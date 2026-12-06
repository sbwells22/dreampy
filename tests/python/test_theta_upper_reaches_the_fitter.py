"""
The upper bound on theta, from every entry point.

theta is the ratio of a random effect's standard deviation to the residual
standard deviation, and is what the optimiser searches over. dreampy 0.1.2
searched between 0 and 100. The 100 was a default of fit_lmm that no public
function could change, and nothing recorded why it was there. lme4 has no
upper bound. On the Perez 2022 plasmablast assay R finds a theta of 508 for
one gene, where dreampy stopped at 100.

The bound is now an argument, theta_upper, with a default of infinity, carried
by the same chain as the other fit settings:

    estimate_weights or fit_models -> fit_genes_parallel -> fit_gene -> fit_lmm

The rules tested here:

    1. Every function in the chain has theta_upper as a named argument with a
       default of infinity.
    2. A value given at any entry point is the upper bound the optimiser
       receives, for every gene; the lower bound stays 0. Left out, or given
       as infinity, the optimiser receives no effective bound: infinity, or a
       number of at least 1e20, which is what Py-BOBYQA itself uses to mean
       unbounded. This holds for array input and for AnnData input.
    3. A value that is not a positive number raises ValueError naming the
       argument, at every entry point, before any gene is fitted.
    4. A formula with no random effect takes the argument and ignores it, and
       refuses a value that is not a positive number all the same.
    5. On data whose best theta is well above 100, the default finds a theta
       above 100, and theta_upper=100 stops at 100 as 0.1.2 did.

For rules 1 to 4 no optimiser is run. Py-BOBYQA is replaced by a stand-in that
records the bounds it is given and returns a fixed stopping point. It exists
in this process only, so those tests fit with one job. Rule 5 runs the
installed optimiser.

Not covered here: worker processes; the theta_bounds argument that fit_lmm
already has, and how the two are reconciled; None and True as values; that the
fits of 0.1.2 come back with theta_upper=100 and both other settings off,
which needs the stored outputs of 0.1.2 and is checked by the validation runs.
"""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from dreampy import fitting
from dreampy.de_types import FitStatus
from dreampy.design import build_model_matrices
from dreampy.preprocessing import estimate_weights

SEED = 11
N_GENES = 12
N_DONORS = 6
N_SAMPLES = 2 * N_DONORS
FORMULA = "~ condition + (1|donor)"
FIXED_FORMULA = "~ condition"

# What Py-BOBYQA uses for "no bound".
UNBOUNDED = 1e20

# Where the stand-in optimiser stops, and how many evaluations it reports.
STOP = 0.5
EVALUATIONS = 10

# Values as a caller gives them, and the upper bound the optimiser should receive.
# None stands for no effective bound.
GIVEN = [
    pytest.param({}, None, id="left_out"),
    pytest.param({"theta_upper": np.inf}, None, id="infinity"),
    pytest.param({"theta_upper": 100.0}, 100.0, id="one_hundred"),
    pytest.param({"theta_upper": 100}, 100.0, id="an_integer"),
    pytest.param({"theta_upper": 7.5}, 7.5, id="seven_and_a_half"),
]

NOT_A_POSITIVE_NUMBER = [
    pytest.param(0.0, id="zero"),
    pytest.param(-1.0, id="negative"),
    pytest.param(np.nan, id="nan"),
    pytest.param("100", id="a_string"),
]


# =============================================================================
# The data
# =============================================================================


def _metadata():
    return pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], N_DONORS),
            "donor": np.repeat([f"d{i}" for i in range(N_DONORS)], 2),
            "lib_size": np.full(N_SAMPLES, 1e6),
        },
        index=[f"s{i:02d}" for i in range(N_SAMPLES)],
    )


def _gene_names():
    return np.array([f"g{i:02d}" for i in range(N_GENES)])


def _expression():
    """Log2 counts per million, genes by samples, with a spread of mean expression."""
    rng = np.random.default_rng(SEED)
    donor_effect = np.repeat(rng.normal(0.0, 0.5, size=(N_GENES, N_DONORS)), 2, axis=1)
    noise = rng.normal(0.0, 0.3, size=(N_GENES, N_SAMPLES))
    return rng.uniform(2.0, 10.0, size=(N_GENES, 1)) + donor_effect + noise


def _anndata(Y):
    """Samples by genes, as the pipeline passes it."""
    return AnnData(
        X=Y.T.astype(np.float64).copy(),
        obs=_metadata(),
        var=pd.DataFrame(index=_gene_names()),
    )


def _matrices(formula=FORMULA):
    X, _coef_names, Z, block_sizes, re_names, _clean, _warnings = build_model_matrices(
        formula, _metadata(), verbose=False
    )
    return X, Z, block_sizes, re_names


# =============================================================================
# The entry points. Each returns (what the function returned, genes fitted).
# =============================================================================


def _fit_lmm(settings, formula=FORMULA):
    X, Z, block_sizes, re_names = _matrices(formula)
    result = fitting.fit_lmm(
        y=_expression()[0],
        X=X,
        Z=Z,
        block_sizes=block_sizes,
        re_names=re_names,
        reml=True,
        **settings,
    )
    return result, 1


def _fit_gene(settings, formula=FORMULA):
    X, Z, block_sizes, re_names = _matrices(formula)
    result = fitting.fit_gene(
        y=_expression()[0],
        X=X,
        Z=Z,
        block_sizes=block_sizes,
        re_names=re_names,
        reml=True,
        ddf=None,
        **settings,
    )
    return result, 1


def _fit_genes_parallel(settings, formula=FORMULA):
    X, Z, block_sizes, re_names = _matrices(formula)
    results = fitting.fit_genes_parallel(
        Y=_expression(),
        X=X,
        Z=Z,
        block_sizes=block_sizes,
        re_names=re_names,
        reml=True,
        n_jobs=1,
        verbose=False,
        ddf=None,
        **settings,
    )
    return results, N_GENES


def _fit_models_array(settings, formula=FORMULA):
    fit = fitting.fit_models(
        _expression(),
        formula,
        _metadata(),
        gene_names=_gene_names(),
        ddf=None,
        n_jobs=1,
        show_progress=False,
        **settings,
    )
    return fit, N_GENES


def _fit_models_anndata(settings, formula=FORMULA):
    fit = fitting.fit_models(
        _anndata(_expression()), formula, ddf=None, n_jobs=1, show_progress=False, **settings
    )
    return fit, N_GENES


def _estimate_weights_array(settings, formula=FORMULA):
    metadata = _metadata()
    out = estimate_weights(
        _expression(),
        formula,
        metadata,
        metadata["lib_size"].to_numpy(),
        span=0.5,
        n_jobs=1,
        quiet=True,
        **settings,
    )
    return out, N_GENES


def _estimate_weights_anndata(settings, formula=FORMULA):
    out = estimate_weights(
        _anndata(_expression()), formula, span=0.5, n_jobs=1, quiet=True, **settings
    )
    return out, N_GENES


ENTRY_POINTS = [
    pytest.param(_fit_lmm, id="fit_lmm"),
    pytest.param(_fit_gene, id="fit_gene"),
    pytest.param(_fit_genes_parallel, id="fit_genes_parallel"),
    pytest.param(_fit_models_array, id="fit_models-array"),
    pytest.param(_fit_models_anndata, id="fit_models-anndata"),
    pytest.param(_estimate_weights_array, id="estimate_weights-array"),
    pytest.param(_estimate_weights_anndata, id="estimate_weights-anndata"),
]

# The entry points that take a formula, for the fixed-effects cases.
FORMULA_ENTRY_POINTS = [
    pytest.param(_fit_models_array, id="fit_models-array"),
    pytest.param(_fit_models_anndata, id="fit_models-anndata"),
    pytest.param(_estimate_weights_array, id="estimate_weights-array"),
    pytest.param(_estimate_weights_anndata, id="estimate_weights-anndata"),
]


# =============================================================================
# The stand-in for Py-BOBYQA
# =============================================================================


class _Exit:
    """What pybobyqa.solve returns, as far as fit_lmm reads it."""

    EXIT_SUCCESS = 0
    EXIT_MAXFUN_WARNING = 1

    def __init__(self, x, f, flag, nf):
        self.x = x
        self.f = f
        self.flag = flag
        self.nf = nf
        self.msg = f"stand-in exit, flag {flag}"


class RecordingOptimiser:
    """Stops at STOP for every theta with a clean exit, and keeps the bounds of each call."""

    def __init__(self):
        self.lower = []
        self.upper = []

    @property
    def n_calls(self):
        return len(self.upper)

    def solve(self, objfun, x0, bounds=None, rhobeg=None, rhoend=None, maxfun=None, **_):
        lower, upper = (None, None) if bounds is None else bounds
        self.lower.append(None if lower is None else np.array(lower, dtype=float))
        self.upper.append(None if upper is None else np.array(upper, dtype=float))
        x = np.full_like(np.asarray(x0, dtype=float), STOP)
        return _Exit(x, objfun(x), 0, EVALUATIONS)


@pytest.fixture
def optimiser(monkeypatch):
    stand_in = RecordingOptimiser()
    monkeypatch.setattr(fitting, "pybobyqa", stand_in, raising=False)
    monkeypatch.setattr(fitting, "PYBOBYQA_AVAILABLE", True)
    return stand_in


def _quietly(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


# =============================================================================
# 1. The argument
# =============================================================================


@pytest.mark.parametrize(
    "function",
    [
        fitting.fit_lmm,
        fitting.fit_gene,
        fitting.fit_genes_parallel,
        fitting.fit_models,
        estimate_weights,
    ],
    ids=lambda f: f.__name__,
)
def test_each_function_in_the_chain_names_theta_upper_with_a_default_of_infinity(function):
    parameters = inspect.signature(function).parameters

    assert "theta_upper" in parameters, f"{function.__name__} has no argument 'theta_upper'"
    assert parameters["theta_upper"].default == np.inf


# =============================================================================
# 2. A value given at an entry point is the bound the optimiser receives
# =============================================================================


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize("given, expected", GIVEN)
def test_theta_upper_given_at_an_entry_point_reaches_the_optimiser_for_every_gene(
    optimiser, entry_point, given, expected
):
    _, n_genes = _quietly(entry_point, given)

    # One run per gene: the stand-in stops cleanly and away from zero.
    assert optimiser.n_calls == n_genes
    for lower, upper in zip(optimiser.lower, optimiser.upper):
        if expected is None:
            assert upper is None or np.all(upper >= UNBOUNDED), upper
        else:
            assert upper is not None
            np.testing.assert_array_equal(upper, expected)
        assert lower is not None
        np.testing.assert_array_equal(lower, 0.0)


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_the_fits_go_through_under_a_bound(optimiser, entry_point):
    """Anchor for the test above: nothing was refused or failed on the way."""
    out, _ = _quietly(entry_point, {"theta_upper": 100.0})

    if hasattr(out, "fit_status"):
        assert np.all(np.asarray(out.fit_status) != FitStatus.FAILED)
    elif isinstance(out, list):
        assert all(result["converged"] for result in out)
    elif isinstance(out, dict):
        assert out["converged"]
    elif hasattr(out, "converged"):
        assert out.converged


# =============================================================================
# 3. A value that is not a positive number
# =============================================================================


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize("value", NOT_A_POSITIVE_NUMBER)
def test_a_theta_upper_that_is_not_a_positive_number_raises_before_any_fit(
    optimiser, entry_point, value
):
    """Without the check, fit_gene would turn the error into a table of failed genes."""
    with pytest.raises(ValueError, match="theta_upper"):
        entry_point({"theta_upper": value})

    assert optimiser.n_calls == 0


# =============================================================================
# 4. A formula with no random effect
# =============================================================================


@pytest.mark.parametrize("entry_point", FORMULA_ENTRY_POINTS)
def test_a_fixed_effects_formula_takes_theta_upper_and_ignores_it(optimiser, entry_point):
    _quietly(entry_point, {"theta_upper": 100.0}, FIXED_FORMULA)

    assert optimiser.n_calls == 0


@pytest.mark.parametrize("entry_point", FORMULA_ENTRY_POINTS)
@pytest.mark.parametrize("value", NOT_A_POSITIVE_NUMBER)
def test_a_fixed_effects_formula_refuses_a_theta_upper_that_is_not_a_positive_number(
    entry_point, value
):
    with pytest.raises(ValueError, match="theta_upper"):
        entry_point({"theta_upper": value}, FIXED_FORMULA)


# =============================================================================
# 5. What the bound does to a fit
# =============================================================================

WIDE_DONORS = 8
PER_DONOR = 3


def _wide_metadata():
    return pd.DataFrame(
        {"donor": np.repeat([f"d{i}" for i in range(WIDE_DONORS)], PER_DONOR)},
        index=[f"s{i:02d}" for i in range(WIDE_DONORS * PER_DONOR)],
    )


def _response_with_a_large_donor_effect():
    """
    One gene whose donors differ by about 5 and whose samples within a donor
    differ by about 0.02, so that the best theta is in the hundreds.
    """
    rng = np.random.default_rng(SEED)
    donor_effect = np.repeat(rng.normal(0.0, 5.0, size=WIDE_DONORS), PER_DONOR)
    noise = rng.normal(0.0, 0.02, size=WIDE_DONORS * PER_DONOR)
    return (8.0 + donor_effect + noise)[None, :]


def _theta(**settings):
    fit = fitting.fit_models(
        _response_with_a_large_donor_effect(),
        "~ (1|donor)",
        _wide_metadata(),
        gene_names=np.array(["g0"]),
        ddf=None,
        n_jobs=1,
        show_progress=False,
        **settings,
    )
    assert np.asarray(fit.fit_status)[0] != FitStatus.FAILED
    return float(fit.theta["donor"][0])


def test_by_default_theta_can_pass_one_hundred():
    """0.1.2 stopped at 100."""
    assert _quietly(_theta) > 100.0


def test_theta_upper_of_one_hundred_stops_theta_at_one_hundred():
    assert _quietly(_theta, theta_upper=100.0) == pytest.approx(100.0, rel=1e-6)


def test_a_bound_above_the_best_theta_changes_nothing():
    unbounded = _quietly(_theta)

    assert _quietly(_theta, theta_upper=1e6) == pytest.approx(unbounded, rel=1e-3)
