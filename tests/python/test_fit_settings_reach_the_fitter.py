"""
The two fit settings, restart and boundary_check, from every entry point.

fit_lmm fits one gene and is where the two settings act. It is reached through
a chain:

    estimate_weights or fit_models -> fit_genes_parallel -> fit_gene -> fit_lmm

The rules tested here:

    1. Every function in the chain has both settings as named arguments, with
       the same defaults: restart=True, boundary_check="step".
    2. A value given at any entry point is the value fit_lmm receives, for
       every gene. A value left out arrives as the default. This holds for
       array input and for AnnData input.
    3. An unknown boundary_check raises ValueError naming the valid values, at
       every entry point, before any gene is fitted. It does not turn into a
       table of failed genes.
    4. A formula with no random effect takes both settings and ignores them. An
       unknown boundary_check is refused there too.
    5. What the settings did comes back up: each gene's diagnostics are in the
       fit that fit_models returns and in what estimate_weights returns, in
       both of its modes.
    6. boundary_check takes effect in parallel worker processes.

For rules 1 to 5 no optimiser is run. Py-BOBYQA is replaced by a stand-in that
returns a fixed stopping point, and fit_lmm is wrapped so that the settings it
receives are recorded. Both replacements exist in this process only, so those
tests fit with one job.

Rule 6 cannot use the replacements, which do not reach a worker process. It
runs the installed optimiser on genes whose grouping variance is zero by
construction, and reads the effect of boundary_check from the diagnostics that
come back. restart has no effect to read there without a fit that exits
uncleanly, so restart in worker processes is not covered.

Not covered here: what the settings do, which is tested where fit_lmm is
tested; DEControl, which no function in the chain reads; the type of restart,
which is not checked by the package.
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
N_GENES = 30
N_DONORS = 6
N_SAMPLES = 2 * N_DONORS
FORMULA = "~ condition + (1|donor)"
FIXED_FORMULA = "~ condition"

DEFAULTS = {"restart": True, "boundary_check": "step"}
VALID_BOUNDARY_CHECKS = ("step", "two_start", "none")

# Py-BOBYQA's exit flags, as fit_lmm reads them.
CLEAN = 0
SLOW_PROGRESS = 2

# Where the stand-in optimiser stops, and how many evaluations it reports.
STOP = 0.5
EVALUATIONS = 10

# Settings as a caller gives them, and what fit_lmm should receive.
SETTINGS = [
    pytest.param({}, DEFAULTS, id="left_out"),
    pytest.param({"restart": True}, DEFAULTS, id="restart_given"),
    pytest.param(
        {"restart": False}, {"restart": False, "boundary_check": "step"}, id="restart_off"
    ),
    pytest.param(
        {"boundary_check": "two_start"},
        {"restart": True, "boundary_check": "two_start"},
        id="two_start",
    ),
    pytest.param(
        {"boundary_check": "none"}, {"restart": True, "boundary_check": "none"}, id="check_off"
    ),
    pytest.param(
        {"restart": False, "boundary_check": "none"},
        {"restart": False, "boundary_check": "none"},
        id="both_off",
    ),
    pytest.param(
        {"restart": False, "boundary_check": "two_start"},
        {"restart": False, "boundary_check": "two_start"},
        id="restart_off_two_start",
    ),
]


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------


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


def _expression_without_donor_variance():
    """
    The same, with each donor's mean removed from every gene. The between-donor
    variance is then exactly zero, and zero is the optimum for theta.
    """
    Y = _expression()
    donor = np.repeat(np.arange(N_DONORS), 2)
    for d in range(N_DONORS):
        columns = donor == d
        Y[:, columns] -= Y[:, columns].mean(axis=1, keepdims=True)
    return Y + 6.0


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


# ---------------------------------------------------------------------------
# The entry points. Each returns (what the function returned, genes fitted).
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# The stand-in for Py-BOBYQA, and the record of what fit_lmm received
# ---------------------------------------------------------------------------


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


class FixedOptimiser:
    """
    A stand-in with no memory between calls, so that it behaves the same for
    every gene however many runs a gene gets.

        "clean"          stops at STOP for every theta, flag 0
        "unclean_first"  stops at STOP; flag 0 if the run started at STOP, which
                         only a restart from this stand-in's own stopping point
                         does, and flag 2 otherwise
        "zero"           stops with every theta at zero, flag 0
    """

    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.n_calls = 0

    def solve(self, objfun, x0, bounds=None, rhobeg=None, rhoend=None, maxfun=None, **_):
        self.n_calls += 1
        x0 = np.asarray(x0, dtype=float)
        flag = CLEAN
        if self.behaviour == "zero":
            x = np.zeros_like(x0)
        else:
            x = np.full_like(x0, STOP)
            if self.behaviour == "unclean_first" and not np.allclose(x0, STOP, rtol=0, atol=1e-9):
                flag = SLOW_PROGRESS
        return _Exit(x, objfun(x), flag, EVALUATIONS)


class Watch:
    def __init__(self, optimiser):
        self.optimiser = optimiser
        self.received = []


_ABSENT = "not received and no default"


@pytest.fixture
def watch(monkeypatch):
    """Install a stand-in optimiser and record the settings each fit_lmm call receives."""

    def install(behaviour="clean"):
        optimiser = FixedOptimiser(behaviour)
        watched = Watch(optimiser)
        real = fitting.fit_lmm
        parameters = inspect.signature(real).parameters

        def recording(*args, **kwargs):
            watched.received.append(
                {
                    name: kwargs.get(
                        name, parameters[name].default if name in parameters else _ABSENT
                    )
                    for name in DEFAULTS
                }
            )
            return real(*args, **kwargs)

        monkeypatch.setattr(fitting, "pybobyqa", optimiser, raising=False)
        monkeypatch.setattr(fitting, "PYBOBYQA_AVAILABLE", True)
        monkeypatch.setattr(fitting, "fit_lmm", recording)
        return watched

    return install


def _statuses(fit):
    return np.asarray(fit.fit_status)


# ---------------------------------------------------------------------------
# 1. The arguments
# ---------------------------------------------------------------------------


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
def test_each_function_in_the_chain_names_both_settings_with_the_same_defaults(function):
    parameters = inspect.signature(function).parameters

    for name, default in DEFAULTS.items():
        assert name in parameters, f"{function.__name__} has no argument {name!r}"
        assert parameters[name].default == default


# ---------------------------------------------------------------------------
# 2. A value given at an entry point is the value fit_lmm receives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize("given, expected", SETTINGS)
def test_settings_given_at_an_entry_point_reach_fit_lmm_for_every_gene(
    watch, entry_point, given, expected
):
    watched = watch("clean")

    _, n_genes = entry_point(given)

    assert len(watched.received) == n_genes
    assert all(received == expected for received in watched.received)
    # The fits went through: one run of the optimiser per gene, none refused.
    assert watched.optimiser.n_calls == n_genes


# ---------------------------------------------------------------------------
# 3. An unknown boundary_check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_an_unknown_boundary_check_raises_at_every_entry_point_before_any_fit(watch, entry_point):
    watched = watch("clean")

    with pytest.raises(ValueError) as raised:
        entry_point({"boundary_check": "bogus"})

    for valid in VALID_BOUNDARY_CHECKS:
        assert valid in str(raised.value)
    assert watched.received == []
    assert watched.optimiser.n_calls == 0


# ---------------------------------------------------------------------------
# 4. A formula with no random effect
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entry_point", FORMULA_ENTRY_POINTS)
@pytest.mark.parametrize("given, expected", SETTINGS)
def test_a_fixed_effects_formula_takes_the_settings_and_ignores_them(
    watch, entry_point, given, expected
):
    watched = watch("clean")

    out, _ = entry_point(given, formula=FIXED_FORMULA)

    assert watched.received == []
    assert watched.optimiser.n_calls == 0
    if entry_point in (_fit_models_array, _fit_models_anndata):
        assert np.all(_statuses(out) == FitStatus.SUCCESS)


@pytest.mark.parametrize("entry_point", FORMULA_ENTRY_POINTS)
def test_an_unknown_boundary_check_is_refused_for_a_fixed_effects_formula_too(watch, entry_point):
    watch("clean")

    with pytest.raises(ValueError) as raised:
        entry_point({"boundary_check": "bogus"}, formula=FIXED_FORMULA)

    for valid in VALID_BOUNDARY_CHECKS:
        assert valid in str(raised.value)


# ---------------------------------------------------------------------------
# 5. What the settings did comes back up
# ---------------------------------------------------------------------------


def _assert_restarted(diagnostics):
    assert diagnostics is not None
    assert diagnostics.restarted is True
    assert diagnostics.n_runs == 2
    assert tuple(diagnostics.exit_flags) == (SLOW_PROGRESS, CLEAN)
    assert tuple(diagnostics.n_feval_runs) == (EVALUATIONS, EVALUATIONS)


def _assert_boundary_record(diagnostics, boundary_check):
    assert diagnostics is not None
    if boundary_check == "none":
        assert diagnostics.n_runs == 1
        assert diagnostics.step_test_drop is None
        assert diagnostics.boundary_rerun is False
    elif boundary_check == "two_start":
        assert diagnostics.n_runs == 2
        assert diagnostics.step_test_drop is None
        assert diagnostics.boundary_rerun is True
    else:
        assert diagnostics.step_test_drop is not None
        assert diagnostics.n_runs == 1 + int(diagnostics.boundary_rerun)


@pytest.mark.parametrize("entry_point", [_fit_models_array, _fit_models_anndata])
def test_fit_models_returns_each_genes_record_of_a_restart(watch, entry_point):
    watch("unclean_first")

    fit, n_genes = entry_point({})

    assert np.all(_statuses(fit) == FitStatus.SUCCESS)
    assert len(fit.diagnostics) == n_genes
    for gene in _gene_names():
        _assert_restarted(fit.diagnostics[gene])


@pytest.mark.parametrize("entry_point", [_fit_models_array, _fit_models_anndata])
def test_fit_models_with_restart_off_reports_the_same_genes_as_failed(watch, entry_point):
    watched = watch("unclean_first")

    fit, n_genes = entry_point({"restart": False})

    assert watched.optimiser.n_calls == n_genes
    assert np.all(_statuses(fit) == FitStatus.FAILED)


@pytest.mark.parametrize("entry_point", [_fit_models_array, _fit_models_anndata])
@pytest.mark.parametrize("boundary_check", VALID_BOUNDARY_CHECKS)
def test_fit_models_returns_each_genes_record_of_the_boundary_check(
    watch, entry_point, boundary_check
):
    watch("zero")

    fit, n_genes = entry_point({"boundary_check": boundary_check})

    # The stand-in stops at zero on every run, so every gene stays at zero.
    assert np.all(_statuses(fit) == FitStatus.BOUNDARY)
    assert len(fit.diagnostics) == n_genes
    for gene in _gene_names():
        _assert_boundary_record(fit.diagnostics[gene], boundary_check)


def test_estimate_weights_returns_each_genes_record_of_a_restart(watch):
    watch("unclean_first")

    (weights, info), n_genes = _estimate_weights_array({})

    assert weights.shape == (n_genes, N_SAMPLES)
    assert np.all(info["converged"])
    assert len(info["gene_diagnostics"]) == n_genes
    for diagnostics in info["gene_diagnostics"]:
        _assert_restarted(diagnostics)


def test_estimate_weights_stores_each_genes_record_of_a_restart_in_the_anndata(watch):
    watch("unclean_first")

    pb, n_genes = _estimate_weights_anndata({})

    assert pb.layers["weights"].shape == (N_SAMPLES, n_genes)
    stored = pb.uns["voom_info"]
    assert np.all(stored["converged"])
    assert len(stored["gene_diagnostics"]) == n_genes
    for diagnostics in stored["gene_diagnostics"]:
        _assert_restarted(diagnostics)


def test_estimate_weights_with_restart_off_has_no_fit_to_build_a_trend_from(watch):
    # Every gene's only run exits uncleanly, so none is converged. This is
    # estimate_weights' existing answer to that: a warning and uniform weights.
    watched = watch("unclean_first")

    with pytest.warns(UserWarning, match="Too few genes with valid model fits"):
        (weights, info), n_genes = _estimate_weights_array({"restart": False})

    assert watched.optimiser.n_calls == n_genes
    np.testing.assert_array_equal(weights, np.ones((n_genes, N_SAMPLES)))
    assert info == {}


@pytest.mark.parametrize("boundary_check", VALID_BOUNDARY_CHECKS)
def test_estimate_weights_returns_each_genes_record_of_the_boundary_check(watch, boundary_check):
    watch("zero")

    (_, info), n_genes = _estimate_weights_array({"boundary_check": boundary_check})

    assert np.all(info["converged"])
    assert np.all(info["hit_lower_bound"])
    assert len(info["gene_diagnostics"]) == n_genes
    for diagnostics in info["gene_diagnostics"]:
        _assert_boundary_record(diagnostics, boundary_check)


# ---------------------------------------------------------------------------
# 6. In parallel worker processes
# ---------------------------------------------------------------------------


def _fit_in_workers(boundary_check):
    X, Z, block_sizes, re_names = _matrices()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitting.fit_genes_parallel(
            Y=_expression_without_donor_variance()[:8],
            X=X,
            Z=Z,
            block_sizes=block_sizes,
            re_names=re_names,
            reml=True,
            n_jobs=2,
            backend="loky",
            verbose=False,
            ddf=None,
            boundary_check=boundary_check,
        )


def test_boundary_check_takes_effect_in_worker_processes():
    unchecked = _fit_in_workers("none")

    # The premise: the installed optimiser puts every one of these genes at zero.
    for result in unchecked:
        assert result["converged"]
        assert result["theta"]["donor"] == 0.0
        assert result["diagnostics"].n_runs == 1
        assert result["diagnostics"].step_test_drop is None

    for result in _fit_in_workers("two_start"):
        assert result["converged"]
        assert result["diagnostics"].n_runs == 2
        assert result["diagnostics"].boundary_rerun is True

    for result in _fit_in_workers("step"):
        assert result["converged"]
        assert result["diagnostics"].step_test_drop is not None
