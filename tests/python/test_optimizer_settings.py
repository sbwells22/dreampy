"""
The optimiser settings, optimizer, maxiter and tol, from every entry point.

fit_lmm fits one gene and is where the optimiser runs. It is reached through
a chain:

    estimate_weights or fit_models -> fit_genes_parallel -> fit_gene -> fit_lmm

The rules tested here:

    1. Every function in the chain has the three settings as named arguments,
       with the same defaults: optimizer="bobyqa", maxiter=100, tol=1e-8.
    2. A value given at any entry point is the value fit_lmm receives, for
       every gene, and the value the optimiser is run with. Py-BOBYQA gets
       tol as its final radius and ten times maxiter as its evaluation
       limit; L-BFGS-B gets maxiter as its iteration limit and tol as both
       of its tolerances.
    3. optimizer is "bobyqa" or "lbfgsb". Anything else, "auto" included,
       raises ValueError naming the two, at every entry point, before any
       gene is fitted, and for a formula with no random effect too.
    4. maxiter is a whole number of at least 1, and tol a finite number above
       zero. Another type raises TypeError and another value ValueError, at
       every entry point, before any gene is fitted, and for a formula with
       no random effect too. A boolean is neither.
    5. A mixed model with optimizer="bobyqa" and no Py-BOBYQA raises
       ImportError that names the package and how to install it, at every
       entry point, before any gene is fitted. Nothing falls back to
       L-BFGS-B. A model with no random effect does not need Py-BOBYQA, and
       optimizer="lbfgsb" runs without it.
    6. The optimiser is never changed inside a fit. If Py-BOBYQA raises on a
       gene, fit_lmm raises; through fit_gene that gene is a failed feature
       with the error as its message, and the other genes are fitted. The
       same holds for a run after the first: a restart, or the run the
       boundary check makes.
    7. fit_gene and fit_genes_parallel refuse a keyword argument fit_lmm
       does not take, with TypeError, before any gene is fitted. The
       arguments of fit_lmm that have no name of their own on those two
       still pass through.

No optimiser is run but L-BFGS-B, where a test asks for it. Py-BOBYQA is
replaced by a stand-in that returns a fixed stopping point and records what
it was given; fit_lmm and scipy's minimize are wrapped so that their calls
are recorded. The replacements exist in this process only, so every fit
here uses one job.

Not covered here: what restart and boundary_check do, which is tested in
test_restart_and_boundary_check.py; the settings in worker processes; that
L-BFGS-B reaches the same optimum as Py-BOBYQA, which it does not always.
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
# The grouping variable arm has one member for each level of condition, so
# design cleaning removes its random effect and the model is fixed-effects.
CLEANED_TO_FIXED_FORMULA = "~ condition + (1|arm)"

DEFAULTS = {"optimizer": "bobyqa", "maxiter": 100, "tol": 1e-8}
VALID_OPTIMIZERS = ("bobyqa", "lbfgsb")

# Where the stand-in optimiser stops, and the text of the error it can raise.
STOP = 0.5
ERROR_TEXT = "the trust region step failed"

# Py-BOBYQA's exit flags, as fit_lmm reads them.
CLEAN = 0
SLOW_PROGRESS = 2


# =============================================================================
# The data
# =============================================================================


def _metadata():
    metadata = pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], N_DONORS),
            "donor": np.repeat([f"d{i}" for i in range(N_DONORS)], 2),
            "lib_size": np.full(N_SAMPLES, 1e6),
        },
        index=[f"s{i:02d}" for i in range(N_SAMPLES)],
    )
    metadata["arm"] = metadata["condition"].map({"a": "x", "b": "y"})
    return metadata


def _gene_names():
    return np.array([f"g{i:02d}" for i in range(N_GENES)])


def _expression():
    """Log2 counts per million, genes by samples, with a donor effect in every gene."""
    rng = np.random.default_rng(SEED)
    donor_effect = np.repeat(rng.normal(0.0, 0.5, size=(N_GENES, N_DONORS)), 2, axis=1)
    noise = rng.normal(0.0, 0.3, size=(N_GENES, N_SAMPLES))
    return rng.uniform(2.0, 10.0, size=(N_GENES, 1)) + donor_effect + noise


def _anndata():
    """Samples by genes, as the pipeline passes it."""
    return AnnData(
        X=_expression().T.astype(np.float64).copy(),
        obs=_metadata(),
        var=pd.DataFrame(index=_gene_names()),
    )


def _matrices(formula):
    X, _coef_names, Z, block_sizes, re_names, _clean, _warnings = build_model_matrices(
        formula, _metadata()
    )
    return X, Z, block_sizes, re_names


# =============================================================================
# The entry points. Each returns (what the function returned, genes fitted).
# =============================================================================


def _fit_lmm(settings, formula=FORMULA):
    X, Z, block_sizes, re_names = _matrices(formula)
    result = fitting.fit_lmm(
        _expression()[0], X, Z, block_sizes, re_names=re_names, reml=True, **settings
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
        **settings,
    )
    return fit, N_GENES


def _fit_models_anndata(settings, formula=FORMULA):
    fit = fitting.fit_models(_anndata(), formula, ddf=None, n_jobs=1, **settings)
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
        **settings,
    )
    return out, N_GENES


def _estimate_weights_anndata(settings, formula=FORMULA):
    out = estimate_weights(_anndata(), formula, span=0.5, n_jobs=1, **settings)
    return out, N_GENES


# Those that go through fit_gene, so that a call of fit_lmm can be counted.
THROUGH_FIT_GENE = [
    pytest.param(_fit_gene, id="fit_gene"),
    pytest.param(_fit_genes_parallel, id="fit_genes_parallel"),
    pytest.param(_fit_models_array, id="fit_models-array"),
    pytest.param(_fit_models_anndata, id="fit_models-anndata"),
    pytest.param(_estimate_weights_array, id="estimate_weights-array"),
    pytest.param(_estimate_weights_anndata, id="estimate_weights-anndata"),
]

ENTRY_POINTS = [pytest.param(_fit_lmm, id="fit_lmm"), *THROUGH_FIT_GENE]

# The entry points that can be given a model with no random effect.
FIXED_ENTRY_POINTS = THROUGH_FIT_GENE

# The two that take a formula and return a fit object.
FIT_MODELS = [
    pytest.param(_fit_models_array, id="fit_models-array"),
    pytest.param(_fit_models_anndata, id="fit_models-anndata"),
]


# =============================================================================
# The stand-in for Py-BOBYQA, and the record of what was called
# =============================================================================


class _Exit:
    """What pybobyqa.solve returns, as far as fit_lmm reads it."""

    EXIT_SUCCESS = 0
    EXIT_MAXFUN_WARNING = 1

    def __init__(self, x, f, flag):
        self.x = x
        self.f = f
        self.flag = flag
        self.nf = 10
        self.msg = f"stand-in exit, flag {flag}"


class StandInOptimiser:
    """
    Stops every run at STOP for every theta, with a clean exit, and records
    what it was given.

        raises_on   the numbers of the calls, counted from 1, that raise
                    RuntimeError(ERROR_TEXT) in place of returning
        flags       the exit flag of each call that returns, by its number;
                    a call not named exits cleanly
        stops       where a call stops, by its number; a call not named
                    stops at STOP
    """

    def __init__(self, raises_on=(), flags=None, stops=None):
        self.raises_on = set(raises_on)
        self.flags = dict(flags or {})
        self.stops = dict(stops or {})
        self.calls = []

    @property
    def n_calls(self):
        return len(self.calls)

    def solve(self, objfun, x0, bounds=None, rhobeg=None, rhoend=None, maxfun=None, **_):
        self.calls.append({"rhoend": rhoend, "maxfun": maxfun})
        number = len(self.calls)
        if number in self.raises_on:
            raise RuntimeError(ERROR_TEXT)
        x = np.full_like(np.asarray(x0, dtype=float), self.stops.get(number, STOP))
        return _Exit(x, objfun(x), self.flags.get(number, CLEAN))


class Watch:
    def __init__(self, optimiser):
        self.optimiser = optimiser
        self.received = []  # the three settings of each fit_lmm call
        self.keywords = []  # every keyword argument of each fit_lmm call
        self.lbfgsb_options = []  # the options of each L-BFGS-B run


_ABSENT = "not received and no default"


@pytest.fixture
def watch(monkeypatch):
    """
    Install the stand-in for Py-BOBYQA and record the calls of fit_lmm and of
    L-BFGS-B. With installed=False the package is made to look as it does
    when Py-BOBYQA is not installed.
    """

    def install(installed=True, **behaviour):
        optimiser = StandInOptimiser(**behaviour)
        watched = Watch(optimiser)
        real_fit_lmm = fitting.fit_lmm
        real_minimize = fitting.minimize
        parameters = inspect.signature(real_fit_lmm).parameters

        def recording_fit_lmm(*args, **kwargs):
            watched.received.append(
                {
                    name: kwargs.get(
                        name, parameters[name].default if name in parameters else _ABSENT
                    )
                    for name in DEFAULTS
                }
            )
            watched.keywords.append(dict(kwargs))
            return real_fit_lmm(*args, **kwargs)

        def recording_minimize(*args, **kwargs):
            watched.lbfgsb_options.append(dict(kwargs.get("options", {})))
            return real_minimize(*args, **kwargs)

        if installed:
            monkeypatch.setattr(fitting, "pybobyqa", optimiser, raising=False)
        monkeypatch.setattr(fitting, "PYBOBYQA_AVAILABLE", installed)
        monkeypatch.setattr(fitting, "fit_lmm", recording_fit_lmm)
        monkeypatch.setattr(fitting, "minimize", recording_minimize)
        return watched

    return install


def _quietly(entry_point, settings, formula=FORMULA):
    """Call an entry point with the warnings a failed feature brings left out."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return entry_point(settings, formula=formula)


# =============================================================================
# 1. The arguments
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
@pytest.mark.parametrize("name", list(DEFAULTS))
def test_each_function_in_the_chain_names_the_setting_with_the_same_default(function, name):
    parameters = inspect.signature(function).parameters

    assert name in parameters, f"{function.__name__} has no argument {name!r}"
    assert parameters[name].default == DEFAULTS[name]


# =============================================================================
# 2. A value given at an entry point is what fit_lmm and the optimiser get
# =============================================================================

SETTINGS = [
    pytest.param({}, DEFAULTS, id="left_out"),
    pytest.param({"optimizer": "bobyqa"}, DEFAULTS, id="bobyqa_given"),
    pytest.param({"maxiter": 37}, {**DEFAULTS, "maxiter": 37}, id="maxiter"),
    pytest.param({"tol": 1e-5}, {**DEFAULTS, "tol": 1e-5}, id="tol"),
    pytest.param({"optimizer": "lbfgsb"}, {**DEFAULTS, "optimizer": "lbfgsb"}, id="lbfgsb"),
    pytest.param(
        {"optimizer": "lbfgsb", "maxiter": 37, "tol": 1e-5},
        {"optimizer": "lbfgsb", "maxiter": 37, "tol": 1e-5},
        id="all_three",
    ),
]


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize("given, expected", SETTINGS)
def test_settings_given_at_an_entry_point_reach_fit_lmm_for_every_gene(
    watch, entry_point, given, expected
):
    watched = watch()

    _, n_genes = entry_point(given)

    assert len(watched.received) == n_genes
    assert all(received == expected for received in watched.received)


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_py_bobyqa_gets_tol_as_its_final_radius(watch, entry_point):
    watched = watch()

    _, n_genes = entry_point({"tol": 1e-5})

    assert watched.optimiser.n_calls >= n_genes
    assert all(call["rhoend"] == 1e-5 for call in watched.optimiser.calls)


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_py_bobyqa_gets_ten_times_maxiter_as_its_evaluation_limit(watch, entry_point):
    watched = watch()

    _, n_genes = entry_point({"maxiter": 37})

    assert watched.optimiser.n_calls >= n_genes
    assert all(call["maxfun"] == 370 for call in watched.optimiser.calls)


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_py_bobyqa_gets_the_defaults_when_nothing_is_given(watch, entry_point):
    watched = watch()

    entry_point({})

    assert all(call == {"rhoend": 1e-8, "maxfun": 1000} for call in watched.optimiser.calls)


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_the_default_optimiser_does_not_run_l_bfgs_b(watch, entry_point):
    watched = watch()

    entry_point({})

    assert watched.lbfgsb_options == []


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_lbfgsb_is_run_when_asked_for_and_py_bobyqa_is_not(watch, entry_point):
    watched = watch()

    _, n_genes = entry_point({"optimizer": "lbfgsb"})

    assert len(watched.lbfgsb_options) >= n_genes
    assert watched.optimiser.n_calls == 0


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_l_bfgs_b_gets_maxiter_as_its_iteration_limit(watch, entry_point):
    watched = watch()

    entry_point({"optimizer": "lbfgsb", "maxiter": 37})

    assert all(options["maxiter"] == 37 for options in watched.lbfgsb_options)


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize("tolerance", ["ftol", "gtol"])
def test_l_bfgs_b_gets_tol_as_each_of_its_tolerances(watch, entry_point, tolerance):
    watched = watch()

    entry_point({"optimizer": "lbfgsb", "tol": 1e-5})

    assert all(options[tolerance] == 1e-5 for options in watched.lbfgsb_options)


@pytest.mark.parametrize("entry_point", FIXED_ENTRY_POINTS)
@pytest.mark.parametrize("given, expected", SETTINGS)
def test_a_model_with_no_random_effect_takes_the_settings_and_ignores_them(
    watch, entry_point, given, expected
):
    watched = watch()

    entry_point(given, formula=FIXED_FORMULA)

    assert watched.received == []
    assert watched.optimiser.n_calls == 0
    assert watched.lbfgsb_options == []


# =============================================================================
# 3. An unknown optimizer
# =============================================================================

UNKNOWN_OPTIMIZERS = [
    pytest.param("auto", id="auto"),
    pytest.param("BOBYQA", id="upper_case"),
    pytest.param("bogus", id="bogus"),
    pytest.param(None, id="none"),
    pytest.param(1, id="a_number"),
]


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize("value", UNKNOWN_OPTIMIZERS)
def test_an_unknown_optimizer_raises_at_every_entry_point_before_any_fit(watch, entry_point, value):
    watched = watch()

    with pytest.raises(ValueError) as raised:
        entry_point({"optimizer": value})

    for valid in VALID_OPTIMIZERS:
        assert valid in str(raised.value)
    assert watched.optimiser.n_calls == 0
    assert watched.lbfgsb_options == []


@pytest.mark.parametrize("entry_point", THROUGH_FIT_GENE)
def test_an_unknown_optimizer_does_not_reach_fit_lmm(watch, entry_point):
    watched = watch()

    with pytest.raises(ValueError):
        entry_point({"optimizer": "bogus"})

    assert watched.received == []


@pytest.mark.parametrize("entry_point", FIXED_ENTRY_POINTS)
@pytest.mark.parametrize("value", UNKNOWN_OPTIMIZERS)
def test_an_unknown_optimizer_is_refused_for_a_model_with_no_random_effect_too(
    watch, entry_point, value
):
    watch()

    with pytest.raises(ValueError) as raised:
        entry_point({"optimizer": value}, formula=FIXED_FORMULA)

    for valid in VALID_OPTIMIZERS:
        assert valid in str(raised.value)


# =============================================================================
# 4. maxiter and tol
# =============================================================================

WRONG_TYPE = [
    pytest.param({"maxiter": True}, id="maxiter_true"),
    pytest.param({"maxiter": False}, id="maxiter_false"),
    pytest.param({"maxiter": 100.0}, id="maxiter_float"),
    pytest.param({"maxiter": "100"}, id="maxiter_text"),
    pytest.param({"maxiter": None}, id="maxiter_none"),
    pytest.param({"tol": True}, id="tol_true"),
    pytest.param({"tol": "1e-8"}, id="tol_text"),
    pytest.param({"tol": None}, id="tol_none"),
    pytest.param({"tol": 1e-8 + 0j}, id="tol_complex"),
]

WRONG_VALUE = [
    pytest.param({"maxiter": 0}, id="maxiter_zero"),
    pytest.param({"maxiter": -5}, id="maxiter_negative"),
    pytest.param({"tol": 0.0}, id="tol_zero"),
    pytest.param({"tol": -1e-8}, id="tol_negative"),
    pytest.param({"tol": np.nan}, id="tol_nan"),
    pytest.param({"tol": np.inf}, id="tol_infinite"),
]

ACCEPTED = [
    pytest.param({"maxiter": 1}, {**DEFAULTS, "maxiter": 1}, id="maxiter_one"),
    pytest.param(
        {"maxiter": np.int64(50)}, {**DEFAULTS, "maxiter": 50}, id="maxiter_numpy_integer"
    ),
    pytest.param({"tol": np.float64(1e-6)}, {**DEFAULTS, "tol": 1e-6}, id="tol_numpy_float"),
    pytest.param({"tol": 1}, {**DEFAULTS, "tol": 1}, id="tol_whole_number"),
]


def _name_of(setting):
    return next(iter(setting))


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize("setting", WRONG_TYPE)
def test_a_setting_of_the_wrong_type_raises_at_every_entry_point_before_any_fit(
    watch, entry_point, setting
):
    watched = watch()

    with pytest.raises(TypeError, match=_name_of(setting)):
        entry_point(setting)

    assert watched.optimiser.n_calls == 0


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize("setting", WRONG_VALUE)
def test_a_setting_out_of_range_raises_at_every_entry_point_before_any_fit(
    watch, entry_point, setting
):
    watched = watch()

    with pytest.raises(ValueError, match=_name_of(setting)):
        entry_point(setting)

    assert watched.optimiser.n_calls == 0


@pytest.mark.parametrize("entry_point", THROUGH_FIT_GENE)
@pytest.mark.parametrize(
    "setting", [{"maxiter": 100.0}, {"maxiter": 0}, {"tol": "1e-8"}, {"tol": 0.0}], ids=str
)
def test_a_refused_setting_does_not_reach_fit_lmm(watch, entry_point, setting):
    watched = watch()

    with pytest.raises((TypeError, ValueError)):
        entry_point(setting)

    assert watched.received == []


@pytest.mark.parametrize("entry_point", FIXED_ENTRY_POINTS)
@pytest.mark.parametrize("setting", WRONG_TYPE)
def test_the_wrong_type_is_refused_for_a_model_with_no_random_effect_too(
    watch, entry_point, setting
):
    watch()

    with pytest.raises(TypeError, match=_name_of(setting)):
        entry_point(setting, formula=FIXED_FORMULA)


@pytest.mark.parametrize("entry_point", FIXED_ENTRY_POINTS)
@pytest.mark.parametrize("setting", WRONG_VALUE)
def test_a_value_out_of_range_is_refused_for_a_model_with_no_random_effect_too(
    watch, entry_point, setting
):
    watch()

    with pytest.raises(ValueError, match=_name_of(setting)):
        entry_point(setting, formula=FIXED_FORMULA)


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize("given, expected", ACCEPTED)
def test_the_edges_of_what_is_accepted(watch, entry_point, given, expected):
    watched = watch()

    _, n_genes = entry_point(given)

    assert len(watched.received) == n_genes
    assert all(received == expected for received in watched.received)


# =============================================================================
# 5. Py-BOBYQA is not installed
# =============================================================================


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize("given", [{}, {"optimizer": "bobyqa"}], ids=["left_out", "given"])
def test_a_mixed_model_without_py_bobyqa_raises_at_every_entry_point(watch, entry_point, given):
    watch(installed=False)

    with pytest.raises(ImportError):
        entry_point(given)


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize("words", ["Py-BOBYQA", "pip install Py-BOBYQA", "lbfgsb"])
def test_the_error_names_the_package_how_to_install_it_and_the_other_optimiser(
    watch, entry_point, words
):
    watch(installed=False)

    with pytest.raises(ImportError, match=words):
        entry_point({})


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_nothing_falls_back_to_l_bfgs_b_without_py_bobyqa(watch, entry_point):
    watched = watch(installed=False)

    with pytest.raises(ImportError):
        entry_point({})

    assert watched.lbfgsb_options == []


@pytest.mark.parametrize("entry_point", THROUGH_FIT_GENE)
def test_no_gene_is_fitted_without_py_bobyqa(watch, entry_point):
    watched = watch(installed=False)

    with pytest.raises(ImportError):
        entry_point({})

    assert watched.received == []


@pytest.mark.parametrize(
    "entry_point",
    [
        pytest.param(_fit_gene, id="fit_gene"),
        pytest.param(_fit_genes_parallel, id="fit_genes_parallel"),
        pytest.param(_estimate_weights_array, id="estimate_weights-array"),
        pytest.param(_estimate_weights_anndata, id="estimate_weights-anndata"),
    ],
)
def test_a_model_with_no_random_effect_does_not_need_py_bobyqa(watch, entry_point):
    watch(installed=False)

    entry_point({}, formula=FIXED_FORMULA)


@pytest.mark.parametrize("entry_point", FIT_MODELS)
def test_a_fixed_effects_fit_without_py_bobyqa_succeeds_for_every_gene(watch, entry_point):
    watch(installed=False)

    fit, _ = entry_point({}, formula=FIXED_FORMULA)

    assert np.all(np.asarray(fit.fit_status) == FitStatus.SUCCESS)


@pytest.mark.parametrize(
    "entry_point",
    [
        pytest.param(_fit_models_anndata, id="fit_models-anndata"),
        pytest.param(_estimate_weights_array, id="estimate_weights-array"),
        pytest.param(_estimate_weights_anndata, id="estimate_weights-anndata"),
    ],
)
def test_a_model_whose_random_effect_is_removed_by_cleaning_does_not_need_py_bobyqa(
    watch, entry_point
):
    watch(installed=False)

    _quietly(entry_point, {}, formula=CLEANED_TO_FIXED_FORMULA)


def test_the_model_cleaned_of_its_random_effect_is_a_fixed_effects_fit(watch):
    watch(installed=False)

    fit, _ = _quietly(_fit_models_array, {}, formula=CLEANED_TO_FIXED_FORMULA)

    assert fit.method == "lm"


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_lbfgsb_runs_without_py_bobyqa(watch, entry_point):
    watched = watch(installed=False)

    _, n_genes = entry_point({"optimizer": "lbfgsb"})

    assert len(watched.lbfgsb_options) >= n_genes


@pytest.mark.parametrize("entry_point", FIT_MODELS)
def test_lbfgsb_without_py_bobyqa_fits_every_gene(watch, entry_point):
    watch(installed=False)

    fit, _ = entry_point({"optimizer": "lbfgsb"})

    assert not np.any(np.asarray(fit.fit_status) == FitStatus.FAILED)


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_an_unknown_optimizer_is_reported_before_the_missing_package(watch, entry_point):
    watch(installed=False)

    with pytest.raises(ValueError):
        entry_point({"optimizer": "auto"})


# =============================================================================
# 6. The optimiser is never changed inside a fit
# =============================================================================


def test_fit_lmm_raises_what_py_bobyqa_raised(watch):
    watch(raises_on=[1])

    with pytest.raises(RuntimeError, match=ERROR_TEXT):
        _fit_lmm({})


def test_fit_lmm_does_not_run_l_bfgs_b_after_py_bobyqa_raised(watch):
    watched = watch(raises_on=[1])

    with pytest.raises(RuntimeError):
        _fit_lmm({})

    assert watched.lbfgsb_options == []


def test_fit_lmm_raises_when_the_restart_raises(watch):
    # The first run exits uncleanly, so the fit is run again; that run raises.
    watched = watch(flags={1: SLOW_PROGRESS}, raises_on=[2])

    with pytest.raises(RuntimeError, match=ERROR_TEXT):
        _fit_lmm({"restart": True, "boundary_check": "none"})

    assert watched.optimiser.n_calls == 2
    assert watched.lbfgsb_options == []


def test_fit_lmm_raises_when_the_run_of_the_boundary_check_raises(watch):
    # The first run stops at zero, which is not the optimum of this gene. The
    # step test asks for another run, and that run raises.
    watched = watch(stops={1: 0.0}, raises_on=[2])

    with pytest.raises(RuntimeError, match=ERROR_TEXT):
        _fit_lmm({"restart": False, "boundary_check": "step"})

    assert watched.optimiser.n_calls == 2
    assert watched.lbfgsb_options == []


def test_the_first_run_alone_is_the_result_when_nothing_asks_for_another(watch):
    # The counterpart of the two tests above: with both off, the second call
    # that would raise is never made.
    watched = watch(flags={1: SLOW_PROGRESS}, raises_on=[2])

    _fit_lmm({"restart": False, "boundary_check": "none"})

    assert watched.optimiser.n_calls == 1


def test_through_fit_gene_the_gene_is_a_failed_feature(watch):
    watch(raises_on=[1])

    result, _ = _fit_gene({})

    assert not result.converged


def test_through_fit_gene_the_error_is_the_message_of_the_feature(watch):
    watch(raises_on=[1])

    result, _ = _fit_gene({})

    assert ERROR_TEXT in result.error


def test_through_fit_gene_l_bfgs_b_is_not_run(watch):
    watched = watch(raises_on=[1])

    _fit_gene({})

    assert watched.lbfgsb_options == []


def test_no_warning_announces_a_change_of_optimiser(watch):
    watch(raises_on=[1])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _fit_gene({})

    assert not any("falling back" in str(warning.message) for warning in caught)


@pytest.mark.parametrize("entry_point", FIT_MODELS)
def test_the_gene_py_bobyqa_raised_on_is_the_one_failed_feature(watch, entry_point):
    # One run for each gene, in order, so the first call is the first gene.
    watch(raises_on=[1])

    fit, _ = _quietly(entry_point, {"restart": False, "boundary_check": "none"})

    status = np.asarray(fit.fit_status)
    assert status[0] == FitStatus.FAILED
    assert np.all(status[1:] == FitStatus.SUCCESS)


@pytest.mark.parametrize("entry_point", FIT_MODELS)
def test_the_fit_object_has_the_error_as_the_message_of_that_gene(watch, entry_point):
    watch(raises_on=[1])

    fit, _ = _quietly(entry_point, {"restart": False, "boundary_check": "none"})

    assert ERROR_TEXT in fit.fit_messages[_gene_names()[0]]


@pytest.mark.parametrize("entry_point", FIT_MODELS)
def test_no_gene_of_the_fit_object_was_fitted_by_l_bfgs_b(watch, entry_point):
    watched = watch(raises_on=[1])

    _quietly(entry_point, {"restart": False, "boundary_check": "none"})

    assert watched.lbfgsb_options == []


def test_fit_genes_parallel_fails_that_gene_and_fits_the_others(watch):
    watch(raises_on=[1])

    results, _ = _fit_genes_parallel({"restart": False, "boundary_check": "none"})

    assert ERROR_TEXT in results[0].error
    assert all(result.error is None and result.converged for result in results[1:])


def test_estimate_weights_gives_that_gene_no_weights(watch):
    watch(raises_on=[1])

    (weights, _), _ = _quietly(
        _estimate_weights_array, {"restart": False, "boundary_check": "none"}
    )

    assert np.all(np.isnan(weights[0]))
    assert np.all(np.isfinite(weights[1:]))


# =============================================================================
# 7. Keyword arguments that pass through to fit_lmm
# =============================================================================

PASSED_THROUGH = [
    pytest.param({"rhobeg": 0.2}, id="rhobeg"),
    pytest.param({"rhobeg_scale": 0.25}, id="rhobeg_scale"),
    pytest.param({"maxfun": 77}, id="maxfun"),
    pytest.param({"boundary_tol": 1e-4}, id="boundary_tol"),
    pytest.param({"satterthwaite_eps": 1e-3}, id="satterthwaite_eps"),
]

NOT_TAKEN = [
    pytest.param("bogus", id="bogus"),
    pytest.param("restart_edge", id="a_removed_argument"),
    pytest.param("optimiser", id="a_misspelling"),
    pytest.param("compute_satterthwaite", id="set_by_the_function_itself"),
]

LOW_LEVEL = [
    pytest.param(_fit_gene, id="fit_gene"),
    pytest.param(_fit_genes_parallel, id="fit_genes_parallel"),
]


@pytest.mark.parametrize("entry_point", LOW_LEVEL)
@pytest.mark.parametrize("name", NOT_TAKEN)
def test_a_keyword_fit_lmm_does_not_take_raises(watch, entry_point, name):
    watch()

    with pytest.raises(TypeError, match=name):
        entry_point({name: True})


@pytest.mark.parametrize("entry_point", LOW_LEVEL)
def test_a_refused_keyword_is_refused_before_any_fit(watch, entry_point):
    watched = watch()

    with pytest.raises(TypeError):
        entry_point({"bogus": True})

    assert watched.received == []
    assert watched.optimiser.n_calls == 0


@pytest.mark.parametrize("entry_point", LOW_LEVEL)
@pytest.mark.parametrize("name", NOT_TAKEN)
def test_such_a_keyword_is_refused_for_a_model_with_no_random_effect_too(watch, entry_point, name):
    watch()

    with pytest.raises(TypeError, match=name):
        entry_point({name: True}, formula=FIXED_FORMULA)


@pytest.mark.parametrize("entry_point", LOW_LEVEL)
@pytest.mark.parametrize("given", PASSED_THROUGH)
def test_an_argument_of_fit_lmm_without_a_name_of_its_own_still_passes_through(
    watch, entry_point, given
):
    watched = watch()
    ((name, value),) = given.items()

    _, n_genes = entry_point(given)

    assert len(watched.keywords) == n_genes
    assert all(keywords[name] == value for keywords in watched.keywords)


@pytest.mark.parametrize("entry_point", LOW_LEVEL)
def test_an_evaluation_limit_given_by_name_is_used_in_place_of_ten_times_maxiter(
    watch, entry_point
):
    watched = watch()

    entry_point({"maxfun": 77, "maxiter": 37})

    assert all(call["maxfun"] == 77 for call in watched.optimiser.calls)


@pytest.mark.parametrize("entry_point", LOW_LEVEL)
@pytest.mark.parametrize("given", PASSED_THROUGH)
def test_such_an_argument_is_accepted_for_a_model_with_no_random_effect(watch, entry_point, given):
    watch()

    entry_point(given, formula=FIXED_FORMULA)
