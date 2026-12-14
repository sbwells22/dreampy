"""
Parts that nothing used are gone.

    1. fit_lmm has no restart_edge argument. It acted only when the caller
       gave a starting theta and the run ended with a theta at zero: the fit
       was then run again from fit_lmm's own start. A caller's start is now
       the only start of the first run. The restart after an unclean exit
       and the boundary check are what act on a fit, and they are tested in
       test_restart_and_boundary_check.py.
    2. The record of a fit has no restart_edge_triggered, on the result of
       fit_lmm or in its diagnostics.
    3. DEControl is gone from dreampy.de_types. No function read it; the
       settings it listed are arguments of the fitting functions.
    4. FeatureFit has no residuals field. It was reserved and never filled:
       the residuals of a fit are dp.residuals(fit, response), and
       fit_models(keep="residuals") stores that array on the fit object.
    5. dreampy.fitting has no KENWARD_ROGER_AVAILABLE. The Kenward-Roger
       module is part of the package, so the flag was always True, and the
       label "Satterthwaite (KR unavailable)" could not be given to a fit.

What stays is tested beside what goes: the theta_init argument and its
record, the residuals of the fit object, the residuals fit_lmm computes for
its own result, the field reserved for the conditional variances of the
member effects, and the flags of the dependencies that are optional.

No optimiser is run in the tests of fit_lmm. Py-BOBYQA is replaced by a
stand-in that returns a scripted stopping point for each call and records
the start it was given.
"""

import dataclasses
import inspect

import numpy as np
import pytest

import dreampy as dp
from dreampy import de_types, fitting
from dreampy.de_types import DEFit, FeatureFit

SEED = 11
N_DONORS = 6
N_PER_DONOR = 4
N_SAMPLES = N_DONORS * N_PER_DONOR

# The start the caller gives, and where the scripted runs stop.
CALLERS_START = 0.5
AWAY_FROM_ZERO = 0.8

# With both off, nothing but the removed argument could make a second run.
ONE_RUN_ONLY = {"restart": False, "boundary_check": "none"}


# =============================================================================
# A gene, and a stand-in for the optimiser
# =============================================================================


def _gene():
    """One random intercept for donor, with a donor effect in the response."""
    rng = np.random.default_rng(SEED)
    donor = np.repeat(np.arange(N_DONORS), N_PER_DONOR)
    condition = np.tile([0.0, 1.0], N_SAMPLES // 2)
    y = (
        5.0
        + 0.5 * condition
        + rng.normal(0.0, 1.0, N_DONORS)[donor]
        + rng.normal(0.0, 0.3, N_SAMPLES)
    )
    X = np.column_stack([np.ones(N_SAMPLES), condition])
    Z = (donor[:, None] == np.arange(N_DONORS)[None, :]).astype(float)
    return y, X, Z, [N_DONORS]


class _Exit:
    """What pybobyqa.solve returns, as far as fit_lmm reads it."""

    EXIT_SUCCESS = 0
    EXIT_MAXFUN_WARNING = 1

    def __init__(self, x, f):
        self.x = x
        self.f = f
        self.flag = 0
        self.nf = 7
        self.msg = "scripted exit"


class _ScriptedOptimiser:
    """
    Stops each call at the next point of its script, with a clean exit. A
    call past the end of the script repeats the last point, so that a test
    which counts calls sees every one.
    """

    def __init__(self, stops):
        self.stops = list(stops)
        self.starts = []

    def solve(self, objfun, x0, **_):
        self.starts.append(np.array(x0, dtype=float))
        x = np.array([self.stops[min(len(self.starts), len(self.stops)) - 1]], dtype=float)
        return _Exit(x, objfun(x))


@pytest.fixture
def scripted(monkeypatch):
    def install(*stops):
        optimiser = _ScriptedOptimiser(stops)
        monkeypatch.setattr(fitting, "pybobyqa", optimiser, raising=False)
        monkeypatch.setattr(fitting, "PYBOBYQA_AVAILABLE", True)
        return optimiser

    return install


def _fit_from_callers_start(**settings):
    y, X, Z, block_sizes = _gene()
    return fitting.fit_lmm(
        y, X, Z, block_sizes, reml=True, theta_init=np.array([CALLERS_START]), **settings
    )


def _field_names(cls):
    return {field.name for field in dataclasses.fields(cls)}


# =============================================================================
# 1. restart_edge
# =============================================================================


def test_the_gene_would_start_away_from_zero_without_a_callers_start():
    # What the removed argument needed in order to act: fit_lmm's own start
    # for this gene is not at zero.
    y, X, Z, block_sizes = _gene()

    assert fitting.compute_starting_theta(y, Z, block_sizes, X)[0] > 1e-5


def test_fit_lmm_has_no_restart_edge_argument():
    assert "restart_edge" not in inspect.signature(fitting.fit_lmm).parameters


@pytest.mark.parametrize("value", [True, False])
def test_fit_lmm_refuses_restart_edge(value):
    y, X, Z, block_sizes = _gene()

    with pytest.raises(TypeError, match="restart_edge"):
        fitting.fit_lmm(y, X, Z, block_sizes, reml=True, restart_edge=value)


def test_a_run_from_a_callers_start_that_ends_at_zero_is_not_run_again(scripted):
    optimiser = scripted(0.0)

    _fit_from_callers_start(**ONE_RUN_ONLY)

    assert len(optimiser.starts) == 1


def test_the_one_run_starts_from_the_callers_start(scripted):
    optimiser = scripted(0.0)

    _fit_from_callers_start(**ONE_RUN_ONLY)

    np.testing.assert_allclose(optimiser.starts[0], [CALLERS_START], rtol=1e-12)


def test_the_point_of_the_one_run_is_the_result(scripted):
    # A second run would stop away from zero. It is not made, so the result
    # is the zero of the first.
    scripted(0.0, AWAY_FROM_ZERO)

    result = _fit_from_callers_start(**ONE_RUN_ONLY)

    np.testing.assert_array_equal(result.theta, [0.0])


def test_the_diagnostics_count_one_run(scripted):
    scripted(0.0, AWAY_FROM_ZERO)

    result = _fit_from_callers_start(**ONE_RUN_ONLY)

    assert result.diagnostics.n_runs == 1


def test_the_message_of_the_fit_does_not_name_restart_edge(scripted):
    scripted(0.0, AWAY_FROM_ZERO)

    result = _fit_from_callers_start(**ONE_RUN_ONLY)

    assert "restart_edge" not in result.message


def test_a_run_from_a_callers_start_that_ends_away_from_zero_is_one_run(scripted):
    optimiser = scripted(AWAY_FROM_ZERO)

    result = _fit_from_callers_start(**ONE_RUN_ONLY)

    assert len(optimiser.starts) == 1
    np.testing.assert_allclose(result.theta, [AWAY_FROM_ZERO], rtol=1e-12)


def test_the_boundary_check_still_acts_on_a_fit_from_a_callers_start(scripted):
    # The first run stops at zero, which is not the optimum of this gene. The
    # step test finds a lower criterion just inside and runs the fit again.
    optimiser = scripted(0.0, AWAY_FROM_ZERO)

    result = _fit_from_callers_start(restart=False, boundary_check="step")

    assert len(optimiser.starts) == 2
    np.testing.assert_allclose(result.theta, [AWAY_FROM_ZERO], rtol=1e-12)


def test_fit_lmm_still_takes_a_starting_theta():
    assert "theta_init" in inspect.signature(fitting.fit_lmm).parameters


def test_the_diagnostics_still_record_the_start_that_was_used(scripted):
    scripted(AWAY_FROM_ZERO)

    result = _fit_from_callers_start(**ONE_RUN_ONLY)

    np.testing.assert_allclose(result.diagnostics.theta_init_used, [CALLERS_START], rtol=1e-12)


# =============================================================================
# 2. restart_edge_triggered
# =============================================================================


@pytest.mark.parametrize(
    "cls", [fitting.LMMResult, fitting.OptimizationDiagnostics], ids=["result", "diagnostics"]
)
def test_the_record_of_a_fit_has_no_restart_edge_field(cls):
    assert "restart_edge_triggered" not in _field_names(cls)


def test_the_result_of_a_fit_has_no_restart_edge_attribute(scripted):
    scripted(AWAY_FROM_ZERO)

    result = _fit_from_callers_start(**ONE_RUN_ONLY)

    assert not hasattr(result, "restart_edge_triggered")


def test_the_diagnostics_of_a_fit_have_no_restart_edge_attribute(scripted):
    scripted(AWAY_FROM_ZERO)

    result = _fit_from_callers_start(**ONE_RUN_ONLY)

    assert not hasattr(result.diagnostics, "restart_edge_triggered")


@pytest.mark.parametrize("name", ["hit_lower_bound", "n_runs", "exit_flags", "theta_optimal"])
def test_the_other_fields_of_the_diagnostics_stay(name):
    assert name in _field_names(fitting.OptimizationDiagnostics)


def test_a_result_in_the_old_dictionary_form_with_the_key_is_still_converted():
    # Stand-ins in the tests return dictionaries, some with this key. The
    # converter never read it.
    converted = FeatureFit.from_dict(
        {
            "beta": np.array([1.0, 2.0]),
            "stdev_unscaled": np.array([0.3, 0.4]),
            "sigma": 0.5,
            "df_resid": 10.0,
            "converged": True,
            "restart_edge_triggered": False,
        }
    )

    assert not hasattr(converted, "restart_edge_triggered")
    np.testing.assert_array_equal(converted.coefficients, [1.0, 2.0])


# =============================================================================
# 3. DEControl
# =============================================================================


def test_the_control_class_is_gone_from_its_module():
    assert not hasattr(de_types, "DEControl")


def test_the_control_class_is_not_in_the_list_of_its_module():
    assert "DEControl" not in de_types.__all__


def test_the_control_class_is_not_in_the_package():
    assert not hasattr(dp, "DEControl")
    assert "DEControl" not in dp.__all__


@pytest.mark.parametrize("name", ["DEFit", "FeatureFit", "FitStatus"])
def test_the_other_types_of_the_module_stay(name):
    assert name in de_types.__all__
    assert hasattr(de_types, name)


# =============================================================================
# 4. FeatureFit.residuals
# =============================================================================


def test_the_result_of_one_feature_has_no_residuals_field():
    assert "residuals" not in _field_names(FeatureFit)


def test_the_result_of_one_feature_refuses_residuals():
    with pytest.raises(TypeError, match="residuals"):
        FeatureFit(
            coefficients=np.array([1.0]),
            stdev_unscaled=np.array([0.3]),
            sigma=0.5,
            df_resid=10.0,
            converged=True,
            residuals=np.zeros(N_SAMPLES),
        )


def test_a_result_of_one_feature_has_no_residuals_attribute():
    feature = FeatureFit(
        coefficients=np.array([1.0]),
        stdev_unscaled=np.array([0.3]),
        sigma=0.5,
        df_resid=10.0,
        converged=True,
    )

    assert not hasattr(feature, "residuals")


@pytest.mark.parametrize("name", ["random_effect_variances", "fitted_values", "random_effects"])
def test_the_other_optional_fields_of_one_feature_stay(name):
    assert name in _field_names(FeatureFit)


def test_the_fit_object_keeps_its_residuals_field():
    assert "residuals" in _field_names(DEFit)


def test_the_result_of_fit_lmm_keeps_its_own_residuals():
    assert "residuals" in _field_names(fitting.LMMResult)


def test_residuals_are_still_a_function_of_the_package():
    assert callable(dp.residuals)
    assert "residuals" in dp.__all__


# =============================================================================
# 5. KENWARD_ROGER_AVAILABLE
# =============================================================================


def test_the_fitting_module_has_no_flag_for_the_kenward_roger_module():
    assert not hasattr(fitting, "KENWARD_ROGER_AVAILABLE")


@pytest.mark.parametrize(
    "name", ["PYBOBYQA_AVAILABLE", "JOBLIB_AVAILABLE", "THREADPOOLCTL_AVAILABLE", "TQDM_AVAILABLE"]
)
def test_the_flags_of_the_optional_dependencies_stay(name):
    assert isinstance(getattr(fitting, name), bool)


def test_the_adjustment_is_still_a_name_of_the_fitting_module():
    """Tests replace it there to make a feature fall back."""
    assert callable(fitting.compute_kr_adjustment)
