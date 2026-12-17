"""
A caller's start is the only start of the first run, and what the fitting
code keeps.

    1. When fit_lmm is given a starting theta, the first run starts there and
       nowhere else. A run that ends with a theta at zero is not run again
       for that reason alone; the restart after an unclean exit and the
       boundary check are what act on a fit, and they are tested in
       test_restart_and_boundary_check.py. fit_lmm takes theta_init, and the
       diagnostics record the start that was used.
    2. The diagnostics of a fit keep their fields.
    3. dreampy.de_types keeps DEFit, FeatureFit and FitStatus.
    4. The fit object and the result of fit_lmm each have a residuals field,
       the result of one feature keeps its optional fields, and residuals is
       a function of the package.
    5. dreampy.fitting keeps the flags of the dependencies that are optional,
       and compute_kr_adjustment is a name of that module.

Rules 2 to 5 check that names exist. They were written beside the removal of
parts that nothing used, to show what the removal left in place.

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

# With both off, nothing makes a second run.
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
# 1. A caller's start
# =============================================================================


def test_the_gene_would_start_away_from_zero_without_a_callers_start():
    # fit_lmm's own start for this gene is not at zero, so a run from it
    # would differ from a run from the caller's start.
    y, X, Z, block_sizes = _gene()

    assert fitting.compute_starting_theta(y, Z, block_sizes, X)[0] > 1e-5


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
# 2. The diagnostics of a fit
# =============================================================================


@pytest.mark.parametrize("name", ["hit_lower_bound", "n_runs", "exit_flags", "theta_optimal"])
def test_the_other_fields_of_the_diagnostics_stay(name):
    assert name in _field_names(fitting.OptimizationDiagnostics)


# =============================================================================
# 3. The types of dreampy.de_types
# =============================================================================


@pytest.mark.parametrize("name", ["DEFit", "FeatureFit", "FitStatus"])
def test_the_other_types_of_the_module_stay(name):
    assert name in de_types.__all__
    assert hasattr(de_types, name)


# =============================================================================
# 4. Residuals and the optional fields
# =============================================================================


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
# 5. The flags of the fitting module
# =============================================================================


@pytest.mark.parametrize(
    "name", ["PYBOBYQA_AVAILABLE", "JOBLIB_AVAILABLE", "THREADPOOLCTL_AVAILABLE", "TQDM_AVAILABLE"]
)
def test_the_flags_of_the_optional_dependencies_stay(name):
    assert isinstance(getattr(fitting, name), bool)


def test_the_adjustment_is_still_a_name_of_the_fitting_module():
    """Tests replace it there to make a feature fall back."""
    assert callable(fitting.compute_kr_adjustment)
