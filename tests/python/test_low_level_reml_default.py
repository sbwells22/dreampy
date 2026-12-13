"""The low-level fitting functions use restricted maximum likelihood by default.

``fit_models`` and ``estimate_weights`` have always defaulted to restricted
maximum likelihood (REML). The functions underneath them defaulted to maximum
likelihood (ML), so a direct call that left ``reml`` out got another estimator
than the pipeline, without a message. These tests hold one rule for all six:
``profile_loglik``, ``evaluate_deviance_surface_1d``,
``compute_satterthwaite_df_from_matrices``, ``fit_lmm``, ``fit_gene`` and
``fit_genes_parallel`` use REML unless ``reml=False`` is passed.

Rules held here
---------------
1. The default of ``reml`` is ``True`` on each of the six, and the argument
   keeps its place in each signature.
2. A call that leaves ``reml`` out gives exactly what ``reml=True`` gives.
3. A call that leaves ``reml`` out does not give what ``reml=False`` gives.
4. Each explicit value still means what it meant: at a variance parameter of
   zero the residual variance is the residual sum of squares over n - p under
   REML and over n under ML.
5. A fixed-effects fit is the same with ``reml`` left out, ``True`` or
   ``False``.

A last section checks only a signature: the private Satterthwaite function
has no default for ``reml``. It is kept apart because it tests that a default
is gone, not behaviour.

No GitHub issue exists for this change. Seeds are 11.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from dreampy import fitting

SEED = 11
N_DONORS = 8
N_SAMPLES = 24
BLOCKS = [N_DONORS]

SIX = (
    "profile_loglik",
    "evaluate_deviance_surface_1d",
    "compute_satterthwaite_df_from_matrices",
    "fit_lmm",
    "fit_gene",
    "fit_genes_parallel",
)

# Where ``reml`` stands among the parameters of each function, counted from 0.
POSITION = {
    "profile_loglik": 6,
    "evaluate_deviance_surface_1d": 8,
    "compute_satterthwaite_df_from_matrices": 7,
    "fit_lmm": 6,
    "fit_gene": 6,
    "fit_genes_parallel": 6,
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _design():
    """Three samples from each of eight donors; an intercept and two covariates."""
    rng = np.random.default_rng(SEED)
    donor = np.repeat(np.arange(N_DONORS), N_SAMPLES // N_DONORS)
    Z = (donor[:, None] == np.arange(N_DONORS)).astype(float)
    condition = np.tile([0.0, 1.0], N_SAMPLES // 2)
    covariate = rng.normal(size=N_SAMPLES)
    X = np.column_stack([np.ones(N_SAMPLES), condition, covariate])
    return rng, donor, X, Z


def _mixed():
    """Three responses with a clear donor effect, so that no fit is at zero."""
    rng, donor, X, Z = _design()
    Y = np.empty((3, N_SAMPLES))
    for g in range(3):
        Y[g] = (
            5.0
            + 0.5 * X[:, 1]
            + 0.3 * X[:, 2]
            + rng.normal(0.0, 1.0, N_DONORS)[donor]
            + rng.normal(0.0, 0.5, N_SAMPLES)
        )
    return Y, X, Z


def _no_donor_effect():
    """A response in which donors differ less than chance: the fit ends at zero.

    The donor means of the residuals are removed, so the estimate of the donor
    variance is zero under REML and under ML.
    """
    rng, donor, X, Z = _design()
    noise = rng.normal(0.0, 0.5, N_SAMPLES)
    residual = noise - X @ np.linalg.lstsq(X, noise, rcond=None)[0]
    for d in range(N_DONORS):
        members = donor == d
        residual[members] -= residual[members].mean()
    residual -= X @ np.linalg.lstsq(X, residual, rcond=None)[0]
    y = 5.0 + 0.5 * X[:, 1] + residual
    return y, X, Z


def _theta_array(theta):
    if isinstance(theta, dict):
        return np.array([theta[key] for key in sorted(theta)], dtype=float)
    return np.atleast_1d(np.asarray(theta, dtype=float))


def _with(reml):
    """Keyword arguments for one of three ways to call: left out, True, False."""
    return {} if reml is None else {"reml": reml}


# One caller for each of the six. Each returns a dictionary of named arrays,
# so that every quantity can be compared in a test of its own.


def _call_profile_loglik(reml):
    Y, X, Z = _mixed()
    result = fitting.profile_loglik(
        np.array([1.0]), Y[0], X, Z, np.ones(N_SAMPLES), BLOCKS, **_with(reml)
    )
    return {
        "deviance": np.array(result.deviance),
        "sigma_e_sq": np.array(result.sigma_e_sq),
    }


def _call_surface(reml):
    Y, X, Z = _mixed()
    weights = np.ones(N_SAMPLES)
    precomputed = fitting.precompute_weighted_products(Y[0], X, Z, weights)
    _thetas, deviances, grid_min = fitting.evaluate_deviance_surface_1d(
        Y[0], X, Z, weights, BLOCKS, precomputed, n_points=25, **_with(reml)
    )
    return {"deviances": np.asarray(deviances), "grid_min": np.array(grid_min)}


def _call_satterthwaite(reml):
    """Degrees of freedom at fixed variance parameters, the same in every call."""
    Y, X, Z = _mixed()
    df = fitting.compute_satterthwaite_df_from_matrices(
        Y[0], X, Z, np.ones(N_SAMPLES), BLOCKS, np.array([1.5]), 0.5, **_with(reml)
    )
    return {"df": np.asarray(df, dtype=float)}


def _call_fit_lmm(reml):
    Y, X, Z = _mixed()
    result = fitting.fit_lmm(Y[0], X, Z, BLOCKS, **_with(reml))
    return {
        "theta": _theta_array(result.theta),
        "sigma_e": np.array(result.sigma_e),
        "beta": np.asarray(result.beta),
        "stdev_unscaled": np.asarray(result.stdev_unscaled),
        "df_resid": np.array(result.df_resid),
    }


def _feature(fit):
    return {
        "theta": _theta_array(fit.theta),
        "sigma": np.array(fit.sigma),
        "coefficients": np.asarray(fit.coefficients),
        "stdev_unscaled": np.asarray(fit.stdev_unscaled),
        "df_resid": np.array(fit.df_resid),
        "df_test": np.asarray(fit.df_test, dtype=float),
    }


def _call_fit_gene(reml):
    Y, X, Z = _mixed()
    fit = fitting.fit_gene(Y[0], X, Z, BLOCKS, ddf="Satterthwaite", **_with(reml))
    return _feature(fit)


def _call_fit_genes_parallel(reml):
    Y, X, Z = _mixed()
    fits = fitting.fit_genes_parallel(
        Y, X, Z, BLOCKS, n_jobs=1, verbose=False, ddf="Satterthwaite", **_with(reml)
    )
    features = [_feature(fit) for fit in fits]
    return {name: np.stack([feature[name] for feature in features]) for name in features[0]}


CALLERS = {
    "profile_loglik": _call_profile_loglik,
    "evaluate_deviance_surface_1d": _call_surface,
    "compute_satterthwaite_df_from_matrices": _call_satterthwaite,
    "fit_lmm": _call_fit_lmm,
    "fit_gene": _call_fit_gene,
    "fit_genes_parallel": _call_fit_genes_parallel,
}

# Every quantity each caller returns: compared between ``reml`` left out and True.
QUANTITIES = [
    ("profile_loglik", "deviance"),
    ("profile_loglik", "sigma_e_sq"),
    ("evaluate_deviance_surface_1d", "deviances"),
    ("evaluate_deviance_surface_1d", "grid_min"),
    ("compute_satterthwaite_df_from_matrices", "df"),
    ("fit_lmm", "theta"),
    ("fit_lmm", "sigma_e"),
    ("fit_lmm", "beta"),
    ("fit_lmm", "stdev_unscaled"),
    ("fit_lmm", "df_resid"),
    ("fit_gene", "theta"),
    ("fit_gene", "sigma"),
    ("fit_gene", "coefficients"),
    ("fit_gene", "stdev_unscaled"),
    ("fit_gene", "df_resid"),
    ("fit_gene", "df_test"),
    ("fit_genes_parallel", "theta"),
    ("fit_genes_parallel", "sigma"),
    ("fit_genes_parallel", "coefficients"),
    ("fit_genes_parallel", "stdev_unscaled"),
    ("fit_genes_parallel", "df_resid"),
    ("fit_genes_parallel", "df_test"),
]

# The quantities that REML and ML are known to give differently on this data.
# The coefficients are left out: the two estimators can give nearly the same.
# So is the minimum of the surface: on this data the two variance parameters,
# 3.016 and 3.010, fall at the same point of the grid.
DIFFERING = [
    ("profile_loglik", "deviance"),
    ("profile_loglik", "sigma_e_sq"),
    ("evaluate_deviance_surface_1d", "deviances"),
    ("compute_satterthwaite_df_from_matrices", "df"),
    ("fit_lmm", "theta"),
    ("fit_lmm", "sigma_e"),
    ("fit_gene", "theta"),
    ("fit_gene", "sigma"),
    ("fit_genes_parallel", "theta"),
    ("fit_genes_parallel", "sigma"),
]


@pytest.fixture(scope="module")
def outputs():
    """Each of the six, called three ways, once for the module."""
    return {
        name: {reml: caller(reml) for reml in (None, True, False)}
        for name, caller in CALLERS.items()
    }


# ---------------------------------------------------------------------------
# Rule 1: the default, and the place of the argument
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", SIX)
def test_reml_defaults_to_true(name):
    parameter = inspect.signature(getattr(fitting, name)).parameters["reml"]
    assert parameter.default is True


@pytest.mark.parametrize("name", SIX)
def test_reml_keeps_its_place_in_the_signature(name):
    parameters = list(inspect.signature(getattr(fitting, name)).parameters)
    assert parameters.index("reml") == POSITION[name]


# ---------------------------------------------------------------------------
# Rule 2: left out is ``reml=True``
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "quantity"), QUANTITIES)
def test_reml_left_out_gives_what_reml_true_gives(outputs, name, quantity):
    left_out = outputs[name][None][quantity]
    as_reml = outputs[name][True][quantity]
    assert np.all(np.isfinite(as_reml)), "the comparison needs finite values"
    np.testing.assert_array_equal(left_out, as_reml)


# ---------------------------------------------------------------------------
# Rule 3: left out is not ``reml=False``
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "quantity"), DIFFERING)
def test_the_two_estimators_differ_on_this_data(outputs, name, quantity):
    """The data can tell the estimators apart; without this, rule 3 says nothing."""
    as_reml = outputs[name][True][quantity]
    as_ml = outputs[name][False][quantity]
    assert not np.allclose(as_reml, as_ml, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize(("name", "quantity"), DIFFERING)
def test_reml_left_out_does_not_give_what_reml_false_gives(outputs, name, quantity):
    left_out = outputs[name][None][quantity]
    as_ml = outputs[name][False][quantity]
    assert not np.allclose(left_out, as_ml, rtol=1e-6, atol=0.0)


# ---------------------------------------------------------------------------
# Rule 4: each explicit value means what it meant
# ---------------------------------------------------------------------------


def _residual_sum_of_squares(y, X):
    residual = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(residual @ residual)


@pytest.mark.parametrize(("reml", "divisor"), [(True, N_SAMPLES - 3), (False, N_SAMPLES)])
def test_profile_loglik_at_zero_divides_by_the_estimators_count(reml, divisor):
    y, X, Z = _no_donor_effect()
    result = fitting.profile_loglik(np.array([0.0]), y, X, Z, np.ones(N_SAMPLES), BLOCKS, reml=reml)
    expected = _residual_sum_of_squares(y, X) / divisor
    np.testing.assert_allclose(result.sigma_e_sq, expected, rtol=1e-10)


@pytest.mark.parametrize("reml", [True, False])
def test_fit_without_a_donor_effect_ends_at_zero(reml):
    """The precondition of the two tests below, under each estimator."""
    y, X, Z = _no_donor_effect()
    result = fitting.fit_lmm(y, X, Z, BLOCKS, reml=reml)
    assert result.converged
    np.testing.assert_array_equal(_theta_array(result.theta), np.zeros(1))


@pytest.mark.parametrize(("reml", "divisor"), [(True, N_SAMPLES - 3), (False, N_SAMPLES)])
def test_fit_lmm_at_zero_has_the_estimators_residual_variance(reml, divisor):
    y, X, Z = _no_donor_effect()
    result = fitting.fit_lmm(y, X, Z, BLOCKS, reml=reml)
    expected = np.sqrt(_residual_sum_of_squares(y, X) / divisor)
    np.testing.assert_allclose(result.sigma_e, expected, rtol=1e-8)


def test_fit_lmm_at_zero_with_reml_left_out_has_the_reml_residual_variance():
    y, X, Z = _no_donor_effect()
    result = fitting.fit_lmm(y, X, Z, BLOCKS)
    expected = np.sqrt(_residual_sum_of_squares(y, X) / (N_SAMPLES - 3))
    np.testing.assert_allclose(result.sigma_e, expected, rtol=1e-8)


def test_fit_gene_at_zero_with_reml_left_out_has_the_reml_residual_variance():
    y, X, Z = _no_donor_effect()
    fit = fitting.fit_gene(y, X, Z, BLOCKS, ddf="Satterthwaite")
    expected = np.sqrt(_residual_sum_of_squares(y, X) / (N_SAMPLES - 3))
    np.testing.assert_allclose(fit.sigma, expected, rtol=1e-8)


# ---------------------------------------------------------------------------
# Rule 5: a fixed-effects fit does not depend on ``reml``
# ---------------------------------------------------------------------------

FIXED_QUANTITIES = ("coefficients", "sigma", "stdev_unscaled", "df_resid")


def _fixed_feature(fit):
    return {name: np.asarray(getattr(fit, name), dtype=float) for name in FIXED_QUANTITIES}


def _fixed(function, reml):
    Y, X, _Z = _mixed()
    if function == "fit_gene":
        return _fixed_feature(fitting.fit_gene(Y[0], X, None, None, **_with(reml)))
    fits = fitting.fit_genes_parallel(Y, X, None, None, n_jobs=1, verbose=False, **_with(reml))
    features = [_fixed_feature(fit) for fit in fits]
    return {name: np.stack([feature[name] for feature in features]) for name in FIXED_QUANTITIES}


@pytest.mark.parametrize("function", ["fit_gene", "fit_genes_parallel"])
@pytest.mark.parametrize("quantity", FIXED_QUANTITIES)
@pytest.mark.parametrize("reml", [True, False])
def test_fixed_effects_fit_is_the_same_whatever_reml_is(function, quantity, reml):
    left_out = _fixed(function, None)[quantity]
    explicit = _fixed(function, reml)[quantity]
    assert np.all(np.isfinite(left_out))
    np.testing.assert_array_equal(left_out, explicit)


# ---------------------------------------------------------------------------
# A default that is gone: the private Satterthwaite function
#
# These two check a signature, not behaviour. They are here for the
# development and are candidates for removal when the tests are gone through
# before a release.
# ---------------------------------------------------------------------------


def test_private_satterthwaite_function_has_no_default_for_reml():
    function = fitting._satterthwaite_df_and_hessian_counts
    parameter = inspect.signature(function).parameters["reml"]
    assert parameter.default is inspect.Parameter.empty


def test_private_satterthwaite_function_refuses_a_call_without_reml():
    Y, X, Z = _mixed()
    with pytest.raises(TypeError, match="reml"):
        fitting._satterthwaite_df_and_hessian_counts(
            Y[0], X, Z, np.ones(N_SAMPLES), BLOCKS, np.array([1.5]), 0.5
        )
