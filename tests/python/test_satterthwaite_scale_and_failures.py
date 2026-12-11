"""
The end of the Satterthwaite calculation: units, limits and failures.

The degrees of freedom of a coefficient, or of a row of weights on the
coefficients, are

    df = 2 v^2 / d

with v the variance of the quantity tested and d the variance of that
variance. Both v^2 and d carry the fourth power of the units of the response,
and the inverse fourth power of the units of a covariate or of a row, so the
ratio has no units.

The rules tested here:

    1. The ratio does not depend on the units. A covariate, the response or a
       row multiplied by a constant gives the same degrees of freedom, over
       several powers of ten. There is no limit on d taken by itself.
    2. d not finite, or negative, is a failure of the calculation: the
       degrees of freedom of that coefficient are NaN, and the feature's
       diagnostics count it in df_not_computed.
    3. d exactly zero is the limit of no uncertainty in the variance: the
       degrees of freedom are n - p. Nothing is counted.
    4. Otherwise the ratio is limited to between 1 and n - p. A ratio below 1
       is held at 1 and counted in df_at_lower_limit. One above n - p is
       held there and not counted.
    5. The two counts are 0 for an ordinary fit, and None where the
       calculation was not made or its Hessian could not be used.
    6. compute_satterthwaite_df_from_matrices() warns when it returns a NaN
       of rule 2. fit_models() warns once for a call, with the number of
       features that have a coefficient without Satterthwaite degrees of
       freedom; a feature whose degrees of freedom are the Kenward-Roger
       ones is not counted.
    7. A feature with such a coefficient keeps its status, its estimates
       and its standard errors, and the other features are as they are
       without it. After ebayes() such a coefficient has a t-statistic and
       no p-value.

Rule 1 is tested at a fitted point, kept fixed while the units change, where
the Hessian is positive definite. Away from such a point a direction of the
Hessian is left out of its inverse, and which one depends on the units.

No fitted model known here has a derivative that is not a number, a negative
d or a ratio below 1, so rules 2 to 4 are reached by stand-ins around three
internal functions: the derivative of the coefficient covariance, the
inverse of the Hessian and the Hessian. A derivative with a value that is not
finite spoils d for every coefficient of its feature, since each d is a sum
over the whole derivative, so the failures made here are of every coefficient
of a feature and never of one among several.

Not covered here: a response on a scale so large that the sigma direction of
the Hessian falls under its absolute eigenvalue limit of 1e-8, which is
lmerTest's limit and is left as it is; get_results(); AnnData input.
"""

import dataclasses
import functools
import warnings

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy import fitting

SEED = 11

# Agreement between two routes to the same number. The rounding noise of the
# calculation is about 1e-8 relative.
RELATIVE = 1e-6

# The text of the two warnings that say degrees of freedom are missing.
NOT_COMPUTED = "could not be computed"


# -----------------------------------------------------------------------------
# The calculation at one fitted point, in several units
# -----------------------------------------------------------------------------

N_DONORS = 12
N_SAMPLES = 2 * N_DONORS
P = 4

# The column of the design that holds a covariate with one value for each
# donor. Its degrees of freedom are well below n - p.
DONOR_LEVEL = 2

# A row on the four coefficients with weight on the donor-level covariate.
ROW = np.array([0.0, 1.0, -2.0, 0.0])


def _indicators(groups):
    levels = np.unique(groups)
    return (np.asarray(groups)[:, None] == levels[None, :]).astype(np.float64)


@functools.cache
def _fitted():
    """
    A response, a design of four columns and one grouping variable, with the
    variance parameters of its fit and the fit's count of doubtful Hessian
    eigenvalues.
    """
    rng = np.random.default_rng(SEED)
    X = np.column_stack(
        [
            np.ones(N_SAMPLES),
            np.tile([0.0, 1.0], N_DONORS),
            np.repeat(rng.normal(size=N_DONORS), 2),
            rng.normal(size=N_SAMPLES),
        ]
    )
    Z = _indicators(np.repeat(np.arange(N_DONORS), 2))
    y = (
        X @ rng.normal(size=P)
        + Z @ rng.normal(0.0, 0.6, size=N_DONORS)
        + rng.normal(0.0, 0.4, size=N_SAMPLES)
    )
    weights = rng.uniform(0.5, 2.0, size=N_SAMPLES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fitting.fit_lmm(
            y=y,
            X=X,
            Z=Z,
            block_sizes=[N_DONORS],
            weights=weights,
            re_names=["donor"],
            reml=True,
            compute_satterthwaite=True,
        )
    problem = {
        "y": y,
        "X": X,
        "Z": Z,
        "weights": weights,
        "block_sizes": [N_DONORS],
        "theta": np.array(fit.theta, dtype=np.float64),
        "sigma": float(fit.sigma_e),
    }
    doubtful = (fit.diagnostics.hessian_negative, fit.diagnostics.hessian_near_zero)
    return problem, doubtful


def _problem():
    return {key: np.array(value, copy=True) for key, value in _fitted()[0].items()} | {
        "block_sizes": [N_DONORS],
        "sigma": _fitted()[0]["sigma"],
    }


def _with_covariate_times(factor):
    problem = _problem()
    problem["X"] = problem["X"].copy()
    problem["X"][:, DONOR_LEVEL] *= factor
    return problem


def _with_response_times(factor):
    """The same model in other units: the response and sigma are both scaled."""
    problem = _problem()
    problem["y"] = problem["y"] * factor
    problem["sigma"] = problem["sigma"] * factor
    return problem


def _df(problem):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitting.compute_satterthwaite_df_from_matrices(reml=True, **problem)


def _df_of_row(row):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitting._satterthwaite_df_and_hessian_counts(
            reml=True, hypotheses=row, **_problem()
        )[0][0]


# -----------------------------------------------------------------------------
# Fits of six features
# -----------------------------------------------------------------------------

N_FEATURES = 6
N_COEF = 3
MARKED = 2  # the feature whose calculation is interfered with
MIXED = "~ condition + x + (1|donor)"

# Donors, two samples each. From 20 samples the default method is
# Satterthwaite; below 20 it is Kenward-Roger.
DONORS = 12
DONORS_KENWARD_ROGER = 8


def _metadata(n_donors=DONORS):
    rng = np.random.default_rng(SEED)
    n_samples = 2 * n_donors
    return pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], n_donors),
            "x": rng.normal(size=n_samples),
            "donor": np.repeat([f"d{i:02d}" for i in range(n_donors)], 2),
        },
        index=[f"s{i:02d}" for i in range(n_samples)],
    )


def _names():
    return np.array([f"f{i:02d}" for i in range(N_FEATURES)])


def _expression(n_donors=DONORS):
    """Features by samples, with a donor effect in every feature."""
    rng = np.random.default_rng(SEED + 1)
    donor = np.repeat(rng.normal(0.0, 0.6, size=(N_FEATURES, n_donors)), 2, axis=1)
    noise = rng.normal(0.0, 0.3, size=(N_FEATURES, 2 * n_donors))
    return rng.uniform(3.0, 9.0, size=(N_FEATURES, 1)) + donor + noise


def _weights(n_donors=DONORS):
    rng = np.random.default_rng(SEED + 2)
    return rng.uniform(1.0, 4.0, size=(N_FEATURES, 2 * n_donors))


def _fit_and_warnings(ddf="Satterthwaite", n_donors=DONORS):
    """The fit, and the texts of the warnings that say degrees of freedom are missing."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = fitting.fit_models(
            _expression(n_donors),
            MIXED,
            _metadata(n_donors),
            weights=_weights(n_donors),
            gene_names=_names(),
            ddf=ddf,
            n_jobs=1,
            show_progress=False,
        )
    return fit, [str(w.message) for w in caught if NOT_COMPUTED in str(w.message)]


def _fit(ddf="Satterthwaite", n_donors=DONORS):
    return _fit_and_warnings(ddf, n_donors)[0]


def _count_of(fit, name):
    return [getattr(fit.diagnostics[feature], name) for feature in _names()]


def _others():
    """Every feature but the one interfered with."""
    return np.arange(N_FEATURES) != MARKED


# -----------------------------------------------------------------------------
# Stand-ins
# -----------------------------------------------------------------------------


def _watch_for_marked_feature(monkeypatch, n_donors=DONORS):
    """A record of whether fit_lmm is, at this moment, fitting the marked feature."""
    real = fitting.fit_lmm
    marked = _expression(n_donors)[MARKED]
    state = {"marked": False}

    def stand_in(*args, **kwargs):
        state["marked"] = np.array_equal(np.asarray(kwargs["y"], dtype=float), marked)
        try:
            return real(*args, **kwargs)
        finally:
            state["marked"] = False

    monkeypatch.setattr(fitting, "fit_lmm", stand_in)
    return state


def _derivative_fails(monkeypatch, value=np.nan, when=None):
    """
    The derivative of the coefficient covariance is replaced by `value`: for
    every feature, or only while `when` holds.
    """
    real = fitting._gradient_of_coefficient_covariance

    def stand_in(*args, **kwargs):
        gradient = np.array(real(*args, **kwargs), dtype=np.float64, copy=True)
        if when is None or when["marked"]:
            gradient[...] = value
        return gradient

    monkeypatch.setattr(fitting, "_gradient_of_coefficient_covariance", stand_in)


def _derivative_fails_for_marked_feature(monkeypatch, n_donors=DONORS):
    state = _watch_for_marked_feature(monkeypatch, n_donors)
    _derivative_fails(monkeypatch, when=state)


def _inverse_times(monkeypatch, factor):
    """The inverse of the Hessian, and so the variance of every variance, times a factor."""
    real = fitting._inverse_of_positive_part
    monkeypatch.setattr(
        fitting, "_inverse_of_positive_part", lambda hessian: factor * real(hessian)
    )


def _hessian_not_finite_for_marked_feature(monkeypatch):
    state = _watch_for_marked_feature(monkeypatch)
    real = fitting._hessian_of_deviance

    def stand_in(*args, **kwargs):
        hessian = real(*args, **kwargs)
        return np.full_like(hessian, np.nan) if state["marked"] else hessian

    monkeypatch.setattr(fitting, "_hessian_of_deviance", stand_in)


def _kenward_roger_not_applied(monkeypatch):
    """The adjustment runs, and is then reported as failed for every feature."""
    real = fitting.compute_kr_adjustment

    def stand_in(*args, **kwargs):
        return dataclasses.replace(real(*args, **kwargs), success=False, fallback_reason="stand-in")

    monkeypatch.setattr(fitting, "compute_kr_adjustment", stand_in)


# -----------------------------------------------------------------------------
# 1. The ratio does not depend on the units
# -----------------------------------------------------------------------------

FACTORS = [1e-4, 1e-2, 1e2, 1e4]
RESPONSE_FACTORS = [1e-3, 1e-2, 1e2, 1e3]


def test_the_hessian_at_the_fitted_point_is_positive_definite():
    assert _fitted()[1] == (0, 0)


def test_the_donor_level_coefficient_is_below_the_upper_limit():
    assert 1.0 < _df(_problem())[DONOR_LEVEL] < 0.9 * (N_SAMPLES - P)


@pytest.mark.parametrize("coefficient", range(P))
@pytest.mark.parametrize("factor", FACTORS)
def test_units_of_a_covariate_do_not_change_the_degrees_of_freedom(factor, coefficient):
    scaled = _df(_with_covariate_times(factor))[coefficient]
    assert scaled == pytest.approx(_df(_problem())[coefficient], rel=RELATIVE)


@pytest.mark.parametrize("coefficient", range(P))
@pytest.mark.parametrize("factor", RESPONSE_FACTORS)
def test_units_of_the_response_do_not_change_the_degrees_of_freedom(factor, coefficient):
    scaled = _df(_with_response_times(factor))[coefficient]
    assert scaled == pytest.approx(_df(_problem())[coefficient], rel=RELATIVE)


def test_the_row_is_below_the_upper_limit():
    assert 1.0 < _df_of_row(ROW) < 0.9 * (N_SAMPLES - P)


@pytest.mark.parametrize("factor", FACTORS)
def test_length_of_a_row_does_not_change_the_degrees_of_freedom(factor):
    assert _df_of_row(factor * ROW) == pytest.approx(_df_of_row(ROW), rel=RELATIVE)


# -----------------------------------------------------------------------------
# 2. A variance of the variance that is not finite, or is negative
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "minus_inf"])
def test_failed_derivative_gives_no_degrees_of_freedom(monkeypatch, value):
    _derivative_fails(monkeypatch, value=value)
    assert np.all(np.isnan(_fit().df_resid_test))


def test_failed_derivative_is_counted(monkeypatch):
    _derivative_fails(monkeypatch)
    assert _count_of(_fit(), "df_not_computed") == [N_COEF] * N_FEATURES


def test_failed_derivative_is_not_counted_as_the_lower_limit(monkeypatch):
    _derivative_fails(monkeypatch)
    assert _count_of(_fit(), "df_at_lower_limit") == [0] * N_FEATURES


def test_negative_variance_of_the_variance_gives_no_degrees_of_freedom(monkeypatch):
    _inverse_times(monkeypatch, -1.0)
    assert np.all(np.isnan(_fit().df_resid_test))


def test_negative_variance_of_the_variance_is_counted(monkeypatch):
    _inverse_times(monkeypatch, -1.0)
    assert _count_of(_fit(), "df_not_computed") == [N_COEF] * N_FEATURES


# -----------------------------------------------------------------------------
# 3. A variance of the variance of exactly zero
# -----------------------------------------------------------------------------


def test_zero_variance_of_the_variance_gives_the_upper_limit(monkeypatch):
    _inverse_times(monkeypatch, 0.0)
    fit = _fit()
    n_samples = 2 * DONORS
    np.testing.assert_array_equal(
        fit.df_resid_test, np.full((N_FEATURES, N_COEF), n_samples - N_COEF)
    )


@pytest.mark.parametrize("name", ["df_not_computed", "df_at_lower_limit"])
def test_zero_variance_of_the_variance_is_not_counted(monkeypatch, name):
    _inverse_times(monkeypatch, 0.0)
    assert _count_of(_fit(), name) == [0] * N_FEATURES


def test_zero_variance_of_the_variance_does_not_warn(monkeypatch):
    _inverse_times(monkeypatch, 0.0)
    assert _fit_and_warnings()[1] == []


# -----------------------------------------------------------------------------
# 4. The limits on the ratio
# -----------------------------------------------------------------------------

# The variance of every variance times this puts every ratio far below 1.
FAR_BELOW_ONE = 1e12


def test_ratio_below_one_is_held_at_one(monkeypatch):
    _inverse_times(monkeypatch, FAR_BELOW_ONE)
    np.testing.assert_array_equal(_fit().df_resid_test, np.ones((N_FEATURES, N_COEF)))


def test_ratio_below_one_is_counted(monkeypatch):
    _inverse_times(monkeypatch, FAR_BELOW_ONE)
    assert _count_of(_fit(), "df_at_lower_limit") == [N_COEF] * N_FEATURES


def test_ratio_below_one_is_not_counted_as_a_failure(monkeypatch):
    _inverse_times(monkeypatch, FAR_BELOW_ONE)
    assert _count_of(_fit(), "df_not_computed") == [0] * N_FEATURES


def test_ratio_below_one_does_not_warn(monkeypatch):
    _inverse_times(monkeypatch, FAR_BELOW_ONE)
    assert _fit_and_warnings()[1] == []


# -----------------------------------------------------------------------------
# 5. The counts where nothing is wrong, and where there is no calculation
# -----------------------------------------------------------------------------

COUNTS = ["df_not_computed", "df_at_lower_limit"]


@pytest.mark.parametrize("name", COUNTS)
def test_ordinary_fit_has_counts_of_zero(name):
    assert _count_of(_fit(), name) == [0] * N_FEATURES


@pytest.mark.parametrize("name", COUNTS)
def test_no_count_without_test_degrees_of_freedom(name):
    assert _count_of(_fit(ddf=None), name) == [None] * N_FEATURES


@pytest.mark.parametrize("name", COUNTS)
def test_no_count_where_the_hessian_is_not_finite(monkeypatch, name):
    _hessian_not_finite_for_marked_feature(monkeypatch)
    assert getattr(_fit().diagnostics[_names()[MARKED]], name) is None


@pytest.mark.parametrize("name", COUNTS)
def test_feature_fitted_with_kenward_roger_has_no_counts(name):
    # The calculation is not made for a feature the Kenward-Roger adjustment
    # is applied to.
    fit = _fit(ddf="adaptive", n_donors=DONORS_KENWARD_ROGER)
    assert _count_of(fit, name) == [None] * N_FEATURES


# -----------------------------------------------------------------------------
# 6. The warnings
# -----------------------------------------------------------------------------


def test_the_function_warns_of_a_coefficient_it_could_not_compute(monkeypatch):
    _derivative_fails(monkeypatch)
    with pytest.warns(UserWarning, match=f"{P} of {P} coefficients {NOT_COMPUTED}"):
        fitting.compute_satterthwaite_df_from_matrices(reml=True, **_problem())


def test_the_function_returns_nan_for_such_a_coefficient(monkeypatch):
    _derivative_fails(monkeypatch)
    assert np.all(np.isnan(_df(_problem())))


def test_the_function_does_not_warn_ordinarily():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitting.compute_satterthwaite_df_from_matrices(reml=True, **_problem())


def test_fit_models_warns_once_for_a_call(monkeypatch):
    _derivative_fails(monkeypatch)
    assert len(_fit_and_warnings()[1]) == 1


def test_fit_models_warning_counts_every_feature(monkeypatch):
    _derivative_fails(monkeypatch)
    assert f"{N_FEATURES} of {N_FEATURES} features have" in _fit_and_warnings()[1][0]


def test_fit_models_warning_counts_one_feature(monkeypatch):
    _derivative_fails_for_marked_feature(monkeypatch)
    assert f"1 of {N_FEATURES} features has" in _fit_and_warnings()[1][0]


def test_fit_models_warning_counts_a_hessian_that_is_not_finite(monkeypatch):
    _hessian_not_finite_for_marked_feature(monkeypatch)
    assert f"1 of {N_FEATURES} features has" in _fit_and_warnings()[1][0]


def test_fit_models_does_not_warn_ordinarily():
    assert _fit_and_warnings()[1] == []


def test_fit_models_does_not_warn_without_test_degrees_of_freedom(monkeypatch):
    _derivative_fails(monkeypatch)
    assert _fit_and_warnings(ddf=None)[1] == []


def test_kenward_roger_is_the_method_at_sixteen_samples():
    fit = _fit(ddf="adaptive", n_donors=DONORS_KENWARD_ROGER)
    assert list(fit.ddf_method_used) == ["Kenward-Roger"] * N_FEATURES


def test_fit_models_does_not_count_a_kenward_roger_feature(monkeypatch):
    _derivative_fails(monkeypatch)
    assert _fit_and_warnings(ddf="adaptive", n_donors=DONORS_KENWARD_ROGER)[1] == []


def test_kenward_roger_feature_keeps_its_degrees_of_freedom(monkeypatch):
    clean = _fit(ddf="adaptive", n_donors=DONORS_KENWARD_ROGER).df_resid_test
    _derivative_fails(monkeypatch)
    fit = _fit(ddf="adaptive", n_donors=DONORS_KENWARD_ROGER)
    np.testing.assert_array_equal(fit.df_resid_test, clean)


def test_fit_models_counts_a_feature_kenward_roger_was_not_applied_to(monkeypatch):
    _kenward_roger_not_applied(monkeypatch)
    _derivative_fails(monkeypatch)
    texts = _fit_and_warnings(ddf="adaptive", n_donors=DONORS_KENWARD_ROGER)[1]
    assert f"{N_FEATURES} of {N_FEATURES} features have" in texts[0]


# -----------------------------------------------------------------------------
# 7. What a feature with such a coefficient keeps
# -----------------------------------------------------------------------------


def test_only_that_feature_is_without_degrees_of_freedom(monkeypatch):
    _derivative_fails_for_marked_feature(monkeypatch)
    expected = np.repeat(~_others()[:, None], N_COEF, axis=1)
    np.testing.assert_array_equal(np.isnan(_fit().df_resid_test), expected)


def test_degrees_of_freedom_of_the_other_features_are_unchanged(monkeypatch):
    clean = _fit().df_resid_test
    _derivative_fails_for_marked_feature(monkeypatch)
    np.testing.assert_array_equal(_fit().df_resid_test[_others()], clean[_others()])


def test_only_that_feature_is_counted(monkeypatch):
    _derivative_fails_for_marked_feature(monkeypatch)
    expected = [N_COEF if feature == MARKED else 0 for feature in range(N_FEATURES)]
    assert _count_of(_fit(), "df_not_computed") == expected


@pytest.mark.parametrize("name", ["fit_status", "coefficients", "stdev_unscaled", "sigma"])
def test_the_fit_of_that_feature_is_unchanged(monkeypatch, name):
    clean = np.array(getattr(_fit(), name), copy=True)
    _derivative_fails_for_marked_feature(monkeypatch)
    np.testing.assert_array_equal(getattr(_fit(), name), clean)


def test_that_feature_has_t_statistics_after_ebayes(monkeypatch):
    _derivative_fails_for_marked_feature(monkeypatch)
    moderated = dp.ebayes(_fit())
    assert np.all(np.isfinite(moderated.t[MARKED]))


def test_that_feature_has_no_p_value_after_ebayes(monkeypatch):
    _derivative_fails_for_marked_feature(monkeypatch)
    moderated = dp.ebayes(_fit())
    assert np.all(np.isnan(moderated.p_value[MARKED]))


def test_p_values_of_the_other_features_are_unchanged_after_ebayes(monkeypatch):
    clean = dp.ebayes(_fit()).p_value
    _derivative_fails_for_marked_feature(monkeypatch)
    moderated = dp.ebayes(_fit())
    assert np.all(np.isfinite(clean))
    np.testing.assert_array_equal(moderated.p_value[_others()], clean[_others()])
