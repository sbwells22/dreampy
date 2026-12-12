"""
squeezeVar where the prior cannot be estimated.

A feature is usable for the prior when its degrees of freedom are finite and
above zero and its variance is finite and not negative. A variance of exactly
zero is usable.

    1. Three or more features, fewer than two of them usable: squeezeVar
       raises ValueError("Could not estimate prior df ..."). limma 3.66.0
       raises the same error with no usable feature and returns the variances
       unshrunk with exactly one. dreampy raises in both, on purpose: one
       feature says nothing about how variances are spread, and a result that
       looks like empirical Bayes and is not should not be handed back.
    2. Three or more features, two or more usable, unequal degrees of freedom
       and fewer than two positive variances: the estimator has no value to
       return, and squeezeVar raises the same error, as limma does.
    3. Two usable features among three or more are enough. Every variance
       exactly zero with equal degrees of freedom is still limma's infinite
       prior with limma's warning.
    4. Fewer than three features in total: never an error. The variances are
       not shrunk and the prior degrees of freedom are 0. The prior variance
       is the median over the usable features and NaN where there is none.
    5. The posterior variance of a feature whose degrees of freedom are
       missing (NaN) is NaN: a missing value marks a fit that failed. The
       posterior variance of a feature with degrees of freedom of zero or
       below is the prior variance: nothing is known about its own variance.
       The first holds with fewer than three features too. The second does
       not: nothing is shrunk there, and such a feature keeps its own
       variance, as in limma.
    6. eBayes and ebayes raise the same error for a fit of three or more
       features of which fewer than two were fitted, and do not for a fit of
       two features.

Not covered here: robust empirical Bayes, which is not implemented; the
agreement of the prior with limma on usable input, which
test_ebayes_limma_reference.py holds.
"""

import warnings

import numpy as np
import pytest

from dreampy.de_types import DEFit
from dreampy.ebayes import eBayes, ebayes, squeezeVar

SEED = 11

# The start of the message. limma's text, which a longer sentence may follow.
MESSAGE = r"^Could not estimate prior df"

# A usable feature.
GOOD_VARIANCE = 1.5
GOOD_DF = 5.0

# Every way for one feature to be unusable: (variance, degrees of freedom).
UNUSABLE = {
    "df_missing": (2.0, np.nan),
    "df_zero": (2.0, 0.0),
    "df_negative": (2.0, -1.0),
    "df_infinite": (2.0, np.inf),
    "variance_missing": (np.nan, GOOD_DF),
    "variance_negative": (-1.0, GOOD_DF),
    "variance_infinite": (np.inf, GOOD_DF),
}
ROUTES = list(UNUSABLE)

# The routes on which the feature's own degrees of freedom say what its
# posterior variance is.
DF_MISSING = "df_missing"
DF_NOT_POSITIVE = ["df_zero", "df_negative"]


def _features(n_usable, n_unusable, route, usable_variances=None, usable_df=None):
    """The usable features first, then n_unusable features of one route."""
    if usable_variances is None:
        usable_variances = [GOOD_VARIANCE + 0.5 * i for i in range(n_usable)]
    if usable_df is None:
        usable_df = [GOOD_DF] * n_usable
    bad_variance, bad_df = UNUSABLE[route]
    variance = np.array(list(usable_variances) + [bad_variance] * n_unusable, dtype=float)
    df = np.array(list(usable_df) + [bad_df] * n_unusable, dtype=float)
    return variance, df


def _squeeze_quietly(variance, df):
    """squeezeVar with its warnings set aside; they are not the subject here."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return squeezeVar(variance, df)


# =============================================================================
# 1. Three or more features, fewer than two usable
# =============================================================================


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("n_total", [3, 7])
def test_no_usable_feature_among_three_or_more_raises(route, n_total):
    """With no usable feature there is nothing to estimate a prior from."""
    variance, df = _features(0, n_total, route)

    with pytest.raises(ValueError, match=MESSAGE):
        _squeeze_quietly(variance, df)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("n_total", [3, 7])
def test_one_usable_feature_among_three_or_more_raises(route, n_total):
    """
    One usable feature is not enough. limma 3.66.0 returns the variances
    unshrunk here; dreampy raises, on purpose.
    """
    variance, df = _features(1, n_total - 1, route)

    with pytest.raises(ValueError, match=MESSAGE):
        _squeeze_quietly(variance, df)


@pytest.mark.parametrize("position", [0, 3, 6])
def test_one_usable_feature_raises_wherever_it_stands(position):
    """The one usable feature may be first, last or between."""
    variance = np.full(7, np.nan)
    df = np.full(7, np.nan)
    variance[position] = GOOD_VARIANCE
    df[position] = GOOD_DF

    with pytest.raises(ValueError, match=MESSAGE):
        _squeeze_quietly(variance, df)


@pytest.mark.parametrize("n_usable", [0, 1])
def test_features_unusable_in_different_ways_raise(n_usable):
    """The unusable features need not be unusable for the same reason."""
    variance = np.array([GOOD_VARIANCE] * n_usable + [v for v, _ in UNUSABLE.values()])
    df = np.array([GOOD_DF] * n_usable + [d for _, d in UNUSABLE.values()])

    with pytest.raises(ValueError, match=MESSAGE):
        _squeeze_quietly(variance, df)


def test_a_feature_needs_both_its_variance_and_its_df_to_be_usable():
    """
    Three finite variances and three good degrees of freedom, but on only one
    feature together.
    """
    variance = np.array([1.0, 2.0, 3.0, np.nan, np.nan])
    df = np.array([4.0, np.nan, np.nan, 6.0, 8.0])

    with pytest.raises(ValueError, match=MESSAGE):
        _squeeze_quietly(variance, df)


# =============================================================================
# 2. Unequal degrees of freedom, fewer than two positive variances
# =============================================================================


@pytest.mark.parametrize(
    "variance",
    [
        pytest.param([0.0, 0.0, 0.0, 0.0], id="no_positive_variance"),
        pytest.param([0.0, 2.0, 0.0, 0.0], id="one_positive_variance"),
    ],
)
def test_unequal_df_with_fewer_than_two_positive_variances_raises(variance):
    """
    Every feature is usable, but with unequal degrees of freedom the estimate
    is made from the positive variances and needs two of them. limma raises
    the same error.
    """
    df = np.array([3.0, 4.0, 5.0, 6.0])

    with pytest.raises(ValueError, match=MESSAGE):
        _squeeze_quietly(np.array(variance), df)


# =============================================================================
# 3. What is enough
# =============================================================================


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "usable_df",
    [pytest.param([5.0, 5.0], id="equal_df"), pytest.param([4.0, 9.0], id="unequal_df")],
)
def test_two_usable_features_among_three_or_more_are_enough(route, usable_df):
    """Two usable features give a prior, whatever the others are."""
    variance, df = _features(2, 3, route, usable_variances=[1.0, 3.0], usable_df=usable_df)

    _, s2_prior, df_prior = _squeeze_quietly(variance, df)

    assert np.isfinite(s2_prior) and s2_prior > 0
    assert df_prior > 0


def test_all_zero_variances_with_equal_df_are_an_infinite_prior():
    """
    A variance of zero is usable. With equal degrees of freedom and every
    variance zero, limma returns an infinite prior and warns that empirical
    Bayes is unreliable; so does dreampy.
    """
    variance = np.zeros(4)
    df = np.full(4, GOOD_DF)

    with pytest.warns(UserWarning, match="eBayes unreliable"):
        _, _, df_prior = squeezeVar(variance, df)

    assert np.isposinf(df_prior)


# =============================================================================
# 4. Fewer than three features
# =============================================================================


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("n_usable, n_unusable", [(0, 1), (0, 2), (1, 1)])
def test_fewer_than_three_features_never_raise(route, n_usable, n_unusable):
    """One or two features are returned with 0 prior degrees of freedom."""
    variance, df = _features(n_usable, n_unusable, route)

    _, _, df_prior = _squeeze_quietly(variance, df)

    assert df_prior == 0.0


@pytest.mark.parametrize("route", ROUTES)
def test_prior_variance_of_two_features_is_that_of_the_usable_one(route):
    """The unusable feature's variance takes no part in the prior variance."""
    variance, df = _features(1, 1, route)

    _, s2_prior, _ = _squeeze_quietly(variance, df)

    assert s2_prior == GOOD_VARIANCE


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("n_total", [1, 2])
def test_prior_variance_with_no_usable_feature_is_missing(route, n_total):
    """With nothing usable the prior variance is NaN, not a made-up number."""
    variance, df = _features(0, n_total, route)

    _, s2_prior, _ = _squeeze_quietly(variance, df)

    assert np.isnan(s2_prior)


def test_usable_features_of_fewer_than_three_keep_their_own_variance():
    """No shrinkage: the posterior variance is the variance."""
    variance = np.array([GOOD_VARIANCE, 4.0])
    df = np.array([GOOD_DF, 9.0])

    s2_post, _, _ = _squeeze_quietly(variance, df)

    np.testing.assert_array_equal(s2_post, variance)


# =============================================================================
# 5. The posterior variance of a feature without degrees of freedom
# =============================================================================


def test_missing_df_gives_no_posterior_variance_among_fewer_than_three():
    """A failed fit that carries a variance does not get it back."""
    variance, df = _features(1, 1, DF_MISSING)

    s2_post, _, _ = _squeeze_quietly(variance, df)

    assert s2_post[0] == GOOD_VARIANCE
    assert np.isnan(s2_post[1])


@pytest.mark.parametrize("route", DF_NOT_POSITIVE)
def test_df_not_above_zero_keeps_its_own_variance_among_fewer_than_three(route):
    """
    With fewer than three features nothing is shrunk, and limma returns every
    variance as it is. The feature still takes no part in the prior variance.
    """
    variance, df = _features(1, 1, route)

    s2_post, _, _ = _squeeze_quietly(variance, df)

    np.testing.assert_array_equal(s2_post, variance)


def _spread_out(n, equal_df):
    """n usable features whose variances are spread widely: a finite prior."""
    rng = np.random.default_rng(SEED)
    variance = np.exp(rng.normal(0.0, 1.5, size=n))
    df = np.full(n, 6.0) if equal_df else rng.uniform(4.0, 12.0, size=n)
    return variance, df


@pytest.mark.parametrize("equal_df", [True, False], ids=["equal_df", "unequal_df"])
def test_missing_df_gives_no_posterior_variance_under_a_finite_prior(equal_df):
    """The failed feature's variance is finite here, and is still not used."""
    variance, df = _spread_out(30, equal_df)
    variance_with = np.append(variance, 2.0)
    df_with = np.append(df, np.nan)

    s2_post, s2_prior, df_prior = _squeeze_quietly(variance_with, df_with)
    s2_post_rest, s2_prior_rest, df_prior_rest = _squeeze_quietly(variance, df)

    assert np.isfinite(df_prior) and df_prior > 0
    assert np.isnan(s2_post[-1])
    np.testing.assert_array_equal(s2_post[:-1], s2_post_rest)
    assert s2_prior == s2_prior_rest
    assert df_prior == df_prior_rest


@pytest.mark.parametrize("equal_df", [True, False], ids=["equal_df", "unequal_df"])
@pytest.mark.parametrize("route", DF_NOT_POSITIVE)
def test_df_not_above_zero_gives_the_prior_variance_under_a_finite_prior(equal_df, route):
    """The feature is left out of the prior and receives it."""
    variance, df = _spread_out(30, equal_df)
    bad_variance, bad_df = UNUSABLE[route]
    variance_with = np.append(variance, bad_variance)
    df_with = np.append(df, bad_df)

    s2_post, s2_prior, df_prior = _squeeze_quietly(variance_with, df_with)
    s2_post_rest, s2_prior_rest, df_prior_rest = _squeeze_quietly(variance, df)

    assert np.isfinite(df_prior) and df_prior > 0
    assert s2_post[-1] == s2_prior
    np.testing.assert_array_equal(s2_post[:-1], s2_post_rest)
    assert s2_prior == s2_prior_rest
    assert df_prior == df_prior_rest


# =============================================================================
# 6. Through eBayes and ebayes
# =============================================================================

N_COLUMNS = 2
N_SAMPLES = 8


def _arrays(n_features, n_fitted):
    """The arrays of a fit whose first n_fitted features were fitted; the rest failed."""
    rng = np.random.default_rng(SEED)
    coefficients = rng.normal(0.0, 1.0, size=(n_features, N_COLUMNS))
    stdev_unscaled = rng.uniform(0.2, 0.8, size=(n_features, N_COLUMNS))
    sigma = rng.uniform(0.5, 2.0, size=n_features)
    df = np.full(n_features, float(N_SAMPLES - N_COLUMNS))
    for values in (coefficients, stdev_unscaled, sigma, df):
        values[n_fitted:] = np.nan
    return coefficients, stdev_unscaled, sigma, df


def _fit(n_features, n_fitted):
    coefficients, stdev_unscaled, sigma, df = _arrays(n_features, n_fitted)
    rng = np.random.default_rng(SEED)
    design = np.column_stack([np.ones(N_SAMPLES), rng.normal(size=N_SAMPLES)])
    return DEFit(
        gene_names=np.array([f"gene_{i:02d}" for i in range(n_features)]),
        sample_names=np.array([f"sample_{i:02d}" for i in range(N_SAMPLES)]),
        formula="~ x",
        design_matrix=design,
        coef_names=["Intercept", "x"],
        coefficients=coefficients,
        stdev_unscaled=stdev_unscaled,
        sigma=sigma,
        df_resid_eb=df,
        df_resid_test=np.tile(df[:, np.newaxis], (1, N_COLUMNS)),
    )


@pytest.mark.parametrize("n_fitted", [0, 1])
def test_ebayes_arrays_with_fewer_than_two_fitted_features_raise(n_fitted):
    """eBayes does not catch the error and go on without a prior."""
    coefficients, stdev_unscaled, sigma, df = _arrays(5, n_fitted)

    with pytest.raises(ValueError, match=MESSAGE), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eBayes(
            coefficients=coefficients,
            stdev_unscaled=stdev_unscaled,
            sigma_sq=sigma**2,
            df_resid=df,
        )


def test_ebayes_on_a_fit_with_one_fitted_feature_raises():
    """A fit of five features of which one was fitted cannot be moderated."""
    fit = _fit(5, 1)

    with pytest.raises(ValueError, match=MESSAGE), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ebayes(fit)


@pytest.mark.parametrize("n_fitted", [1, 2])
def test_ebayes_on_a_fit_of_two_features_does_not_raise(n_fitted):
    """Two features are too few for a prior, and that is not an error."""
    fit = _fit(2, n_fitted)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ebayes(fit)

    assert result.df_prior == 0.0


def test_ebayes_on_a_fit_with_two_fitted_features_among_five_does_not_raise():
    """Two fitted features are enough for a prior."""
    fit = _fit(5, 2)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ebayes(fit)

    assert result.df_prior > 0
