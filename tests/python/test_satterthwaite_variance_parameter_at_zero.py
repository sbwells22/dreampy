"""
Satterthwaite degrees of freedom when a variance parameter is at zero.

The Satterthwaite degrees of freedom of a coefficient are

    df = 2 V^2 / (g' A g)

where V is the variance of the coefficient, g is the gradient of V in the
variance parameters (one theta per random effect, then sigma), and A is twice
the inverse of the Hessian of the deviance in those parameters. dreampy takes
the gradient and the Hessian by finite differences: it evaluates V and the
deviance a small step above and a small step below each parameter.

A theta cannot go below zero, and a fit often ends with a theta at zero. The
point a step below zero is then needed. dreampy 0.1.2 moved that point to a
floor of 1e-10, in effect to zero, so the difference became one-sided. The
deviance and the coefficient variances depend on each theta only through its
square, so the value a step below zero is the value a step above it, and the
right point to evaluate is the mirror point.

With the mirror point two things are exact for a theta of zero. The gradient
entry of that theta is zero. Every mixed second difference that involves that
theta is zero. The random effect whose theta is zero then has no part in the
degrees of freedom at all. With the floor neither is zero, and each is divided
by the curvature of the deviance in that theta. The error is therefore small
for most features and large for a feature whose deviance is nearly flat in the
direction of the zero theta, which is a feature that sits close to the point
where its variance component would leave zero. On the Perez 2022 data such
features were up to 5% low.

The rules tested here:

    1. When every theta is zero and sigma is the residual standard deviation
       of the fixed-effects fit, the degrees of freedom of every coefficient
       are n - p: the model is then the fixed-effects model, whose residual
       degrees of freedom they are.
    2. A random effect whose theta is zero drops out: the degrees of freedom
       are those of the model without that random effect, at the same values
       of the other theta and of sigma, whichever of the two random effects
       is written first.

Each rule is tested on a response made nearly flat in the direction of the
zero theta, because that is where the floor goes wrong by enough to see. The
response is not picked by hand. It is simulated values with their group means
taken out, plus a group effect whose size is found by bisection, so that the
slope of the deviance in the square of the zero theta is a small positive
fraction, FLATNESS, of what it is with no group effect. The slope is computed
in this file, from the covariance matrix of the response written out in full,
and not with dreampy. Two tests check that the tuning arrived where it was
meant to; if they fail, the other tests say nothing.

The values n - p and "the model without that random effect" are exact
properties and not reference numbers, so nothing here is compared with R.

A third rule guards an input no fit produces: a theta below zero given to the
function is taken as zero. 0.1.2 moved every point of the differences to the
floor for such a theta, which left the Hessian singular in it.

Not covered here: a theta between zero and one step of the difference, where
the mirror point is also used but no exact value is known; a fit by maximum
likelihood, whose value with every theta at zero is n and is cut to n - p by
the upper limit under either scheme; features in which no theta is within a
step of zero, which this change must leave as they were and which the
reference tests of the mixed-model designs cover.
"""

import warnings

import numpy as np
import pytest

from dreampy.fitting import compute_satterthwaite_df_from_matrices

SEED = 11
N_DONORS = 12
PER_DONOR = 3
N_COHORTS = 4
N_SAMPLES = N_DONORS * PER_DONOR
N_COEF = 2
COEFS = [0, 1]

# The slope of the deviance in the square of the zero theta, as a fraction of
# its value for a response with no group effect.
FLATNESS = 1e-5

# Where the second rule is evaluated. Any point serves: the rule holds at
# every value of the other theta and of sigma, not only at an optimum.
THETA_DONOR = 0.6
SIGMA = 0.4

# The floor is wrong by 1e-3 or more on these responses. The mirror point is
# exact but for the rounding of the differences, a few parts in 1e7.
RTOL = 1e-5


# ---------------------------------------------------------------------------
# The design
# ---------------------------------------------------------------------------


def _design():
    """Twelve donors of three samples, nested in four cohorts; one condition."""
    donor = np.repeat(np.arange(N_DONORS), PER_DONOR)
    cohort = donor % N_COHORTS
    condition = (donor // N_COHORTS) % 2
    X = np.column_stack([np.ones(N_SAMPLES), condition.astype(float)])
    Z_donor = np.eye(N_DONORS)[donor]
    Z_cohort = np.eye(N_COHORTS)[cohort]
    return donor, cohort, X, Z_donor, Z_cohort


def _draws():
    """Weights with mean 1, and the noise and group effects the responses use."""
    rng = np.random.default_rng(SEED)
    weights = rng.uniform(0.5, 2.0, size=N_SAMPLES)
    weights = weights / weights.mean()
    donor_effect = rng.normal(size=N_DONORS)
    cohort_effect = rng.normal(size=N_COHORTS)
    noise = rng.normal(size=N_SAMPLES) / np.sqrt(weights)
    return weights, donor_effect, cohort_effect, noise


DONOR, COHORT, X, Z_DONOR, Z_COHORT = _design()
WEIGHTS, DONOR_EFFECT, COHORT_EFFECT, NOISE = _draws()


# ---------------------------------------------------------------------------
# The slope of the deviance, written out in full
# ---------------------------------------------------------------------------


def _residual_sigma(y):
    """Residual standard deviation of the weighted fixed-effects fit."""
    xtwx = X.T @ (WEIGHTS[:, None] * X)
    beta = np.linalg.solve(xtwx, X.T @ (WEIGHTS * y))
    resid = y - X @ beta
    return float(np.sqrt(np.sum(WEIGHTS * resid**2) / (N_SAMPLES - N_COEF)))


def _slope_in_theta_squared(y, Z_zero, sigma, Z_other=None, theta_other=0.0):
    """
    Derivative of the REML deviance in the square of a theta that is at zero.

    The response has covariance V = sigma^2 (W^-1 + theta_other^2 Z_other
    Z_other' + u Z_zero Z_zero'), and the derivative is taken in u at u = 0,
    with sigma held fixed:

        sigma^2 ( trace(Z_zero' P Z_zero) - |Z_zero' P y|^2 )

    where P = V^-1 - V^-1 X (X' V^-1 X)^-1 X' V^-1. Twice this is the
    curvature of the deviance in the theta itself. A positive value means the
    deviance rises as the theta leaves zero.
    """
    cov = np.diag(1.0 / WEIGHTS)
    if Z_other is not None:
        cov = cov + theta_other**2 * (Z_other @ Z_other.T)
    cov = sigma**2 * cov
    cov_inv = np.linalg.inv(cov)
    cov_inv_x = cov_inv @ X
    proj = cov_inv - cov_inv_x @ np.linalg.solve(X.T @ cov_inv_x, cov_inv_x.T)
    proj_z = proj @ Z_zero
    return float(sigma**2 * (np.trace(Z_zero.T @ proj_z) - np.sum((proj_z.T @ y) ** 2)))


def _tune(slope_for_size):
    """
    Size of a group effect at which the slope is FLATNESS times its value at
    size zero. The slope falls as the effect grows; found by bisection.
    """
    target = FLATNESS * slope_for_size(0.0)
    if not target > 0:
        raise AssertionError("the slope with no group effect is not positive")
    upper = 1.0
    while slope_for_size(upper) > target:
        upper *= 2.0
        if upper > 1e6:
            raise AssertionError("no group effect makes the deviance flat")
    lower = 0.0
    for _ in range(200):
        middle = 0.5 * (lower + upper)
        if slope_for_size(middle) > target:
            lower = middle
        else:
            upper = middle
    return lower


# ---------------------------------------------------------------------------
# The two responses
# ---------------------------------------------------------------------------


def _without_group_means(values, group):
    """The values with the weighted mean of each group taken out."""
    out = values.copy()
    for level in np.unique(group):
        rows = group == level
        out[rows] -= np.average(values[rows], weights=WEIGHTS[rows])
    return out


def _response_flat_in_donor(size):
    """Noise without its donor means, plus a donor effect of the given size."""
    return 5.0 + 0.4 * (_without_group_means(NOISE, DONOR) + size * DONOR_EFFECT[DONOR])


def _response_flat_in_cohort(size):
    """A donor effect and noise, without their cohort means, plus a cohort effect."""
    base = _without_group_means(0.6 * DONOR_EFFECT[DONOR] + NOISE, COHORT)
    return 5.0 + 0.4 * (base + size * COHORT_EFFECT[COHORT])


def _slope_every_theta_zero(size):
    y = _response_flat_in_donor(size)
    return _slope_in_theta_squared(y, Z_DONOR, _residual_sigma(y))


def _slope_cohort_theta_zero(size):
    y = _response_flat_in_cohort(size)
    return _slope_in_theta_squared(y, Z_COHORT, SIGMA, Z_other=Z_DONOR, theta_other=THETA_DONOR)


@pytest.fixture(scope="module")
def every_theta_zero():
    """A response nearly flat in the donor theta, with every theta at zero."""
    size = _tune(_slope_every_theta_zero)
    y = _response_flat_in_donor(size)
    return {"y": y, "sigma": _residual_sigma(y), "size": size}


@pytest.fixture(scope="module")
def cohort_theta_zero():
    """A response nearly flat in the cohort theta, at a donor theta above zero."""
    size = _tune(_slope_cohort_theta_zero)
    return {"y": _response_flat_in_cohort(size), "size": size}


def _df(y, Z, block_sizes, theta, sigma):
    return compute_satterthwaite_df_from_matrices(
        y, X, Z, WEIGHTS, block_sizes, np.asarray(theta, dtype=float), sigma, reml=True
    )


# ---------------------------------------------------------------------------
# The tuning arrived where it was meant to
# ---------------------------------------------------------------------------


def test_response_is_nearly_flat_in_the_donor_theta(every_theta_zero):
    """The slope is positive, and FLATNESS of the slope with no donor effect."""
    slope = _slope_every_theta_zero(every_theta_zero["size"])
    reference = _slope_every_theta_zero(0.0)
    assert slope > 0
    assert slope == pytest.approx(FLATNESS * reference, rel=1e-3)


def test_response_is_nearly_flat_in_the_cohort_theta(cohort_theta_zero):
    """The slope is positive, and FLATNESS of the slope with no cohort effect."""
    slope = _slope_cohort_theta_zero(cohort_theta_zero["size"])
    reference = _slope_cohort_theta_zero(0.0)
    assert slope > 0
    assert slope == pytest.approx(FLATNESS * reference, rel=1e-3)


# ---------------------------------------------------------------------------
# Rule 1: every theta zero gives n - p
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("coef", COEFS)
def test_every_theta_zero_gives_n_minus_p_with_one_random_effect(every_theta_zero, coef):
    """One random effect, its theta at zero: the degrees of freedom are n - p."""
    df = _df(every_theta_zero["y"], Z_DONOR, [N_DONORS], [0.0], every_theta_zero["sigma"])
    assert df[coef] == pytest.approx(N_SAMPLES - N_COEF, rel=RTOL)


@pytest.mark.parametrize("coef", COEFS)
def test_every_theta_zero_gives_n_minus_p_with_two_random_effects(every_theta_zero, coef):
    """Two random effects, both thetas at zero: the degrees of freedom are n - p."""
    Z = np.hstack([Z_DONOR, Z_COHORT])
    df = _df(every_theta_zero["y"], Z, [N_DONORS, N_COHORTS], [0.0, 0.0], every_theta_zero["sigma"])
    assert df[coef] == pytest.approx(N_SAMPLES - N_COEF, rel=RTOL)


# ---------------------------------------------------------------------------
# Rule 2: a random effect whose theta is zero drops out
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def without_the_cohort(cohort_theta_zero):
    """Degrees of freedom of the model with the donor random effect only."""
    return _df(cohort_theta_zero["y"], Z_DONOR, [N_DONORS], [THETA_DONOR], SIGMA)


@pytest.mark.parametrize("coef", COEFS)
def test_model_without_the_cohort_is_inside_the_limits(without_the_cohort, coef):
    """The value compared with is not one of the limits, which would hide an error."""
    assert 1.0 < without_the_cohort[coef] < N_SAMPLES - N_COEF


@pytest.mark.parametrize("coef", COEFS)
def test_zero_theta_written_second_drops_out(cohort_theta_zero, without_the_cohort, coef):
    """Donor then cohort, the cohort theta at zero: as the model without the cohort."""
    Z = np.hstack([Z_DONOR, Z_COHORT])
    df = _df(cohort_theta_zero["y"], Z, [N_DONORS, N_COHORTS], [THETA_DONOR, 0.0], SIGMA)
    assert df[coef] == pytest.approx(without_the_cohort[coef], rel=RTOL)


@pytest.mark.parametrize("coef", COEFS)
def test_zero_theta_written_first_drops_out(cohort_theta_zero, without_the_cohort, coef):
    """Cohort then donor, the cohort theta at zero: as the model without the cohort."""
    Z = np.hstack([Z_COHORT, Z_DONOR])
    df = _df(cohort_theta_zero["y"], Z, [N_COHORTS, N_DONORS], [0.0, THETA_DONOR], SIGMA)
    assert df[coef] == pytest.approx(without_the_cohort[coef], rel=RTOL)


# ---------------------------------------------------------------------------
# Rule 3: a theta below zero is taken as zero
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("coef", COEFS)
def test_negative_theta_is_taken_as_zero(cohort_theta_zero, coef):
    """A cohort theta of -0.5 gives what a cohort theta of zero gives."""
    Z = np.hstack([Z_DONOR, Z_COHORT])
    at_zero = _df(cohort_theta_zero["y"], Z, [N_DONORS, N_COHORTS], [THETA_DONOR, 0.0], SIGMA)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        below = _df(cohort_theta_zero["y"], Z, [N_DONORS, N_COHORTS], [THETA_DONOR, -0.5], SIGMA)
    assert below[coef] == pytest.approx(at_zero[coef], rel=RTOL)
