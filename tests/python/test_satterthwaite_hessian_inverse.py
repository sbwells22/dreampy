"""
The inverse of the Hessian in the Satterthwaite degrees of freedom.

The calculation is

    df = 2 V^2 / (g' A g)

for each coefficient, with V the variance of the coefficient, g its gradient
in the variance parameters, and A twice the inverse of the Hessian of the
deviance in those parameters.

lmerTest does not invert the Hessian directly. It takes the eigenvalues and
eigenvectors of the Hessian, keeps the eigenvalues above 1e-8, inverts those,
and rebuilds the matrix from them and their eigenvectors:

    eig_h <- eigen(h, symmetric=TRUE)
    pos <- eig_h$values > tol                       # tol = 1e-8
    h_inv <- with(eig_h, vectors[, pos] %*% diag(1/values[pos]) %*% t(vectors[, pos]))

A direction of the variance parameters whose eigenvalue is negative, zero or
tiny contributes nothing. The direct inverse lets such a direction contribute
a negative or a very large term, and the degrees of freedom that come out are
arbitrary. dreampy 0.1.2 inverted directly.

These tests are on the function that takes the inverse, given matrices made
by hand for which the answer is known without it. They are not on a fitted
model. No gene of the references simulated in R has a Hessian with an
eigenvalue at or below 1e-8, so a comparison with R cannot tell the two
inverses apart, and a fit built to have such a Hessian would have nothing to
be compared with but the code under test.

The rules:

    a Hessian with every eigenvalue above 1e-8 has its ordinary inverse
    a direction with a negative eigenvalue is left out
    a direction with an eigenvalue of 1e-8 or less is left out
    the limit is 1e-8 itself, whatever the size of the other eigenvalues
    a Hessian with no eigenvalue above 1e-8 has an inverse of zero
    a Hessian with a value that is not finite is refused

Not covered here: an eigenvalue exactly at 1e-8, which the rule leaves out
but which rounding in the decomposition could put on either side; a matrix
that is not symmetric or not square, which the calculation never makes; the
degrees of freedom of a fitted model with such a Hessian, for the reason
above.
"""

import numpy as np
import pytest

from dreampy import fitting

SEED = 11

# lmerTest's limit on an eigenvalue. Written here and not read from dreampy,
# so that the tests hold the code to R's value.
LIMIT = 1e-8


def _inverse(hessian):
    """dreampy's inverse of a Hessian. Looked up at the call, so that each test fails on its own."""
    return fitting._inverse_of_positive_part(np.asarray(hessian, dtype=float))


def _rotation(size):
    """An orthogonal matrix that is not a permutation of the identity."""
    rng = np.random.default_rng(SEED)
    q, _ = np.linalg.qr(rng.normal(size=(size, size)))
    return q


def _positive_definite(size):
    """A symmetric matrix with eigenvalues 0.5, 1.5, ..., in rotated directions."""
    q = _rotation(size)
    return q @ np.diag(0.5 + np.arange(size)) @ q.T


# -----------------------------------------------------------------------------
# Every eigenvalue above the limit: the ordinary inverse
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("size", [2, 3, 4])
def test_positive_definite_hessian_has_its_ordinary_inverse(size):
    hessian = _positive_definite(size)
    np.testing.assert_allclose(_inverse(hessian), np.linalg.inv(hessian), rtol=1e-12, atol=1e-14)


def test_inverse_is_symmetric():
    result = _inverse(_positive_definite(3))
    np.testing.assert_allclose(result, result.T, rtol=0, atol=1e-14)


def test_hessian_is_not_changed():
    hessian = _positive_definite(3)
    before = hessian.copy()
    _inverse(hessian)
    np.testing.assert_array_equal(hessian, before)


# -----------------------------------------------------------------------------
# A direction at or below the limit is left out
# -----------------------------------------------------------------------------


def test_negative_eigenvalue_is_left_out():
    result = _inverse(np.diag([4.0, -2.0, 0.5]))
    np.testing.assert_allclose(result, np.diag([0.25, 0.0, 2.0]), rtol=0, atol=1e-14)


def test_zero_eigenvalue_is_left_out():
    result = _inverse(np.diag([4.0, 0.0]))
    np.testing.assert_allclose(result, np.diag([0.25, 0.0]), rtol=0, atol=1e-14)


def test_eigenvalue_below_the_limit_is_left_out():
    result = _inverse(np.diag([4.0, LIMIT / 10.0]))
    np.testing.assert_allclose(result, np.diag([0.25, 0.0]), rtol=0, atol=1e-14)


def test_eigenvalue_above_the_limit_is_kept():
    result = _inverse(np.diag([4.0, 2.0 * LIMIT]))
    np.testing.assert_allclose(result, np.diag([0.25, 0.5 / LIMIT]), rtol=1e-12, atol=1e-14)


def test_left_out_direction_need_not_be_a_parameter():
    """The direction left out is an eigenvector, here not along any one parameter."""
    q = _rotation(3)
    hessian = q @ np.diag([3.0, -1.0, 2.0]) @ q.T
    expected = q @ np.diag([1.0 / 3.0, 0.0, 0.5]) @ q.T
    np.testing.assert_allclose(_inverse(hessian), expected, rtol=0, atol=1e-12)


def test_gradient_along_a_left_out_direction_contributes_nothing():
    """g' A g is zero for a gradient that lies along a direction left out."""
    q = _rotation(3)
    hessian = q @ np.diag([3.0, -1.0, 2.0]) @ q.T
    gradient = q[:, 1]
    assert abs(gradient @ _inverse(hessian) @ gradient) <= 1e-12


# -----------------------------------------------------------------------------
# The limit is 1e-8 itself, not a fraction of the largest eigenvalue
# -----------------------------------------------------------------------------


def test_small_eigenvalue_beside_a_large_one_is_kept():
    """1e-3 is a billionth of 1e6 and is kept, because it is above 1e-8."""
    result = _inverse(np.diag([1e6, 1e-3]))
    np.testing.assert_allclose(result, np.diag([1e-6, 1e3]), rtol=1e-12, atol=0)


def test_eigenvalues_below_the_limit_are_left_out_whatever_their_ratio():
    """1e-9 and 1e-10 are within a factor of ten of each other and both are left out."""
    result = _inverse(np.diag([1e-9, 1e-10]))
    np.testing.assert_array_equal(result, np.zeros((2, 2)))


# -----------------------------------------------------------------------------
# No eigenvalue above the limit: an inverse of zero
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hessian",
    [np.diag([-1.0, -3.0]), np.zeros((2, 2)), np.diag([LIMIT / 10.0, -LIMIT / 10.0])],
    ids=["negative", "zero", "tiny"],
)
def test_no_eigenvalue_above_the_limit_gives_zero(hessian):
    result = _inverse(hessian)
    assert result.shape == hessian.shape
    np.testing.assert_array_equal(result, np.zeros_like(hessian))


# -----------------------------------------------------------------------------
# A value that is not finite is refused
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "minus_inf"])
def test_value_that_is_not_finite_is_refused(value):
    hessian = _positive_definite(3)
    hessian[0, 1] = value
    hessian[1, 0] = value
    with pytest.raises(ValueError, match="not finite"):
        _inverse(hessian)
