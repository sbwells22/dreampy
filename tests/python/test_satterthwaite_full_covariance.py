"""
Satterthwaite degrees of freedom from the full covariance matrix.

The calculation is

    df = 2 (l' V l)^2 / (g' A g)

for a hypothesis l, a row of weights on the coefficients: V is the covariance
matrix of the coefficients, g the gradient of l' V l in the variance
parameters, and A twice the inverse of the Hessian of the deviance in them. A
row that picks one coefficient gives that coefficient's degrees of freedom,
which is all dreampy computed before. V and its derivative are now computed
once for a feature, whatever the number of coefficients or rows.

The rules tested here, on the private function that takes the rows:

    1. Without rows, and with one row for each coefficient, the result is the
       same, and it is what the public function returns.
    2. A row gives the degrees of freedom that the same quantity has when it
       is a coefficient: the design is rewritten so that the row's
       combination is one of its coefficients, and the two are compared.
    3. The result does not depend on the length or the sign of a row, for
       lengths within a factor of ten.
    4. Where every variance parameter of the random effects is zero and sigma
       is at its residual value, any row has n - p degrees of freedom.
    5. Several rows give, row by row, what each gives alone. A row given
       flat, not as a matrix of one row, is one row.
    6. A row of zeros, and a row with a value that is not a number, give NaN
       for that row and leave the others alone. Rows of the wrong width are
       refused. The counts of doubtful Hessian eigenvalues do not depend on
       the rows.
    7. The number of factorisations for one feature is
       1 + 8 k + 4 k (k - 1) for the Hessian and 8 k for the gradient, with k
       random effects, and does not depend on the number of coefficients.
       With a variance parameter at zero it is no larger.
    8. The functions that took one coefficient at a time are gone.

No model is fitted. The variance parameters are given, as the calculation is
defined at any point and the tests then do not depend on an optimiser.

Not covered here: agreement with lmerTest, which the tests against its
reference values hold for single coefficients and for which no reference
with contrasts exists yet; that the degrees of freedom of the coefficients
are unchanged by the rewrite of the calculation, which was compared between
the code before and after and is not a test; a row, a covariate or a response
on a very different scale, where the calculation's absolute limit on the
variance of a variance, 1e-15, takes over and returns n - p.
"""

import warnings

import numpy as np
import pytest

from dreampy import fitting

SEED = 11
N_DONORS = 12
N_SAMPLES = 2 * N_DONORS
N_BATCHES = 4

# The variance parameters at which the calculation is made. None is zero.
THETA_DONOR = 0.8
THETA_BATCH = 0.4
SIGMA = 0.5

# Agreement between two routes to the same number. The rounding noise of the
# calculation is about 1e-8 relative.
RELATIVE = 1e-6


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------


def _indicators(groups):
    levels = np.unique(groups)
    return (groups[:, None] == levels[None, :]).astype(np.float64)


def _problem(n_random=2, p=4, weighted=True):
    """A response, a design with p columns and n_random grouping variables."""
    rng = np.random.default_rng(SEED)
    donor = np.repeat(np.arange(N_DONORS), 2)
    batch = rng.integers(0, N_BATCHES, size=N_SAMPLES)
    batch[:N_BATCHES] = np.arange(N_BATCHES)

    # An intercept, a condition that varies within a donor, a covariate that
    # is one value for each donor, and a covariate that varies freely. The
    # donor-level covariate keeps the degrees of freedom away from n - p.
    X = np.column_stack(
        [
            np.ones(N_SAMPLES),
            np.tile([0.0, 1.0], N_DONORS),
            np.repeat(rng.normal(size=N_DONORS), 2),
            rng.normal(size=N_SAMPLES),
        ]
    )[:, :p]

    blocks = [_indicators(donor), _indicators(batch)][:n_random]
    Z = np.column_stack(blocks)
    block_sizes = [block.shape[1] for block in blocks]
    theta = np.array([THETA_DONOR, THETA_BATCH])[:n_random]

    y = (
        X @ rng.normal(size=p)
        + sum(block @ rng.normal(0.0, 0.5, size=block.shape[1]) for block in blocks)
        + rng.normal(0.0, SIGMA, size=N_SAMPLES)
    )
    weights = rng.uniform(0.5, 2.0, size=N_SAMPLES) if weighted else np.ones(N_SAMPLES)
    return {
        "y": y,
        "X": X,
        "Z": Z,
        "weights": weights,
        "block_sizes": block_sizes,
        "theta": theta,
        "sigma": SIGMA,
    }


def _calculation(problem, reml=True, **more):
    """What the private function returns: degrees of freedom and the two counts."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitting._satterthwaite_df_and_hessian_counts(reml=reml, **problem, **more)


def _df(problem, rows=None, reml=True):
    if rows is None:
        return _calculation(problem, reml=reml)[0]
    return _calculation(problem, reml=reml, hypotheses=rows)[0]


# Rows on four coefficients: a contrast of two, a weighted sum of three, and
# one coefficient. The first two put weight on the donor-level covariate, so
# that their degrees of freedom are below n - p at the values used here.
CONTRAST = np.array([0.0, 1.0, -2.0, 0.0])
WEIGHTED_SUM = np.array([0.0, 0.25, 0.5, 0.25])
SECOND_COEFFICIENT = np.array([0.0, 1.0, 0.0, 0.0])

ROWS = [
    pytest.param(CONTRAST, id="contrast"),
    pytest.param(WEIGHTED_SUM, id="weighted_sum"),
]

ESTIMATORS = [pytest.param(True, id="reml"), pytest.param(False, id="ml")]


# ---------------------------------------------------------------------------
# 1. Without rows, and with one row for each coefficient
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reml", ESTIMATORS)
def test_one_row_for_each_coefficient_is_the_result_without_rows(reml):
    problem = _problem()

    np.testing.assert_array_equal(
        _df(problem, np.eye(4), reml=reml), _df(problem, reml=reml), strict=True
    )


@pytest.mark.parametrize("reml", ESTIMATORS)
def test_the_public_function_returns_the_result_without_rows(reml):
    problem = _problem()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        public = fitting.compute_satterthwaite_df_from_matrices(reml=reml, **problem)

    np.testing.assert_array_equal(_df(problem, np.eye(4), reml=reml), public, strict=True)


# ---------------------------------------------------------------------------
# 2. A row against the same quantity as a coefficient
# ---------------------------------------------------------------------------


def _with_row_as_coefficient(problem, row, position=1):
    """
    The same model written so that row @ beta is coefficient `position`.

    With T the identity but for `row` in that position, the coefficients
    T @ beta belong to the design X @ inverse(T). The fitted space, and so the
    variance parameters, are unchanged.
    """
    transform = np.eye(len(row))
    transform[position] = row
    rewritten = dict(problem)
    rewritten["X"] = problem["X"] @ np.linalg.inv(transform)
    return rewritten


@pytest.mark.parametrize("reml", ESTIMATORS)
@pytest.mark.parametrize("row", ROWS)
def test_a_row_has_the_degrees_of_freedom_of_the_same_quantity_as_a_coefficient(row, reml):
    problem = _problem()
    as_coefficient = _df(_with_row_as_coefficient(problem, row), reml=reml)[1]

    by_row = _df(problem, row, reml=reml)[0]

    assert 1.0 < as_coefficient < N_SAMPLES - 4  # not at a limit
    assert by_row == pytest.approx(as_coefficient, rel=RELATIVE)


@pytest.mark.parametrize("row", ROWS)
def test_a_row_is_not_a_copy_of_a_coefficients_degrees_of_freedom(row):
    """The comparison above would pass for a function that ignored the row."""
    problem = _problem()
    coefficients = _df(problem)

    by_row = _df(problem, row)[0]

    assert np.all(np.abs(coefficients - by_row) > RELATIVE * by_row)


@pytest.mark.parametrize("row", ROWS)
def test_a_row_with_one_random_effect(row):
    problem = _problem(n_random=1)
    as_coefficient = _df(_with_row_as_coefficient(problem, row))[1]

    assert _df(problem, row)[0] == pytest.approx(as_coefficient, rel=RELATIVE)


@pytest.mark.parametrize("row", ROWS)
def test_a_row_without_weights(row):
    problem = _problem(weighted=False)
    as_coefficient = _df(_with_row_as_coefficient(problem, row))[1]

    assert _df(problem, row)[0] == pytest.approx(as_coefficient, rel=RELATIVE)


# ---------------------------------------------------------------------------
# 3. The length and the sign of a row
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factor", [2.0, -1.0, 0.1, 10.0])
@pytest.mark.parametrize("row", ROWS)
def test_the_result_does_not_depend_on_the_length_or_sign_of_a_row(row, factor):
    problem = _problem()

    assert _df(problem, factor * row)[0] == pytest.approx(_df(problem, row)[0], rel=RELATIVE)


# ---------------------------------------------------------------------------
# 4. Every theta zero: n - p for any row
# ---------------------------------------------------------------------------


def _every_theta_zero(n_random):
    """Theta at zero and sigma at the residual value of the fixed-effects fit."""
    problem = _problem(n_random=n_random, weighted=False)
    X, y = problem["X"], problem["y"]
    residual = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    problem["theta"] = np.zeros(n_random)
    problem["sigma"] = float(np.sqrt(residual @ residual / (N_SAMPLES - X.shape[1])))
    return problem


@pytest.mark.parametrize("n_random", [1, 2])
@pytest.mark.parametrize("row", ROWS)
def test_every_theta_zero_gives_n_minus_p_for_a_row(row, n_random):
    by_row = _df(_every_theta_zero(n_random), row)[0]

    assert by_row == pytest.approx(N_SAMPLES - 4, rel=1e-5)


# ---------------------------------------------------------------------------
# 5. Several rows
# ---------------------------------------------------------------------------


def test_several_rows_give_one_value_each():
    rows = np.array([CONTRAST, WEIGHTED_SUM, SECOND_COEFFICIENT])

    assert _df(_problem(), rows).shape == (3,)


@pytest.mark.parametrize("position", [0, 1, 2])
def test_each_of_several_rows_gives_what_it_gives_alone(position):
    problem = _problem()
    rows = np.array([CONTRAST, WEIGHTED_SUM, SECOND_COEFFICIENT])

    together = _df(problem, rows)

    assert together[position] == _df(problem, rows[position : position + 1])[0]


def test_a_flat_row_is_one_row():
    problem = _problem()

    flat = _df(problem, CONTRAST)

    np.testing.assert_array_equal(flat, _df(problem, CONTRAST[np.newaxis, :]), strict=True)
    assert flat.shape == (1,)


def test_a_row_that_picks_a_coefficient_gives_that_coefficients_value():
    problem = _problem()

    assert _df(problem, SECOND_COEFFICIENT)[0] == _df(problem)[1]


# ---------------------------------------------------------------------------
# 6. Rows that cannot be tested, and the counts
# ---------------------------------------------------------------------------


def test_a_row_of_zeros_has_no_degrees_of_freedom():
    rows = np.array([CONTRAST, np.zeros(4)])

    assert np.isnan(_df(_problem(), rows)[1])


def test_a_row_of_zeros_leaves_the_other_rows_alone():
    problem = _problem()
    rows = np.array([CONTRAST, np.zeros(4)])

    assert _df(problem, rows)[0] == _df(problem, CONTRAST)[0]


def test_a_row_with_a_value_that_is_not_a_number_has_no_degrees_of_freedom():
    rows = np.array([CONTRAST, [0.0, np.nan, 1.0, 0.0]])

    assert np.isnan(_df(_problem(), rows)[1])


def test_a_row_with_a_value_that_is_not_a_number_leaves_the_other_rows_alone():
    problem = _problem()
    rows = np.array([CONTRAST, [0.0, np.nan, 1.0, 0.0]])

    assert _df(problem, rows)[0] == _df(problem, CONTRAST)[0]


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(np.array([1.0, -1.0, 0.0]), id="flat_too_short"),
        pytest.param(np.ones((2, 5)), id="matrix_too_wide"),
        pytest.param(np.ones((4, 1)), id="column"),
    ],
)
def test_rows_of_the_wrong_width_are_refused(rows):
    with pytest.raises(ValueError, match="hypotheses"):
        _calculation(_problem(), hypotheses=rows)


def test_the_count_of_negative_eigenvalues_does_not_depend_on_the_rows():
    problem = _problem()

    assert _calculation(problem, hypotheses=CONTRAST)[1] == _calculation(problem)[1]


def test_the_count_of_eigenvalues_near_zero_does_not_depend_on_the_rows():
    problem = _problem()

    assert _calculation(problem, hypotheses=CONTRAST)[2] == _calculation(problem)[2]


# ---------------------------------------------------------------------------
# 7. The number of factorisations
# ---------------------------------------------------------------------------


@pytest.fixture
def factorisations(monkeypatch):
    """One entry for each call of the function that factorises at a theta."""
    calls = []
    real = fitting._compute_cholesky_factors

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(fitting, "_compute_cholesky_factors", counting)
    return calls


def _expected_factorisations(k):
    hessian = 1 + 8 * k + 4 * k * (k - 1)
    gradient = 8 * k
    return hessian + gradient


@pytest.mark.parametrize("p", [2, 4])
@pytest.mark.parametrize("n_random", [1, 2])
def test_the_number_of_factorisations_for_one_feature(n_random, p, factorisations):
    _df(_problem(n_random=n_random, p=p))

    assert len(factorisations) == _expected_factorisations(n_random)


@pytest.mark.parametrize("n_random", [1, 2])
def test_rows_cost_no_factorisation(n_random, factorisations):
    rows = np.array([CONTRAST, WEIGHTED_SUM, SECOND_COEFFICIENT, -CONTRAST, np.ones(4)])

    _df(_problem(n_random=n_random), rows)

    assert len(factorisations) == _expected_factorisations(n_random)


@pytest.mark.parametrize("n_random", [1, 2])
def test_a_theta_at_zero_costs_no_more_factorisations(n_random, factorisations):
    problem = _problem(n_random=n_random)
    problem["theta"] = np.array([0.0, THETA_BATCH])[:n_random]

    _df(problem)

    assert 0 < len(factorisations) <= _expected_factorisations(n_random)


# ---------------------------------------------------------------------------
# 8. What is gone
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["_compute_var_beta_at_varpar", "_compute_gradient_var_beta", "_compute_varpar_vcov"],
)
def test_the_functions_for_one_coefficient_at_a_time_are_gone(name):
    assert not hasattr(fitting, name)
