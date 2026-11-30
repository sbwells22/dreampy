"""
Mixed-model fits are compared with an independently computed optimum.

For each simulated gene, fit_lmm's variance parameters are checked against a
reference found without any of the fitter's code: the profiled criterion is
evaluated from the marginal covariance matrix by dense algebra, minimised over
a grid, and polished by a derivative-free search.

Two things are required of every fit:

1. Its criterion is within TOLERANCE of the reference optimum.
2. Each variance component is flagged as at the boundary exactly when forcing
   it to zero costs no more than TOLERANCE.

The designs are small and the variance components weak, so that the criterion
surface is flat near zero. That is where an optimiser can stop at zero when a
better positive value exists, which reports "no random effect" for a gene that
has one.
"""

import numpy as np
import pytest
from scipy.optimize import minimize

from dreampy import fitting

SEED = 11
GENES_PER_CASE = 25

# Largest acceptable excess of a fit's criterion over the reference optimum,
# and the largest cost at which zero still counts as optimal for a component.
# With Py-BOBYQA 1.5.0 the largest excess observed over these designs was
# 2.8e-14, which is rounding error in a criterion of size 100.
TOLERANCE = 1e-8

# Reference search: zero plus a geometric grid, refined once, then polished.
GRID_UPPER = 50.0
GRID_LOWEST_POSITIVE = 1e-3
N_COARSE = 16
N_FINE = 11

N_DONORS = 12
N_SAMPLES = 24
N_BATCHES = 4
SD_DONOR = (0.0, 0.2, 0.5, 1.0)
SD_BATCH = (0.0, 0.3)

# (case index, number of random intercepts, precision weights, REML)
CASES = [
    pytest.param(0, 1, False, True, id="one_intercept-unweighted-reml"),
    pytest.param(1, 1, False, False, id="one_intercept-unweighted-ml"),
    pytest.param(2, 1, True, True, id="one_intercept-weighted-reml"),
    pytest.param(3, 1, True, False, id="one_intercept-weighted-ml"),
    pytest.param(4, 2, False, True, id="two_intercepts-unweighted-reml"),
    pytest.param(5, 2, False, False, id="two_intercepts-unweighted-ml"),
    pytest.param(6, 2, True, True, id="two_intercepts-weighted-reml"),
    pytest.param(7, 2, True, False, id="two_intercepts-weighted-ml"),
]


def _indicator(labels):
    """One column per level, 1.0 where the sample has that level."""
    levels = np.unique(labels)
    return (labels[:, None] == levels[None, :]).astype(float)


def _design():
    """12 donors with 2 samples each, condition within donor, a crossed batch."""
    rng = np.random.default_rng(SEED)
    donor = np.repeat(np.arange(N_DONORS), N_SAMPLES // N_DONORS)
    condition = np.tile([0.0, 1.0], N_DONORS)
    batch = rng.permutation(np.repeat(np.arange(N_BATCHES), N_SAMPLES // N_BATCHES))
    X = np.column_stack([np.ones(N_SAMPLES), condition])
    return X, condition, _indicator(donor), _indicator(batch)


def _simulate_gene(rng, gene, n_intercepts, weighted, condition, Z_donor, Z_batch):
    """Response and weights for one gene. Variance components cycle with the gene index."""
    sd_donor = SD_DONOR[gene % len(SD_DONOR)]
    sd_batch = SD_BATCH[(gene // len(SD_DONOR)) % len(SD_BATCH)]
    y = 1.0 + 0.5 * condition + Z_donor @ rng.normal(0.0, sd_donor, Z_donor.shape[1])
    y = y + rng.normal(size=N_SAMPLES)
    if n_intercepts == 2:
        y = y + Z_batch @ rng.normal(0.0, sd_batch, Z_batch.shape[1])
    weights = np.ones(N_SAMPLES)
    if weighted:
        weights = rng.gamma(4.0, size=N_SAMPLES)
        weights = weights / weights.mean()
    return y, weights


def _dense_criterion(theta, y, X, Zs, weights, reml):
    """
    Profiled -2 log-likelihood (ML) or REML criterion at each row of theta.

    The covariance of y is sigma^2 V, with
    V = diag(1 / weights) + sum_j theta_j^2 Z_j Z_j'.
    theta has shape (m, k); the result has shape (m,).
    """
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    m = theta.shape[0]
    n, p = X.shape

    V = np.broadcast_to(np.diag(1.0 / weights), (m, n, n)).copy()
    for j, Z in enumerate(Zs):
        V += (theta[:, j] ** 2)[:, None, None] * (Z @ Z.T)[None, :, :]

    sign, logdet_v = np.linalg.slogdet(V)
    assert np.all(sign > 0), "marginal covariance is not positive definite"

    vinv_x = np.linalg.solve(V, np.broadcast_to(X, (m, n, p)))
    vinv_y = np.linalg.solve(V, np.broadcast_to(y[:, None], (m, n, 1)))[..., 0]
    xt_vinv_x = np.einsum("ij,mjk->mik", X.T, vinv_x)
    xt_vinv_y = np.einsum("ij,mj->mi", X.T, vinv_y)
    beta = np.linalg.solve(xt_vinv_x, xt_vinv_y[..., None])[..., 0]
    residual = y[None, :] - beta @ X.T
    rss = np.einsum("mi,mi->m", residual, np.linalg.solve(V, residual[..., None])[..., 0])

    if reml:
        df = n - p
        sign_x, logdet_x = np.linalg.slogdet(xt_vinv_x)
        assert np.all(sign_x > 0), "X' V^-1 X is not positive definite"
        return logdet_v + logdet_x + df * (1.0 + np.log(2.0 * np.pi * rss / df))
    return logdet_v + n * (1.0 + np.log(2.0 * np.pi * rss / n))


def _reference_minimum(y, X, Zs, weights, reml, fixed_zero=None):
    """
    Smallest criterion value found by a grid search followed by a polish.

    With fixed_zero = j, component j is held at exactly zero and the others
    are searched, which gives the cost of forcing that component to zero.

    The criterion depends on theta only through theta squared, so the polish
    searches over unconstrained values and evaluates at their absolute values.
    It therefore needs no bounds and cannot stall on the boundary.
    """
    k = len(Zs)
    free = [j for j in range(k) if j != fixed_zero]
    coarse = np.concatenate([[0.0], np.geomspace(GRID_LOWEST_POSITIVE, GRID_UPPER, N_COARSE)])
    axes = [np.array([0.0]) if j == fixed_zero else coarse for j in range(k)]

    best = np.zeros(k)
    best_value = np.inf
    for _ in range(2):  # the coarse grid, then one refinement around its best point
        mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, k)
        values = _dense_criterion(mesh, y, X, Zs, weights, reml)
        i = int(np.argmin(values))
        if values[i] < best_value:
            best_value = float(values[i])
            best = mesh[i].copy()
        refined = []
        for j in range(k):
            if j == fixed_zero:
                refined.append(np.array([0.0]))
                continue
            at = int(np.argmin(np.abs(axes[j] - best[j])))
            lower = axes[j][max(at - 1, 0)]
            upper = axes[j][min(at + 1, len(axes[j]) - 1)]
            refined.append(np.linspace(lower, upper, N_FINE))
        axes = refined

    if free:

        def objective(v):
            theta = np.zeros(k)
            theta[free] = np.abs(v)
            return float(_dense_criterion(theta[None, :], y, X, Zs, weights, reml)[0])

        polished = minimize(
            objective,
            np.maximum(best[free], GRID_LOWEST_POSITIVE),
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 2000, "maxfev": 4000},
        )
        best_value = min(best_value, float(polished.fun))
    return best_value


def test_reference_criterion_is_the_one_the_fitter_minimises():
    """The dense criterion used as the reference equals the fitter's profiled deviance."""
    X, condition, Z_donor, Z_batch = _design()
    rng = np.random.default_rng([SEED, 99])
    y, weights = _simulate_gene(rng, 3, 2, True, condition, Z_donor, Z_batch)
    Z = np.hstack([Z_donor, Z_batch])

    for reml in (False, True):
        for theta in ([0.0, 0.0], [0.4, 0.0], [0.7, 0.3], [2.0, 1.5]):
            reference = _dense_criterion([theta], y, X, [Z_donor, Z_batch], weights, reml)[0]
            fitter = fitting.profile_loglik(
                np.array(theta), y, X, Z, weights, [N_DONORS, N_BATCHES], reml=reml
            ).deviance
            np.testing.assert_allclose(reference, fitter, rtol=0, atol=1e-10)


@pytest.mark.parametrize("case, n_intercepts, weighted, reml", CASES)
def test_fit_reaches_the_optimum_and_labels_the_boundary(case, n_intercepts, weighted, reml):
    """
    Every fit is at the reference optimum, and its boundary flags are right.

    A fit that stops at zero when a positive variance is better fails both
    checks: its criterion is above the optimum, and it flags as boundary a
    component for which zero is costly.
    """
    if not fitting.PYBOBYQA_AVAILABLE:
        pytest.fail(
            "Py-BOBYQA is not installed. dreampy would fit these models with its fallback "
            "optimiser, which is known to stop at zero for some genes that have a positive "
            "variance component. Install Py-BOBYQA to run this test."
        )

    X, condition, Z_donor, Z_batch = _design()
    Zs = [Z_donor] if n_intercepts == 1 else [Z_donor, Z_batch]
    Z = np.hstack(Zs)
    block_sizes = [z.shape[1] for z in Zs]
    rng = np.random.default_rng([SEED, case])

    above_optimum = []
    wrong_flags = []
    for gene in range(GENES_PER_CASE):
        y, weights = _simulate_gene(rng, gene, n_intercepts, weighted, condition, Z_donor, Z_batch)

        fit = fitting.fit_lmm(y, X, Z, block_sizes, weights=weights, reml=reml)
        assert fit.converged, f"gene {gene}: the fit did not converge ({fit.message})"
        theta = np.atleast_1d(np.asarray(fit.theta, dtype=float))
        flagged = np.atleast_1d(np.asarray(fit.hit_lower_bound, dtype=bool))

        optimum = _reference_minimum(y, X, Zs, weights, reml)
        excess = _dense_criterion(theta[None, :], y, X, Zs, weights, reml)[0] - optimum
        if excess > TOLERANCE:
            above_optimum.append(
                f"gene {gene}: theta {theta.tolist()}, criterion {excess:.2e} above"
            )

        for j in range(n_intercepts):
            zero_cost = _reference_minimum(y, X, Zs, weights, reml, fixed_zero=j) - optimum
            if flagged[j] != (zero_cost <= TOLERANCE):
                wrong_flags.append(
                    f"gene {gene}, component {j}: flagged as boundary = {bool(flagged[j])}, "
                    f"theta = {theta[j]:.3g}, forcing zero costs {zero_cost:.2e}"
                )

    problems = []
    if above_optimum:
        problems.append(
            f"{len(above_optimum)} of {GENES_PER_CASE} fits are more than {TOLERANCE:g} above "
            "the reference optimum:"
        )
        problems.extend(above_optimum)
    if wrong_flags:
        problems.append(f"{len(wrong_flags)} boundary flags disagree with the reference:")
        problems.extend(wrong_flags)
    assert not problems, "\n".join(problems)
