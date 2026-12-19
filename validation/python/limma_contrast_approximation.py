"""
How far limma's contrast standard deviations are from the exact ones when a
fixed-effects fit has precision weights.

For a fixed-effects model, variancePartition::dream fits with limma::lmFit and
applies contrasts with limma::contrasts.fit. contrasts.fit does not factorise
the design again for each feature: it combines each feature's own unscaled
standard deviations, which are exact, with one correlation matrix for all
features, that of the design without weights. limma's help page says so: with
precision weights and a design that is not orthogonal, the unscaled standard
deviations it gives a contrast "are approximate rather than exact". The
estimate of a contrast is exact, and so is everything about the coefficients
themselves.

dreampy computes the unscaled standard deviation of a contrast c for each
feature from that feature's own matrix, sqrt(c' (X'WX)^-1 c), which is exact.
A weighted fixed-effects contrast can therefore differ between dream and
dreampy in its standard error, and so in its t-statistic and p-value. This
script shows by how much, as a function of how widely the weights range.

It needs numpy and nothing else: neither dreampy nor R. contrasts.fit is
written out below from limma 3.66.0, R/contrasts.R. That the transcription is
right was checked against R once: on the Design D reference
(tests/R/generate_design_d_refs.R), whose weights are uniform between 0.5 and
2.5, R reported a median relative difference of 1.19% and a largest of 15.1%
from the exact value, and this script gives 1.2% and 15% for weights drawn the
same way.

The design is that of the Design D reference: 36 samples, 12 donors with one
sample at each of three stages, and an age for each donor; the model is
~ stage + age. The three contrasts are those of the reference.

The weights are random draws, not voom weights. Real weights vary less
erratically from sample to sample, and the size of the difference on real
data has not been measured.

Usage:

    python validation/python/limma_contrast_approximation.py
"""

import numpy as np

SEED = 11
N_FEATURES = 200

AGE_BY_DONOR = np.array([23, 58, 36, 71, 27, 62, 40, 49, 31, 67, 44, 53], dtype=float)

# Rows: (Intercept), stage early, stage late, age.
CONTRASTS = {
    "late_vs_early": [0.0, -1.0, 1.0, 0.0],
    "disease_vs_control": [0.0, 0.5, 0.5, 0.0],
    "late_vs_ten_years": [0.0, 0.0, 1.0, -10.0],
}


def design_matrix() -> np.ndarray:
    """The design of ~ stage + age for the 36 samples of the Design D reference."""
    donor = np.repeat(np.arange(1, 13), 3)
    within_donor = np.tile(np.arange(1, 4), 12)
    stage = (donor + within_donor) % 3  # 0 control, 1 early, 2 late
    return np.column_stack([np.ones(36), stage == 1, stage == 2, AGE_BY_DONOR[donor - 1]]).astype(
        float
    )


def exact_stdev(X: np.ndarray, weights: np.ndarray, contrasts: np.ndarray) -> np.ndarray:
    """sqrt(c' (X'WX)^-1 c) for each contrast, from this feature's own weights."""
    covariance = np.linalg.inv(X.T @ (X * weights[:, None]))
    return np.sqrt(np.einsum("ic,ij,jc->c", contrasts, covariance, contrasts))


def limma_stdev(X: np.ndarray, weights: np.ndarray, contrasts: np.ndarray) -> np.ndarray:
    """
    What limma::contrasts.fit gives: the feature's own standard deviations of
    the coefficients, combined through the correlation matrix of the design
    without weights.
    """
    unweighted = np.linalg.inv(X.T @ X)
    scale = np.sqrt(np.diag(unweighted))
    correlation = unweighted / np.outer(scale, scale)
    R = np.linalg.cholesky(correlation).T  # upper triangular, as R's chol()
    own = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * weights[:, None]))))
    return np.sqrt(np.sum((R @ (own[:, None] * contrasts)) ** 2, axis=0))


def relative_difference(X: np.ndarray, weights: np.ndarray, contrasts: np.ndarray) -> np.ndarray:
    """(features, contrasts): |limma - exact| / exact."""
    rows = []
    for feature_weights in weights:
        exact = exact_stdev(X, feature_weights, contrasts)
        rows.append(np.abs(limma_stdev(X, feature_weights, contrasts) - exact) / exact)
    return np.array(rows)


def log_uniform(rng: np.random.Generator, low: float, high: float, shape) -> np.ndarray:
    return np.exp(rng.uniform(np.log(low), np.log(high), shape))


def main() -> None:
    X = design_matrix()
    contrasts = np.array(list(CONTRASTS.values())).T
    rng = np.random.default_rng(SEED)
    shape = (N_FEATURES, X.shape[0])
    cases = [
        ("equal", np.ones(shape)),
        ("uniform, 0.9 to 1.1", rng.uniform(0.9, 1.1, shape)),
        ("uniform, 0.5 to 2.5", rng.uniform(0.5, 2.5, shape)),
        ("log-uniform, 0.1 to 10", log_uniform(rng, 0.1, 10.0, shape)),
        ("log-uniform, 0.01 to 100", log_uniform(rng, 0.01, 100.0, shape)),
    ]

    print(f"{N_FEATURES} features, {X.shape[0]} samples, ~ stage + age, seed {SEED}")
    print("Relative difference of limma's unscaled standard deviation of a contrast")
    print("from the exact one, over features and the three contrasts:")
    print()
    print("| Weights | Median | 95th percentile | Largest |")
    print("|---|---|---|---|")
    for label, weights in cases:
        difference = relative_difference(X, weights, contrasts)
        print(
            f"| {label} | {np.median(difference):.2%} | "
            f"{np.percentile(difference, 95):.2%} | {difference.max():.1%} |"
        )
    print()
    print("By contrast, for weights uniform between 0.5 and 2.5:")
    difference = relative_difference(X, cases[2][1], contrasts)
    for index, name in enumerate(CONTRASTS):
        print(
            f"  {name}: median {np.median(difference[:, index]):.2%}, "
            f"largest {difference[:, index].max():.1%}"
        )


if __name__ == "__main__":
    main()
