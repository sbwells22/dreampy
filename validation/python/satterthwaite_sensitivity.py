"""
satterthwaite_sensitivity.py — how sensitive are dreampy's Satterthwaite degrees
of freedom to the finite-difference step, on the validation data?

A diagnostic, not a test and not part of the package. It changes nothing in
dreampy and compares nothing with R.

What it does
------------
It runs the same pipeline as validate_wells2025.py / validate_perez2022.py with
the default ("proposed") settings:

  pseudobulk -> filter_samples -> TMM -> filter_by_expr -> log2CPM ->
  weights (fitted by ML) -> fit (REML, Satterthwaite) -> eBayes

Then, for every fitted feature, at dreampy's own fitted (theta, sigma), it
computes the Satterthwaite degrees of freedom three times:

  default     dreampy's scheme: one central difference, step
              1e-4 * max(|parameter|, 1). Recomputed here with dreampy's own
              helper functions, so the denominator can be recorded.
  Richardson  the scheme of numDeriv, which lmerTest and so dream use:
              Hessian from steps of 10% of each parameter, Jacobian from steps
              of 1e-4 of each parameter, each halved three times and
              extrapolated; the Hessian inverted over its eigenvalues above
              1e-8 only. It is applied to dreampy's own deviance and
              coefficient variances, with the weights of each feature
              rescaled to mean 1, as fit_gene() rescales them before a
              mixed-model fit.

  reflected   dreampy's formulas and dreampy's step, changed in one thing: a
              point with a theta below zero is evaluated at |theta|, where
              dreampy moves it to its floor of 1e-10. The deviance and the
              coefficient variances depend on theta only through its square,
              so this is the value at that point. Where no theta is within one
              step of zero this scheme is dreampy's scheme. It separates the
              effect of the clamp at zero from the effect of the step.

The optimiser plays no part in the comparison: all use the same fitted point.

The p-values under Richardson and under the reflected scheme come from
dreampy's own ebayes(), given the fit with only its test degrees of freedom
replaced. The moderated t-statistic does
not depend on those, so a change in p is a change from the degrees of freedom
alone.

Flatness
--------
noise_ratio estimates the rounding error of dreampy's second difference along
the flattest direction of the deviance, relative to the curvature there:

  4 * machine epsilon * |deviance| * (sum_i |v_i| / h_i)^2 / smallest eigenvalue

where v is the eigenvector of the smallest eigenvalue of the (Richardson)
Hessian and h_i dreampy's step for parameter i. A value near 1 means the
default scheme's curvature in that direction is mostly rounding error. The raw
smallest eigenvalue is also written; it depends on the scale of the response.

Outputs, in --out (default validation/data/<dataset>/satterthwaite_sensitivity)
------------------------------------------------------------------------------
  <dataset>_satt_sensitivity_features.csv.gz  one row per assay, feature, coefficient
  <dataset>_satt_sensitivity_by_assay.csv     counts and quantiles per assay
  <dataset>_satt_sensitivity_by_coef.csv      the same per assay and coefficient
  <dataset>_satt_sensitivity_by_zero.csv      by coefficient and how many thetas are at zero
  <dataset>_satt_sensitivity_by_flatness.csv  the difference by decade of noise_ratio
  <dataset>_satt_sensitivity_worst.csv        the rows with the largest differences
  <dataset>_satt_sensitivity_run_info.json    settings and versions

Usage
-----
  python validation/python/satterthwaite_sensitivity.py --dataset wells2025
  python validation/python/satterthwaite_sensitivity.py --dataset perez2022
  # a quick trial: one assay, the first 200 features
  python validation/python/satterthwaite_sensitivity.py --dataset wells2025 \
      --assays cd8_mait --max-features 200

Not handled
-----------
  - Kenward-Roger and ML fits; contrasts (single coefficients only).
  - R's own values: nothing here is compared with R.
  - A formula without a random effect: the script stops.
  - Features dreampy did not report (FAILED, LOW_DF): one row per coefficient
    with the status and no numbers.

Uses private functions of dreampy.fitting (names beginning with an
underscore). If they change, this script must change with them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dreampy.fitting import (
    _WEIGHT_FLOOR,
    _coefficient_covariance_at_varpar,
    _compute_cholesky_factors,
    _deviance_at_varpar,
    _gradient_of_coefficient_covariance,
    _hessian_of_deviance,
    _inverse_of_positive_part,
    _SolveCache,
    precompute_weighted_products,
)

# =============================================================================
# Constants
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent

# The pipeline constants of the two validation scripts. They must stay equal to
# those in validate_wells2025.py and validate_perez2022.py.
DATASETS = {
    "wells2025": dict(
        formula="~ age_groups + (1|donor_id) + (1|tissue_abbrev)",
        groupby=["MMoCHi_annotation", "donor_id", "tissue_abbrev"],
    ),
    "perez2022": dict(
        formula="~ sle + (1 | donor_id) + (1 | Processing_Cohort)",
        groupby=["author_cell_type", "sample_id"],
    ),
}
MIN_CELLS = 20
MIN_SAMPLES = 4
MIN_COUNT = 5
MIN_PROP = 0.4
WEIGHTS_SPAN = 0.5
WEIGHTS_REML = False  # the weights are fitted by ML, as in the R references
FIT_REML = True
FIT_SETTINGS = dict(restart=True, boundary_check="step")  # the "proposed" config

# dreampy's scheme (fitting.py): the step, and the two limits on the result.
DEFAULT_EPS = 1e-4
DENOMINATOR_FLOOR = 1e-15
DF_LOWER = 1.0

# numDeriv's Richardson defaults (version 2016.8-1.1) and lmerTest's tolerance.
ND_HESSIAN_D = 0.1
ND_JACOBIAN_D = 1e-4
ND_EPS = 1e-4
ND_R = 4
ND_ZERO_TOL = float(np.sqrt(np.finfo(float).eps / 7e-7))
EIGEN_TOL = 1e-8

# A theta below this counts as at zero: boundary_tol of dreampy.fitting.
BOUNDARY_THETA_TOL = 1e-5

# Differences above these are counted in the summaries. 1e-3 is the tolerance
# of the reference tests for the Satterthwaite degrees of freedom and for p.
COUNT_LEVELS = (1e-4, 1e-3, 1e-2)

N_WORST = 200

# The differences the summaries count. Each is relative.
#   rel_diff_df            dreampy against Richardson, rows at a limit left out
#   rel_diff_df_raw        the same before the limits, every row
#   rel_diff_p             dreampy against Richardson, in p
#   rel_diff_df_reflected  reflected against Richardson: what the step leaves
#   rel_diff_p_reflected   the same in p
#   rel_diff_df_clamp      dreampy against reflected: what the clamp does
#   rel_diff_p_clamp       the same in p
DIFFERENCES = (
    "rel_diff_df",
    "rel_diff_df_raw",
    "rel_diff_p",
    "rel_diff_df_reflected",
    "rel_diff_p_reflected",
    "rel_diff_df_clamp",
    "rel_diff_p_clamp",
)

# The recomputed default scheme must reproduce the fit's own degrees of freedom
# to this relative difference for at least half the rows, or the script stops.
RECOMPUTED_TOL = 1e-6

STATUS_NAMES = {
    0: "SUCCESS",
    1: "FAILED",
    2: "BOUNDARY",
    3: "SINGULAR",
    4: "LOW_DF",
    5: "NO_VARIANCE",
}


# =============================================================================
# Richardson differences, as numDeriv computes them
# =============================================================================


def _first_steps(x: np.ndarray, d: float) -> np.ndarray:
    """numDeriv's first step: d * |x|, or eps where x is at zero."""
    return np.abs(d * x) + ND_EPS * (np.abs(x) < ND_ZERO_TOL)


def _extrapolate(a: np.ndarray) -> np.ndarray:
    """Richardson extrapolation over the last axis of r estimates, steps halved each time."""
    a = np.array(a, dtype=float)
    r = a.shape[-1]
    for m in range(1, r):
        for k in range(r - m):
            a[..., k] = (a[..., k + 1] * 4**m - a[..., k]) / (4**m - 1)
    return a[..., 0]


def richardson_hessian(func, x: np.ndarray) -> np.ndarray:
    """
    Hessian of a scalar function, as numDeriv::hessian(method="Richardson") with
    its defaults: 1 + 2*r*m + r*m*(m-1) evaluations for m parameters.
    """
    x = np.asarray(x, dtype=float)
    m = len(x)
    f0 = func(x)
    h0 = _first_steps(x, ND_HESSIAN_D)
    eye = np.eye(m)
    hessian = np.zeros((m, m))
    diagonal = np.zeros(m)

    for i in range(m):
        h = h0.copy()
        a = np.zeros(ND_R)
        for k in range(ND_R):
            a[k] = (func(x + eye[i] * h) - 2 * f0 + func(x - eye[i] * h)) / h[i] ** 2
            h = h / 2
        diagonal[i] = _extrapolate(a)
        hessian[i, i] = diagonal[i]

    for i in range(m):
        for j in range(i):
            h = h0.copy()
            a = np.zeros(ND_R)
            for k in range(ND_R):
                step = eye[i] * h + eye[j] * h
                a[k] = (
                    func(x + step)
                    - 2 * f0
                    + func(x - step)
                    - diagonal[i] * h[i] ** 2
                    - diagonal[j] * h[j] ** 2
                ) / (2 * h[i] * h[j])
                h = h / 2
            hessian[i, j] = hessian[j, i] = _extrapolate(a)

    return hessian


def richardson_jacobian(func, x: np.ndarray) -> np.ndarray:
    """
    Jacobian of a vector function, as numDeriv::jacobian(method="Richardson")
    with its defaults: 2*r*m evaluations. Rows are outputs, columns parameters.
    """
    x = np.asarray(x, dtype=float)
    m = len(x)
    n_out = len(func(x))
    h0 = _first_steps(x, ND_JACOBIAN_D)
    eye = np.eye(m)
    jacobian = np.zeros((n_out, m))

    for i in range(m):
        h = h0.copy()
        a = np.zeros((n_out, ND_R))
        for k in range(ND_R):
            a[:, k] = (func(x + eye[i] * h) - func(x - eye[i] * h)) / (2 * h[i])
            h = h / 2
        jacobian[:, i] = _extrapolate(a)

    return jacobian


# =============================================================================
# One feature
# =============================================================================


def _limited(df_raw: float, denominator: float, n: int, p: int) -> float:
    """dreampy's limits on a Satterthwaite value: the denominator rule, then the clamp."""
    if not np.isfinite(denominator):
        return np.nan
    df = df_raw if denominator > DENOMINATOR_FLOOR else np.inf
    if np.isnan(df):
        return np.nan
    return float(min(max(df, DF_LOWER), n - p))


def diagnose_feature(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    weights: np.ndarray,
    block_sizes: list[int],
    theta: np.ndarray,
    sigma: float,
    reml: bool = True,
) -> dict:
    """
    Both schemes for one feature at the point (theta, sigma).

    Returns a dict of arrays of length p (one value per coefficient) and
    scalars. Nothing is raised for a numerical failure: the scheme that failed
    has NaN and its message is in "error_default", "error_richardson" or
    "error_reflected".
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    Z = np.asarray(Z, dtype=float)
    n, p = X.shape
    block_sizes = list(block_sizes)
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    if len(theta) != len(block_sizes):
        raise ValueError(f"{len(theta)} thetas for {len(block_sizes)} random effects")
    if not (np.all(np.isfinite(theta)) and np.isfinite(sigma) and sigma > 0):
        raise ValueError("theta and sigma must be finite, and sigma positive")

    weights = np.maximum(np.asarray(weights, dtype=float), _WEIGHT_FLOOR)
    precomputed = precompute_weighted_products(y, X, Z, weights)
    varpar = np.concatenate([theta, [float(sigma)]])

    nan_p = np.full(p, np.nan)
    out = dict(
        df_default_raw=nan_p.copy(),
        df_default=nan_p.copy(),
        denominator_default=nan_p.copy(),
        df_richardson_raw=nan_p.copy(),
        df_richardson=nan_p.copy(),
        denominator_richardson=nan_p.copy(),
        df_reflected_raw=nan_p.copy(),
        df_reflected=nan_p.copy(),
        denominator_reflected=nan_p.copy(),
        deviance=np.nan,
        eig_min=np.nan,
        eig_max=np.nan,
        n_eig_not_positive=np.nan,
        noise_ratio=np.nan,
        seconds_default=np.nan,
        seconds_richardson=np.nan,
        seconds_reflected=np.nan,
        error_default="",
        error_richardson="",
        error_reflected="",
    )

    # --- dreampy's scheme, with dreampy's own helpers -------------------------
    start = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # As dreampy's own calculation: one cache of solves for the
            # feature, the covariance of the coefficients and its derivative
            # taken once, and each coefficient read from their diagonals.
            cache = _SolveCache(y, X, Z, block_sizes, precomputed)
            hessian_default = _hessian_of_deviance(
                varpar,
                y,
                X,
                Z,
                weights,
                block_sizes,
                reml,
                precomputed,
                DEFAULT_EPS,
                cache=cache,
            )
            vcov = 2.0 * _inverse_of_positive_part(hessian_default)
            covariance = _coefficient_covariance_at_varpar(varpar, cache)
            covariance_gradient = None
            for j in range(p):
                var_j = covariance[j, j]
                if not np.isfinite(var_j) or var_j <= 0:
                    continue
                if covariance_gradient is None:
                    covariance_gradient = _gradient_of_coefficient_covariance(
                        varpar, cache, DEFAULT_EPS
                    )
                gradient = covariance_gradient[:, j, j]
                denominator = float(gradient @ vcov @ gradient)
                out["denominator_default"][j] = denominator
                with np.errstate(divide="ignore", invalid="ignore"):
                    raw = 2 * var_j**2 / denominator if denominator != 0 else np.inf
                out["df_default_raw"][j] = raw
                out["df_default"][j] = _limited(raw, denominator, n, p)
    except Exception as error:  # recorded in the output, not hidden
        out["error_default"] = f"{type(error).__name__}: {error}"
    out["seconds_default"] = time.perf_counter() - start

    # --- Richardson, on dreampy's deviance and coefficient variances ----------
    # The deviance depends on theta only through its square, so a point with a
    # negative theta, which numDeriv visits when theta is at zero, has the
    # value of the point with |theta|. dreampy's functions do not take a
    # negative theta, so |theta| is passed.
    def folded(vp):
        vp = np.array(vp, dtype=float)
        vp[:-1] = np.abs(vp[:-1])
        return vp

    def deviance(vp):
        return _deviance_at_varpar(folded(vp), y, X, Z, weights, block_sizes, reml, precomputed)

    def coefficient_variances(vp):
        vp = folded(vp)
        _L, _RZX, RXtRX = _compute_cholesky_factors(vp[:-1], block_sizes, precomputed)
        return vp[-1] ** 2 * np.diag(np.linalg.inv(RXtRX))

    start = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f0 = float(deviance(varpar))
            out["deviance"] = f0
            hessian = richardson_hessian(deviance, varpar)
            if not np.all(np.isfinite(hessian)):
                raise FloatingPointError("the Hessian has a value that is not finite")
            eigenvalues, eigenvectors = np.linalg.eigh(hessian)
            positive = eigenvalues > EIGEN_TOL
            out["eig_min"] = float(eigenvalues[0])
            out["eig_max"] = float(eigenvalues[-1])
            out["n_eig_not_positive"] = int(np.sum(~positive))

            steps = DEFAULT_EPS * np.maximum(np.abs(varpar), 1.0)
            if eigenvalues[0] > 0:
                along = float(np.sum(np.abs(eigenvectors[:, 0]) / steps)) ** 2
                out["noise_ratio"] = 4 * np.finfo(float).eps * abs(f0) * along / eigenvalues[0]
            else:
                out["noise_ratio"] = np.inf

            if not np.any(positive):
                raise FloatingPointError("the Hessian has no eigenvalue above the tolerance")
            kept = eigenvectors[:, positive]
            vcov_r = 2 * (kept / eigenvalues[positive]) @ kept.T

            variances = coefficient_variances(varpar)
            jacobian = richardson_jacobian(coefficient_variances, varpar)
            for j in range(p):
                if not np.isfinite(variances[j]) or variances[j] <= 0:
                    continue
                denominator = float(jacobian[j] @ vcov_r @ jacobian[j])
                out["denominator_richardson"][j] = denominator
                with np.errstate(divide="ignore", invalid="ignore"):
                    raw = 2 * variances[j] ** 2 / denominator if denominator != 0 else np.inf
                out["df_richardson_raw"][j] = raw
                out["df_richardson"][j] = _limited(raw, denominator, n, p)
    except Exception as error:  # recorded in the output, not hidden
        out["error_richardson"] = f"{type(error).__name__}: {error}"
    out["seconds_richardson"] = time.perf_counter() - start

    # --- dreampy's formulas and step, with reflection at zero -----------------
    # The same differences, the same step, the same plain inverse and the same
    # helper for a coefficient's variance as dreampy's scheme. The one change:
    # a point with a theta below zero is evaluated at |theta| (folded), and the
    # difference is divided by the full gap, as the formulas assume.
    start = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = len(varpar)
            steps = DEFAULT_EPS * np.maximum(np.abs(varpar), 1.0)
            eye = np.eye(m)
            f0 = deviance(varpar)
            hessian = np.zeros((m, m))
            for i in range(m):
                for k in range(i, m):
                    ei = eye[i] * steps[i]
                    ek = eye[k] * steps[k]
                    if i == k:
                        hessian[i, i] = (deviance(varpar + ei) - 2 * f0 + deviance(varpar - ei)) / (
                            steps[i] * steps[i]
                        )
                    else:
                        hessian[i, k] = hessian[k, i] = (
                            deviance(varpar + ei + ek)
                            - deviance(varpar + ei - ek)
                            - deviance(varpar - ei + ek)
                            + deviance(varpar - ei - ek)
                        ) / (4 * steps[i] * steps[k])
            try:
                vcov_s = 2.0 * np.linalg.inv(hessian)
            except np.linalg.LinAlgError:
                vcov_s = 2.0 * np.linalg.pinv(hessian)

            reflected_cache = _SolveCache(y, X, Z, block_sizes, precomputed)

            def variance_of(vp, j):
                return _coefficient_covariance_at_varpar(folded(vp), reflected_cache)[j, j]

            for j in range(p):
                var_j = variance_of(varpar, j)
                if not np.isfinite(var_j) or var_j <= 0:
                    continue
                gradient = np.zeros(m)
                for i in range(m):
                    plus = varpar.copy()
                    minus = varpar.copy()
                    plus[i] += steps[i]
                    minus[i] -= steps[i]
                    gradient[i] = (variance_of(plus, j) - variance_of(minus, j)) / (
                        plus[i] - minus[i]
                    )
                denominator = float(gradient @ vcov_s @ gradient)
                out["denominator_reflected"][j] = denominator
                with np.errstate(divide="ignore", invalid="ignore"):
                    raw = 2 * var_j**2 / denominator if denominator != 0 else np.inf
                out["df_reflected_raw"][j] = raw
                out["df_reflected"][j] = _limited(raw, denominator, n, p)
    except Exception as error:  # recorded in the output, not hidden
        out["error_reflected"] = f"{type(error).__name__}: {error}"
    out["seconds_reflected"] = time.perf_counter() - start

    return out


# =============================================================================
# One assay
# =============================================================================


def _relative_difference(a, b) -> np.ndarray:
    """|a / b - 1|, NaN where either is not finite or b is zero."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b) & (b != 0)
    out = np.full(a.shape, np.nan)
    out[ok] = np.abs(a[ok] / b[ok] - 1.0)
    return out


def diagnose_assay(
    fit,
    fit_eb,
    Y: np.ndarray,
    Z: np.ndarray,
    block_sizes: list[int],
    grouping_names: list[str],
    ebayes,
    dataset: str = "",
    assay: str = "",
    n_jobs: int = 1,
    max_features: int | None = None,
) -> tuple[pd.DataFrame, object]:
    """
    Both schemes for every feature of one fitted assay.

    Parameters
    ----------
    fit, fit_eb : DEFit before and after ebayes()
    Y : (n_features, n_samples) the response the fit was given
    Z, block_sizes, grouping_names : the random part of the design of the fit
    ebayes : dreampy.ebayes, passed in so that this function needs no import
    max_features : only the first so many features (a trial run). The p-values
        under Richardson are then for those features only; the others keep the
        fit's own degrees of freedom.

    Returns the table (one row per feature and coefficient) and the fit after
    ebayes() with the Richardson degrees of freedom.
    """
    from joblib import Parallel, delayed

    X = np.asarray(fit.design_matrix, dtype=float)
    n, p = X.shape
    Y = np.asarray(Y, dtype=float)
    n_features = len(fit.gene_names)
    if Y.shape != (n_features, n):
        raise ValueError(f"Y has shape {Y.shape}; the fit has {n_features} features, {n} samples")
    if fit.method != "lmm" or fit.theta is None:
        raise ValueError("the fit has no random effect: there is nothing to diagnose")
    grouping_names = list(grouping_names)
    if sorted(fit.theta) != sorted(grouping_names):
        raise ValueError(
            f"the fit's random effects {sorted(fit.theta)} are not the design's "
            f"{sorted(grouping_names)}"
        )
    if Z.shape != (n, int(np.sum(block_sizes))):
        raise ValueError(f"Z has shape {Z.shape}; expected ({n}, {int(np.sum(block_sizes))})")
    if fit.df_resid_test.shape != (n_features, p):
        raise ValueError("the fit's test degrees of freedom do not have one column per coefficient")

    # The weights as the mixed-model fit used them. fit_gene() rescales the
    # weights of each feature to mean 1 before fitting, and the fit's sigma is
    # on that scale; the fit object keeps the weights as they were given.
    if fit.weights is not None:
        weights = np.asarray(fit.weights, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            weights = weights / np.mean(weights, axis=1, keepdims=True)
    else:
        weights = np.ones((n_features, n))
    thetas = np.column_stack([np.asarray(fit.theta[name], dtype=float) for name in grouping_names])
    sigma = np.asarray(fit.sigma, dtype=float)
    status = np.asarray(fit.fit_status)

    last = n_features if max_features is None else min(int(max_features), n_features)
    usable = [
        i
        for i in range(last)
        if np.all(np.isfinite(thetas[i])) and np.isfinite(sigma[i]) and sigma[i] > 0
    ]

    results = Parallel(n_jobs=n_jobs)(
        delayed(diagnose_feature)(
            Y[i], X, Z, weights[i], list(block_sizes), thetas[i], float(sigma[i]), bool(fit.reml)
        )
        for i in usable
    )
    by_feature = dict(zip(usable, results, strict=True))

    # p-values under Richardson: the fit with only its test degrees of freedom replaced.
    df_test_richardson = np.array(fit.df_resid_test, dtype=float, copy=True)
    for i, result in by_feature.items():
        df_test_richardson[i, :] = result["df_richardson"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_eb_richardson = ebayes(replace(fit, df_resid_test=df_test_richardson))

    # The same for the reflected scheme.
    df_test_reflected = np.array(fit.df_resid_test, dtype=float, copy=True)
    for i, result in by_feature.items():
        df_test_reflected[i, :] = result["df_reflected"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_eb_reflected = ebayes(replace(fit, df_resid_test=df_test_reflected))

    rows = []
    for i in range(last):
        result = by_feature.get(i)
        for j, coef in enumerate(fit.coef_names):
            row = dict(
                dataset=dataset,
                assay=assay,
                feature=fit.gene_names[i],
                coef=coef,
                status=STATUS_NAMES.get(int(status[i]), str(int(status[i]))),
                n_samples=n,
                n_coef=p,
                df_upper_limit=n - p,
            )
            for k, name in enumerate(grouping_names):
                row[f"theta_{name}"] = thetas[i, k]
            row["sigma"] = sigma[i]
            row["diagnosed"] = result is not None
            row["df_fit"] = fit.df_resid_test[i, j]
            row["t"] = fit_eb.t[i, j]
            row["p_fit"] = fit_eb.p_value[i, j]
            if result is not None:
                row["theta_min"] = float(np.min(thetas[i]))
                row["theta_max"] = float(np.max(thetas[i]))
                n_zero = int(np.sum(thetas[i] < BOUNDARY_THETA_TOL))
                row["any_theta_at_zero"] = n_zero > 0
                row["thetas_at_zero"] = (
                    "none" if n_zero == 0 else "all" if n_zero == thetas.shape[1] else "some"
                )
                for key in (
                    "df_default_raw",
                    "df_default",
                    "denominator_default",
                    "df_richardson_raw",
                    "df_richardson",
                    "denominator_richardson",
                    "df_reflected_raw",
                    "df_reflected",
                    "denominator_reflected",
                ):
                    row[key] = result[key][j]
                row["p_richardson"] = fit_eb_richardson.p_value[i, j]
                row["p_reflected"] = fit_eb_reflected.p_value[i, j]
                for key in (
                    "deviance",
                    "eig_min",
                    "eig_max",
                    "n_eig_not_positive",
                    "noise_ratio",
                    "seconds_default",
                    "seconds_richardson",
                    "seconds_reflected",
                    "error_default",
                    "error_richardson",
                    "error_reflected",
                ):
                    row[key] = result[key]
            rows.append(row)

    table = pd.DataFrame(rows)
    if table.empty or not table["diagnosed"].any():
        return table, fit_eb_richardson

    upper = table["df_upper_limit"].to_numpy(dtype=float)
    for scheme in ("default", "richardson", "reflected"):
        value = table[f"df_{scheme}"].to_numpy(dtype=float)
        table[f"{scheme}_at_upper_limit"] = np.isfinite(value) & (value >= upper)
        table[f"{scheme}_at_lower_limit"] = np.isfinite(value) & (value <= DF_LOWER)
        denominator = table[f"denominator_{scheme}"].to_numpy(dtype=float)
        table[f"{scheme}_denominator_small"] = np.isfinite(denominator) & (
            denominator <= DENOMINATOR_FLOOR
        )
    at_limit = (
        table["default_at_upper_limit"]
        | table["default_at_lower_limit"]
        | table["richardson_at_upper_limit"]
        | table["richardson_at_lower_limit"]
    )
    table["at_a_limit"] = at_limit

    # The differences. Rows at a limit are left out of the first: both schemes
    # give the limit, or one does, and neither says how far apart they are.
    rel_df = _relative_difference(table["df_default"], table["df_richardson"])
    rel_df[at_limit.to_numpy()] = np.nan
    table["rel_diff_df"] = rel_df
    table["rel_diff_df_raw"] = _relative_difference(
        table["df_default_raw"], table["df_richardson_raw"]
    )
    table["rel_diff_p"] = _relative_difference(table["p_fit"], table["p_richardson"])
    # The reflected scheme against Richardson: what the step alone leaves. No
    # row is left out: with every theta at zero both give n - p, to rounding.
    table["rel_diff_df_reflected"] = _relative_difference(
        table["df_reflected"], table["df_richardson"]
    )
    table["rel_diff_p_reflected"] = _relative_difference(
        table["p_reflected"], table["p_richardson"]
    )
    # The reflected scheme against dreampy's own: what the clamp alone does.
    table["rel_diff_df_clamp"] = _relative_difference(table["df_default"], table["df_reflected"])
    table["rel_diff_p_clamp"] = _relative_difference(table["p_fit"], table["p_reflected"])
    # The recomputation of dreampy's own value against the value in the fit.
    table["rel_diff_recomputed"] = _relative_difference(table["df_default"], table["df_fit"])

    # The check that the diagnosis is at the point, and on the data, of the
    # fit: dreampy's scheme recomputed here must give the fit's own value. A
    # few features may differ through rounding; most must not.
    recomputed = table["rel_diff_recomputed"].dropna()
    if len(recomputed) and float(np.median(recomputed)) > RECOMPUTED_TOL:
        raise RuntimeError(
            f"{assay}: dreampy's scheme recomputed here does not give the degrees of freedom "
            f"of the fit (median relative difference {float(np.median(recomputed)):.2g}). "
            "The diagnosis is not at the fit's point or not on its data, and means nothing."
        )

    return table, fit_eb_richardson


# =============================================================================
# Summaries
# =============================================================================


def _quantiles(values: pd.Series) -> dict:
    values = values.dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return dict(n=0, median=np.nan, q99=np.nan, max=np.nan)
    return dict(
        n=len(values),
        median=float(np.median(values)),
        q99=float(np.quantile(values, 0.99)),
        max=float(np.max(values)),
    )


def summarise_by_assay(table: pd.DataFrame) -> pd.DataFrame:
    """Counts and quantiles per assay. Rows are feature-coefficient pairs."""
    rows = []
    for (dataset, assay), part in table.groupby(["dataset", "assay"], sort=False):
        done = part[part["diagnosed"]]
        row = dict(
            dataset=dataset,
            assay=assay,
            n_samples=int(part["n_samples"].iloc[0]),
            n_coef=int(part["n_coef"].iloc[0]),
            n_features=part["feature"].nunique(),
            n_features_diagnosed=done["feature"].nunique(),
            n_rows=len(done),
        )
        if len(done) == 0:
            rows.append(row)
            continue
        row["n_rows_at_a_limit"] = int(done["at_a_limit"].sum())
        row["n_rows_error_default"] = int((done["error_default"] != "").sum())
        row["n_rows_error_richardson"] = int((done["error_richardson"] != "").sum())
        row["n_rows_error_reflected"] = int((done["error_reflected"] != "").sum())
        per_feature = done.drop_duplicates("feature")
        row["n_features_eig_not_positive"] = int((per_feature["n_eig_not_positive"] > 0).sum())
        row["n_features_theta_at_zero"] = int(per_feature["any_theta_at_zero"].sum())
        row["eig_min_smallest"] = float(per_feature["eig_min"].min())
        for level in COUNT_LEVELS:
            row[f"n_features_noise_ratio_above_{level:g}"] = int(
                (per_feature["noise_ratio"] > level).sum()
            )
        for name in (*DIFFERENCES, "rel_diff_recomputed"):
            for key, value in _quantiles(done[name]).items():
                row[f"{name}_{key}"] = value
            for level in COUNT_LEVELS:
                row[f"{name}_n_above_{level:g}"] = int((done[name] > level).sum())
        row["seconds_default_mean"] = float(per_feature["seconds_default"].mean())
        row["seconds_richardson_mean"] = float(per_feature["seconds_richardson"].mean())
        row["seconds_reflected_mean"] = float(per_feature["seconds_reflected"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_by(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Counts and quantiles of every difference for each combination of the key columns."""
    done = table[table["diagnosed"]]
    if len(done) == 0:
        return pd.DataFrame()
    rows = []
    for values, part in done.groupby(keys, sort=True):
        values = values if isinstance(values, tuple) else (values,)
        row = dict(zip(keys, values, strict=True))
        row["n_rows"] = len(part)
        for name in DIFFERENCES:
            for key, value in _quantiles(part[name]).items():
                row[f"{name}_{key}"] = value
            for level in COUNT_LEVELS:
                row[f"{name}_n_above_{level:g}"] = int((part[name] > level).sum())
        # The largest change in a p-value itself, not relative to it.
        row["abs_diff_p_max"] = float(np.nanmax(np.abs(part["p_fit"] - part["p_richardson"])))
        row["abs_diff_p_reflected_max"] = float(
            np.nanmax(np.abs(part["p_reflected"] - part["p_richardson"]))
        )
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_by_flatness(table: pd.DataFrame) -> pd.DataFrame:
    """The difference in the degrees of freedom by decade of noise_ratio."""
    done = table[table["diagnosed"]].copy()
    if len(done) == 0:
        return pd.DataFrame()
    ratio = done["noise_ratio"].to_numpy(dtype=float)
    decade = np.full(len(done), "not finite", dtype=object)
    finite = np.isfinite(ratio) & (ratio > 0)
    exponent = np.clip(np.floor(np.log10(ratio[finite])), -12, 1).astype(int)
    decade[finite] = [f"1e{e:+03d} to 1e{e + 1:+03d}" for e in exponent]
    order = np.full(len(done), 99.0)
    order[finite] = exponent
    done["noise_ratio_decade"] = decade
    done["_order"] = order
    rows = []
    for (_, label), part in done.groupby(["_order", "noise_ratio_decade"], sort=True):
        row = dict(noise_ratio_decade=label, n_rows=len(part), n_features=part["feature"].nunique())
        row["n_rows_theta_at_zero"] = int(part["any_theta_at_zero"].sum())
        for name in DIFFERENCES:
            for key, value in _quantiles(part[name]).items():
                row[f"{name}_{key}"] = value
            for level in COUNT_LEVELS:
                row[f"{name}_n_above_{level:g}"] = int((part[name] > level).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def worst_rows(table: pd.DataFrame, n_rows: int = N_WORST) -> pd.DataFrame:
    """The rows with the largest difference in the degrees of freedom, then in p."""
    done = table[table["diagnosed"]]
    if len(done) == 0:
        return done
    by_df = done.sort_values("rel_diff_df", ascending=False, na_position="last").head(n_rows)
    by_p = done.sort_values("rel_diff_p", ascending=False, na_position="last").head(n_rows)
    by_reflected = done.sort_values(
        "rel_diff_df_reflected", ascending=False, na_position="last"
    ).head(n_rows)
    flagged = done[
        (done["n_eig_not_positive"] > 0)
        | (done["error_default"] != "")
        | (done["error_richardson"] != "")
        | (done["error_reflected"] != "")
    ].head(n_rows)
    return pd.concat([by_df, by_p, by_reflected, flagged]).drop_duplicates(
        ["assay", "feature", "coef"]
    )


# =============================================================================
# The pipeline of the validation scripts
# =============================================================================


def run(dataset: str, out_dir: Path, assays, max_features, n_jobs: int, input_h5ad: Path) -> None:
    if not Path(input_h5ad).exists():
        raise FileNotFoundError(
            f"{input_h5ad} not found. Run preprocess_{dataset}.py first, or pass --input."
        )

    import dreampy as dp
    import scanpy as sc

    settings = DATASETS[dataset]
    formula = settings["formula"]
    data_dir = REPO_ROOT / "validation" / "data" / dataset
    for protected in (data_dir / "r_ref", data_dir / "v0_1_2", data_dir / "timing", data_dir):
        if out_dir.resolve() == protected.resolve():
            raise RuntimeError(f"{out_dir} holds other outputs. Pass another folder with --out.")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"dataset {dataset}; formula {formula}; settings {FIT_SETTINGS}; outputs {out_dir}")
    started = time.perf_counter()

    ad = sc.read_h5ad(input_h5ad)
    pb = dp.aggregate_pseudobulk(ad, groupby=settings["groupby"])
    pb = dp.filter_samples(pb, min_cells=MIN_CELLS, min_samples=MIN_SAMPLES)
    pb = dp.compute_tmm_factors(pb, assay_col="assays")
    assays_dict = dp.filter_by_expr(pb, assay_col="assays", min_count=MIN_COUNT, min_prop=MIN_PROP)

    if assays:
        unknown = sorted(set(assays) - set(assays_dict))
        if unknown:
            raise ValueError(f"no such assay: {unknown}. The assays are {sorted(assays_dict)}")
        assays_dict = {name: assays_dict[name] for name in assays}

    tables = []
    for assay_name, assay_pb in assays_dict.items():
        t0 = time.perf_counter()
        assay_pb = dp.log2cpm(assay_pb)
        assay_pb = dp.estimate_weights(
            assay_pb,
            formula=formula,
            reml=WEIGHTS_REML,
            n_jobs=n_jobs,
            span=WEIGHTS_SPAN,
            **FIT_SETTINGS,
        )
        fit = dp.fit_models(
            assay_pb,
            formula=formula,
            n_jobs=n_jobs,
            reml=FIT_REML,
            assay_name=assay_name,
            ddf="Satterthwaite",
            **FIT_SETTINGS,
        )
        fit_eb = dp.ebayes(fit)
        seconds_fit = time.perf_counter() - t0

        # The random part of the design the fit used. The fit keeps X but not Z.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            design = dp.build_design(formula, assay_pb.obs)
        if not design.is_mixed:
            raise RuntimeError(f"{assay_name}: the design has no random effect")
        if not np.array_equal(np.asarray(design.X), np.asarray(fit.design_matrix)):
            raise RuntimeError(f"{assay_name}: the rebuilt design is not the design of the fit")

        X_data = assay_pb.X.toarray() if hasattr(assay_pb.X, "toarray") else np.asarray(assay_pb.X)
        t1 = time.perf_counter()
        table, _ = diagnose_assay(
            fit,
            fit_eb,
            Y=X_data.T,
            Z=np.array(design.Z),
            block_sizes=list(design.block_sizes),
            grouping_names=list(design.grouping_names),
            ebayes=dp.ebayes,
            dataset=dataset,
            assay=assay_name,
            n_jobs=n_jobs,
            max_features=max_features,
        )
        seconds_diagnose = time.perf_counter() - t1
        tables.append(table)

        done = table[table["diagnosed"]] if len(table) else table
        worst = float(done["rel_diff_df"].max()) if len(done) else float("nan")
        print(
            f"  {assay_name}: {fit.design_matrix.shape[0]} samples, "
            f"{done['feature'].nunique() if len(done) else 0} features diagnosed; "
            f"largest difference in df {worst:.2e}; "
            f"fit {seconds_fit:.0f} s, diagnosis {seconds_diagnose:.0f} s"
        )

    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    if table.empty:
        raise RuntimeError("nothing was diagnosed")

    stem = f"{dataset}_satt_sensitivity"
    table.to_csv(out_dir / f"{stem}_features.csv.gz", index=False)
    by_assay = summarise_by_assay(table)
    by_assay.to_csv(out_dir / f"{stem}_by_assay.csv", index=False)
    summarise_by(table, ["assay", "coef"]).to_csv(out_dir / f"{stem}_by_coef.csv", index=False)
    summarise_by(table, ["coef", "thetas_at_zero"]).to_csv(
        out_dir / f"{stem}_by_zero.csv", index=False
    )
    summarise_by_flatness(table).to_csv(out_dir / f"{stem}_by_flatness.csv", index=False)
    worst_rows(table).to_csv(out_dir / f"{stem}_worst.csv", index=False)

    run_info = dict(
        dataset=dataset,
        formula=formula,
        fit_settings=FIT_SETTINGS,
        weights_estimator="REML" if WEIGHTS_REML else "ML",
        fit_estimator="REML" if FIT_REML else "ML",
        assays=list(assays_dict),
        max_features=max_features,
        n_jobs=n_jobs,
        default_eps=DEFAULT_EPS,
        richardson=dict(hessian_d=ND_HESSIAN_D, jacobian_d=ND_JACOBIAN_D, eps=ND_EPS, r=ND_R),
        eigen_tol=EIGEN_TOL,
        dreampy_version=getattr(dp, "__version__", "unknown"),
        numpy_version=np.__version__,
        python_version=sys.version.split()[0],
        input=str(input_h5ad),
        seconds_total=round(time.perf_counter() - started, 1),
        timestamp=datetime.now().isoformat(timespec="seconds"),
    )
    (out_dir / f"{stem}_run_info.json").write_text(json.dumps(run_info, indent=2) + "\n")

    columns = [
        "assay",
        "n_samples",
        "n_features_diagnosed",
        "n_rows_at_a_limit",
        "n_features_eig_not_positive",
        "rel_diff_df_max",
        "rel_diff_df_n_above_0.001",
        "rel_diff_p_max",
        "rel_diff_p_n_above_0.001",
        "rel_diff_df_reflected_max",
        "rel_diff_df_reflected_n_above_0.001",
        "rel_diff_recomputed_max",
    ]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(by_assay[[c for c in columns if c in by_assay.columns]].to_string(index=False))
    print(f"wrote 7 files to {out_dir} in {run_info['seconds_total']} s")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--assays", nargs="*", default=None, help="only these assays")
    parser.add_argument("--max-features", type=int, default=None, help="only the first N features")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--input", type=Path, default=None, help="the filtered .h5ad")
    parser.add_argument("--out", type=Path, default=None, help="the output folder")
    args = parser.parse_args(argv)
    if args.max_features is not None and args.max_features < 1:
        parser.error("--max-features must be at least 1")

    data_dir = REPO_ROOT / "validation" / "data" / args.dataset
    input_h5ad = args.input or data_dir / f"{args.dataset}_filtered.h5ad"
    out_dir = args.out or data_dir / "satterthwaite_sensitivity"
    run(args.dataset, out_dir, args.assays, args.max_features, args.n_jobs, input_h5ad)


if __name__ == "__main__":
    main()
