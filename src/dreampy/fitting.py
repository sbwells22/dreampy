"""
Unified Linear Mixed Model Fitting for dreampy.

This module provides the core LMM fitting functionality supporting:
- Single random effect (k=1): ~ condition + (1|donor)
- Multiple crossed random effects (k>=1): ~ condition + (1|donor) + (1|batch)

The implementation follows lme4pureR's plsJSS algorithm for numerical
equivalence with R's lme4::lmer().

Mathematical Background
-----------------------
The linear mixed model is:

    y = Xβ + Zu + ε

where:
    - y is the n×1 response vector
    - X is the n×p fixed effects design matrix
    - β is the p×1 fixed effects coefficient vector
    - Z is the n×q random effects design matrix (block-structured for k>1)
    - u ~ N(0, σ²Λ'Λ) is the q×1 random effects vector
    - ε ~ N(0, σ²W⁻¹) is the n×1 residual vector
    - Λ is the relative covariance factor (block-diagonal for random intercepts)

For k random intercept terms:
    - Z = [Z₁ | Z₂ | ... | Zₖ] where Zᵢ is the indicator matrix for term i
    - Λ = diag(θ₁I, θ₂I, ..., θₖI) where θᵢ = σᵤᵢ/σₑ

References
----------
- Bates et al. (2015). "Fitting Linear Mixed-Effects Models Using lme4"
- lme4pureR: https://github.com/lme4/lme4pureR
- Hoffman & Roussos (2024). "dreamlet" R package
"""

from __future__ import annotations

import numbers
import sys
import time
import warnings
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import pandas as pd
    from anndata import AnnData

    from .de_types import DEFit

import numpy as np
from numpy.linalg import LinAlgError, lstsq
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

from ._messages import logger as _log
from ._messages import progress_messages as _progress_messages
from .de_types import FeatureFit
from .kenward_roger import compute_kr_adjustment, compute_vcov_beta_from_fit

# Optional dependencies
try:
    import pybobyqa

    PYBOBYQA_AVAILABLE = True
except ImportError:
    PYBOBYQA_AVAILABLE = False

try:
    from joblib import Parallel, delayed

    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False

try:
    from threadpoolctl import threadpool_limits

    THREADPOOLCTL_AVAILABLE = True
except ImportError:
    THREADPOOLCTL_AVAILABLE = False

try:
    from tqdm import tqdm

    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False


# =============================================================================
# Numerical Constants
# =============================================================================
#
# These constants define the numerical regime for theta (variance ratios)
# and related quantities. They form an ordered progression:
#
#   optimizer lower bound (0.0)
#     → _PARAM_FLOOR (1e-10)      : positivity guarantee for optimization
#     → _THETA_EFFECTIVELY_ZERO   : model class boundary (LMM → LM fallback)
#     → _THETA_SNAP_ZERO (1e-6)   : post-optimization snap to exact 0.0
#     → _BOUNDARY_TOL_DEFAULT     : boundary detection (a theta counted as at zero)
#
# The ordering is load-bearing: floor < effectively_zero < snap < boundary_tol.
# Violating it causes optimizer oscillation, RDF branch instability, and
# boundary detection errors.

# Positivity floor for theta and varpar during optimization.
# Prevents log(0) and division-by-zero in profile likelihood evaluation.
_PARAM_FLOOR = 1e-10

# Positivity floor for observation weights.
# Same value as _PARAM_FLOOR but semantically distinct — weights are data,
# not optimization parameters. lme4 assumes positive weights without clamping;
# we clamp defensively.
_WEIGHT_FLOOR = 1e-10

# Ridge regularization added to a matrix when Cholesky factorization fails.
# Also used as the "all theta ≈ 0" early-return threshold in compute_rdf.
_CHOLESKY_REG = 1e-8

# Model class boundary: below this, a RE term contributes negligibly and
# compute_rdf returns classical df (n - p). This is a statistical decision,
# not purely numerical — it determines when an LMM is treated as an LM.
_THETA_EFFECTIVELY_ZERO = 1e-8

# Post-optimization: snap theta values below this to exact 0.0.
_THETA_SNAP_ZERO = 1e-6

# Default tolerance for detecting boundary convergence (theta ≈ 0): the
# default of fit_lmm's boundary_tol, behind hit_boundary in its result.
_BOUNDARY_TOL_DEFAULT = 1e-5

# Values of the boundary_check setting of fit_lmm.
_BOUNDARY_CHECKS = ("step", "two_start", "none")

# The optimisers of fit_lmm. "bobyqa" is Py-BOBYQA and is the default;
# "lbfgsb" is scipy's L-BFGS-B and runs only when asked for.
_OPTIMIZERS = ("bobyqa", "lbfgsb")

# The arguments of fit_lmm that fit_gene and fit_genes_parallel have no name
# for and pass on as given.
_FIT_LMM_KEYWORDS = frozenset(
    {
        "theta_init",
        "theta_bounds",
        "boundary_tol",
        "rhobeg",
        "rhobeg_scale",
        "maxfun",
        "diagnostics_surface",
        "diagnostics_path",
        "surface_n_points",
        "surface_theta_range",
        "satterthwaite_eps",
    }
)

# Restart after an unclean exit: two unclean runs count as a converged fit
# when their criteria agree to within this.
_RESTART_AGREEMENT_TOL = 1e-8

# Step test for a theta at zero: the theta is set to _STEP_TEST_SIZE and the
# fit is run again if the criterion falls by more than _STEP_TEST_THRESHOLD.
# The criterion depends on theta through its square, so a smaller step sees
# almost nothing: on the Wells 2025 and Perez 2022 data a step of 1e-5 found
# none of the five fits that a step of 1e-3 found.
_STEP_TEST_SIZE = 1e-3
_STEP_TEST_THRESHOLD = 1e-10

# boundary_check="two_start": the second start's point replaces the first
# only if its criterion is lower by more than this.
_TWO_START_MARGIN = 1e-8

# Floor for within-group variance in method-of-moments initialization.
# Intentionally much larger than _PARAM_FLOOR — prevents extreme initial
# theta when var_within is near-zero (e.g., near-constant genes), which
# would bias the optimizer starting point.
_INIT_VARIANCE_FLOOR = 1e-6

# Verify ordering invariant. If this fires, someone broke the numerical regime.
assert _PARAM_FLOOR < _THETA_EFFECTIVELY_ZERO < _THETA_SNAP_ZERO < _BOUNDARY_TOL_DEFAULT, (
    "Numerical constants must satisfy: "
    "_PARAM_FLOOR < _THETA_EFFECTIVELY_ZERO < _THETA_SNAP_ZERO < _BOUNDARY_TOL_DEFAULT"
)


# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class OptimizationDiagnostics:
    """
    Complete optimization diagnostics for debugging convergence.

    This dataclass captures detailed information about the optimization
    process for a single gene's mixed model fit. Minimal fields are always
    populated for every LMM gene fit. Expensive fields are only populated
    when explicitly requested via diagnostics flags.

    Surface evaluation (diagnostics_surface=True) is currently supported
    for single-RE models (k=1) only — it evaluates deviance over a 1D
    grid of theta values. For k>1, surface evaluation is skipped.

    Path tracking (diagnostics_path=True) works for any k — it records
    the sequence of theta vectors visited by the optimizer, which can be
    overlaid on the deviance surface (k=1) or examined directly (k>1).

    Attributes
    ----------
    surface_thetas : np.ndarray, optional
        Grid of theta values where deviance was evaluated.
        Shape: (n_points,). Only populated if diagnostics_surface=True
        and k=1.
    surface_deviances : np.ndarray, optional
        Deviance values at each theta in surface_thetas.
        Only populated if diagnostics_surface=True and k=1.
    surface_grid_min : np.ndarray, optional
        Theta value with lowest deviance on the evaluation grid.
        Only populated if diagnostics_surface=True and k=1.
    theta_path : np.ndarray, optional
        Sequence of theta values visited during optimization.
        Shape: (n_steps, k) for k>1 or (n_steps,) for k=1.
        Only populated if diagnostics_path=True.
    deviance_path : np.ndarray, optional
        Deviance values at each theta in theta_path.
        Only populated if diagnostics_path=True.
    path_truncated : bool
        True if path recording hit MAX_PATH limit and was truncated.
    theta_init_used : np.ndarray
        Initial theta values used for optimization. Always populated.
    theta_optimal : np.ndarray
        Final optimized theta values. Always populated.
    convergence_reason : str, optional
        Message describing convergence status. Always populated.
    n_feval : int, optional
        Total number of function evaluations. Always populated.
    time_elapsed : float, optional
        Time taken for optimization in seconds. Always populated.
    hit_lower_bound : np.ndarray
        Boolean mask: True where theta_optimal < boundary_tol. Always populated.
    converged_to_grid_min : bool, optional
        True if theta_optimal is close to surface_grid_min.
        Only meaningful if surface was evaluated (k=1).
    n_runs : int
        Number of complete optimizer runs made for this fit. Always populated.
    exit_flags : tuple
        Exit flag of each run, in order. An int for a Py-BOBYQA run (0 is a
        clean exit), None for an L-BFGS-B run. Always populated.
    n_feval_runs : tuple
        Function evaluations of each run, in order. Always populated.
    restarted : bool
        True if the fit was run again after an unclean exit (restart=True).
    step_test_drop : float, optional
        Largest fall of the criterion when one theta at zero was set to 1e-3.
        Positive means the criterion fell. None if no step test was made.
    boundary_rerun : bool
        True if the boundary check made one more run.
    boundary_rerun_kept : bool, optional
        Whether the point of that run was kept. None if no such run was made.
    """

    # Surface evaluation (only if diagnostics_surface=True)
    surface_thetas: np.ndarray | None = None
    surface_deviances: np.ndarray | None = None
    surface_grid_min: np.ndarray | None = None

    # Path tracking (only if diagnostics_path=True)
    theta_path: np.ndarray | None = None
    deviance_path: np.ndarray | None = None
    path_truncated: bool = False

    # Always populated for every LMM gene fit
    theta_init_used: np.ndarray | None = None
    theta_optimal: np.ndarray | None = None
    convergence_reason: str | None = None
    n_feval: int | None = None
    time_elapsed: float | None = None

    # Boundary behavior flags — always populated for every LMM gene fit
    hit_lower_bound: np.ndarray | None = None  # Per-component boolean array

    # Convergence check (only if surface evaluated)
    converged_to_grid_min: bool | None = None

    # Runs of the optimizer — always populated for every LMM gene fit
    n_runs: int = 0
    exit_flags: tuple = ()
    n_feval_runs: tuple = ()
    restarted: bool = False

    # Boundary check
    step_test_drop: float | None = None
    boundary_rerun: bool = False
    boundary_rerun_kept: bool | None = None

    # The Hessian behind the Satterthwaite degrees of freedom: how many of its
    # eigenvalues are below -1e-8, and how many within 1e-8 of zero. Those
    # directions are left out of its inverse. lmerTest warns of each; dreampy
    # records them. None when that Hessian was not computed.
    hessian_negative: int | None = None
    hessian_near_zero: int | None = None

    # The end of the Satterthwaite calculation, counted over the coefficients:
    # how many have no degrees of freedom because the variance of the variance
    # was not finite or was negative (they are NaN), and how many had a ratio
    # below 1 and are held at 1. None when the Hessian was not computed, or
    # could not be.
    df_not_computed: int | None = None
    df_at_lower_limit: int | None = None


@dataclass
class CholeskyFactors:
    """
    Cholesky factorization products at a given theta.

    These are the expensive intermediate matrices from the normal equations
    solve that multiple downstream consumers need (stdev_unscaled, rdf,
    Satterthwaite, KR). Computing them once in profile_loglik and passing
    them forward eliminates redundant Cholesky decompositions.

    All matrices are at the OPTIMAL theta (post-optimization).

    Attributes
    ----------
    L : np.ndarray (q_total, q_total)
        Lower Cholesky factor of Λ'Z'WZΛ + I
    RZX : np.ndarray (q_total, p)
        L⁻¹(Λ'Z'WX)
    RXtRX : np.ndarray (p, p)
        Downdated cross-product: X'WX - RZX'RZX
    L_RXtRX : np.ndarray (p, p) or None
        Lower Cholesky factor of RXtRX. None if Cholesky failed
        (β was solved via lstsq fallback).
    """

    L: np.ndarray
    RZX: np.ndarray
    RXtRX: np.ndarray
    L_RXtRX: np.ndarray | None = None


@dataclass
class ProfileResult:
    """
    Complete output from profile_loglik at a given theta.

    Bundles the deviance, estimated parameters, and Cholesky factors
    so that downstream consumers (stdev_unscaled, rdf) can reuse the
    expensive factorizations without recomputing them.

    Attributes
    ----------
    deviance : float
        Profiled deviance (-2 * log-likelihood)
    sigma_e_sq : float
        Profiled residual variance (pwrss / degFree)
    beta : np.ndarray (p,)
        Fixed effects estimates
    wrss : float
        Weighted residual sum of squares
    u : np.ndarray (q_total,)
        Spherical random effects (BLUPs)
    b : np.ndarray (q_total,)
        Actual random effects (b = Λu)
    factors : CholeskyFactors
        Cholesky factorization products for reuse
    """

    deviance: float
    sigma_e_sq: float
    beta: np.ndarray
    wrss: float
    u: np.ndarray
    b: np.ndarray
    factors: CholeskyFactors


@dataclass
class LMMResult:
    """
    Results from fitting a weighted linear mixed model.

    Supports FE-only (k=0), single (k=1) and multiple (k>1) random effects.
    For k=0 (from fit_lm), theta/sigma_u/block_sizes/re_names are empty.
    For backward compatibility, scalar accessors are provided when k=1.

    Attributes
    ----------
    theta : np.ndarray
        (k,) Optimized theta values (θᵢ = σᵤᵢ/σₑ)
    sigma_u : np.ndarray
        (k,) Random effect standard deviations
    sigma_e : float
        Residual standard deviation
    beta : np.ndarray
        (p,) Fixed effect coefficients
    u : np.ndarray
        (q_total,) Spherical random effects (BLUPs)
    b : np.ndarray
        (q_total,) Actual random effects (b = Λu)
    fitted_values : np.ndarray
        (n,) Xβ + Zb
    residuals : np.ndarray
        (n,) y - fitted
    converged : bool
        Optimization converged
    n_obs : int
        Number of observations
    n_groups : List[int]
        Number of groups per RE term
    n_fixed : int
        Number of fixed effects
    loglik : float
        Log-likelihood at optimum
    reml_loglik : float, optional
        REML log-likelihood (if REML=True)
    Amean : float
        Mean of response (for voom compatibility)
    n_iter : int
        Optimizer iterations
    message : str
        Convergence message
    hit_lower_bound : np.ndarray
        (k,) Boolean mask for boundary theta
    re_names : List[str]
        Names of random effect terms
    block_sizes : List[int]
        Number of levels per RE term
    diagnostics : OptimizationDiagnostics, optional
        Full diagnostics if requested
    """

    # Variance components (array-valued for k>=1)
    theta: np.ndarray
    sigma_u: np.ndarray
    sigma_e: float

    # Fixed effects
    beta: np.ndarray

    # Random effects
    u: np.ndarray  # Spherical
    b: np.ndarray  # Actual (b = Λu)

    # Fitted values and residuals
    fitted_values: np.ndarray
    residuals: np.ndarray

    # Model information
    converged: bool
    n_obs: int
    n_groups: list[int]
    n_fixed: int

    # Likelihood
    loglik: float
    reml_loglik: float | None = None

    # For voom compatibility
    Amean: float = 0.0

    # Diagnostics (always present)
    n_iter: int = 0
    message: str = ""

    # Boundary flags (array for k>=1)
    hit_lower_bound: np.ndarray = field(default_factory=lambda: np.array([False]))

    # RE metadata
    re_names: list[str] = field(default_factory=list)
    block_sizes: list[int] = field(default_factory=list)

    # Full diagnostics object (only if requested)
    diagnostics: OptimizationDiagnostics | None = None

    # === Standard errors and degrees of freedom (for eBayes) ===
    stdev_unscaled: np.ndarray = field(default_factory=lambda: np.array([]))
    # (p,) sqrt(diag(inv(X'WX))) for LM, sqrt(diag(inv(RXtRX))) for LMM
    # "Unscaled" means NOT divided by sigma. Actual SE = sigma * stdev_unscaled

    cov_unscaled: np.ndarray | None = None
    # (p, p) inv(X'WX) for LM, inv(RXtRX) for LMM: the covariance matrix of
    # the coefficients divided by sigma^2. Its diagonal is stdev_unscaled^2.
    # NaN in every entry where the cross-product could not be factorized.

    df_resid: float = 0.0
    # Residual degrees of freedom (n - p for Phase 1 minimal implementation)

    df_satterthwaite: np.ndarray | None = None
    # (p,) Satterthwaite degrees of freedom per coefficient (if computed).
    # With contrasts, (k + p,): those of the contrasts, then the coefficients.

    contrast_estimate: np.ndarray | None = None
    # (k,) the estimate of each contrast, l' beta. None without contrasts.

    contrast_stdev_unscaled: np.ndarray | None = None
    # (k,) sqrt(l' C l) for each contrast, with C the unscaled covariance of
    # the coefficients, or the pseudoinverse stdev_unscaled came from where
    # the cross-product could not be factorized. None without contrasts.

    # === Scalar accessors for k=1 backward compatibility ===

    @property
    def sigma_u_scalar(self) -> float:
        """Get sigma_u as scalar (for k=1 backward compat)."""
        if len(self.sigma_u) == 1:
            return float(self.sigma_u[0])
        raise ValueError("sigma_u_scalar only valid for k=1")

    @property
    def theta_scalar(self) -> float:
        """Get theta as scalar (for k=1 backward compat)."""
        if len(self.theta) == 1:
            return float(self.theta[0])
        raise ValueError("theta_scalar only valid for k=1")

    @property
    def n_groups_scalar(self) -> int:
        """Get n_groups as scalar (for k=1 backward compat)."""
        if len(self.n_groups) == 1:
            return self.n_groups[0]
        raise ValueError("n_groups_scalar only valid for k=1")

    @property
    def hit_lower_bound_any(self) -> bool:
        """True if ANY theta hit lower bound."""
        return bool(np.any(self.hit_lower_bound))

    @property
    def k(self) -> int:
        """Number of random effect terms."""
        return len(self.theta)

    @property
    def q_total(self) -> int:
        """Total random effect levels across all terms."""
        return sum(self.n_groups)

    @property
    def deviance(self) -> float:
        """Deviance = -2 * loglik."""
        return -2 * self.loglik


# Z and block_sizes are built once per assay by
# design.build_model_matrices() and passed through.


# =============================================================================
# Precomputation
# =============================================================================


def precompute_weighted_products(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    weights: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Pre-compute weighted cross-products that don't depend on theta.

    This EXACTLY matches lme4pureR's initialization step:

    R code (plsJSS):
        sqrtW <- Diagonal(x=sqrt(weights))
        WX <- sqrtW %*% X
        Wy <- sqrtW %*% y
        ZtW <- Zt %*% sqrtW
        XtWX <- crossprod(WX)
        XtWy <- crossprod(WX, Wy)
        ZtWX <- ZtW %*% WX
        ZtWy <- ZtW %*% Wy

    Parameters
    ----------
    y : np.ndarray (n,)
        Response vector
    X : np.ndarray (n, p)
        Fixed effects design matrix
    Z : np.ndarray (n, q_total)
        Combined random effects design matrix
    weights : np.ndarray (n,)
        Prior weights (voom precision weights)

    Returns
    -------
    dict with pre-computed products
    """
    sqrtW = np.sqrt(weights)

    # W^{1/2} X and W^{1/2} y
    WX = sqrtW[:, np.newaxis] * X  # (n, p)
    Wy = sqrtW * y  # (n,)

    # Z' W^{1/2}
    ZtW_sqrt = Z.T * sqrtW[np.newaxis, :]  # (q_total, n)

    # Cross-products
    XtWX = WX.T @ WX  # = X' W X, (p, p)
    XtWy = WX.T @ Wy  # = X' W y, (p,)
    ZtWX = ZtW_sqrt @ WX  # = Z' W X, (q_total, p)
    ZtWy = ZtW_sqrt @ Wy  # = Z' W y, (q_total,)
    ZtWZ = ZtW_sqrt @ ZtW_sqrt.T  # = Z' W Z, (q_total, q_total)

    # Weight normalization term for deviance
    sum_log_weights = np.sum(np.log(weights))

    # Products needed by compute_rdf (hat matrix factors CL, CR)
    # ZtSqrtW = Z' @ diag(√W) — used for CL = L⁻¹ Λ' Z' √W
    # XtSqrtW = X' @ diag(√W) — used for CR = RX⁻ᵀ (X'√W - RZX' CL)
    # Note: ZtSqrtW is identical to ZtW_sqrt computed above
    XtSqrtW = X.T * sqrtW[np.newaxis, :]  # (p, n)

    return {
        "XtWX": XtWX,
        "XtWy": XtWy,
        "ZtWX": ZtWX,
        "ZtWy": ZtWy,
        "ZtWZ": ZtWZ,
        "sqrtW": sqrtW,
        "sum_log_weights": sum_log_weights,
        "ZtSqrtW": ZtW_sqrt,  # (q_total, n) — reuse, no recomputation
        "XtSqrtW": XtSqrtW,  # (p, n)
    }


# =============================================================================
# Core LMM Factorization and Solve
# =============================================================================


def _lambda_scale_rows(
    source: np.ndarray,
    theta: np.ndarray,
    block_sizes: list[int],
) -> np.ndarray:
    """
    Apply block-diagonal Λ scaling to rows of source.

    For each RE term i, rows in block i are scaled by θᵢ:
        result[block_i] = θᵢ * source[block_i]

    This is the single-loop Λ operation used for:
    - Λ'Z'WX  (2D matrix)
    - Λ'Z'Wy  (1D vector)
    - Λu → b  (1D vector)
    - Λ'Z'√W  (2D matrix)

    Parameters
    ----------
    source : np.ndarray
        (q_total,) vector or (q_total, m) matrix to scale.
    theta : np.ndarray (k,)
        Variance ratios, one per RE term.
    block_sizes : List[int]
        Number of levels per RE term.

    Returns
    -------
    np.ndarray
        Same shape as source, with rows scaled by their block's theta.
    """
    result = np.zeros_like(source)
    col = 0
    for theta_k, q_k in zip(theta, block_sizes):
        result[col : col + q_k] = theta_k * source[col : col + q_k]
        col += q_k
    return result


def _compute_cholesky_factors(
    theta: np.ndarray,
    block_sizes: list[int],
    precomputed: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Cholesky factors at given theta.

    This is Steps I-III of the lme4pureR algorithm: Λ-scaling of Z'WZ
    and Z'WX, Cholesky factorization of Λ'Z'WZΛ + I, and downdating
    of X'WX.

    Used by _SolveCache for the perturbed points of the Satterthwaite
    calculation, and internally by _lmm_core_solve for the full solve.

    Parameters
    ----------
    theta : np.ndarray (k,)
        Variance ratios θᵢ = σᵤᵢ/σₑ. Clamped to ≥_PARAM_FLOOR internally.
    block_sizes : List[int]
        Number of levels per RE term.
    precomputed : dict
        Weighted products (must contain XtWX, ZtWX, ZtWZ).

    Returns
    -------
    L : np.ndarray (q, q)
        Cholesky factor of Λ'Z'WZΛ + I
    RZX : np.ndarray (q, p)
        L⁻¹(Λ'Z'WX)
    RXtRX : np.ndarray (p, p)
        Downdated cross-product X'WX - RZX'RZX
    """
    q_total = sum(block_sizes)

    theta = np.maximum(theta, _PARAM_FLOOR)

    XtWX = precomputed["XtWX"]
    ZtWX = precomputed["ZtWX"]
    ZtWZ = precomputed["ZtWZ"]

    # Step I: Build Λ'Z'WZΛ + I
    LtZtWZL = np.zeros_like(ZtWZ)
    col_i = 0
    for _i, (theta_i, q_i) in enumerate(zip(theta, block_sizes)):
        col_j = 0
        for _j, (theta_j, q_j) in enumerate(zip(theta, block_sizes)):
            block = ZtWZ[col_i : col_i + q_i, col_j : col_j + q_j]
            LtZtWZL[col_i : col_i + q_i, col_j : col_j + q_j] = theta_i * theta_j * block
            col_j += q_j
        col_i += q_i

    LtZtWZL_plus_I = LtZtWZL + np.eye(q_total)

    try:
        L = cholesky(LtZtWZL_plus_I, lower=True)
    except LinAlgError:
        warnings.warn(
            "Unexpected loss of positive-definiteness in RE precision matrix "
            "(Λ'Z'WZΛ + I); adding ridge regularization. This may indicate "
            "numerical issues with the input data.",
            stacklevel=2,
        )
        LtZtWZL_plus_I += np.eye(q_total) * _CHOLESKY_REG
        L = cholesky(LtZtWZL_plus_I, lower=True)

    # Step II: Λ'Z'WX and RZX = L⁻¹(Λ'Z'WX)
    LambdatZtWX = _lambda_scale_rows(ZtWX, theta, block_sizes)

    RZX = solve_triangular(L, LambdatZtWX, lower=True)

    # Step III: RXtRX = X'WX - RZX'RZX
    RXtRX = XtWX - RZX.T @ RZX

    return L, RZX, RXtRX


@dataclass
class _CoreSolveResult:
    """
    Internal result from _lmm_core_solve.

    Contains all intermediate quantities needed by both profile_loglik
    (profiled deviance) and _deviance_at_varpar (unprofiled deviance).
    """

    factors: CholeskyFactors
    beta: np.ndarray
    u: np.ndarray
    b: np.ndarray
    wrss: float
    pwrss: float
    log_det_L: float
    log_det_RXtRX: float


def _lmm_core_solve(
    theta: np.ndarray,
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    block_sizes: list[int],
    precomputed: dict,
    cholesky_tuple: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> _CoreSolveResult:
    """
    Core LMM solve at given theta: factorize, solve normal equations,
    compute random effects, residuals, and log determinants.

    This is the single implementation of the lme4pureR plsJSS algorithm
    (Steps I-VI minus the deviance formula). Called by:
    - profile_loglik: applies profiled deviance formula (σ² = pwrss/df)
    - _deviance_at_varpar: applies unprofiled deviance formula (σ² provided)

    Parameters
    ----------
    theta : np.ndarray (k,)
        Variance ratios. Clamped to ≥_PARAM_FLOOR in _compute_cholesky_factors.
    y : np.ndarray (n,)
        Response vector.
    X : np.ndarray (n, p)
        Fixed effects design matrix.
    Z : np.ndarray (n, q_total)
        Random effects design matrix.
    block_sizes : List[int]
        Number of levels per RE term.
    precomputed : dict
        Weighted products from precompute_weighted_products().
    cholesky_tuple : (L, RZX, RXtRX), optional
        Pre-computed Cholesky factors. When provided, skips
        _compute_cholesky_factors. Use for the optimal theta where
        factors are already available from a previous call.

    Returns
    -------
    _CoreSolveResult
        All quantities needed for deviance computation and downstream use.
    """
    _n = len(y)
    _p = X.shape[1]
    _q_total = Z.shape[1]

    theta = np.atleast_1d(theta).astype(np.float64)

    XtWy = precomputed["XtWy"]
    ZtWy = precomputed["ZtWy"]
    sqrtW = precomputed["sqrtW"]

    # Steps I-III: Cholesky factorization (or reuse)
    if cholesky_tuple is not None:
        L, RZX, RXtRX = cholesky_tuple
    else:
        L, RZX, RXtRX = _compute_cholesky_factors(theta, block_sizes, precomputed)

    # Compute Λ'Z'Wy
    LambdatZtWy = _lambda_scale_rows(ZtWy, theta, block_sizes)

    # cu = L⁻¹(Λ'Z'Wy)
    cu = solve_triangular(L, LambdatZtWy, lower=True)

    # RXtRy = X'Wy - RZX'cu
    RXtRy = XtWy - RZX.T @ cu

    # Solve for β via Cholesky of RXtRX
    L_RXtRX = None
    try:
        L_RXtRX = cholesky(RXtRX, lower=True)
        beta = cho_solve((L_RXtRX, True), RXtRy)
    except LinAlgError:
        beta, _, _, _ = lstsq(RXtRX, RXtRy, rcond=None)

    # Step IV: Spherical random effects u = L⁻ᵀ(cu - RZX @ β)
    u = solve_triangular(L.T, cu - RZX @ beta, lower=False)

    # Step V: Actual random effects b = Λu, residuals, WRSS
    b = _lambda_scale_rows(u, theta, block_sizes)

    fitted = X @ beta + Z @ b
    resid = y - fitted
    resid_weighted = sqrtW * resid
    wrss = np.dot(resid_weighted, resid_weighted)
    pwrss = wrss + np.dot(u, u)

    # Step VI: Log determinants
    log_det_L = np.sum(np.log(np.diag(L)))

    # log|RXtRX| (needed for REML; computed unconditionally since it's cheap)
    try:
        if L_RXtRX is None:
            L_RXtRX = cholesky(RXtRX, lower=True)
        log_det_RXtRX = 2 * np.sum(np.log(np.diag(L_RXtRX)))
    except LinAlgError:
        log_det_RXtRX = np.log(max(np.linalg.det(RXtRX), 1e-300))

    return _CoreSolveResult(
        factors=CholeskyFactors(L=L, RZX=RZX, RXtRX=RXtRX, L_RXtRX=L_RXtRX),
        beta=beta,
        u=u,
        b=b,
        wrss=wrss,
        pwrss=pwrss,
        log_det_L=log_det_L,
        log_det_RXtRX=log_det_RXtRX,
    )


# =============================================================================
# Profile Likelihood (Generalized for k>=1)
# =============================================================================


def profile_loglik(
    theta: np.ndarray,
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    weights: np.ndarray,
    block_sizes: list[int],
    reml: bool = True,
    precomputed: dict | None = None,
) -> ProfileResult:
    """
    Compute profile deviance for k>=1 random intercept terms.

    This generalizes the lme4pureR plsJSS algorithm to handle:
    - k=1: Single random effect
    - k>1: Multiple crossed random intercepts

    Parameters
    ----------
    theta : np.ndarray (k,)
        Vector of theta values, one per RE term (θᵢ = σᵤᵢ/σₑ)
    y : np.ndarray (n,)
        Response vector
    X : np.ndarray (n, p)
        Fixed effects design matrix
    Z : np.ndarray (n, q_total)
        Combined random effects design matrix
    weights : np.ndarray (n,)
        Prior weights
    block_sizes : List[int]
        Number of groups per RE term
    reml : bool
        Restricted maximum likelihood (True, the default) or maximum
        likelihood (False).
    precomputed : dict, optional
        Pre-computed weighted products

    Returns
    -------
    ProfileResult
        Bundled results: deviance, sigma_e_sq, beta, wrss, u, b, and
        CholeskyFactors (L, RZX, RXtRX, L_RXtRX) for downstream reuse.
    """
    n = len(y)
    p = X.shape[1]
    k = len(block_sizes)

    # Ensure theta is array
    theta = np.atleast_1d(theta).astype(np.float64)

    if len(theta) != k:
        raise ValueError(f"theta length ({len(theta)}) must match number of RE terms ({k})")

    # Pre-compute if not provided
    if precomputed is None:
        precomputed = precompute_weighted_products(y, X, Z, weights)

    # Core solve: factorize, solve normal equations, compute residuals
    core = _lmm_core_solve(theta, y, X, Z, block_sizes, precomputed)

    # Degrees of freedom
    degFree = (n - p) if reml else n

    # Profile out σ²
    sigma_e_sq = core.pwrss / degFree

    # Profiled deviance formula
    if reml:
        logDet = 2 * core.log_det_L + core.log_det_RXtRX
        base_deviance = logDet + degFree * (
            1.0 + np.log(2.0 * np.pi * core.pwrss) - np.log(degFree)
        )
    else:
        base_deviance = 2 * core.log_det_L + degFree * (
            1.0 + np.log(2.0 * np.pi * core.pwrss) - np.log(degFree)
        )

    # Weight correction for R compatibility
    weight_correction = -precomputed.get("sum_log_weights", 0.0)
    deviance = base_deviance + weight_correction

    return ProfileResult(
        deviance=deviance,
        sigma_e_sq=sigma_e_sq,
        beta=core.beta,
        wrss=core.wrss,
        u=core.u,
        b=core.b,
        factors=core.factors,
    )


def _unscaled_covariance_from_factor(L_factor: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """
    The inverse of a cross-product from its lower Cholesky factor, and the
    square roots of that inverse's diagonal.

    With L the factor of a cross-product C, inv(C) = L⁻ᵀ L⁻¹, and entry
    (j, j) of it is the sum of squares of column j of L⁻¹. The diagonal of
    the matrix returned is set to those sums, so that its square roots are
    the standard deviations returned, to the last bit.

    Returns
    -------
    cov_unscaled : np.ndarray (p, p)
    stdev_unscaled : np.ndarray (p,)
    """
    L_inv = solve_triangular(L_factor, np.eye(p), lower=True)
    diagonal = np.sum(L_inv**2, axis=0)
    cov_unscaled = L_inv.T @ L_inv
    cov_unscaled[np.diag_indices(p)] = diagonal
    return cov_unscaled, np.sqrt(diagonal)


def _contrast_array(contrasts, p: int, function: str) -> np.ndarray | None:
    """
    The contrasts of a low-level call as a (p, k) array of floats, or None.

    The low-level functions take matrices as they are given, as they take X
    and Z: only the shape is checked. fit_models() checks contrasts in full.
    """
    if contrasts is None:
        return None
    array = np.asarray(contrasts, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, np.newaxis]
    if array.ndim != 2 or array.shape[0] != p:
        raise ValueError(
            f"{function}: contrasts has shape {np.shape(contrasts)}; it needs one row for each "
            f"of the {p} coefficients and one column for each contrast."
        )
    return array


def _contrast_stdev_unscaled(
    contrasts: np.ndarray, cov_unscaled: np.ndarray, cross_product: np.ndarray
) -> np.ndarray:
    """
    The unscaled standard deviation of each contrast, sqrt(l' C l).

    C is the unscaled covariance of the coefficients. Where the
    cross-product could not be factorized that matrix is NaN and the
    standard deviations of the coefficients came from a pseudoinverse; those
    of the contrasts then come from the same pseudoinverse. A quadratic form
    that rounding leaves below zero is taken as zero.

    Parameters
    ----------
    contrasts : np.ndarray (p, k)
    cov_unscaled : np.ndarray (p, p)
        The inverse of the cross-product, or NaN in every entry.
    cross_product : np.ndarray (p, p)
        X'WX for a fixed-effects fit, the downdated RXtRX for a mixed model.
    """
    covariance = cov_unscaled
    if not np.all(np.isfinite(covariance)):
        try:
            covariance = np.linalg.pinv(cross_product)
        except (LinAlgError, np.linalg.LinAlgError):
            return np.full(contrasts.shape[1], np.nan)
    quadratic = np.einsum("ik,ij,jk->k", contrasts, covariance, contrasts)
    return np.sqrt(np.maximum(quadratic, 0.0))


def compute_cov_unscaled_lmm(
    factors: CholeskyFactors,
    p: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    The covariance matrix of the coefficients of an LMM divided by sigma
    squared, and stdev_unscaled, from pre-computed Cholesky factors.

    For LMMs, the covariance of beta is:
        Cov(β) = σ² * (RXtRX)^{-1}
    where RXtRX = X'WX - RZX'RZX is the downdated cross-product.

    Parameters
    ----------
    factors : CholeskyFactors
        Pre-computed Cholesky factors from profile_loglik
    p : int
        Number of fixed effects

    Returns
    -------
    cov_unscaled : np.ndarray (p, p)
        inv(RXtRX). NaN in every entry if RXtRX cannot be factorized: the
        pseudoinverse that stdev_unscaled then falls back to is not a
        covariance matrix to compute with.
    stdev_unscaled : np.ndarray (p,)
        sqrt(diag(inv(RXtRX))), or NaN if computation fails. Where the
        matrix is not NaN, these are the square roots of its diagonal.
    """
    # If profile_loglik already computed L_RXtRX, reuse it
    if factors.L_RXtRX is not None:
        try:
            return _unscaled_covariance_from_factor(factors.L_RXtRX, p)
        except LinAlgError:
            pass  # Fall through to recomputation

    # L_RXtRX was None (β solved via lstsq) — try Cholesky on RXtRX
    try:
        L_RXtRX = cholesky(factors.RXtRX, lower=True)
        return _unscaled_covariance_from_factor(L_RXtRX, p)
    except LinAlgError:
        pass

    # Fallback: pseudoinverse, for the standard deviations only
    no_covariance = np.full((p, p), np.nan)
    try:
        RXtRX_inv = np.linalg.pinv(factors.RXtRX)
        return no_covariance, np.sqrt(np.maximum(np.diag(RXtRX_inv), 0.0))
    except Exception:
        return no_covariance, np.full(p, np.nan)


def compute_stdev_unscaled_lmm(
    factors: CholeskyFactors,
    p: int,
) -> np.ndarray:
    """
    Compute stdev_unscaled for LMM from pre-computed Cholesky factors.

    For LMMs, the covariance of beta is:
        Cov(β) = σ² * (RXtRX)^{-1}
    where RXtRX = X'WX - RZX'RZX is the downdated cross-product.

    Returns:
        stdev_unscaled = sqrt(diag((RXtRX)^{-1}))

    Parameters
    ----------
    factors : CholeskyFactors
        Pre-computed Cholesky factors from profile_loglik
    p : int
        Number of fixed effects

    Returns
    -------
    stdev_unscaled : np.ndarray (p,)
        sqrt(diag(inv(RXtRX))), or NaN if computation fails
    """
    _cov_unscaled, stdev_unscaled = compute_cov_unscaled_lmm(factors, p)
    return stdev_unscaled


def rdf_from_matrices(A: np.ndarray, B: np.ndarray) -> float:
    """
    Compute residual degrees of freedom from hat matrix factors.

    Given H = A'A + B'B where A and B are low rank, compute:
        rdf = n - 2*tr(H) + tr(H²)

    in O(qn + pn) instead of O(n²) by using eigendecomposition.

    This matches variancePartition::rdf_from_matrices() exactly.

    Parameters
    ----------
    A : np.ndarray (q, n)
        First factor matrix (CL from LMM)
    B : np.ndarray (p, n)
        Second factor matrix (CR from LMM)

    Returns
    -------
    rdf : float
        Residual degrees of freedom: n - 2*tr(H) + tr(H²)

    Notes
    -----
    Mathematical derivation:

    H = A'A + B'B  (n × n hat matrix)

    tr(H) = tr(A'A) + tr(B'B) = ||A||²_F + ||B||²_F

    tr(H²) = tr((A'A + B'B)²)
           = tr(A'A A'A) + 2*tr(A'A B'B) + tr(B'B B'B)

    Using cyclic property of trace:
    - tr(A'A A'A) = tr(AA' AA') = ||AA'||²_F = Σ(λ_i)² where λ_i are eigenvalues of AA'
    - tr(B'B B'B) = Σ(μ_j)² where μ_j are eigenvalues of BB'
    - tr(A'A B'B) = tr(BA' AB') = ||BA'||²_F

    Since eigenvalues of AA' equal squared singular values of A:
    - Σ(λ_i)² = Σ(σ_i⁴) where σ_i are singular values of A

    Algorithm (from R):
    1. Compute eigendecomposition of AA' → eigenvalues λ_i, eigenvectors U
    2. s_a² = λ_i (eigenvalues = squared singular values)
    3. Compute eigenvalues of BB' → μ_j
    4. s_b² = μ_j
    5. G = BA' @ U (orthogonal transformation preserves Frobenius norm)
    6. ||BA'||²_F = ||G||²_F = sum(G²)
    7. tr(H²) = sum(s_a⁴) + 2*sum(G²) + sum(s_b⁴)

    Reference: variancePartition R/rdf_functions.R::rdf_from_matrices
    """
    # Get dimensions
    q, n = A.shape
    p, n_check = B.shape

    if n != n_check:
        raise ValueError(f"A and B must have same number of columns: {n} != {n_check}")

    # Handle edge case: empty matrices
    if q == 0 and p == 0:
        return float(n)

    # Tolerance for numerical stability
    tol = 1e-12

    # =========================================================================
    # Eigendecomposition of AA' (q × q)
    # =========================================================================
    if q > 0:
        AAt = A @ A.T
        try:
            eigvals_A, U = np.linalg.eigh(AAt)
        except np.linalg.LinAlgError:
            # Fallback to SVD if eigendecomposition fails
            U, s, _ = np.linalg.svd(A, full_matrices=False)
            eigvals_A = s**2

        # Floor negative eigenvalues (numerical noise)
        eigvals_A = np.maximum(eigvals_A, 0.0)

        # Filter out tiny eigenvalues for stability
        valid_A = eigvals_A > tol
        eigvals_A_valid = eigvals_A[valid_A]
        U_valid = U[:, valid_A]

        # s_a² = eigenvalues of AA' (= squared singular values of A)
        s_a_sq = eigvals_A_valid
    else:
        s_a_sq = np.array([])
        U_valid = np.zeros((0, 0))

    # =========================================================================
    # Eigendecomposition of BB' (p × p) - values only
    # =========================================================================
    if p > 0:
        BBt = B @ B.T
        try:
            eigvals_B = np.linalg.eigvalsh(BBt)
        except np.linalg.LinAlgError:
            # Fallback to SVD
            s = np.linalg.svd(B, compute_uv=False)
            eigvals_B = s**2

        # Floor negative eigenvalues
        eigvals_B = np.maximum(eigvals_B, 0.0)

        # s_b² = eigenvalues of BB'
        s_b_sq = eigvals_B
    else:
        s_b_sq = np.array([])

    # =========================================================================
    # Cross-term: ||BA'||²_F = ||BA' @ U||²_F (U is orthogonal)
    # =========================================================================
    if q > 0 and p > 0 and U_valid.shape[1] > 0:
        # G = B @ A' @ U_valid
        G = B @ A.T @ U_valid
        cross_term = np.sum(G**2)
    else:
        cross_term = 0.0

    # =========================================================================
    # Compute rdf = n - 2*tr(H) + tr(H²)
    # =========================================================================

    # tr(H) = ||A||²_F + ||B||²_F = sum(s_a²) + sum(s_b²)
    tr_H = np.sum(s_a_sq) + np.sum(s_b_sq)

    # tr(H²) = sum(s_a⁴) + 2*||BA'||²_F + sum(s_b⁴)
    tr_H_sq = np.sum(s_a_sq**2) + 2.0 * cross_term + np.sum(s_b_sq**2)

    rdf = n - 2.0 * tr_H + tr_H_sq

    return float(rdf)


def compute_rdf(
    theta: np.ndarray,
    factors: CholeskyFactors,
    precomputed: dict,
    block_sizes: list[int],
    n: int,
    p: int,
) -> float:
    """
    Compute trace-based residual degrees of freedom for eBayes shrinkage.

    This computes the approximate residual df for a linear mixed model,
    matching variancePartition::rdf.merMod().

    For a linear model, rdf = n - p exactly.
    For a mixed model, rdf accounts for df "consumed" by random effects.

    Parameters
    ----------
    theta : np.ndarray (k,)
        Variance component ratios (σ_u / σ_e) at optimal values
    factors : CholeskyFactors
        Pre-computed L, RZX, RXtRX, L_RXtRX from profile_loglik
    precomputed : Dict
        Precomputed products (must include ZtSqrtW, XtSqrtW)
    block_sizes : List[int]
        Number of levels per random effect term
    n : int
        Number of observations
    p : int
        Number of fixed effects

    Returns
    -------
    rdf : float
        Residual degrees of freedom, capped at n - p (classical df)

    Notes
    -----
    The hat matrix for a weighted LMM is H = CL'CL + CR'CR where:

        CL = L⁻¹ @ Λ' @ Z' @ diag(√W)
        CR = RX⁻ᵀ @ (X' @ diag(√W) - RZX' @ CL)

    where L, RZX come from CholeskyFactors, and ZtSqrtW, XtSqrtW
    from precomputed.

    The residual df is: rdf = n - 2*tr(H) + tr(H²)
    This is computed efficiently using rdf_from_matrices(CL, CR).

    Reference: variancePartition R/rdf_functions.R::rdf.merMod
    """
    k = len(block_sizes)
    q_total = sum(block_sizes)

    # Classical df as upper bound
    classical_df = float(n - p)

    # Handle edge cases
    if k == 0 or q_total == 0:
        return max(classical_df, 0.0)

    theta = np.atleast_1d(theta).astype(np.float64)

    if len(theta) != k:
        raise ValueError(f"theta length ({len(theta)}) must match number of RE terms ({k})")

    # Floor theta for numerical stability
    theta = np.maximum(theta, _PARAM_FLOOR)

    # If all theta effectively zero, this is not a mixed model — return classical df
    if np.all(theta < _THETA_EFFECTIVELY_ZERO):
        return max(classical_df, 0.0)

    # =========================================================================
    # Extract precomputed ZtSqrtW and XtSqrtW
    # =========================================================================
    ZtSqrtW = precomputed["ZtSqrtW"]  # (q_total, n)
    XtSqrtW = precomputed["XtSqrtW"]  # (p, n)

    # =========================================================================
    # Compute Λ'Z'√W using block scaling (theta-dependent, can't cache)
    # =========================================================================
    LambdatZtSqrtW = _lambda_scale_rows(ZtSqrtW, theta, block_sizes)

    # =========================================================================
    # CL = L⁻¹ @ Λ' @ Z' @ diag(√W)  — reuse L from factors
    # =========================================================================
    try:
        CL = solve_triangular(factors.L, LambdatZtSqrtW, lower=True)  # (q_total, n)
    except LinAlgError:
        return max(classical_df, 0.0)

    # =========================================================================
    # CR = L_RXtRX⁻¹ @ (XtSqrtW - RZX' @ CL)  — reuse L_RXtRX, RZX
    # =========================================================================
    # Need L_RXtRX. Reuse from factors if available, else compute.
    L_RXtRX = factors.L_RXtRX
    if L_RXtRX is None:
        try:
            L_RXtRX = cholesky(factors.RXtRX, lower=True)
        except LinAlgError:
            # Downdating can produce near-singular RXtRX due to
            # floating-point cancellation — expected numerical behavior
            try:
                warnings.warn(
                    "Downdated cross-product (RXtRX) required ridge stabilization "
                    "for Cholesky factorization in residual df computation.",
                    stacklevel=2,
                )
                L_RXtRX = cholesky(factors.RXtRX + np.eye(p) * _CHOLESKY_REG, lower=True)
            except LinAlgError:
                return max(classical_df, 0.0)

    temp = XtSqrtW - factors.RZX.T @ CL  # (p, n)

    try:
        CR = solve_triangular(L_RXtRX, temp, lower=True)  # (p, n)
    except LinAlgError:
        return max(classical_df, 0.0)

    # =========================================================================
    # Compute rdf using efficient trace formula
    # =========================================================================
    rdf = rdf_from_matrices(CL, CR)

    # Cap at classical df (should never exceed, but numerical stability)
    rdf = min(rdf, classical_df)

    # Floor at 0 (shouldn't happen, but safety)
    rdf = max(rdf, 0.0)

    return rdf


# =============================================================================
# Starting Value Computation
# =============================================================================


def compute_starting_theta(
    y: np.ndarray,
    Z: np.ndarray,
    block_sizes: list[int],
    X: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute initial theta values using method of moments.

    Parameters
    ----------
    y : np.ndarray (n,)
        Response vector
    Z : np.ndarray (n, q_total)
        Random effects indicator matrix
    block_sizes : List[int]
        Number of groups per RE term
    X : np.ndarray, optional
        Fixed effects design matrix (for residual computation)

    Returns
    -------
    theta_init : np.ndarray (k,)
        Initial theta values, one per RE term
    """
    n = len(y)
    k = len(block_sizes)

    # Compute residuals from fixed effects if X provided
    if X is not None:
        try:
            beta_ols, _, _, _ = lstsq(X, y, rcond=None)
            resid = y - X @ beta_ols
        except (LinAlgError, ValueError):
            resid = y - y.mean()
    else:
        resid = y - y.mean()

    theta_init = np.zeros(k)
    ones_n = np.ones(n)

    col = 0
    for i in range(k):
        q_i = block_sizes[i]
        Z_block = Z[:, col : col + q_i]
        col += q_i

        n_groups = q_i

        if n_groups <= 1:
            theta_init[i] = 0.1
            continue

        # Group sums and sizes via Z columns
        group_sums = Z_block.T @ resid  # (q_i,)
        group_sizes = Z_block.T @ ones_n  # (q_i,)

        # Between-group variance
        group_means = group_sums / np.maximum(group_sizes, 1)
        overall_mean = resid.mean()

        var_between = np.sum(group_sizes * (group_means - overall_mean) ** 2) / (n_groups - 1)

        # Within-group variance via residual from group means
        fitted_group = Z_block @ group_means
        var_within = np.sum((resid - fitted_group) ** 2) / max(n - n_groups, 1)

        # Estimate variance component
        avg_group_size = n / n_groups
        sigma_u_sq = max(0, (var_between - var_within) / avg_group_size)
        sigma_e_sq = max(var_within, _INIT_VARIANCE_FLOOR)

        # theta = sigma_u / sigma_e
        theta_init[i] = np.sqrt(sigma_u_sq / sigma_e_sq) if sigma_e_sq > 0 else 0.5
        theta_init[i] = np.clip(theta_init[i], 0.01, 10.0)

    return theta_init


# =============================================================================
# Deviance Surface Evaluation (for diagnostics)
# =============================================================================


def evaluate_deviance_surface_1d(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    weights: np.ndarray,
    block_sizes: list[int],
    precomputed: dict,
    theta_range: tuple[float, float] = (0.0, 5.0),
    n_points: int = 100,
    reml: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Evaluate deviance over a 1D grid of theta values (for k=1).

    ``reml`` chooses the criterion: restricted maximum likelihood (True, the
    default) or maximum likelihood (False). Pass the estimator of the fit
    the surface is drawn for.

    Returns
    -------
    thetas : np.ndarray (n_points,)
    deviances : np.ndarray (n_points,)
    grid_min : float - theta at minimum deviance
    """
    thetas = np.linspace(theta_range[0], theta_range[1], n_points)

    deviances = np.array(
        [
            profile_loglik(
                np.array([theta]), y, X, Z, weights, block_sizes, reml=reml, precomputed=precomputed
            ).deviance
            for theta in thetas
        ]
    )

    grid_min = thetas[np.argmin(deviances)]

    return thetas, deviances, grid_min


# =============================================================================
# Satterthwaite Degrees of Freedom
# =============================================================================
# Consolidated from satterthwaite.py (Phase 2.4). These functions implement the
# lmerTest Satterthwaite approximation for denominator df in mixed models:
#   1. Parametrize on varpar = (θ₁,...,θₖ, σ)
#   2. Compute Hessian of deviance w.r.t. varpar via central finite differences
#   3. Invert: Cov(varpar) = 2 × H⁻¹
#   4. Delta method: Var(Var(β̂ⱼ)) = ∇ᵥₐᵣₚₐᵣ[Var(β̂ⱼ)]' × Cov(varpar) × ∇
#   5. Satterthwaite: df_j = 2 × Var(β̂ⱼ)² / Var(Var(β̂ⱼ))


def _deviance_at_varpar(
    varpar: np.ndarray,
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    weights: np.ndarray,
    block_sizes: list[int],
    reml: bool,
    precomputed: dict,
    cholesky_tuple: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    cache: _SolveCache | None = None,
) -> float:
    """
    Compute deviance at given varpar = (theta, sigma) WITHOUT profiling sigma.

    This is the key difference from profile_loglik: we use the provided sigma
    instead of computing σ² = pwrss / df. Matches lmerTest's devfun_vp().

    Shares the core LMM solve with profile_loglik via _lmm_core_solve.

    Note: The weight correction term (-sum_log_weights) is intentionally omitted.
    It is a constant that does not depend on varpar, so it cancels in the
    Hessian (second derivatives) and gradient (first differences) and has no
    effect on Satterthwaite df. Omitting it means f0 disagrees with
    profile_loglik's deviance by this constant — harmless for computation.

    Parameters
    ----------
    cholesky_tuple : optional (L, RZX, RXtRX)
        Pre-computed Cholesky factors at this varpar. When provided,
        skips _compute_cholesky_factors. Use for the optimal varpar
        where factors are already available from profile_loglik.
    cache : _SolveCache, optional
        The solves of this feature by theta. When given, and no
        cholesky_tuple is, the solve at this theta is taken from it, so a
        point that differs from an earlier one in sigma alone costs no
        factorization. The value is the same to the last bit.
    """
    n = len(y)
    p = X.shape[1]

    # Extract theta and sigma from varpar
    theta = varpar[:-1]
    sigma = varpar[-1]
    sigma_sq = sigma**2

    # Ensure positive
    theta = np.maximum(theta, _PARAM_FLOOR)
    sigma_sq = max(sigma_sq, _PARAM_FLOOR**2)

    # Core solve (shared with profile_loglik). Only theta enters it.
    if cache is not None and cholesky_tuple is None:
        log_det_L, log_det_RXtRX, pwrss = cache.deviance_terms(theta)
    else:
        core = _lmm_core_solve(
            theta, y, X, Z, block_sizes, precomputed, cholesky_tuple=cholesky_tuple
        )
        log_det_L, log_det_RXtRX, pwrss = core.log_det_L, core.log_det_RXtRX, core.pwrss

    # Degrees of freedom
    degFree = (n - p) if reml else n

    # Deviance WITHOUT profiling sigma (uses provided σ² instead of pwrss/df)
    if reml:
        deviance = (
            2 * log_det_L
            + log_det_RXtRX
            + degFree * np.log(2 * np.pi * sigma_sq)
            + pwrss / sigma_sq
        )
    else:
        deviance = 2 * log_det_L + degFree * np.log(2 * np.pi * sigma_sq) + pwrss / sigma_sq

    return deviance


def _unscaled_coefficient_covariance(RXtRX: np.ndarray) -> np.ndarray:
    """
    The inverse of RXtRX: the coefficient covariance divided by sigma squared.

    Each diagonal entry is formed as it was when one coefficient was taken at
    a time, from the solve for that coefficient alone, so that it has the
    same value to the last bit. A matrix of NaN if RXtRX cannot be inverted.
    """
    p = RXtRX.shape[0]
    try:
        L_RXtRX = cholesky(RXtRX, lower=True)
        columns = np.zeros((p, p))
        diagonal = np.zeros(p)
        for j in range(p):
            # Solve L_RXtRX @ x = e_j; entry (j, j) of the inverse is ||x||²
            e_j = np.zeros(p)
            e_j[j] = 1.0
            x = solve_triangular(L_RXtRX, e_j, lower=True)
            columns[:, j] = x
            diagonal[j] = np.sum(x**2)
        unscaled = columns.T @ columns
        unscaled[np.diag_indices(p)] = diagonal
        return unscaled
    except LinAlgError:
        # Fallback to pseudoinverse
        try:
            return np.linalg.pinv(RXtRX)
        except (LinAlgError, np.linalg.LinAlgError):
            return np.full((p, p), np.nan)


class _SolveCache:
    """
    The solves of one feature, by theta, for the Satterthwaite calculation.

    The Hessian of the deviance and the gradient of the coefficient
    covariance are finite differences over varpar = (theta, sigma). What
    costs time at a point is the factorization, and that depends on theta
    alone: the deviance takes sigma through two terms in closed form, and
    the coefficient covariance through a factor of sigma squared. A point
    that differs from one already solved in sigma alone is therefore served
    from here. Nothing is approximated: a value taken from the cache is the
    value the solve gives.

    One cache serves one feature in one call and is then dropped.
    """

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        Z: np.ndarray,
        block_sizes: list[int],
        precomputed: dict,
    ):
        self._y = y
        self._X = X
        self._Z = Z
        self._block_sizes = block_sizes
        self._precomputed = precomputed
        self._factors: dict[bytes, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._deviance_terms: dict[bytes, tuple[float, float, float]] = {}
        self._unscaled_covariance: dict[bytes, np.ndarray] = {}

    @staticmethod
    def _key(theta: np.ndarray) -> bytes:
        return np.ascontiguousarray(theta, dtype=np.float64).tobytes()

    def _factors_at(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = self._key(theta)
        if key not in self._factors:
            self._factors[key] = _compute_cholesky_factors(
                theta, self._block_sizes, self._precomputed
            )
        return self._factors[key]

    def deviance_terms(self, theta: np.ndarray) -> tuple[float, float, float]:
        """log|L|, log|RXtRX| and the penalized residual sum of squares at theta."""
        key = self._key(theta)
        if key not in self._deviance_terms:
            core = _lmm_core_solve(
                theta,
                self._y,
                self._X,
                self._Z,
                self._block_sizes,
                self._precomputed,
                cholesky_tuple=self._factors_at(theta),
            )
            self._deviance_terms[key] = (core.log_det_L, core.log_det_RXtRX, core.pwrss)
        return self._deviance_terms[key]

    def unscaled_covariance(self, theta: np.ndarray) -> np.ndarray:
        """The coefficient covariance at theta, divided by sigma squared."""
        key = self._key(theta)
        if key not in self._unscaled_covariance:
            _L, _RZX, RXtRX = self._factors_at(theta)
            self._unscaled_covariance[key] = _unscaled_coefficient_covariance(RXtRX)
        return self._unscaled_covariance[key]


def _coefficient_covariance_at_varpar(
    varpar: np.ndarray,
    cache: _SolveCache,
    cholesky_tuple: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """
    The covariance matrix of the coefficients at varpar = (theta, sigma).

    V = σ² × RXtRX⁻¹, with RXtRX the downdated cross-product at theta. For
    any number of variance parameters; sigma is the last.

    Parameters
    ----------
    cache : _SolveCache
        The solves of this feature by theta.
    cholesky_tuple : optional (L, RZX, RXtRX)
        Pre-computed Cholesky factors at this varpar. When provided they are
        used and the cache is not. Use for the optimal varpar where factors
        are already available from profile_loglik.

    Returns
    -------
    np.ndarray (p, p)
        NaN in every entry if RXtRX cannot be inverted.
    """
    theta = varpar[:-1]
    sigma_sq = varpar[-1] ** 2

    if cholesky_tuple is not None:
        _L, _RZX, RXtRX = cholesky_tuple
        unscaled = _unscaled_coefficient_covariance(RXtRX)
    else:
        unscaled = cache.unscaled_covariance(theta)

    return sigma_sq * unscaled


# Richardson extrapolation, with the settings of numDeriv 2016.8-1.1, which
# lmerTest uses for the Satterthwaite degrees of freedom. A derivative is taken
# by central differences at _RICHARDSON_ROUNDS step sizes, each half the last,
# and the estimates are combined so that their leading error terms cancel.
_RICHARDSON_ROUNDS = 4
# First step, as a fraction of the parameter: numDeriv::hessian uses 0.1 and
# numDeriv::jacobian 1e-4.
_HESSIAN_STEP_FRACTION = 0.1
_GRADIENT_STEP_FRACTION = 1e-4
# A parameter smaller than this has `eps` added to its first step, so that a
# parameter of zero still gets one. numDeriv's zero.tol, about 1.78e-5.
_STEP_ZERO_TOL = float(np.sqrt(np.finfo(np.float64).eps / 7e-7))
# numDeriv's eps: what is added to the first step of a parameter at or near
# zero. The default of fit_lmm(satterthwaite_eps=), and what fit_gene() uses
# for a Satterthwaite fall-back when no other value was passed through it.
_SATTERTHWAITE_EPS = 1e-4


def _richardson_first_steps(varpar: np.ndarray, fraction: float, eps: float) -> np.ndarray:
    """First step for each parameter: |fraction * x| + eps * (|x| < zero.tol)."""
    magnitude = np.abs(varpar)
    return fraction * magnitude + eps * (magnitude < _STEP_ZERO_TOL)


def _richardson_extrapolate(estimates: np.ndarray) -> float | np.ndarray:
    """
    Combine difference estimates taken at steps h, h/2, h/4, ... into one.

    Each pass removes the next even power of h from the error:
    a[k] <- (4^m a[k+1] - a[k]) / (4^m - 1), for m = 1, 2, ...

    The estimates run along the first axis. Given one number per step the
    result is a number; given an array per step, an array, each entry
    extrapolated on its own.
    """
    a = np.array(estimates, dtype=np.float64, copy=True)
    for order in range(1, len(a)):
        factor = 4.0**order
        a = (factor * a[1:] - a[:-1]) / (factor - 1.0)
    return float(a[0]) if a.ndim == 1 else a[0]


def _reflect_theta(varpar: np.ndarray) -> np.ndarray:
    """
    Return a copy of varpar = (theta, sigma) with each theta at its absolute value.

    The finite differences of the Satterthwaite calculation need the deviance
    and the coefficient variances one step below each parameter. For a theta
    within a step of zero that point is below zero. The value there is known:
    with one theta per random effect, as here, both quantities depend on each
    theta only through its square, so the value at -t is the value at t. The
    point is therefore evaluated at its mirror point. dreampy 0.1.2 moved it
    to the floor instead, which made the difference one-sided and the degrees
    of freedom too low where the deviance is nearly flat in that theta.

    Sigma, the last entry, is left as it is. A theta that is not below zero
    is returned unchanged, so a point with no theta below zero is evaluated
    exactly as before.

    This holds for random intercepts. The off-diagonal parameters of a random
    slope are not even in this sense and would need their own treatment.
    """
    reflected = np.array(varpar, dtype=np.float64, copy=True)
    reflected[:-1] = np.abs(reflected[:-1])
    return reflected


# lmerTest's limit on an eigenvalue of the Hessian. A direction whose
# eigenvalue is not above it is left out of the inverse. Absolute, as R's.
_HESSIAN_EIGENVALUE_LIMIT = 1e-8


def _inverse_of_positive_part(hessian: np.ndarray) -> np.ndarray:
    """
    Invert a symmetric Hessian over the directions with a positive eigenvalue.

    Follows lmerTest:
        eig_h <- eigen(h, symmetric=TRUE)
        pos <- eig_h$values > tol                       # tol = 1e-8
        h_inv <- with(eig_h, vectors[, pos] %*% diag(1/values[pos]) %*% t(vectors[, pos]))

    A Hessian with every eigenvalue above the limit gets its ordinary inverse,
    up to rounding. A direction whose eigenvalue is negative, zero or at most
    the limit contributes nothing; the direct inverse would let it contribute
    a negative or a very large term. With no eigenvalue above the limit the
    inverse is zero.

    The lower triangle is read, as R's eigen(symmetric=TRUE) reads it. The
    input is not changed.

    Raises
    ------
    ValueError
        If the Hessian has a value that is not finite. The decomposition
        would return missing values for it without raising.
    """
    hessian = np.asarray(hessian, dtype=np.float64)
    if not np.all(np.isfinite(hessian)):
        raise ValueError("Hessian has a value that is not finite")

    values, vectors = np.linalg.eigh(hessian)
    keep = values > _HESSIAN_EIGENVALUE_LIMIT
    kept = vectors[:, keep]
    return (kept / values[keep]) @ kept.T


def _count_doubtful_eigenvalues(hessian: np.ndarray) -> tuple[int, int]:
    """
    Count the eigenvalues of a symmetric Hessian that its inverse leaves out.

    Returns (negative, near_zero): the eigenvalues below minus the limit of
    1e-8, and those from minus the limit to the limit, both ends included.
    lmerTest warns of the first as negative eigenvalues and of the second as
    eigenvalues close to zero. Together they are the directions that
    _inverse_of_positive_part leaves out, which keeps an eigenvalue only
    above the limit. lmerTest's own two tests are strict on both sides and so
    count an eigenvalue exactly at the limit under neither heading.

    Raises
    ------
    ValueError
        If the Hessian has a value that is not finite.
    """
    hessian = np.asarray(hessian, dtype=np.float64)
    if not np.all(np.isfinite(hessian)):
        raise ValueError("Hessian has a value that is not finite")

    values = np.linalg.eigvalsh(hessian)
    negative = int(np.sum(values < -_HESSIAN_EIGENVALUE_LIMIT))
    near_zero = int(np.sum(np.abs(values) <= _HESSIAN_EIGENVALUE_LIMIT))
    return negative, near_zero


def _evaluation_point(varpar: np.ndarray) -> np.ndarray:
    """
    The point at which a perturbed varpar is evaluated: a theta below zero at
    its mirror point (_reflect_theta), and then the floor, which only a sigma
    below it or a theta of exactly zero can still meet.
    """
    return np.maximum(_reflect_theta(varpar), _PARAM_FLOOR)


def _hessian_of_deviance(
    varpar: np.ndarray,
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    weights: np.ndarray,
    block_sizes: list[int],
    reml: bool,
    precomputed: dict,
    eps: float = 1e-4,
    cholesky_tuple_opt: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    cache: _SolveCache | None = None,
) -> np.ndarray:
    """
    The Hessian of the deviance in varpar, by finite differences.

    Follows lmerTest:
        h <- numDeriv::hessian(func=devfun_vp, x=varpar_opt, ...)

    The Hessian is taken as numDeriv::hessian takes it, by Richardson
    extrapolation. For each parameter the second difference is formed at four
    steps, the first 0.1 times the parameter (plus eps for a parameter below
    about 1.78e-5) and each half the last, and extrapolated. An off-diagonal
    entry uses two points per step, both parameters moved up and both moved
    down, and the extrapolated diagonal entries:

        (f(x + h_i + h_j) - 2 f(x) + f(x - h_i - h_j)
            - H_ii h_i^2 - H_jj h_j^2) / (2 h_i h_j)

    A perturbed point with a theta below zero is evaluated at its mirror point
    (_evaluation_point). lme4's deviance is even in theta, so that is the
    value numDeriv gets there. 1 + 4 m (m + 1) evaluations for m parameters.

    The evaluations that move sigma, alone or with a theta, are at a theta
    that another evaluation has already solved, because a pair is moved by
    the steps of its two diagonal entries. With the solves kept by theta
    (_SolveCache) the Hessian therefore costs 1 + 8 k + 4 k (k - 1)
    factorizations for k random effects, and fewer where a theta is zero
    and mirrored points coincide.

    What is done with it is the caller's: the Satterthwaite calculation
    inverts it over its eigenvalues above 1e-8 (_inverse_of_positive_part)
    and counts the eigenvalues that leaves out.

    Parameters
    ----------
    eps : float
        numDeriv's eps: the amount added to the first step of a parameter
        that is at or near zero. Not a relative step.
    cholesky_tuple_opt : optional (L, RZX, RXtRX)
        Pre-computed Cholesky factors at the optimal varpar. Used only for
        the f0 (center point) deviance evaluation. Perturbed-point
        evaluations compute their own factors since theta/sigma differ.
    cache : _SolveCache, optional
        The solves of this feature by theta, shared with the gradient of
        the coefficient covariance. One is made here if none is given.
    """
    m = len(varpar)  # k+1
    if cache is None:
        cache = _SolveCache(y, X, Z, block_sizes, precomputed)

    def deviance(vp, cholesky_tuple=None):
        return _deviance_at_varpar(
            _evaluation_point(vp),
            y,
            X,
            Z,
            weights,
            block_sizes,
            reml,
            precomputed,
            cholesky_tuple=cholesky_tuple,
            cache=cache,
        )

    # f0 at the optimal point reuses pre-computed Cholesky factors
    f0 = deviance(varpar, cholesky_tuple=cholesky_tuple_opt)
    first_steps = _richardson_first_steps(varpar, _HESSIAN_STEP_FRACTION, eps)
    unit = np.eye(m)
    hessian = np.zeros((m, m))

    # Diagonal: second differences at halving steps, extrapolated
    for i in range(m):
        h = first_steps[i]
        estimates = np.zeros(_RICHARDSON_ROUNDS)
        for k in range(_RICHARDSON_ROUNDS):
            f_plus = deviance(varpar + h * unit[i])
            f_minus = deviance(varpar - h * unit[i])
            estimates[k] = (f_plus - 2.0 * f0 + f_minus) / (h * h)
            h = h / 2.0
        hessian[i, i] = _richardson_extrapolate(estimates)

    # Off-diagonal: both parameters up, both down, and the diagonal entries
    for i in range(m):
        for j in range(i):
            hi = first_steps[i]
            hj = first_steps[j]
            estimates = np.zeros(_RICHARDSON_ROUNDS)
            for k in range(_RICHARDSON_ROUNDS):
                step = hi * unit[i] + hj * unit[j]
                f_plus = deviance(varpar + step)
                f_minus = deviance(varpar - step)
                estimates[k] = (
                    f_plus - 2.0 * f0 + f_minus - hessian[i, i] * hi * hi - hessian[j, j] * hj * hj
                ) / (2.0 * hi * hj)
                hi = hi / 2.0
                hj = hj / 2.0
            hessian[i, j] = _richardson_extrapolate(estimates)
            hessian[j, i] = hessian[i, j]

    return hessian


def _gradient_of_coefficient_covariance(
    varpar: np.ndarray,
    cache: _SolveCache,
    eps: float = 1e-4,
) -> np.ndarray:
    """
    The derivative of the coefficient covariance in each entry of varpar.

    Taken once for a feature, for the whole matrix, as numDeriv::jacobian
    takes it, by Richardson extrapolation: the central difference at four
    steps, the first 1e-4 times the parameter (plus eps for a parameter below
    about 1.78e-5) and each half the last, extrapolated, each entry of the
    matrix on its own. A point with a theta below zero is evaluated at its
    mirror point (_evaluation_point), so the derivative in a theta of exactly
    zero is exactly zero, as it is for a function that is even in that theta.

    8 evaluations per parameter, whatever the number of coefficients. Those
    for sigma are at the theta of the centre point and cost one
    factorization between them, or none if the cache already holds it.

    Parameters
    ----------
    cache : _SolveCache
        The solves of this feature by theta.
    eps : float
        numDeriv's eps: the amount added to the first step of a parameter
        that is at or near zero. Not a relative step.

    Returns
    -------
    np.ndarray (m, p, p)
        Entry i is the derivative of the covariance in parameter i.
    """
    m = len(varpar)
    first_steps = _richardson_first_steps(varpar, _GRADIENT_STEP_FRACTION, eps)
    unit = np.eye(m)

    def covariance(vp):
        return _coefficient_covariance_at_varpar(_evaluation_point(vp), cache)

    gradient = []
    for i in range(m):
        h = first_steps[i]
        estimates = []
        for _k in range(_RICHARDSON_ROUNDS):
            cov_plus = covariance(varpar + h * unit[i])
            cov_minus = covariance(varpar - h * unit[i])
            estimates.append((cov_plus - cov_minus) / (2.0 * h))
            h = h / 2.0
        gradient.append(_richardson_extrapolate(np.array(estimates)))

    return np.array(gradient)


def compute_satterthwaite_df_from_matrices(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    weights: np.ndarray,
    block_sizes: list[int],
    theta: np.ndarray,
    sigma: float,
    reml: bool = True,
    eps: float = 1e-4,
    precomputed: dict | None = None,
    cholesky_factors=None,
    hypotheses: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute Satterthwaite df from pre-built matrices.

    Without hypotheses, one value for each coefficient. With hypotheses, a
    (r, p) array or one row of p weights on the coefficients, one value for
    each row: the degrees of freedom of that linear combination, which is how
    a contrast is tested. A row with one weight of 1 gives the value of its
    coefficient.

    The count of doubtful eigenvalues of the Hessian, which fit_lmm() keeps
    in the record of a fit, is not returned here.

    For each coefficient, df = 2 V^2 / (g' A g): V is the variance of the
    coefficient, g its gradient in the variance parameters (each theta, then
    sigma), and A twice the inverse of the Hessian of the deviance in those
    parameters. Both are taken numerically, as lmerTest takes them with
    numDeriv: by Richardson extrapolation of central differences at four
    step sizes. dreampy 0.1.2 used one central difference with a step of
    1e-4, which agreed with lmerTest to about 1e-6 for most features and
    was up to 0.8% away where the deviance is nearly flat.

    Where a theta is within a step of zero the point below it is evaluated
    at its mirror point, so a random effect whose theta is zero has no part
    in the result, and a fit with every theta at zero and sigma at its
    residual value has n - p degrees of freedom under REML. dreampy 0.1.2
    was low in such fits, most where the deviance is nearly flat in the
    theta at zero.

    The ratio has no units: a covariate or a response in other units gives
    the same degrees of freedom, where the Hessian is positive definite. It
    is limited to between 1 and n - p. A coefficient whose g' A g is exactly
    zero has n - p. One whose g' A g is not finite, or is negative, has NaN,
    and a warning says how many there are; dreampy 0.1.2 returned
    n - p for these, and for any g' A g at or below 1e-15, which depended on
    the units of the data.

    Parameters
    ----------
    y : np.ndarray (n,)
        Response vector
    X : np.ndarray (n, p)
        Fixed effects design matrix
    Z : np.ndarray (n, q_total)
        Random effects design matrix
    weights : np.ndarray (n,)
        Observation weights
    block_sizes : List[int]
        Number of levels per RE term
    theta : np.ndarray (k,)
        Optimal theta values (sigma_u / sigma_e for each RE term). A value
        below 1e-10, a negative one included, is treated as zero.
    sigma : float
        Optimal residual standard deviation (sigma_e)
    reml : bool
        The estimator of the fit that ``theta`` and ``sigma`` come from:
        restricted maximum likelihood (True, the default) or maximum
        likelihood (False). It must match that fit. The arrays cannot show
        which estimator produced them, so variance parameters of a maximum
        likelihood fit passed without ``reml=False`` give degrees of freedom
        for the wrong criterion, and nothing warns.
    eps : float
        The amount added to the first step of a parameter that is at or
        near zero (below about 1.78e-5), as numDeriv's eps. The steps of
        the other parameters are fractions of the parameter and are not
        set by this. Until 0.1.2 this was the relative step of every
        parameter.
    precomputed : dict, optional
        Pre-computed weighted products from precompute_weighted_products().
        When provided, skips redundant recomputation. Must contain at
        minimum: XtWX, XtWy, ZtWX, ZtWy, ZtWZ, sqrtW, sum_log_weights.
    cholesky_factors : CholeskyFactors, optional
        Pre-computed Cholesky factors at optimal theta from profile_loglik.
        When provided, eliminates redundant factorizations for evaluations
        at the optimal varpar (f0 in Hessian, Var(beta_j) for each j).
        Duck-typed: must have .L, .RZX, .RXtRX attributes.
    hypotheses : np.ndarray (r, p), optional
        One row for each linear combination of the coefficients to give
        degrees of freedom for, in place of the coefficients themselves. A
        row with a single 1 is that coefficient.

    Returns
    -------
    df : np.ndarray (p,), or (r,) with hypotheses
        Satterthwaite degrees of freedom for each fixed effect coefficient,
        or for each row of hypotheses.
        NaN for a coefficient whose variance is not finite or not positive,
        or whose g' A g is not finite or is negative, and for every
        coefficient when the Hessian cannot be used.
    """
    df, _negative, _near_zero, not_computed, _at_lower_limit = _satterthwaite_df_and_hessian_counts(
        y,
        X,
        Z,
        weights,
        block_sizes,
        theta,
        sigma,
        reml=reml,
        eps=eps,
        precomputed=precomputed,
        cholesky_factors=cholesky_factors,
        hypotheses=hypotheses,
    )
    if not_computed:
        warnings.warn(
            f"compute_satterthwaite_df_from_matrices: the Satterthwaite degrees of freedom of "
            f"{not_computed} of {_count(len(df), 'coefficient')} could not be computed, because "
            "the variance of the variance was not finite or was negative. They are NaN.",
            stacklevel=2,
        )
    return df


def _satterthwaite_df_and_hessian_counts(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    weights: np.ndarray,
    block_sizes: list[int],
    theta: np.ndarray,
    sigma: float,
    reml: bool,
    eps: float = 1e-4,
    precomputed: dict | None = None,
    cholesky_factors=None,
    hypotheses: np.ndarray | None = None,
) -> tuple[np.ndarray, int | None, int | None, int | None, int | None]:
    """
    The Satterthwaite degrees of freedom of each coefficient, or of each of
    the hypotheses given, with the count of doubtful eigenvalues of the
    Hessian behind them and the counts of rows without a ratio or held at
    the lower limit.

    For a hypothesis l, a row of weights on the coefficients,

        df = 2 (l' V l)^2 / (g' A g)

    with V the covariance matrix of the coefficients, g the gradient of
    l' V l in the variance parameters, and A twice the inverse of the
    Hessian of the deviance in them. V and its derivative are computed
    once for the feature, and each row is then two products. A row that
    picks one coefficient gives that coefficient's degrees of freedom.

    The other arguments are those of compute_satterthwaite_df_from_matrices(),
    which returns the first of the three for the coefficients. ``reml`` has
    no default here: every caller states the estimator of its fit.

    Parameters
    ----------
    hypotheses : np.ndarray (r, p) or (p,), optional
        One hypothesis in each row; one of p values is taken as one row.
        Each row is tested on its own. None, the default, is one row for
        each coefficient. A row with another number of values than there
        are coefficients raises ValueError.

    Returns
    -------
    df : np.ndarray (r,)
        One value for each row: the ratio, limited to between 1 and n - p,
        and n - p where g' A g is exactly zero. NaN for a row whose variance
        l' V l is not finite or not positive, which includes a row of
        zeros, and for a row whose g' A g is not finite or is negative.
    negative, near_zero : int or None
        See _count_doubtful_eigenvalues. None when the Hessian could not be
        computed or has a value that is not finite; df is then NaN.
    not_computed, at_lower_limit : int or None
        How many rows are NaN because g' A g is not finite or is negative,
        and how many had a ratio below 1 and are held at 1. None where the
        two before them are None.
    """
    n = len(y)
    p = X.shape[1]
    k = len(block_sizes)

    # Validate inputs
    theta = np.atleast_1d(theta).astype(np.float64)
    if len(theta) != k:
        raise ValueError(f"theta has {len(theta)} elements but block_sizes has {k} elements")

    # The hypotheses: one row for each coefficient unless rows are given.
    if hypotheses is None:
        rows = np.eye(p)
    else:
        rows = np.atleast_2d(np.asarray(hypotheses, dtype=np.float64))
        if rows.ndim != 2 or rows.shape[1] != p:
            raise ValueError(
                f"hypotheses has shape {np.shape(hypotheses)}; each row needs one value "
                f"for each of the {p} coefficients"
            )
    n_rows = rows.shape[0]

    # A fit never returns a theta below zero. One given here is taken as zero.
    # Without this the centre point, which is floored, and the perturbed
    # points, which are mirrored, would not belong together. dreampy 0.1.2
    # floored every point, which left the Hessian singular in that theta.
    # NaN stays NaN.
    theta = np.maximum(theta, 0.0)

    # Ensure weights are positive
    weights = np.maximum(weights, _WEIGHT_FLOOR)

    # Construct varpar = (theta, sigma)
    varpar = np.concatenate([theta, [sigma]])

    # Precompute weighted products — reuse from caller if available
    if precomputed is None:
        precomputed = precompute_weighted_products(y, X, Z, weights)

    # Build cholesky tuple from CholeskyFactors for optimal-point reuse.
    # Duck-typed: check for .L attribute rather than importing CholeskyFactors.
    cholesky_tuple_opt = None
    if cholesky_factors is not None and hasattr(cholesky_factors, "L"):
        cholesky_tuple_opt = (cholesky_factors.L, cholesky_factors.RZX, cholesky_factors.RXtRX)

    # The solves of this feature by theta, shared by the Hessian and the
    # gradient of the coefficient covariance.
    cache = _SolveCache(y, X, Z, block_sizes, precomputed)

    # Compute varpar covariance matrix
    # cholesky_tuple_opt is passed for the f0 (center point) evaluation.
    # Perturbed-point evaluations take their solves from the cache.
    try:
        hessian = _hessian_of_deviance(
            varpar,
            y,
            X,
            Z,
            weights,
            block_sizes,
            reml,
            precomputed,
            eps,
            cholesky_tuple_opt=cholesky_tuple_opt,
            cache=cache,
        )
        negative, near_zero = _count_doubtful_eigenvalues(hessian)
        varpar_vcov = 2.0 * _inverse_of_positive_part(hessian)
    except Exception as e:
        warnings.warn(f"Failed to compute varpar_vcov: {e}", stacklevel=2)
        return np.full(n_rows, np.nan), None, None, None, None

    # The covariance of the coefficients, reusing the factors at the optimal
    # point, and its derivative in each variance parameter: once per feature.
    covariance = _coefficient_covariance_at_varpar(varpar, cache, cholesky_tuple=cholesky_tuple_opt)
    covariance_gradient = None

    # Compute df for each hypothesis
    df = np.zeros(n_rows)
    not_computed = 0
    at_lower_limit = 0

    for r in range(n_rows):
        row = rows[r]

        # Variance of this hypothesis
        var_r = row @ covariance @ row

        if not np.isfinite(var_r) or var_r <= 0:
            df[r] = np.nan
            continue

        # Gradient of that variance w.r.t. varpar
        if covariance_gradient is None:
            covariance_gradient = _gradient_of_coefficient_covariance(varpar, cache, eps)
        grad_r = np.array([row @ derivative @ row for derivative in covariance_gradient])

        # Variance of variance estimate via delta method
        # Var(l' V l) approx= grad' @ varpar_vcov @ grad
        var_var_r = grad_r @ varpar_vcov @ grad_r

        # A variance of the variance that is not finite, or is negative, is
        # a failure of the calculation and not a number of degrees of freedom.
        if not np.isfinite(var_var_r) or var_var_r < 0:
            df[r] = np.nan
            not_computed += 1
            continue

        # The ratio. Its units cancel, so no limit is put on the denominator:
        # exactly zero is the limit of no uncertainty in the variance.
        if var_var_r == 0:
            df_r = np.inf
        else:
            with np.errstate(over="ignore"):
                df_r = 2 * var_r**2 / var_var_r

        # Lower and upper limits, applied to the ratio
        if df_r < 1.0:
            at_lower_limit += 1
        df[r] = min(max(df_r, 1.0), n - p)

    return df, negative, near_zero, not_computed, at_lower_limit


# =============================================================================
# Main Fitting Function
# =============================================================================


def _validate_boundary_check(boundary_check) -> None:
    """Raise ValueError unless boundary_check is one of the valid settings."""
    if not isinstance(boundary_check, str) or boundary_check not in _BOUNDARY_CHECKS:
        raise ValueError(
            f"Unknown boundary_check: {boundary_check!r}. Use 'step', 'two_start' or 'none'"
        )


def _validate_optimizer_settings(optimizer, maxiter, tol) -> None:
    """
    Raise unless the three optimiser settings can be used.

    optimizer is "bobyqa" or "lbfgsb" (ValueError). maxiter is a whole
    number (TypeError) of at least 1 (ValueError). tol is a real number
    (TypeError) that is finite and above zero (ValueError). A boolean is
    neither a whole number nor a real number here.
    """
    if not isinstance(optimizer, str) or optimizer not in _OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {optimizer!r}. Use 'bobyqa' or 'lbfgsb'")

    if isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer)):
        raise TypeError(f"maxiter must be a whole number, got {type(maxiter).__name__}")
    if maxiter < 1:
        raise ValueError(f"maxiter must be at least 1, got {maxiter}")

    if isinstance(tol, (bool, np.bool_)) or not isinstance(
        tol, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"tol must be a number, got {type(tol).__name__}")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError(f"tol must be a finite number above zero, got {tol}")


def _require_optimizer(optimizer: str) -> None:
    """
    Raise ImportError if a mixed model is to be fitted with Py-BOBYQA and it
    is not installed. Nothing falls back to L-BFGS-B. The flag is read when
    this is called, not when the module is imported.
    """
    if optimizer == "bobyqa" and not PYBOBYQA_AVAILABLE:
        raise ImportError(
            "A mixed model is fitted with Py-BOBYQA, which is not installed. Install it "
            "with: pip install Py-BOBYQA. L-BFGS-B is used only when asked for, with "
            "optimizer='lbfgsb'; it can stop at a variance of zero that is not the "
            "optimum."
        )


def _validate_fit_lmm_keywords(kwargs: dict, function: str) -> None:
    """
    Raise TypeError for a keyword argument that fit_lmm does not take, or
    that the calling function sets itself. Checked before any fit, on a
    model with no random effect too: inside a fit the error would be turned
    into a failed feature.
    """
    unknown = sorted(set(kwargs) - _FIT_LMM_KEYWORDS)
    if unknown:
        raise TypeError(
            f"{function}() got an unexpected keyword argument: "
            f"{', '.join(repr(name) for name in unknown)}. The keyword arguments passed "
            f"on to fit_lmm() are: {', '.join(sorted(_FIT_LMM_KEYWORDS))}"
        )


# =============================================================================
# keep: the optional outputs of fit_models and estimate_weights
# =============================================================================

# The optimizer diagnostics that are kept only when named. estimate_weights
# takes these two; fit_models takes them and the two stored arrays.
_KEEP_DIAGNOSTICS = ("diagnostics_path", "diagnostics_surface")
_KEEP_OF_FIT_MODELS = ("residuals", "fitted_values", *_KEEP_DIAGNOSTICS)
# Reserved: a name fit_models knows and cannot yet give.
_KEEP_NOT_YET = ("random_effect_variances",)


def _names_to_keep(keep, function: str, allowed: tuple[str, ...]) -> frozenset[str]:
    """
    The names in keep, as a set, after checking each against `allowed`.

    None keeps nothing. One name may be given as a string, which is one name
    and not its letters. A name given twice counts once. keep itself is not
    changed.

    Raises
    ------
    TypeError
        If keep is not a name or a collection of names.
    NotImplementedError
        From fit_models, for a name that is reserved.
    ValueError
        For a name of fit_models given to estimate_weights, and for a name
        that is not known. The message lists the names `function` takes.
    """
    takes = ", ".join(repr(name) for name in allowed)
    if keep is None:
        return frozenset()
    given = [keep] if isinstance(keep, str) else keep
    try:
        names = list(given)
    except TypeError:
        names = None
    if names is None or any(not isinstance(name, str) for name in names):
        raise TypeError(
            f"{function}: keep takes a list of names, or one name, and got {keep!r}. "
            f"The names it takes are: {takes}."
        )

    reserved = [name for name in names if name in _KEEP_NOT_YET]
    if reserved and allowed == _KEEP_OF_FIT_MODELS:
        raise NotImplementedError(
            f"{function}: keep has {reserved[0]!r}, which is not available in this version: "
            "the conditional variances of the member effects are not computed yet. "
            f"The names keep takes are: {takes}."
        )
    elsewhere = [name for name in names if name in _KEEP_OF_FIT_MODELS and name not in allowed]
    if elsewhere:
        listed = ", ".join(repr(name) for name in dict.fromkeys(elsewhere))
        raise ValueError(
            f"{function}: keep cannot take {listed} here. Residuals and fitted values belong "
            "to the model fit: ask fit_models() for them with keep, or compute them from its "
            "fit with dp.residuals() and dp.fitted_values(). The names keep takes in "
            f"{function} are: {takes}."
        )
    unknown = [name for name in names if name not in allowed]
    if unknown:
        listed = ", ".join(repr(name) for name in dict.fromkeys(unknown))
        raise ValueError(
            f"{function}: keep has {listed}, which is not a name it knows. "
            f"The names it takes are: {takes}."
        )
    return frozenset(names)


def _check_keep_against_design(names: frozenset[str], design, function: str) -> None:
    """
    Refuse a diagnostics name that the model to be fitted cannot have.

    The model is the one the design holds, after cleaning: a formula whose
    random effects were all removed is a model without a random effect.
    """
    asked = [name for name in _KEEP_DIAGNOSTICS if name in names]
    if not asked:
        return
    listed = " and ".join(repr(name) for name in asked)
    model = design.formula.to_string()
    messages = " Messages from the design: " + " ".join(design.messages) if design.messages else ""
    if not design.is_mixed:
        raise ValueError(
            f"{function}: keep has {listed}, and the model fitted has no random effect: "
            f"'{model}'. The optimizer diagnostics exist for a mixed model only.{messages}"
        )
    n_random = len(design.grouping_names)
    if "diagnostics_surface" in names and n_random != 1:
        raise ValueError(
            f"{function}: keep has 'diagnostics_surface', and the model fitted has "
            f"{n_random} random effects: '{model}'. The surface is computed for exactly one "
            f"random effect. 'diagnostics_path' is available for any number.{messages}"
        )


# =============================================================================
# Checks on a setting and on the data, shared by fit_models and estimate_weights
# =============================================================================

# What the optimizer is given as the upper bound on theta when there is none.
# Py-BOBYQA uses this value itself for a parameter without a bound, and has no
# handling of infinity.
_NO_UPPER_BOUND = 1e20

# A feature whose response has a variance below this is not fitted. The value
# is the one variancePartition uses.
_RESPONSE_VARIANCE_MIN = 1e-5

# A response counts as reproduced by the fixed-effect columns when the root
# mean square of its least-squares residual is at most this many times machine
# precision times its largest absolute value.
_ZERO_RESIDUAL_FACTOR = 1e3

# A mixed-model fit is kept when its residual degrees of freedom are at least
# 1, less this. A fit that sits exactly at 1 is computed as 1.00000007 or so.
_RESIDUAL_DF_TOLERANCE = 1e-6

_LOW_VARIANCE_MESSAGE = "Response variance is below the threshold"
_ZERO_RESIDUAL_MESSAGE = "Residual variance is zero"
_NO_WEIGHTS_MESSAGE = "no weights: the first fit in estimate_weights did not succeed"
_NO_RESIDUAL_DF_MESSAGE = (
    "fewer than one residual degree of freedom: the random effects reproduce the data, "
    "so no residual variance can be estimated"
)


def _validate_theta_upper(theta_upper) -> None:
    """Raise ValueError unless theta_upper is a positive number. Infinity is one."""
    is_number = isinstance(theta_upper, numbers.Real) and not isinstance(
        theta_upper, (bool, np.bool_)
    )
    if not is_number or np.isnan(theta_upper) or theta_upper <= 0:
        raise ValueError(
            "theta_upper must be a positive number, or infinity for no upper bound; "
            f"got {theta_upper!r}"
        )


def _warn_of_missing_test_df(results) -> None:
    """
    One warning for a call of fit_models(), if any fitted feature has a
    coefficient or contrast whose test degrees of freedom are NaN, by
    Satterthwaite or by Kenward-Roger.
    """
    affected = 0
    for result in results:
        if result.error is not None or result.low_df or result.df_test is None:
            continue
        if np.any(np.isnan(np.asarray(result.df_test, dtype=np.float64))):
            affected += 1
    if affected == 0:
        return
    verb = "has" if affected == 1 else "have"
    warnings.warn(
        f"fit_models: {affected} of {_count(len(results), 'feature')} {verb} a coefficient "
        "or contrast whose test degrees of freedom could not be computed. It has "
        "NaN for its degrees of freedom and its p-value; the estimate, its standard "
        "error and the rest of the feature are reported, and the feature's status is "
        "unchanged. For a feature with Satterthwaite degrees of freedom, "
        "'df_not_computed' in fit.diagnostics counts the coefficients and contrasts "
        "whose variance of the variance was not finite or was negative. For a feature "
        "with Kenward-Roger degrees of freedom, fit.ddf_method_used says why.",
        stacklevel=3,
    )


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _numeric_array(values, what: str, function: str) -> np.ndarray:
    """The values as a numeric array. Raises ValueError if they are not numbers."""
    if hasattr(values, "toarray"):
        values = values.toarray()
    array = np.asarray(values)
    if not (np.issubdtype(array.dtype, np.number) or array.dtype == bool):
        try:
            array = array.astype(np.float64)
        except (TypeError, ValueError):
            raise ValueError(
                f"{function}: {what} must be numeric, but its values have type {array.dtype}"
            ) from None
    return array


def _check_response(Y, function: str) -> np.ndarray:
    """
    The response as a two-dimensional array with every value finite.

    Raises
    ------
    ValueError
        If the response is not two-dimensional, is not numeric, or has a
        value that is NaN or infinite. Nothing has been fitted when it is
        raised.
    """
    Y = _numeric_array(Y, "the response", function)
    if Y.ndim != 2:
        raise ValueError(
            f"{function}: the response must be two-dimensional, features by samples, "
            f"but its shape is {Y.shape}"
        )
    not_finite = ~np.isfinite(Y)
    if not_finite.any():
        n_values = int(not_finite.sum())
        n_features = int(not_finite.any(axis=1).sum())
        raise ValueError(
            f"{function}: the response has {_count(n_values, 'value')} that "
            f"{'is' if n_values == 1 else 'are'} not finite (NaN or infinite), in "
            f"{_count(n_features, 'feature')}. Remove those features or samples, or replace "
            "the values, before fitting."
        )
    return Y


def _check_weights(weights, shape: tuple, function: str) -> tuple[np.ndarray, np.ndarray]:
    """
    The weights as an array of the shape of the response, and which features have none.

    A feature has no weights when every one of its weights is NaN. That is
    how estimate_weights marks a feature whose first fit did not succeed. It
    is not an error: the feature is reported as a failed feature. Any other
    weight that is not positive and finite is an error.

    Returns
    -------
    weights : np.ndarray
    no_weights : np.ndarray of bool, one per feature

    Raises
    ------
    ValueError
        If the weights are not numeric, do not have the shape of the
        response, or hold a negative, zero, infinite or stray NaN value.
        Nothing has been fitted when it is raised.
    """
    weights = _numeric_array(weights, "the weights", function)
    if weights.shape != tuple(shape):
        raise ValueError(
            f"{function}: the weights have shape {weights.shape} but the response has shape "
            f"{tuple(shape)}. The weights must have one value for each feature and sample."
        )
    no_weights = np.all(np.isnan(weights), axis=1)
    with np.errstate(invalid="ignore"):
        unusable = ~(np.isfinite(weights) & (weights > 0))
    unusable[no_weights, :] = False
    if unusable.any():
        n_values = int(unusable.sum())
        n_features = int(unusable.any(axis=1).sum())
        raise ValueError(
            f"{function}: {_count(n_values, 'weight')} in {_count(n_features, 'feature')} "
            f"{'is' if n_values == 1 else 'are'} not positive and finite. Every weight must "
            "be a positive, finite number; a sample cannot be left out of one feature by "
            "giving it a weight of zero. The only exception is a feature whose weights are "
            "all NaN, which has no weights and is reported as a failed feature."
        )
    return weights, no_weights


def _compare_sample_names(data_names, metadata_index, function: str) -> None:
    """
    Stop if metadata passed beside an AnnData is for other samples, or in another order.

    Metadata with an integer index names nothing, so there is nothing to
    compare; its rows are taken to be in the order of the data.
    """
    if np.issubdtype(np.asarray(metadata_index).dtype, np.integer):
        return
    names_data = [str(name) for name in data_names]
    names_metadata = [str(name) for name in metadata_index]
    if names_data == names_metadata:
        return
    if len(set(names_data)) == len(names_data) and set(names_data) == set(names_metadata):
        raise ValueError(
            f"{function}: the sample names of the metadata are those of the data in another "
            "order. Each sample would be given another sample's covariates. Put the metadata "
            "in the order of the data, for example metadata.loc[adata.obs_names]."
        )
    differing = [f"'{a}' against '{b}'" for a, b in zip(names_data, names_metadata) if a != b][:3]
    raise ValueError(
        f"{function}: the sample names of the metadata are not the sample names of the data "
        f"(the data against the metadata: {', '.join(differing)}). Pass the metadata of "
        "these samples, in the order of the data."
    )


def _features_not_to_fit(Y: np.ndarray, X: np.ndarray) -> dict[int, str]:
    """
    The features that cannot be fitted whatever the model, each with its reason.

    Two kinds, both decided from the response and the fixed-effect columns
    alone, so the answer is the same with and without random effects and does
    not depend on the optimizer:

    - the response has next to no variance (below 1e-5, the threshold of
      variancePartition). The variance is the unweighted sample variance;
    - the fixed-effect columns reproduce the response to rounding. Any model
      that contains those columns then has no residual variance. An ordinary
      fit reports a residual standard deviation near 1e-15 for such a
      feature, which is rounding and not an estimate.

    Parameters
    ----------
    Y : np.ndarray (n_features, n_samples)
        The response, checked by _check_response.
    X : np.ndarray (n_samples, p)
        The fixed-effect columns of the design.

    Returns
    -------
    dict
        Row index to message, for the features not to fit. Empty if every
        feature can be fitted.
    """
    n_features, n_samples = Y.shape
    reasons: dict[int, str] = {}
    if n_features == 0:
        return reasons

    values = Y.astype(np.float64)

    if n_samples > 1:
        variance = np.var(values, axis=1, ddof=1)
    else:
        variance = np.zeros(n_features)
    for i in np.flatnonzero(variance < _RESPONSE_VARIANCE_MIN):
        reasons[int(i)] = _LOW_VARIANCE_MESSAGE

    coefficients = lstsq(X, values.T, rcond=None)[0]
    residual = values - (X @ coefficients).T
    root_mean_square = np.sqrt(np.mean(residual**2, axis=1))
    rounding = _ZERO_RESIDUAL_FACTOR * np.finfo(np.float64).eps * np.max(np.abs(values), axis=1)
    for i in np.flatnonzero(root_mean_square <= rounding):
        reasons.setdefault(int(i), _ZERO_RESIDUAL_MESSAGE)

    return reasons


def _member_effects_by_grouping(
    b: np.ndarray, block_sizes: list[int], names: list[str]
) -> dict[str, np.ndarray]:
    """
    The member effects of a fit, split by grouping variable.

    b holds the effects of every member of every grouping variable, in the
    order of the columns of Z. Each grouping variable gets its own array, in
    the order of its members' columns.
    """
    effects = {}
    start = 0
    for name, size in zip(names, block_sizes, strict=True):
        effects[name] = np.array(b[start : start + size], dtype=np.float64)
        start += size
    return effects


def _below_one_residual_df(converged: bool, sigma: float, df_resid: float) -> bool:
    """
    Whether a mixed-model fit that succeeded has fewer than one residual
    degree of freedom, by more than the tolerance.

    The one rule for LOW_DF: fit_lmm() applies it to skip the test degrees of
    freedom, fit_gene() to mark the result, and fit_models() to set the
    feature aside. A fit that did not converge, or has no usable residual
    variance, has failed for that reason and is not below the line.
    """
    if not converged or not np.isfinite(sigma) or sigma <= 0:
        return False  # failed already, for another reason
    return bool(np.isfinite(df_resid) and df_resid < 1.0 - _RESIDUAL_DF_TOLERANCE)


def _has_no_residual_df(result: FeatureFit) -> bool:
    """Whether a mixed-model fit that succeeded has fewer than one residual degree of freedom."""
    return _below_one_residual_df(result.converged, result.sigma, result.df_resid)


def fit_lmm(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    block_sizes: list[int],
    weights: np.ndarray | None = None,
    re_names: list[str] | None = None,
    reml: bool = True,
    theta_init: np.ndarray | None = None,
    theta_bounds: tuple[float, float] = (0.0, np.inf),
    maxiter: int = 100,
    tol: float = 1e-8,
    boundary_tol: float = _BOUNDARY_TOL_DEFAULT,
    rhobeg: float | None = None,
    rhobeg_scale: float = 0.5,
    maxfun: int | None = None,
    optimizer: str = "bobyqa",
    diagnostics_surface: bool = False,
    diagnostics_path: bool = False,
    surface_n_points: int = 100,
    surface_theta_range: tuple[float, float] = (0.0, 5.0),
    compute_satterthwaite: bool = False,
    satterthwaite_eps: float = _SATTERTHWAITE_EPS,
    restart: bool = True,
    boundary_check: str = "step",
    theta_upper: float = np.inf,
    contrasts: np.ndarray | None = None,
    _skip_test_df_below_one_rdf: bool = False,
) -> LMMResult:
    """
    Fit a weighted linear mixed model with k>=1 random intercept terms.

    With contrasts, a (p, k) array of weights on the coefficients, the result
    also has the estimate and the unscaled standard deviation of each
    contrast, and df_satterthwaite holds the degrees of freedom of the
    contrasts and then those of the coefficients. The array is used as given.

    Model: y = Xβ + Z₁u₁ + Z₂u₂ + ... + ε
    where uᵢ ~ N(0, σ²ᵤᵢ I), ε ~ N(0, σ²ₑ W⁻¹)

    This is the unified fitting function that handles both:
    - k=1: Single random effect (e.g., (1|donor))
    - k>1: Multiple random effects (e.g., (1|donor) + (1|batch))

    Parameters
    ----------
    y : np.ndarray (n,)
        Response variable
    X : np.ndarray (n, p)
        Fixed effects design matrix (should include intercept if desired)
    Z : np.ndarray (n, q_total)
        Random effects indicator matrix. Built once per assay by
        build_model_matrices(), not per gene.
    block_sizes : List[int]
        Number of groups per RE term, e.g. [23, 5] for two crossed RE.
        len(block_sizes) == k, sum(block_sizes) == q_total.
    weights : np.ndarray (n,), optional
        Observation-level precision weights. Default is all ones.
    re_names : List[str], optional
        Names for random effects. Default: ["RE_0", "RE_1", ...]
    reml : bool
        Restricted maximum likelihood (True, the default) or maximum
        likelihood (False). ``fit_models`` and ``estimate_weights`` have the
        same default.
    theta_init : np.ndarray (k,), optional
        Initial values for theta. If None, computed from data.
    theta_bounds : tuple
        Lower and upper bound for each theta. Default (0.0, infinity). The
        upper bound used is the smaller of this one and theta_upper, so
        either argument can set it.
    maxiter : int
        The budget of one run of the optimiser. Default 100. It does not
        mean the same thing for the two optimisers: Py-BOBYQA is given ten
        times this as its limit on evaluations of the criterion (unless
        maxfun is given), and L-BFGS-B is given it as its limit on
        iterations, each of which takes several evaluations. A restart or
        a run of the boundary check has the same budget again. Not a whole
        number raises TypeError, and below 1 ValueError.
    tol : float
        When a run stops. Default 1e-8. For Py-BOBYQA it is the final
        trust-region radius (rhoend), a distance in theta; for L-BFGS-B it
        is both ftol and gtol, which are on the criterion and its gradient.
        Not a number raises TypeError, and not finite or not above zero
        ValueError.
    boundary_tol : float
        Tolerance for detecting boundary. Default _BOUNDARY_TOL_DEFAULT.
    rhobeg : float, optional
        Initial trust region radius. None = auto.
    rhobeg_scale : float
        Scale factor for automatic rhobeg. Default 0.5.
    maxfun : int, optional
        Py-BOBYQA's limit on evaluations of the criterion in one run.
        None = maxiter * 10. Not used by L-BFGS-B.
    optimizer : str
        "bobyqa" (default) or "lbfgsb". Any other value raises ValueError.
        - "bobyqa": Py-BOBYQA, a derivative-free trust-region method, the
          method of lme4's default optimiser. It has to be installed: if it
          is not, ImportError is raised and nothing falls back to "lbfgsb".
        - "lbfgsb": scipy's L-BFGS-B, with a finite-difference gradient. It
          runs only when asked for by this name. It can stop at a variance
          parameter of zero that is not the optimum, so its boundary fits
          are less reliable.
        The optimiser is the same for every run of a fit. If it raises, the
        fit raises: no other optimiser is tried.
    diagnostics_surface : bool
        Evaluate deviance surface over a 1D theta grid (k=1 only;
        silently skipped for k>1). Default False.
    diagnostics_path : bool
        Track optimization path (works for any k). Default False.
    surface_n_points : int
        Grid points for surface. Default 100.
    surface_theta_range : tuple
        Range for surface. Default (0.0, 5.0).
    compute_satterthwaite : bool
        Compute Satterthwaite degrees of freedom. Default False.
        Adds ~5× overhead per gene but provides accurate df for mixed models.
    satterthwaite_eps : float
        The step used for a variance parameter at or near zero in the
        Satterthwaite computation; see compute_satterthwaite_df_from_matrices.
        Default 1e-4.
    restart : bool
        If True (default), a run of the optimizer that exits uncleanly is
        followed by one more run from the point at which it stopped. Unclean
        means any Py-BOBYQA exit flag other than 0, the evaluation limit
        included, or an unsuccessful L-BFGS-B run. The point with the lower
        criterion is kept. The fit is converged if the second run exits
        cleanly, or if the two runs' criteria agree to within 1e-8.
        If False, convergence is judged as in 0.1.2: Py-BOBYQA flags 0 and 1
        are converged.
        Under either setting, a fit that ends with every theta at zero and a
        finite criterion is converged whatever the flags. With restart=True
        this applies after the second run, to the point kept.
    boundary_check : str
        What is done with a converged fit that has a theta at exactly zero.
        "step" (default): each zero theta in turn is set to 1e-3 and the
        criterion evaluated; if it falls by more than 1e-10, the fit is run
        once more from the point at which it stopped and the point with the
        lower criterion is kept.
        "two_start": the fit is run once more from a start of 1 for every
        theta, and that point is kept only if its criterion is lower by more
        than 1e-8. No step test is made. This costs one more run for every
        fit with a theta at zero.
        "none": nothing.
        A run made by the boundary check never changes whether the fit is
        converged. restart=False with boundary_check="none" gives the fitting
        of 0.1.2, together with theta_upper=100.
    theta_upper : float
        Upper bound on every theta. Default infinity: no bound, as in lme4.
        dreampy 0.1.2 stopped at 100. A value that is not a positive number
        raises ValueError. With no bound Py-BOBYQA is given 1e20, its own
        value for a parameter without one.
    contrasts : np.ndarray, optional
        Weights on the coefficients: one row for each of the p coefficients
        and one column for each contrast; a vector is one contrast. The
        result then has contrast_estimate and contrast_stdev_unscaled, and
        its test degrees of freedom have the contrasts first and the
        coefficients after them. Only the shape is checked, and a wrong
        shape raises ValueError; fit_models() checks contrasts in full.

    Notes
    -----
    The matrices are taken as given. X is not checked for rank, and nothing
    checks that y, X, Z and the weights hold finite numbers. fit_models()
    and build_design() are the checked route.

    Returns
    -------
    LMMResult
        Fitted model results

    Examples
    --------
    >>> # Single RE (k=1)
    >>> result = fit_lmm(y, X, Z, block_sizes=[23], weights=w)

    >>> # Multiple RE (k=2)
    >>> result = fit_lmm(y, X, Z, block_sizes=[23, 5], re_names=['donor', 'batch'])
    """
    # Constants for path tracking
    MAX_PATH = 500
    PATH_EPS_ABS = 1e-8
    PATH_EPS_REL = 1e-4

    n = len(y)
    p = X.shape[1]
    k = len(block_sizes)
    q_total = sum(block_sizes)

    if Z.shape != (n, q_total):
        raise ValueError(f"Z shape {Z.shape} inconsistent with n={n}, sum(block_sizes)={q_total}")

    _validate_boundary_check(boundary_check)
    _validate_theta_upper(theta_upper)
    _validate_optimizer_settings(optimizer, maxiter, tol)
    _require_optimizer(optimizer)

    # The bounds on theta. Either argument can set the upper one; the smaller
    # applies. It is infinite when there is none.
    theta_lower = float(theta_bounds[0])
    theta_cap = min(float(theta_bounds[1]), float(theta_upper))

    # Default RE names
    if re_names is None:
        re_names = [f"RE_{i}" for i in range(k)]
    elif len(re_names) != k:
        raise ValueError(f"re_names length ({len(re_names)}) must match len(block_sizes) ({k})")

    # Default weights
    if weights is None:
        weights = np.ones(n)
    weights = np.maximum(weights, _WEIGHT_FLOOR)

    # Precompute weighted products
    precomputed = precompute_weighted_products(y, X, Z, weights)

    # Compute starting theta if not provided
    if theta_init is None:
        theta_init = compute_starting_theta(y, Z, block_sizes, X)
    theta_init = np.atleast_1d(theta_init).astype(np.float64)

    if len(theta_init) != k:
        raise ValueError(f"theta_init length ({len(theta_init)}) must match k ({k})")

    theta_init_used = theta_init.copy()

    # Compute rhobeg if not provided
    if rhobeg is None:
        _rhobeg = max(np.mean(theta_init) * rhobeg_scale, 0.1)
    else:
        _rhobeg = rhobeg

    # Compute maxfun if not provided
    if maxfun is None:
        _maxfun = maxiter * 10
    else:
        _maxfun = maxfun

    # The optimiser is the one asked for, in every run of this fit.
    use_bobyqa = optimizer == "bobyqa"

    # Track diagnostics
    total_nfeval = 0
    run_flags = []  # exit flag of each run: int for Py-BOBYQA, None for L-BFGS-B
    run_nfevals = []  # function evaluations of each run

    # Path tracking variables
    theta_path_list = []
    deviance_path_list = []
    path_truncated = False
    last_recorded_theta = None

    # Start timing (cheap — single time.time() call, always available in minimal diagnostics)
    start_time = time.time()

    # Objective function
    def objective(theta_vec):
        nonlocal path_truncated, last_recorded_theta

        theta_vec = np.atleast_1d(theta_vec)
        theta_vec = np.maximum(theta_vec, _PARAM_FLOOR)

        deviance = profile_loglik(
            theta_vec, y, X, Z, weights, block_sizes, reml=reml, precomputed=precomputed
        ).deviance

        # Path tracking with meaningful-change filtering
        if diagnostics_path and not path_truncated:
            should_record = False
            if last_recorded_theta is None:
                should_record = True
            else:
                abs_diff = np.max(np.abs(theta_vec - last_recorded_theta))
                rel_diff = abs_diff / max(np.max(np.abs(last_recorded_theta)), _PARAM_FLOOR)
                if abs_diff > PATH_EPS_ABS or rel_diff > PATH_EPS_REL:
                    should_record = True

            if should_record:
                if len(theta_path_list) < MAX_PATH:
                    theta_path_list.append(theta_vec.copy())
                    deviance_path_list.append(deviance)
                    last_recorded_theta = theta_vec.copy()
                else:
                    path_truncated = True

        return deviance

    def run_optimization(init_theta, current_rhobeg):
        """
        One complete run of the optimizer.

        Returns theta, converged by the rule of 0.1.2 (Py-BOBYQA flag 0 or 1),
        function evaluations, message, and whether the exit was clean (flag 0).
        """
        nonlocal total_nfeval

        init_theta = np.maximum(init_theta, _THETA_SNAP_ZERO)
        bounds_lower = np.full(k, theta_lower)
        if np.isfinite(theta_cap):
            # A start above the bound is moved onto it, and the first radius
            # is kept to half the gap between the bounds, which is the widest
            # Py-BOBYQA accepts. Neither can apply with a bound of 100: the
            # start is at most 10 and the radius at most 5.
            init_theta = np.minimum(init_theta, theta_cap)
            current_rhobeg = min(current_rhobeg, 0.5 * (theta_cap - theta_lower))
            bounds_upper = np.full(k, theta_cap)
        else:
            bounds_upper = np.full(k, _NO_UPPER_BOUND)

        if use_bobyqa:
            # An error raised by Py-BOBYQA is not caught: the fit raises, and
            # no other optimiser is run in its place.
            result = pybobyqa.solve(
                objective,
                x0=init_theta,
                bounds=(bounds_lower, bounds_upper),
                rhobeg=current_rhobeg,
                rhoend=tol,
                maxfun=_maxfun,
                seek_global_minimum=False,
                objfun_has_noise=False,
                scaling_within_bounds=False,
                do_logging=False,
                print_progress=False,
            )

            theta_opt = np.maximum(result.x, 0.0)
            total_nfeval += result.nf
            success = result.flag in [result.EXIT_SUCCESS, result.EXIT_MAXFUN_WARNING]
            clean = result.flag == result.EXIT_SUCCESS
            run_flags.append(int(result.flag))
            run_nfevals.append(int(result.nf))

            return theta_opt, success, result.nf, f"BOBYQA: flag={result.flag}", clean

        # L-BFGS-B, which runs only when optimizer="lbfgsb"
        result = minimize(
            objective,
            x0=init_theta,
            method="L-BFGS-B",
            bounds=[(theta_lower, theta_cap if np.isfinite(theta_cap) else None)] * k,
            options={"maxiter": maxiter, "ftol": tol, "gtol": tol},
        )

        total_nfeval += result.nfev
        theta_opt = np.maximum(result.x, 0.0)
        success = bool(result.success)
        run_flags.append(None)
        run_nfevals.append(int(result.nfev))
        return theta_opt, success, result.nfev, str(result.message), success

    def usual_rhobeg(start):
        """The first radius of a run that starts at `start`."""
        return max(np.mean(start) * rhobeg_scale, 0.1) if rhobeg is None else rhobeg

    def snap_to_zero(theta):
        return np.where(theta < _THETA_SNAP_ZERO, 0.0, theta)

    def profile_at(theta):
        return profile_loglik(
            theta, y, X, Z, weights, block_sizes, reml=reml, precomputed=precomputed
        )

    # Run optimization
    theta_opt, converged, n_iter, message, clean_exit = run_optimization(theta_init, _rhobeg)

    # Clean up boundary cases
    theta_opt = snap_to_zero(theta_opt)

    # The ProfileResult at theta_opt, once it has been computed. The steps
    # below compute it only when they need a criterion to compare, so that a
    # fit they do not touch costs one evaluation after its run, as in 0.1.2.
    opt_result = None

    # Restart after an unclean exit. The point with the lower criterion is
    # kept; on a tie, the restart's. Never more than one restart.
    restarted = False
    if restart and not clean_exit:
        restarted = True
        first_result = profile_at(theta_opt)
        theta_r, _, n_iter_r, msg_r, clean_exit_r = run_optimization(
            theta_opt, usual_rhobeg(theta_opt)
        )
        theta_r = snap_to_zero(theta_r)
        restart_result = profile_at(theta_r)
        first_dev = first_result.deviance
        restart_dev = restart_result.deviance

        if np.isfinite(restart_dev) and not (np.isfinite(first_dev) and first_dev < restart_dev):
            theta_opt = theta_r
            opt_result = restart_result
            n_iter = n_iter_r
        else:
            opt_result = first_result

        if clean_exit_r:
            converged = True
        else:
            # Two unclean exits: converged only if they agree on the criterion.
            converged = bool(
                np.isfinite(first_dev)
                and np.isfinite(restart_dev)
                and abs(first_dev - restart_dev) <= _RESTART_AGREEMENT_TOL
            )
        message = f"{message}; restart: {msg_r}"

    # Override convergence for all-boundary theta with valid deviance.
    # When all theta components snap to 0.0 (no RE variance), BOBYQA may report
    # non-success because its trust region collapsed at the lower bounds.
    # This is not a failure — theta=0 IS the optimum. R's lmer handles this via
    # lmerControl(check.conv.singular = .makeCC("ignore", tol=1e-4)).
    # Only override when ALL components are zero (partial boundary with
    # converged=False could indicate genuine optimizer failure on nonzero components).
    # With restart=True this is reached after the restart, so it applies to the
    # point kept, and the fit then goes on to the boundary check like any other.
    if not converged and np.all(theta_opt == 0.0):
        if opt_result is None:
            opt_result = profile_at(theta_opt)
        if np.isfinite(opt_result.deviance):
            converged = True

    # Boundary check: a converged fit with a theta at exactly zero. At most one
    # more run, and it never changes whether the fit is converged.
    step_test_drop = None
    boundary_rerun = False
    boundary_rerun_kept = None
    if boundary_check != "none" and converged and np.any(theta_opt == 0.0):
        if opt_result is None:
            opt_result = profile_at(theta_opt)
        stop_dev = opt_result.deviance

        if np.isfinite(stop_dev):
            extra_start = None
            margin = 0.0
            if boundary_check == "step":
                drops = []
                for i in np.flatnonzero(theta_opt == 0.0):
                    stepped = theta_opt.copy()
                    stepped[i] = _STEP_TEST_SIZE
                    drop = stop_dev - profile_at(stepped).deviance
                    if np.isfinite(drop):
                        drops.append(float(drop))
                # NaN if the criterion was finite at none of the stepped points.
                step_test_drop = max(drops) if drops else float("nan")
                if step_test_drop > _STEP_TEST_THRESHOLD:
                    extra_start = theta_opt
            else:  # "two_start"
                extra_start = np.clip(np.ones(k), theta_lower, theta_cap)
                margin = _TWO_START_MARGIN

            if extra_start is not None:
                boundary_rerun = True
                theta_x, _, n_iter_x, msg_x, _ = run_optimization(
                    extra_start, usual_rhobeg(extra_start)
                )
                theta_x = snap_to_zero(theta_x)
                extra_result = profile_at(theta_x)
                boundary_rerun_kept = bool(
                    np.isfinite(extra_result.deviance) and extra_result.deviance < stop_dev - margin
                )
                if boundary_rerun_kept:
                    theta_opt = theta_x
                    opt_result = extra_result
                    n_iter = n_iter_x
                message = f"{message}; boundary_check={boundary_check}: {msg_x}"

    # Compute boundary flags (per-component)
    hit_lower_bound = theta_opt < boundary_tol

    # Recompute at optimal theta — keep ProfileResult for downstream reuse
    if opt_result is None:
        opt_result = profile_at(theta_opt)
    deviance = opt_result.deviance
    sigma_e_sq = opt_result.sigma_e_sq
    beta = opt_result.beta
    u = opt_result.u
    b = opt_result.b
    factors = opt_result.factors

    # Compute variance components
    sigma_e = np.sqrt(sigma_e_sq)
    sigma_u = theta_opt * sigma_e

    # Fitted values
    fitted_values = X @ beta + Z @ b
    residuals = y - fitted_values

    # Log-likelihood
    loglik = -deviance / 2

    # Compute the unscaled covariance of the coefficients and stdev_unscaled
    # at optimal theta — reuse Cholesky factors
    cov_unscaled, stdev_unscaled = compute_cov_unscaled_lmm(factors, p)

    # The contrasts: estimates and unscaled standard deviations
    contrasts = _contrast_array(contrasts, p, "fit_lmm")
    contrast_estimate = None
    contrast_stdev_unscaled = None
    if contrasts is not None:
        contrast_estimate = contrasts.T @ beta
        contrast_stdev_unscaled = _contrast_stdev_unscaled(contrasts, cov_unscaled, factors.RXtRX)

    # Residual degrees of freedom — reuse Cholesky factors
    try:
        df_resid = compute_rdf(
            theta=theta_opt,
            factors=factors,
            precomputed=precomputed,
            block_sizes=block_sizes,
            n=n,
            p=p,
        )
    except Exception as e:
        warnings.warn(
            f"Trace-based rdf computation failed: {e}. Using classical n-p.", stacklevel=2
        )
        df_resid = max(n - p, 0)

    # Compute Satterthwaite degrees of freedom if requested. With
    # _skip_test_df_below_one_rdf, which fit_gene() passes and nothing else
    # should, a fit below one residual degree of freedom gets none: it is set
    # aside as LOW_DF, and its test degrees of freedom would be thrown away.
    # They and the four counts are then None, as when they are not asked for.
    skip_test_df = _skip_test_df_below_one_rdf and _below_one_residual_df(
        converged, sigma_e, df_resid
    )
    df_satterthwaite = None
    hessian_negative = None
    hessian_near_zero = None
    df_not_computed = None
    df_at_lower_limit = None
    if compute_satterthwaite and not skip_test_df:
        try:
            (
                df_satterthwaite,
                hessian_negative,
                hessian_near_zero,
                df_not_computed,
                df_at_lower_limit,
            ) = _satterthwaite_df_and_hessian_counts(
                y=y,
                X=X,
                Z=Z,
                weights=weights,
                block_sizes=block_sizes,
                theta=theta_opt,
                sigma=sigma_e,
                reml=reml,
                eps=satterthwaite_eps,
                precomputed=precomputed,
                cholesky_factors=factors,
                # The rows tested: each contrast, then each coefficient. The
                # rows of the coefficients are computed as they are without
                # contrasts.
                hypotheses=None if contrasts is None else np.vstack([contrasts.T, np.eye(p)]),
            )
        except Exception as e:
            warnings.warn(f"Satterthwaite df computation failed: {e}", stacklevel=2)
            n_tested = p if contrasts is None else p + contrasts.shape[1]
            df_satterthwaite = np.full(n_tested, np.nan)

    # Build OptimizationDiagnostics — minimal fields always, expensive fields gated
    elapsed = time.time() - start_time

    # Expensive: surface evaluation (k=1 only) and path tracking
    surface_thetas = None
    surface_deviances = None
    surface_grid_min = None
    converged_to_grid_min = None
    theta_path = None
    deviance_path = None

    if diagnostics_surface or diagnostics_path:
        # Surface evaluation: k=1 only. Evaluates deviance over a 1D grid
        # of theta values for visual inspection of the optimization landscape.
        # For k>1, use diagnostics_path to inspect the optimizer trajectory.
        if diagnostics_surface and k == 1:
            surface_thetas, surface_deviances, surface_grid_min = evaluate_deviance_surface_1d(
                y,
                X,
                Z,
                weights,
                block_sizes,
                precomputed,
                theta_range=surface_theta_range,
                n_points=surface_n_points,
                reml=reml,
            )
            converged_to_grid_min = abs(theta_opt[0] - surface_grid_min) < 0.1

        # Build path arrays
        theta_path = np.array(theta_path_list) if theta_path_list else None
        deviance_path = np.array(deviance_path_list) if deviance_path_list else None

    diag_obj = OptimizationDiagnostics(
        # Expensive fields (None unless explicitly requested)
        surface_thetas=surface_thetas,
        surface_deviances=surface_deviances,
        surface_grid_min=np.atleast_1d(surface_grid_min) if surface_grid_min is not None else None,
        theta_path=theta_path,
        deviance_path=deviance_path,
        path_truncated=path_truncated,
        converged_to_grid_min=converged_to_grid_min,
        # Minimal fields (always populated)
        theta_init_used=theta_init_used,
        theta_optimal=theta_opt,
        convergence_reason=message,
        n_feval=total_nfeval,
        time_elapsed=elapsed,
        hit_lower_bound=hit_lower_bound,
        n_runs=len(run_flags),
        exit_flags=tuple(run_flags),
        n_feval_runs=tuple(run_nfevals),
        restarted=restarted,
        step_test_drop=step_test_drop,
        boundary_rerun=boundary_rerun,
        boundary_rerun_kept=boundary_rerun_kept,
        hessian_negative=hessian_negative,
        hessian_near_zero=hessian_near_zero,
        df_not_computed=df_not_computed,
        df_at_lower_limit=df_at_lower_limit,
    )

    return LMMResult(
        theta=theta_opt,
        sigma_u=sigma_u,
        sigma_e=sigma_e,
        beta=beta,
        u=u,
        b=b,
        fitted_values=fitted_values,
        residuals=residuals,
        converged=converged,
        n_obs=n,
        n_groups=block_sizes,
        n_fixed=p,
        loglik=loglik,
        reml_loglik=loglik if reml else None,
        Amean=np.mean(y),
        n_iter=n_iter,
        message=message,
        hit_lower_bound=hit_lower_bound,
        re_names=re_names,
        block_sizes=block_sizes,
        diagnostics=diag_obj,
        stdev_unscaled=stdev_unscaled,
        cov_unscaled=cov_unscaled,
        df_resid=float(df_resid),
        df_satterthwaite=df_satterthwaite,
        contrast_estimate=contrast_estimate,
        contrast_stdev_unscaled=contrast_stdev_unscaled,
    )


# =============================================================================
# Fixed Effects Fallback
# =============================================================================


def fit_lm(
    y: np.ndarray,
    X: np.ndarray,
    weights: np.ndarray | None = None,
    contrasts: np.ndarray | None = None,
) -> LMMResult:
    """
    Fit a weighted linear model (no random effects).

    With contrasts, a (p, k) array of weights on the coefficients, the result
    also has the estimate of each contrast and its unscaled standard
    deviation, sqrt(l' inv(X'WX) l), from this fit's own weights. limma's
    contrasts.fit, which dream uses, combines the standard deviations of the
    coefficients through the correlation matrix of the unweighted design and
    is approximate when there are weights; the value here is exact. The
    array is used as given.

    This is the primary fitting function for FE-only formulas (no random
    effects in the formula). It matches R's limma::lmFit() behavior:
    weights are used as-is (no per-gene rescaling to mean 1).

    Weight convention
    -----------------
    R's dreamlet dispatches FE formulas to lmFit(), which uses raw voom
    weights. RE formulas go to run_lmm() → lmer(), which rescales weights
    per gene to mean 1 for consistent variance component estimation.

    dreampy mirrors this: fit_gene() calls fit_lm() with raw weights
    for FE formulas and fit_lmm() with rescaled weights for RE formulas.
    This ensures all genes entering eBayes have sigma/stdev_unscaled on a
    consistent scale within each population.

    Parameters
    ----------
    y : np.ndarray (n,)
        Response variable
    X : np.ndarray (n, p)
        Design matrix (should include intercept if desired)
    weights : np.ndarray (n,), optional
        Observation-level precision weights. Default is all ones.
        For the FE path these should be raw voom weights (NOT rescaled).
    contrasts : np.ndarray, optional
        Weights on the coefficients: one row for each of the p coefficients
        and one column for each contrast; a vector is one contrast. The
        result then has contrast_estimate and contrast_stdev_unscaled, as
        described above. Only the shape is checked, and a wrong shape
        raises ValueError; fit_models() checks contrasts in full.

    Returns
    -------
    LMMResult
        Fitted model results (with theta=0, sigma_u=0)
    """
    n = len(y)
    p = X.shape[1]

    # Default weights
    if weights is None:
        weights = np.ones(n)
    weights = np.maximum(weights, _WEIGHT_FLOOR)

    # Weighted least squares: (X'WX)^{-1} X'Wy
    sqrtW = np.sqrt(weights)
    WX = sqrtW[:, np.newaxis] * X
    Wy = sqrtW * y

    XtWX = WX.T @ WX
    XtWy = WX.T @ Wy

    # Track whether Cholesky succeeded (needed for stdev_unscaled)
    L = None
    try:
        L = cholesky(XtWX, lower=True)
        beta = cho_solve((L, True), XtWy)
    except LinAlgError:
        beta, _, _, _ = lstsq(XtWX, XtWy, rcond=None)

    # Compute inv(XtWX), the unscaled covariance of the coefficients, and
    # stdev_unscaled = sqrt(diag(inv(XtWX)))
    # If Cholesky succeeded: inv(XtWX) = L^{-T} @ L^{-1}
    # diag(inv(XtWX))_j = sum_i (L^{-1})_{i,j}^2
    # Where only a pseudoinverse can be had, the standard deviations come
    # from it as before and the matrix is NaN.
    cov_unscaled = np.full((p, p), np.nan)
    if L is not None:
        try:
            cov_unscaled, stdev_unscaled = _unscaled_covariance_from_factor(L, p)
        except LinAlgError:
            # Fallback: use pseudoinverse
            try:
                XtWX_inv = np.linalg.pinv(XtWX)
                stdev_unscaled = np.sqrt(np.maximum(np.diag(XtWX_inv), 0.0))
            except (LinAlgError, np.linalg.LinAlgError):
                stdev_unscaled = np.full(p, np.nan)
    else:
        # Cholesky failed, use pseudoinverse
        try:
            XtWX_inv = np.linalg.pinv(XtWX)
            stdev_unscaled = np.sqrt(np.maximum(np.diag(XtWX_inv), 0.0))
        except (LinAlgError, np.linalg.LinAlgError):
            stdev_unscaled = np.full(p, np.nan)

    # The contrasts: estimates and unscaled standard deviations
    contrasts = _contrast_array(contrasts, p, "fit_lm")
    contrast_estimate = None
    contrast_stdev_unscaled = None
    if contrasts is not None:
        contrast_estimate = contrasts.T @ beta
        contrast_stdev_unscaled = _contrast_stdev_unscaled(contrasts, cov_unscaled, XtWX)

    # Residual degrees of freedom
    df_resid = max(n - p, 0)

    # Fitted values and residuals
    fitted_values = X @ beta
    residuals = y - fitted_values

    # Weighted residual sum of squares
    wtres = sqrtW * residuals
    wrss = np.sum(wtres**2)

    # Residual variance (unbiased estimator for sigma used by eBayes)
    df = n - p
    sigma_e_sq = wrss / df if df > 0 else wrss
    sigma_e = np.sqrt(sigma_e_sq)

    # ML log-likelihood: uses σ²_ML = wrss/n (MLE, not unbiased estimator)
    sigma_e_sq_ml = wrss / n if n > 0 else wrss
    loglik = -0.5 * n * (np.log(2 * np.pi * sigma_e_sq_ml) + 1) if n > 0 else 0.0

    # For LM (no random effects), Satterthwaite df = n - p for all coefficients
    df_satterthwaite = np.full(p, float(df_resid))

    return LMMResult(
        theta=np.array([]),
        sigma_u=np.array([]),
        sigma_e=sigma_e,
        beta=beta,
        u=np.array([]),
        b=np.array([]),
        fitted_values=fitted_values,
        residuals=residuals,
        converged=True,
        n_obs=n,
        n_groups=[],
        n_fixed=p,
        loglik=loglik,
        reml_loglik=None,
        Amean=np.mean(y),
        n_iter=0,
        message="WLS fit (no random effects)",
        hit_lower_bound=np.array([], dtype=bool),
        re_names=[],
        block_sizes=[],
        diagnostics=None,
        stdev_unscaled=stdev_unscaled,
        cov_unscaled=cov_unscaled,
        df_resid=float(df_resid),
        df_satterthwaite=df_satterthwaite,
        contrast_estimate=contrast_estimate,
        contrast_stdev_unscaled=contrast_stdev_unscaled,
    )


# =============================================================================
# High-Level Gene Fitting Interface
# =============================================================================


def fit_gene(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray | None,
    block_sizes: list[int] | None,
    weights: np.ndarray | None = None,
    re_names: list[str] | None = None,
    reml: bool = True,
    ddf: Literal["Satterthwaite", "Kenward-Roger", "adaptive"] | None = "adaptive",
    restart: bool = True,
    boundary_check: str = "step",
    theta_upper: float = np.inf,
    contrasts: np.ndarray | None = None,
    optimizer: str = "bobyqa",
    maxiter: int = 100,
    tol: float = 1e-8,
    **kwargs,
) -> FeatureFit:
    """
    Fit a single gene, dispatching to LMM or LM based on formula structure.

    With contrasts, a (p, k) array of weights on the coefficients,
    coefficients, stdev_unscaled and df_test of the result have k + p
    entries: the contrasts, then the coefficients. cov_unscaled stays (p, p).
    The array is used as given; fit_models() is where contrasts are checked.
    Under Kenward-Roger a contrast has its standard deviation from the
    adjusted covariance and the Kenward-Roger degrees of freedom of its row.

    ddf_method of the result says what produced the test degrees of freedom:
    "Satterthwaite"; "Kenward-Roger"; "Kenward-Roger (df not computed:
    <reasons>)" where the adjustment is applied and a tested column has no
    degrees of freedom, which is NaN in that column only; or "Satterthwaite
    (KR ...: <reason>)" where Kenward-Roger was asked for and the feature
    fell back, one reason being an ill-conditioned adjusted covariance.

    This is the interface used by parallel fitting. It handles:
    - Dispatch: Z determines LMM vs LM path
    - Weight convention: RE path rescales to mean 1 (matching R's run_lmm),
      FE path uses raw weights (matching R's lmFit)
    - Converting LMMResult to dict format for aggregation

    Weight rescaling convention
    --------------------------
    R's dreamlet uses two distinct weight conventions:

    - RE formulas → run_lmm() → lmer(): weights rescaled per gene to mean 1
      for consistent variance component (θ = σ_u/σ_e) estimation.
    - FE formulas → lmFit(): raw voom weights, no rescaling.

    This matters because weight rescaling changes the absolute scale of
    sigma and stdev_unscaled (their product SE is invariant). eBayes
    pools sigma² across genes, so all genes must be on the same scale.
    Mixing rescaled and unrescaled genes would corrupt s2_prior.

    Parameters
    ----------
    y : np.ndarray (n,)
        Gene expression values
    X : np.ndarray (n, p)
        Design matrix
    Z : np.ndarray (n, q_total) or None
        Random effects indicator matrix. None → FE-only (LM path).
        Built once per assay by build_model_matrices().
    block_sizes : List[int] or None
        Number of groups per RE term. None → FE-only (LM path).
    weights : np.ndarray (n,), optional
        Precision weights (raw voom weights)
    re_names : List[str], optional
        RE names (required if Z is not None)
    reml : bool
        Restricted maximum likelihood (True, the default) or maximum
        likelihood (False), for a model with a random effect. A
        fixed-effects fit does not depend on it.
    ddf : str, optional
        Degrees of freedom method (only used for RE path):
        - "Satterthwaite": Use Satterthwaite approximation
        - "Kenward-Roger": Use Kenward-Roger small-sample correction
        - "adaptive": Use KR if n < 20, else Satterthwaite (matches dreamlet)
        - None: Satterthwaite and Kenward-Roger are skipped. The test
          degrees of freedom are then n - p for a model without a random
          effect, and the trace-based residual degrees of freedom for a
          mixed model.
    restart : bool
        Run a fit once more after an unclean optimizer exit. Default True.
        RE path only; see fit_lmm.
    boundary_check : str
        What is done with a fit that ends with a theta at zero: "step"
        (default), "two_start" or "none". RE path only; see fit_lmm. An
        unknown value raises ValueError, also for a formula with no random
        effect.
    theta_upper : float
        Upper bound on every theta. Default infinity: no bound. RE path
        only; see fit_lmm. A value that is not a positive number raises
        ValueError, also for a formula with no random effect.
    optimizer : str
        "bobyqa" (default) or "lbfgsb". RE path only; see fit_lmm. With
        "bobyqa" and a random effect, Py-BOBYQA has to be installed:
        ImportError otherwise, and nothing falls back to "lbfgsb". An
        unknown value raises ValueError, also for a model with no random
        effect.
    maxiter : int
        Ten times this is Py-BOBYQA's limit on evaluations of the criterion
        in one run; for L-BFGS-B it is the limit on iterations. Default 100.
        RE path only; see fit_lmm. Not a whole number raises TypeError and
        below 1 ValueError, also for a model with no random effect.
    tol : float
        Py-BOBYQA's final trust-region radius; for L-BFGS-B both of its
        tolerances. Default 1e-8. RE path only; see fit_lmm. Not a number
        raises TypeError, and not finite or not above zero ValueError, also
        for a model with no random effect.
    contrasts : np.ndarray, optional
        Weights on the coefficients: one row for each of the p coefficients
        and one column for each contrast; a vector is one contrast. Every
        per-column array of the result then has the contrasts first and the
        coefficients after them. Only the shape is checked, and a wrong
        shape raises ValueError; fit_models() checks contrasts in full.
    **kwargs
        Arguments of fit_lmm that have no name here, passed on as given (RE
        path only): theta_init, theta_bounds, boundary_tol, rhobeg,
        rhobeg_scale, maxfun, diagnostics_surface, diagnostics_path,
        surface_n_points, surface_theta_range, satterthwaite_eps. Any other
        name raises TypeError before anything is fitted, also for a model
        with no random effect.

    Notes
    -----
    The matrices are taken as given: no check of the rank of X or of the
    values of y, X, Z and the weights. fit_models() and build_design() are
    the checked route.

    A mixed-model fit with fewer than one residual degree of freedom, by the
    rule of FitStatus.LOW_DF, gets no test degrees of freedom: neither
    Satterthwaite nor Kenward-Roger is computed, whatever ddf says. It is
    returned with low_df True, df_test and ddf_method None, the four counts of
    the Satterthwaite calculation None in its diagnostics, and the other
    numbers the fitter produced. fit_models() is where it becomes a LOW_DF
    feature with every statistic NaN.

    Returns
    -------
    FeatureFit
        What the fitter produced. A fit that did not converge is returned
        with converged False, its numbers and the record of the optimiser's
        run; only a fit that raised an error has no numbers, and it carries
        the error. Whether a fit failed is decided where the fit object is
        built.
    """
    # Checked before anything is fitted: an error raised inside the fit below
    # is turned into a failed gene, and a mistyped setting is not a failed fit.
    _validate_boundary_check(boundary_check)
    _validate_theta_upper(theta_upper)
    _validate_optimizer_settings(optimizer, maxiter, tol)
    _validate_fit_lmm_keywords(kwargs, "fit_gene")

    n = len(y)
    p = X.shape[1]

    # Dispatch based on formula structure, not on runtime exceptions.
    # This is the single source of truth: the formula determines the path.
    is_lmm = Z is not None
    if is_lmm:
        _require_optimizer(optimizer)

    contrasts = _contrast_array(contrasts, p, "fit_gene")
    n_contrasts = 0 if contrasts is None else contrasts.shape[1]

    # Handle weights: copy to avoid mutating caller's array
    if weights is None:
        w = np.ones(n)
    else:
        w = weights.copy()

    # =====================================================================
    # FE path: weighted least squares with raw weights (matches lmFit)
    # =====================================================================
    if not is_lmm:
        w = np.maximum(w, _WEIGHT_FLOOR)
        # No weight rescaling — matches R's lmFit which uses raw voom weights

        result = fit_lm(y=y, X=X, weights=w, contrasts=contrasts)

        # FE path: classical df, no Satterthwaite/KR
        return FeatureFit(
            coefficients=_contrasts_then(result.contrast_estimate, result.beta),
            stdev_unscaled=_contrasts_then(result.contrast_stdev_unscaled, result.stdev_unscaled),
            sigma=result.sigma_e,
            df_resid=result.df_resid,
            converged=bool(result.converged),
            ave_expr=result.Amean,
            fitted_values=result.fitted_values,
            cov_unscaled=result.cov_unscaled,
        )

    # =====================================================================
    # RE path: linear mixed model with rescaled weights (matches run_lmm)
    # =====================================================================
    # Rescale weights to mean 1: required for consistent θ estimation
    # across genes. R's run_lmm() does this before calling lmer().
    w = w / np.mean(w)
    w = np.maximum(w, _WEIGHT_FLOOR)

    effective_ddf = _resolve_ddf(ddf, n)

    # fit_lmm computes the Satterthwaite degrees of freedom only where they
    # are the method. Under Kenward-Roger they are the fall-back, and are
    # computed below for a feature that needs them and for no other.
    compute_satt = effective_ddf == "Satterthwaite"

    # Fit the mixed model. No fallback to fit_lm — if fit_lmm converges
    # to θ=0, compute_rdf and compute_stdev_unscaled_lmm both gracefully
    # reduce to their FE equivalents (verified numerically). If fit_lmm
    # genuinely fails, the gene gets NaN → FitStatus.FAILED in eBayes.
    try:
        result = fit_lmm(
            y=y,
            X=X,
            Z=Z,
            block_sizes=block_sizes,
            weights=w,
            re_names=re_names,
            reml=reml,
            compute_satterthwaite=compute_satt,
            restart=restart,
            boundary_check=boundary_check,
            theta_upper=theta_upper,
            contrasts=contrasts,
            optimizer=optimizer,
            maxiter=maxiter,
            tol=tol,
            _skip_test_df_below_one_rdf=True,
            **kwargs,
        )

    except Exception as e:
        return _failed_feature(n, p, y, error=str(e), mixed=True, n_contrasts=n_contrasts)

    # A fit that did not converge, or has no usable residual variance, is
    # returned with the numbers the fitter left. It is not adjusted further
    # and carries no test degrees of freedom: fit_models() takes the method
    # from the first result that names one, and such a fit is not one to
    # take it from.
    usable = bool(result.converged) and np.isfinite(result.sigma_e) and result.sigma_e > 0

    # A fit below one residual degree of freedom is usable and is set aside
    # all the same, by the rule fit_lmm() skipped its Satterthwaite degrees of
    # freedom by. It gets no test degrees of freedom, and no Kenward-Roger
    # adjustment or fall-back; its other numbers are kept, for the fit object
    # to mask.
    low_df = _below_one_residual_df(result.converged, result.sigma_e, result.df_resid)
    has_test_df = usable and not low_df

    # Get base values from fit
    stdev_unscaled = _contrasts_then(result.contrast_stdev_unscaled, result.stdev_unscaled)
    cov_unscaled = result.cov_unscaled
    df_satterthwaite = result.df_satterthwaite if has_test_df else None
    ddf_method_used = effective_ddf if has_test_df else None
    diagnostics = result.diagnostics
    fell_back = False

    # Apply Kenward-Roger adjustment if requested
    if has_test_df and effective_ddf == "Kenward-Roger":
        try:
            # Slice Z into per-term blocks
            Z_blocks = []
            col = 0
            for bs in block_sizes:
                Z_blocks.append(Z[:, col : col + bs])
                col += bs

            vcov_beta = compute_vcov_beta_from_fit(
                X=X,
                Z_blocks=Z_blocks,
                theta=result.theta,
                sigma_e=result.sigma_e,
                weights=w,
            )

            # Compute KR adjustment
            kr_result = compute_kr_adjustment(
                theta=result.theta,
                sigma_e=result.sigma_e,
                vcov_beta=vcov_beta,
                X=X,
                Z_blocks=Z_blocks,
                weights=w,
                reml=reml,
                hypotheses=(np.vstack([contrasts.T, np.eye(p)]) if n_contrasts else None),
            )

            if kr_result.success:
                # The adjusted standard errors, and the adjusted matrix they
                # are the diagonal of, divided by sigma squared as they are.
                # A contrast's comes from the same adjusted matrix, with the
                # arithmetic of a coefficient's: the square root first, then
                # sigma, so that one weight of one repeats the coefficient
                # to the last bit.
                cov_unscaled = kr_result.vcov_adj / result.sigma_e**2
                stdev_unscaled = kr_result.stdev_unscaled_adj
                if n_contrasts:
                    of_contrasts = _contrast_stdev_unscaled(
                        contrasts, kr_result.vcov_adj, kr_result.vcov_adj
                    )
                    stdev_unscaled = _contrasts_then(of_contrasts / result.sigma_e, stdev_unscaled)
                df_satterthwaite = np.asarray(kr_result.df, dtype=np.float64)
                ddf_method_used = _kenward_roger_label(df_satterthwaite, kr_result.df_reasons)
            else:
                # KR failed, fall back to Satterthwaite
                ddf_method_used = f"Satterthwaite (KR fallback: {kr_result.fallback_reason})"
                fell_back = True

        except Exception as e:
            # KR computation failed, fall back to Satterthwaite
            ddf_method_used = f"Satterthwaite (KR error: {str(e)[:50]})"
            fell_back = True

    if fell_back:
        df_satterthwaite, diagnostics = _satterthwaite_after_the_fit(
            y=y,
            X=X,
            Z=Z,
            weights=w,
            block_sizes=block_sizes,
            result=result,
            reml=reml,
            eps=kwargs.get("satterthwaite_eps", _SATTERTHWAITE_EPS),
            contrasts=contrasts,
        )

    names = list(result.re_names)
    return FeatureFit(
        random_effects=_member_effects_by_grouping(result.b, block_sizes, names),
        coefficients=_contrasts_then(result.contrast_estimate, result.beta),
        stdev_unscaled=stdev_unscaled,
        sigma=result.sigma_e,
        df_resid=result.df_resid,
        converged=bool(result.converged),
        message=result.message,
        ave_expr=result.Amean,
        theta={name: result.theta[i] for i, name in enumerate(names)},
        sigma_u={name: result.sigma_u[i] for i, name in enumerate(names)},
        hit_boundary={name: bool(result.hit_lower_bound[i]) for i, name in enumerate(names)},
        at_boundary=bool(result.hit_lower_bound_any),
        df_test=df_satterthwaite,
        ddf_method=ddf_method_used,
        cov_unscaled=cov_unscaled,
        fitted_values=result.fitted_values,
        diagnostics=diagnostics,
        low_df=low_df,
    )


def _satterthwaite_after_the_fit(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    weights: np.ndarray,
    block_sizes: list[int],
    result: LMMResult,
    reml: bool,
    eps: float,
    contrasts: np.ndarray | None,
) -> tuple[np.ndarray, OptimizationDiagnostics | None]:
    """
    The Satterthwaite degrees of freedom of a finished fit, and its
    diagnostics with the four counts of that calculation filled in.

    For a feature that Kenward-Roger was asked for and not applied to. It is
    the calculation fit_lmm() makes with compute_satterthwaite=True, from the
    same data, weights, theta and sigma, and gives the same numbers to the
    last bit; under Kenward-Roger fit_lmm() is not asked for it, so that a
    feature the adjustment is applied to does not pay for a calculation
    whose result it would not use.

    Returns
    -------
    df : np.ndarray
        One value for each coefficient, or with contrasts for each contrast
        and then each coefficient. NaN in every entry, with a warning, if
        the calculation raises.
    diagnostics : OptimizationDiagnostics
        A copy of the fit's, with hessian_negative, hessian_near_zero,
        df_not_computed and df_at_lower_limit from this calculation.
    """
    p = X.shape[1]
    hypotheses = None if contrasts is None else np.vstack([contrasts.T, np.eye(p)])
    counts: tuple[int | None, int | None, int | None, int | None] = (None, None, None, None)
    try:
        df, *found = _satterthwaite_df_and_hessian_counts(
            y=y,
            X=X,
            Z=Z,
            weights=weights,
            block_sizes=block_sizes,
            theta=result.theta,
            sigma=result.sigma_e,
            reml=reml,
            eps=eps,
            hypotheses=hypotheses,
        )
        counts = tuple(found)
    except Exception as e:
        warnings.warn(f"Satterthwaite df computation failed: {e}", stacklevel=2)
        df = np.full(p if contrasts is None else p + contrasts.shape[1], np.nan)
    if result.diagnostics is None:
        return df, None
    diagnostics = replace(
        result.diagnostics,
        hessian_negative=counts[0],
        hessian_near_zero=counts[1],
        df_not_computed=counts[2],
        df_at_lower_limit=counts[3],
    )
    return df, diagnostics


def _resolve_ddf(ddf: str | None, n_samples: int) -> str | None:
    """
    The method for the test degrees of freedom, for a number of samples.

    "adaptive" is Kenward-Roger below 20 samples and Satterthwaite from 20,
    as dreamlet's. Anything else is returned as given. The same for every
    feature of an assay, so fit_models() records it once.
    """
    if ddf == "adaptive":
        return "Kenward-Roger" if n_samples < 20 else "Satterthwaite"
    return ddf


def _kenward_roger_label(df: np.ndarray, reasons) -> str:
    """
    The method label of a feature the Kenward-Roger adjustment is applied to.

    "Kenward-Roger" where every tested column has degrees of freedom.
    Otherwise "Kenward-Roger (df not computed: <reasons>)", with the reason
    of each column that has none, each reason once, in the order of the
    columns.
    """
    missing = np.flatnonzero(np.isnan(df))
    if missing.size == 0:
        return "Kenward-Roger"
    given = list(reasons) if reasons is not None else []
    named = [given[i] if i < len(given) and given[i] else "no reason given" for i in missing]
    return f"Kenward-Roger (df not computed: {'; '.join(dict.fromkeys(named))})"


def _contrasts_then(of_contrasts: np.ndarray | None, of_coefficients: np.ndarray) -> np.ndarray:
    """The values of the contrasts followed by those of the coefficients."""
    if of_contrasts is None:
        return of_coefficients
    return np.concatenate([of_contrasts, of_coefficients])


def _failed_feature(
    n: int, p: int, y: np.ndarray, error: str, mixed: bool, n_contrasts: int = 0
) -> FeatureFit:
    """
    The result of a feature that has no fit: the fitter raised an error, or
    fit_models() did not fit the feature or set its fit aside.

    Every number is NaN but the mean of the response, which describes the
    data and not the fit. With contrasts the per-column vectors have an
    entry for each contrast as well.
    """
    return FeatureFit(
        coefficients=np.full(n_contrasts + p, np.nan),
        stdev_unscaled=np.full(n_contrasts + p, np.nan),
        sigma=np.nan,
        df_resid=np.nan,
        converged=False,
        ave_expr=np.mean(y),
        theta={} if mixed else None,
        sigma_u={} if mixed else None,
        hit_boundary={} if mixed else None,
        fitted_values=np.full(n, np.nan),
        error=error,
    )


def fit_genes_parallel(
    Y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray | None,
    block_sizes: list[int] | None,
    weights_matrix: np.ndarray | None = None,
    re_names: list[str] | None = None,
    reml: bool = True,
    n_jobs: int = -1,
    backend: str = "loky",
    verbose: bool = False,
    ddf: Literal["Satterthwaite", "Kenward-Roger", "adaptive"] | None = "adaptive",
    restart: bool = True,
    boundary_check: str = "step",
    theta_upper: float = np.inf,
    contrasts: np.ndarray | None = None,
    optimizer: str = "bobyqa",
    maxiter: int = 100,
    tol: float = 1e-8,
    **kwargs,
) -> list[FeatureFit]:
    """
    Fit gene models in parallel using joblib.

    With contrasts, a (p, k) array of weights on the coefficients, every
    result has the contrasts in front of the coefficients, as fit_gene()
    describes. The array is used as given.

    Dispatches each gene to fit_gene(), which routes to fit_lmm (RE) or
    fit_lm (FE) based on Z. Weight rescaling convention is
    handled internally by fit_gene (RE: rescaled to mean 1, FE: raw).

    Parameters
    ----------
    Y : np.ndarray (n_genes, n_samples)
        Gene expression matrix
    X : np.ndarray (n_samples, p)
        Design matrix
    Z : np.ndarray (n_samples, q_total) or None
        Random effects indicator matrix. None → FE-only fitting.
        Built once per assay by build_model_matrices().
    block_sizes : List[int] or None
        Number of groups per RE term. None → FE-only fitting.
    weights_matrix : np.ndarray (n_genes, n_samples), optional
        Per-gene precision weights (raw voom weights)
    re_names : List[str], optional
        RE names
    reml : bool
        Restricted maximum likelihood (True, the default) or maximum
        likelihood (False), for a model with a random effect. A
        fixed-effects fit does not depend on it.
    n_jobs : int
        Parallel jobs. -1 = all cores
    backend : str
        Joblib backend
    verbose : bool
        If True, show this function's progress messages on standard error
        for the length of the call. They are always sent to the "dreampy"
        logger at level INFO, whatever this is; warnings do not depend on it.
    ddf : str, optional
        Degrees of freedom method (RE path only):
        - "Satterthwaite": Use Satterthwaite approximation
        - "Kenward-Roger": Use Kenward-Roger small-sample correction
        - "adaptive": Use KR if n < 20, else Satterthwaite (matches dreamlet)
        - None: Satterthwaite and Kenward-Roger are skipped. The test
          degrees of freedom are then n - p for a model without a random
          effect, and the trace-based residual degrees of freedom for a
          mixed model.
    restart : bool
        Run a fit once more after an unclean optimizer exit. Default True.
        RE path only; see fit_lmm.
    boundary_check : str
        What is done with a fit that ends with a theta at zero: "step"
        (default), "two_start" or "none". RE path only; see fit_lmm. An
        unknown value raises ValueError, also for a formula with no random
        effect.
    theta_upper : float
        Upper bound on every theta. Default infinity: no bound. RE path
        only; see fit_lmm. A value that is not a positive number raises
        ValueError, also for a formula with no random effect.
    optimizer : str
        "bobyqa" (default) or "lbfgsb". RE path only; see fit_lmm. With
        "bobyqa" and a random effect, Py-BOBYQA has to be installed:
        ImportError otherwise, and nothing falls back to "lbfgsb". An
        unknown value raises ValueError, also for a model with no random
        effect.
    maxiter : int
        Ten times this is Py-BOBYQA's limit on evaluations of the criterion
        in one run; for L-BFGS-B it is the limit on iterations. Default 100.
        RE path only; see fit_lmm. Not a whole number raises TypeError and
        below 1 ValueError, also for a model with no random effect.
    tol : float
        Py-BOBYQA's final trust-region radius; for L-BFGS-B both of its
        tolerances. Default 1e-8. RE path only; see fit_lmm. Not a number
        raises TypeError, and not finite or not above zero ValueError, also
        for a model with no random effect.
    contrasts : np.ndarray, optional
        Weights on the coefficients, (p, k), given to every gene; see
        fit_gene.
    **kwargs
        Arguments of fit_lmm that have no name here, passed on as given;
        see fit_gene. Any other name raises TypeError before any gene is
        fitted.

    Notes
    -----
    The matrices are taken as given: no check of the rank of X, of the
    shapes of Y and the weights, or of their values. fit_models() and
    build_design() are the checked route.

    Returns
    -------
    list of FeatureFit
        The result of each gene, in the order of the rows of Y; see
        fit_gene.
    """
    # Checked here, once, because fit_gene would otherwise raise in every worker.
    _validate_boundary_check(boundary_check)
    _validate_theta_upper(theta_upper)
    _validate_optimizer_settings(optimizer, maxiter, tol)
    _validate_fit_lmm_keywords(kwargs, "fit_genes_parallel")
    if Z is not None:
        _require_optimizer(optimizer)
    contrasts = _contrast_array(contrasts, X.shape[1], "fit_genes_parallel")

    if not JOBLIB_AVAILABLE:
        raise ImportError(
            "joblib is required for parallel fitting. Install with: pip install joblib"
        )

    n_genes = Y.shape[0]

    # Pre-slice data
    y_slices = [Y[i, :].copy() for i in range(n_genes)]
    if weights_matrix is not None:
        w_slices = [weights_matrix[i, :].copy() for i in range(n_genes)]
    else:
        w_slices = [None] * n_genes

    # Define single-gene fitting function
    def _fit_one_gene(i, y, w):
        result = fit_gene(
            y=y,
            X=X,
            Z=Z,
            block_sizes=block_sizes,
            weights=w,
            re_names=re_names,
            reml=reml,
            ddf=ddf,
            restart=restart,
            boundary_check=boundary_check,
            theta_upper=theta_upper,
            contrasts=contrasts,
            optimizer=optimizer,
            maxiter=maxiter,
            tol=tol,
            **kwargs,
        )
        return i, result

    # Progress bar
    with _progress_messages(verbose):
        if TQDM_AVAILABLE and verbose:
            iterator = tqdm(range(n_genes), desc="Fitting genes", file=sys.stderr)
        else:
            iterator = range(n_genes)
            _log.info(f"Fitting {n_genes} genes...")

        # Execute
        if n_jobs == 1:
            results_unordered = [_fit_one_gene(i, y_slices[i], w_slices[i]) for i in iterator]
        else:
            if THREADPOOLCTL_AVAILABLE:
                with threadpool_limits(limits=1, user_api="blas"):
                    results_unordered = Parallel(n_jobs=n_jobs, backend=backend)(
                        delayed(_fit_one_gene)(i, y_slices[i], w_slices[i]) for i in iterator
                    )
            else:
                if n_jobs != 1:
                    warnings.warn(
                        "threadpoolctl not available. Parallel execution may cause "
                        "BLAS thread oversubscription.",
                        stacklevel=2,
                    )
                results_unordered = Parallel(n_jobs=n_jobs, backend=backend)(
                    delayed(_fit_one_gene)(i, y_slices[i], w_slices[i]) for i in iterator
                )

    # Sort by index
    results = [r for _, r in sorted(results_unordered, key=lambda x: x[0])]

    return results


# =============================================================================
# High-Level API: fit_models()
# =============================================================================


def fit_models(
    Y: np.ndarray | AnnData,
    formula: str,
    metadata: pd.DataFrame | None = None,
    weights: np.ndarray | None = None,
    gene_names: np.ndarray | None = None,
    assay_name: str | None = None,
    reml: bool = True,
    ddf: Literal["Satterthwaite", "Kenward-Roger", "adaptive"] | None = "adaptive",
    n_jobs: int = 1,
    backend: str = "loky",
    verbose: bool = False,
    restart: bool = True,
    boundary_check: str = "step",
    on_redundant: str = "drop",
    theta_upper: float = np.inf,
    keep=None,
    contrasts=None,
    on_invalid: str = "raise",
    optimizer: str = "bobyqa",
    maxiter: int = 100,
    tol: float = 1e-8,
) -> DEFit:
    """
    Fit gene-wise linear (mixed) models.

    This is the Tier 1 API for model fitting. It wraps fit_genes_parallel()
    with formula parsing and design matrix construction.

    Parameters
    ----------
    Y : np.ndarray or AnnData
        Expression matrix. If ndarray: (genes × samples), typically log2 CPM.
        If AnnData: expects (samples × genes) in .X, will transpose internally.
        Every value must be finite.
    formula : str, Formula or Design
        Model formula, e.g., "~ condition + age + (1|donor)", or a design
        built from one by build_design(). A design is used as it is: nothing
        is checked or cleaned again and no warning about it is issued. Use
        one to fit the same model more than once, or to share it with
        estimate_weights().
        A left-hand side in a formula is ignored. A numeric or boolean
        column is fitted as one slope: an integer-coded category must be
        made categorical or text to be fitted as a factor. A variance
        component estimated from very few levels of a grouping variable is
        weak; dreampy fits it and does not warn.
    metadata : pd.DataFrame, optional
        Sample metadata with formula variables as columns, one row per
        sample, in the order of the samples of Y.
        If Y is AnnData and metadata is None, reads from Y.obs.
        If Y is AnnData and metadata is given, the metadata is used and its
        sample names are compared with those of Y: other names, or the same
        names in another order, raise. Metadata with an integer index has no
        names to compare and is taken to be in the order of Y. With array
        input nothing can be compared: the rows must be in the order of the
        samples of Y.
        Must not be given with a design.
    weights : np.ndarray, optional
        Precision weights matrix (genes × samples). If None, uses unweighted fit.
        If Y is AnnData and weights is None, reads from Y.layers['weights'] if present.
        Every weight must be positive and finite; a weight of zero is not a
        way to leave a sample out. The one exception is a gene whose weights
        are all NaN, which is how estimate_weights() marks a gene whose first
        fit did not succeed: it is reported as a failed gene.
    gene_names : np.ndarray, optional
        Gene identifiers (length must match Y.shape[0] for array, Y.shape[1] for AnnData).
        If None and Y is AnnData, reads from Y.var_names.
        If None and Y is array, uses numeric indices [0, 1, 2, ...].
    assay_name : str, optional
        Name of assay/cell type. Stored in DEFit for multi-assay pipelines.
    reml : bool
        Use REML estimation. Default: True
    ddf : str, optional
        Denominator degrees of freedom method:
        - "Satterthwaite": df adjustment only
        - "Kenward-Roger": vcov AND df adjustment (small-sample correction)
        - "adaptive" (default): Kenward-Roger if n_samples < 20, else
          Satterthwaite (matches dreamlet's ddf='adaptive')
        - None: Satterthwaite and Kenward-Roger are skipped. The test
          degrees of freedom are then n - p for a model without a random
          effect, and the trace-based residual degrees of freedom for a
          mixed model.
    n_jobs : int
        Number of parallel jobs. Default: 1 (sequential).
        Use -1 for all available cores.
    backend : str
        Joblib backend. Default: 'loky'
    verbose : bool
        If True, show this function's progress messages on standard error
        for the length of the call. They are always sent to the "dreampy"
        logger at level INFO, whatever this is; warnings do not depend on it.
    restart : bool
        If True (default), a gene whose optimizer run exits uncleanly is run
        once more from the point at which it stopped, and counts as converged
        if the second run exits cleanly or reaches the same criterion. If
        False, convergence is judged as in 0.1.2. Mixed models only.
    boundary_check : str
        What is done with a converged fit that has a variance parameter at
        exactly zero. Mixed models only.
        - "step" (default): a small step off zero is tried for each such
          parameter, and the gene is fitted once more only if that lowers the
          criterion.
        - "two_start": every such gene is fitted once more from a second
          starting point, and the better of the two fits is kept. On the
          Wells 2025 and Perez 2022 validation data this took 20 to 45% more
          function evaluations in the fitting step and changed about one fit
          in ten thousand.
        - "none": nothing.
        restart=False with boundary_check="none" gives the fitting of 0.1.2.
        Under any setting a few fits in ten thousand can stop at a local
        optimum, as they can in lme4, and a fit can differ slightly between
        one process and parallel workers.
    on_redundant : {"drop", "raise"}
        What to do when a term or a column of the formula adds nothing to the
        model. "drop" (default) removes it and issues a DesignWarning; the
        smaller model is the same model for everything reported. "raise"
        makes every such removal an error, before anything is fitted. See
        build_design(). No effect with a design, which keeps the setting it
        was built with.
    theta_upper : float
        Upper bound on the variance parameters the optimizer searches over
        (theta, the ratio of a random effect's standard deviation to the
        residual standard deviation). Default infinity: no bound, as in
        lme4. dreampy 0.1.2 stopped at 100; theta_upper=100 with
        restart=False and boundary_check="none" gives its fitting. A value
        that is not a positive number raises ValueError. Mixed models only.
    keep : list of str, optional
        What to store on the fit beyond what is always there. Default None:
        nothing. A list, tuple or set of names, or one name as a string.
        - "residuals": fit.residuals, genes × samples, what
          dp.residuals(fit, Y) gives: the response minus the fitted values.
        - "fitted_values": fit.fitted_values, genes × samples, what
          dp.fitted_values(fit) gives: the fixed part plus the member
          effects of the random effects.
        - "diagnostics_path": in each gene's entry of fit.diagnostics, the
          variance parameters the optimizer visited and the criterion at
          each. Mixed models, with any number of random effects.
        - "diagnostics_surface": in each gene's entry of fit.diagnostics,
          the criterion on a grid of 100 values of the variance parameter
          from 0 to 5. Mixed models with exactly one random effect. One
          hundred evaluations more for each gene.
        Each stored array takes genes × samples × 8 bytes. Both can be
        computed from the fit afterwards, with dp.residuals() and
        dp.fitted_values(); the path and the surface cannot. Always stored,
        and so not named here: the member effects, cov_unscaled, the weights
        if given, and the basic diagnostics of a mixed-model fit.
    contrasts : dict or pandas.DataFrame, optional
        Linear combinations of the coefficients to estimate and test with
        the model. Default None: the coefficients alone. A dictionary from
        the name of each contrast to an expression in the names of the
        coefficients, such as {"late_vs_early": "stage_late - stage_early"},
        or to a dictionary of weights, {"stage_late": 1, "stage_early": -1};
        or a DataFrame from dp.make_contrasts(), coefficients by contrasts.
        dp.coef_names() gives the names a formula produces. The contrasts
        are checked against the design before any gene is fitted, as
        dreampy.contrasts.check_contrasts describes.

        The fit then holds the contrasts in front of the coefficients:
        fit.test_names is the contrast names and then fit.coef_names, and
        coefficients, stdev_unscaled, df_resid_test and every statistic
        ebayes() adds have a column for each. fit.contrast_matrix
        (n_coef, n_contrasts) and fit.contrast_names record what was
        tested. coef_names, design_matrix, cov_unscaled and
        model_coefficients describe the model and are unchanged, and the
        columns of the coefficients are the same numbers as without
        contrasts. A feature that has no fit is NaN in every column.

        For each feature a contrast with weights l has the estimate
        l' beta and the unscaled standard deviation sqrt(l' C l), with C
        that feature's cov_unscaled. Its test degrees of freedom are n - p
        for a fixed-effects model and, for a mixed model, the Satterthwaite
        value of l, within the limits a coefficient's has. With weights
        this standard deviation is exact for each feature; limma's
        contrasts.fit, which dream uses, takes it from the correlation
        matrix of the unweighted design and is approximate there, so a
        weighted fixed-effects contrast differs from dream's in its
        standard deviation and in what follows from it.

        Mixed models: Satterthwaite only in this version.
    on_invalid : {"raise", "skip"}
        What to do with a contrast of a dictionary that names a coefficient
        this model does not have. Default "raise": a ValueError. "skip": the
        model is fitted without that contrast, and one ContrastWarning names
        each contrast skipped and why. This is for fitting one dictionary
        of contrasts to several models, some without every level. If every
        contrast is skipped the fit is the fit without contrasts. Any other
        fault in a contrast raises whatever on_invalid is, and so does any
        fault in a DataFrame.
    optimizer : {"bobyqa", "lbfgsb"}
        The optimiser of the variance parameters. Mixed models only.
        - "bobyqa" (default): Py-BOBYQA, the method of lme4's default
          optimiser. It has to be installed for a mixed model: if it is
          not, ImportError is raised before any gene is fitted. Nothing
          falls back to "lbfgsb".
        - "lbfgsb": scipy's L-BFGS-B. It runs only when asked for by this
          name. It can stop at a variance of zero that is not the optimum,
          so more of its boundary fits are wrong; boundary_check guards
          against that in part.
        If the optimiser raises on a gene, that gene is a failed feature
        with the error as its message; no other optimiser is tried. Any
        other value raises ValueError, also for a formula with no random
        effect.
    maxiter : int
        The budget of one run of the optimiser. Default 100. The two
        optimisers count it differently: Py-BOBYQA may evaluate the
        criterion up to ten times this number, and L-BFGS-B may take this
        number of iterations, each of several evaluations. Mixed models
        only. Not a whole number raises TypeError, and below 1 ValueError,
        also for a formula with no random effect.
    tol : float
        When a run of the optimiser stops. Default 1e-8. Py-BOBYQA's final
        trust-region radius; both tolerances of L-BFGS-B. Mixed models
        only. Not a number raises TypeError, and not finite or not above
        zero ValueError, also for a formula with no random effect.

    Raises
    ------
    ImportError
        For a mixed model with optimizer="bobyqa" when Py-BOBYQA is not
        installed.
    TypeError
        If keep is not a name or a collection of names.
    NotImplementedError
        If keep names "random_effect_variances", which is not computed in
        this version.
    ValueError
        Before any gene is fitted: if keep has a name that is not known; if
        it has a diagnostics name and the model fitted has no random effect,
        which includes a model whose random effects the design removed; or
        if it has "diagnostics_surface" and the model has more than one.
    TypeError, ValueError
        Before any gene is fitted: whatever dreampy.contrasts.check_contrasts
        raises for the contrasts, and a ValueError if on_invalid is not
        "raise" or "skip".
    ValueError
        Before any gene is fitted, and the same for a formula with and
        without a random effect: if Y is not two-dimensional or has a value
        that is NaN or infinite; if the weights do not have the shape of Y,
        or hold a value that is not positive and finite; if the metadata
        does not match the samples; and whatever build_design() raises for
        the formula.

    Returns
    -------
    DEFit
        Fitted model container with:
        - coefficients: (n_genes, n_coef) array
        - sigma: (n_genes,) array of residual SDs
        - sigma_u: Dict mapping RE names to (n_genes,) arrays
        - fit_status: (n_genes,) FitStatus enum array
        - assay_name: str if provided
        - ddf_method: str indicating which df method was used
        - etc.

    Notes
    -----
    This function:
    1. Parses the formula to extract fixed and random effects
    2. Builds the design matrix X from metadata
    3. Builds the random effects structure from grouping variables
    4. Fits gene-wise LMMs (if random effects) or LMs (if fixed only)
    5. Returns results in a DEFit container

    Some genes are not reported, without being fitted or after it. Each
    keeps its row, has NaN for every fitted statistic, takes no part in
    ebayes(), is listed by failed_genes(), and has its reason in fit_messages.

    With the status FitStatus.FAILED, as for a fit that raised an error or did
    not converge:

    - the response has a variance below 1e-5 across the samples, the
      threshold variancePartition uses;
    - the fixed-effect columns reproduce the response to rounding, so there
      is no residual variance to estimate;
    - the gene has no weights (every weight NaN).

    With the status FitStatus.LOW_DF:

    - for a mixed model, the fit has fewer than one residual degree of
      freedom: the random effects reproduce the data. Nothing went wrong in
      the fit; the model has no residual degrees of freedom for that gene.
      dreamlet drops such a gene before empirical Bayes. This can happen for
      many genes when the grouping variables between them have nearly a
      level per sample.

    For more control, use fit_genes_parallel() directly. It checks nothing.

    Example
    -------
    >>> # Array mode
    >>> from dreampy import log2cpm, compute_tmm_factors, fit_models
    >>> norm_factors = compute_tmm_factors(counts)
    >>> y = log2cpm(counts, norm_factors=norm_factors)
    >>> fit = fit_models(y, "~ condition + (1|donor)", metadata)

    >>> # AnnData mode
    >>> pb = estimate_weights(pb, "~ condition + (1|donor)")
    >>> fit = fit_models(pb, "~ condition + (1|donor)", assay_name="CD4_T")
    """

    _validate_boundary_check(boundary_check)
    _validate_theta_upper(theta_upper)
    _validate_optimizer_settings(optimizer, maxiter, tol)
    # The names to keep: checked here, and against the model once its design
    # is known, in both cases before anything is fitted.
    kept = _names_to_keep(keep, "fit_models", _KEEP_OF_FIT_MODELS)
    if not isinstance(on_invalid, str) or on_invalid not in ("raise", "skip"):
        raise ValueError(
            f"Unknown on_invalid={on_invalid!r}. Use 'raise' to stop on a contrast that names a "
            "coefficient this model does not have, or 'skip' to fit without that contrast."
        )

    # Imported here, not at the top of the module, to avoid a circular import
    from .de_types import create_de_fit_from_results
    from .design import Design, _design_for_call

    has_design = isinstance(formula, Design)

    # =================================================================
    # Handle AnnData input
    # =================================================================
    is_anndata = hasattr(Y, "X") and hasattr(Y, "obs")
    metadata_passed = metadata is not None

    if is_anndata:
        adata = Y

        # Extract Y matrix (transpose from samples×genes to genes×samples)
        if hasattr(adata.X, "toarray"):
            Y = adata.X.toarray().T
        else:
            Y = np.asarray(adata.X).T

        # Extract metadata from .obs if not provided. A design needs none.
        if metadata is None and not has_design:
            metadata = adata.obs

        # Extract gene_names from .var_names if not provided
        if gene_names is None:
            gene_names = adata.var_names.values

        # Extract weights from .layers['weights'] if present and not provided
        if weights is None and "weights" in adata.layers:
            # Transpose from samples×genes to genes×samples
            if hasattr(adata.layers["weights"], "toarray"):
                weights = adata.layers["weights"].toarray().T
            else:
                weights = np.asarray(adata.layers["weights"]).T

    # The response: two-dimensional and finite, or nothing is fitted.
    Y = _check_response(Y, "fit_models")
    n_genes, n_samples = Y.shape

    # Validate metadata is provided (required for both modes, unless a design is given)
    if not has_design:
        if metadata is None:
            raise ValueError(
                "metadata is required. For array input, pass metadata explicitly. "
                "For AnnData input, metadata is read from adata.obs."
            )

        if n_samples != len(metadata):
            raise ValueError(f"Y has {n_samples} samples but metadata has {len(metadata)} rows")

        # Metadata passed beside an AnnData: is it for these samples, in this order?
        if is_anndata and metadata_passed:
            _compare_sample_names(adata.obs.index, metadata.index, "fit_models")

    # Validate gene_names if provided
    if gene_names is not None:
        gene_names = np.asarray(gene_names)
        if len(gene_names) != n_genes:
            raise ValueError(
                f"gene_names length ({len(gene_names)}) does not match "
                f"number of genes in Y ({n_genes})"
            )

    # The weights: of the shape of the response, and positive and finite. A
    # gene whose weights are all NaN has none, and is not fitted.
    no_weights = np.zeros(n_genes, dtype=bool)
    if weights is not None:
        weights, no_weights = _check_weights(weights, Y.shape, "fit_models")

    # The design: built once for this assay from the formula, or used as given.
    # Each message about a formula is issued here, once, as a DesignWarning
    # that points at the caller.
    design = _design_for_call(
        formula,
        metadata,
        on_redundant,
        n_samples,
        function="fit_models",
        sample_names=adata.obs.index if is_anndata else None,
    )
    _check_keep_against_design(kept, design, "fit_models")

    # The contrasts: checked against the design before anything is fitted.
    # None when none were given, and when every one was skipped.
    contrast_frame = None
    if contrasts is not None:
        from .contrasts import check_contrasts

        contrast_frame = check_contrasts(contrasts, design, on_invalid=on_invalid, stacklevel=3)
    contrast_matrix = None if contrast_frame is None else contrast_frame.to_numpy(dtype=float)
    contrast_names = None if contrast_frame is None else list(contrast_frame.columns)
    n_contrasts = 0 if contrast_matrix is None else contrast_matrix.shape[1]

    # Copies, so that nothing in the fitting code can write to the design.
    X = np.array(design.X)
    coef_names = list(design.coef_names)
    Z = np.array(design.Z) if design.is_mixed else None
    block_sizes = list(design.block_sizes) if design.is_mixed else None
    re_names = list(design.grouping_names) if design.is_mixed else None
    formula_clean = design.formula.to_string()

    # Default weights
    if weights is None:
        weights_matrix = np.ones((n_genes, n_samples))
    else:
        weights_matrix = weights

    # Genes that are not fitted, each with its reason. The first reason that
    # applies is the one reported.
    not_fitted = _features_not_to_fit(Y, X)
    for i in np.flatnonzero(no_weights):
        not_fitted.setdefault(int(i), _NO_WEIGHTS_MESSAGE)
    to_fit = [i for i in range(n_genes) if i not in not_fitted]

    # Fit the others. They are fitted as if the genes set aside were not there.
    if to_fit:
        every_gene = len(to_fit) == n_genes
        fitted = fit_genes_parallel(
            Y=Y if every_gene else Y[to_fit],
            X=X,
            Z=Z,
            block_sizes=block_sizes,
            weights_matrix=weights_matrix if every_gene else weights_matrix[to_fit],
            re_names=re_names,
            reml=reml,
            n_jobs=n_jobs,
            backend=backend,
            verbose=verbose,
            ddf=ddf,
            restart=restart,
            boundary_check=boundary_check,
            theta_upper=theta_upper,
            contrasts=contrast_matrix,
            optimizer=optimizer,
            maxiter=maxiter,
            tol=tol,
            **(
                {
                    "diagnostics_path": "diagnostics_path" in kept,
                    "diagnostics_surface": "diagnostics_surface" in kept,
                }
                if Z is not None
                else {}
            ),
        )
    else:
        fitted = []

    # A mixed-model fit with fewer than one residual degree of freedom is not
    # reported: the random effects reproduce the data, and the fit has no
    # usable test. dreamlet keeps only genes with rdf >= 1 at this point. The
    # gene gets the status LOW_DF, not FAILED: the fit ran. The record of the
    # optimizer's run is kept; the statistics are not.
    if Z is not None:
        for j, result in enumerate(fitted):
            if _has_no_residual_df(result):
                failed = _failed_feature(
                    n_samples,
                    X.shape[1],
                    Y[to_fit[j]],
                    error=_NO_RESIDUAL_DF_MESSAGE,
                    mixed=True,
                    n_contrasts=n_contrasts,
                )
                failed.diagnostics = result.diagnostics
                failed.low_df = True
                fitted[j] = failed

    # One result per gene, in the order of Y.
    results = [None] * n_genes
    for j, i in enumerate(to_fit):
        results[i] = fitted[j]
    for i, reason in not_fitted.items():
        results[i] = _failed_feature(
            n_samples, X.shape[1], Y[i], error=reason, mixed=Z is not None, n_contrasts=n_contrasts
        )

    _warn_of_missing_test_df(results)

    # Use provided gene_names or fall back to numeric indices
    if gene_names is None:
        gene_names_final = np.arange(n_genes)
    else:
        gene_names_final = gene_names
    sample_names = np.array(design.sample_names)

    fit = create_de_fit_from_results(
        gene_results=results,
        gene_names=gene_names_final,
        sample_names=sample_names,
        formula=formula_clean,
        design_matrix=X,
        coef_names=coef_names,
        method="lmm" if Z is not None else "lm",
        reml=reml,
        weights=weights_matrix if weights is not None else None,
        assay_name=assay_name,
        design=design,
        ddf_method=_resolve_ddf(ddf, n_samples) if Z is not None else None,
        contrast_matrix=contrast_matrix,
        contrast_names=contrast_names,
    )
    # The outputs asked for are those the functions of model_outputs give
    # for this fit, so that stored and computed values are the same numbers.
    if "fitted_values" in kept or "residuals" in kept:
        from .model_outputs import fitted_values as _fitted_values
        from .model_outputs import residuals as _residuals

        stored = {}
        if "fitted_values" in kept:
            stored["fitted_values"] = _fitted_values(fit)
        if "residuals" in kept:
            stored["residuals"] = _residuals(fit, Y)
        fit = replace(fit, **stored)
    return fit


# =============================================================================
# Exports
# =============================================================================

__all__ = [  # noqa: RUF022
    # Data classes
    "LMMResult",
    "OptimizationDiagnostics",
    "CholeskyFactors",
    "ProfileResult",
    # High-level API
    "fit_models",
    # Core functions
    "fit_lmm",
    "fit_lm",
    "fit_gene",
    "fit_genes_parallel",
    # Satterthwaite
    "compute_satterthwaite_df_from_matrices",
    # Helpers
    "precompute_weighted_products",
    "profile_loglik",
    "compute_starting_theta",
]
