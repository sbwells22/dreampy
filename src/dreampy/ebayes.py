"""
Empirical Bayes Moderation in dreampy

Functions for empirical Bayes variance shrinkage and moderated statistics.
Matches limma::eBayes() and limma::squeezeVar() behavior.

Key Functions:
- trigamma_inverse(): Solve trigamma(y) = x via Newton-Raphson
- _fit_f_dist(): Fit scaled F-distribution to variances
- squeezeVar(): Shrink variances toward common prior
- eBayes(): Full empirical Bayes moderation pipeline
"""

import warnings
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import digamma, gammaln, polygamma
from scipy.stats import norm
from scipy.stats import t as t_dist

# Import DEFit for type hints - use TYPE_CHECKING to allow forward reference
# Actual import done inside ebayes() to avoid potential circular imports
if TYPE_CHECKING:
    from .de_types import DEFit


# =============================================================================
# Constants
# =============================================================================

# Variance floors used when the prior is estimated. Both are multiples of a
# median, and both are taken from limma 3.66.0.
#   Equal residual df (fitFDist):             x <- pmax(x, 1e-5 * m)
#   Unequal residual df (fitFDistUnequalDF1): xpos <- pmax(x, 1e-12 * m)
VARIANCE_FLOOR_FACTOR = 1e-5
_UNEQUAL_DF_FLOOR_FACTOR = 1e-12

# limma's warnings about exact-zero variances (fitFDist.R), reused word for word
# so that a user who searches for one finds limma's documentation of it.
_WARN_SOME_ZERO = "Zero sample variances detected, have been offset away from zero"
_WARN_MOST_ZERO = "More than half of residual variances are exactly zero: eBayes unreliable"

# Smallest p-value used when converting a t-statistic to a standardized z-score.
# Matches variancePartition::topTable(), which applies pmax(P.Value, 1e-300)
# before calling qnorm(). It caps |z_std| at about 37.07.
_Z_STD_P_FLOOR = 1e-300

__all__ = [
    "EBayesResult",
    "eBayes",
    "ebayes",
    "squeezeVar",
    "trigamma_inverse",
]


# =============================================================================
# Core Functions
# =============================================================================


def trigamma_inverse(x: np.ndarray) -> np.ndarray:
    """
    Solve trigamma(y) = x for y via Newton-Raphson.

    Parameters
    ----------
    x : np.ndarray
        Input values (positive). trigamma(y) approaches 0 as y→∞
        and approaches ∞ as y→0.

    Returns
    -------
    y : np.ndarray
        Values such that scipy.special.polygamma(1, y) ≈ x

    Notes
    -----
    Algorithm from limma::trigammaInverse():

    1. Handle edge cases:
       - x < 0: return NaN
       - x > 1e7: return 1/sqrt(x) (asymptotic)
       - x < 1e-6: return 1/x (asymptotic)

    2. Newton-Raphson iteration:
       y_new = y + trigamma(y) * (1 - trigamma(y)/x) / psigamma(y)

    3. Convergence: |y_new - y| / y < 1e-8

    Reference: limma/R/ebayes.R::trigammaInverse
    """
    x = np.asarray(x, dtype=np.float64)
    scalar_input = x.ndim == 0
    x = np.atleast_1d(x)

    y = np.empty_like(x)

    # Handle edge cases
    neg_mask = x < 0
    large_mask = x > 1e7
    small_mask = x < 1e-6
    normal_mask = ~neg_mask & ~large_mask & ~small_mask

    y[neg_mask] = np.nan
    y[large_mask] = 1.0 / np.sqrt(x[large_mask])
    y[small_mask] = 1.0 / x[small_mask]

    # Newton-Raphson for remaining values
    if np.any(normal_mask):
        x_valid = x[normal_mask]
        # Initial guess: 0.5 + 1/x
        y_iter = 0.5 + 1.0 / x_valid

        for _ in range(50):
            tri = polygamma(1, y_iter)  # trigamma
            psi = polygamma(2, y_iter)  # tetragamma (derivative of trigamma)

            # Newton step: y_new = y - f(y)/f'(y)
            # where f(y) = trigamma(y) - x
            # f'(y) = tetragamma(y)
            # Limma uses: y + tri*(1 - tri/x)/psi
            # which is equivalent to: y - (tri - x)/psi when simplified
            dif = tri * (1 - tri / x_valid) / psi
            y_iter = y_iter + dif

            if np.max(np.abs(dif / y_iter)) < 1e-8:
                break

        y[normal_mask] = y_iter

    return y[0] if scalar_input else y


def _apply_variance_floor(sigma_sq: np.ndarray) -> np.ndarray:
    """
    Move small and zero variances away from zero, as limma::fitFDist does.

    Used only when the prior is estimated on the equal-df path. The posterior
    variance of each gene is computed from its original value, not from the
    floored one.

    Parameters
    ----------
    sigma_sq : np.ndarray
        Variances that take part in estimating the prior. They must be finite.
        Exact zeros are allowed. Values a rounding error below zero are
        treated as zero.

    Returns
    -------
    sigma_sq_floored : np.ndarray
        The variances, none smaller than the floor.

    Warns
    -----
    UserWarning
        If some variances are exactly zero, or if more than half are. The
        texts are limma's. Only one of the two is given.

    Notes
    -----
    From limma 3.66.0, fitFDist.R:

        x <- pmax(x, 0)
        m <- median(x)
        if (m == 0) {
            warning("More than half of residual variances are exactly zero: ...")
            m <- 1
        } else {
            if (any(x == 0)) warning("Zero sample variances detected, ...")
        }
        x <- pmax(x, 1e-5 * m)

    The median is taken over all the values, zeros included. When more than
    half are zero the median is zero, and the floor becomes the absolute value
    1e-5, which does not depend on the scale of the data. limma calls the
    result unreliable in that case, and so does the warning.
    """
    s2 = np.maximum(np.asarray(sigma_sq, dtype=np.float64), 0.0)
    if s2.size == 0:
        return s2

    m = float(np.median(s2))
    if m == 0:
        # stacklevel 4: the caller of squeezeVar
        warnings.warn(_WARN_MOST_ZERO, UserWarning, stacklevel=4)
        m = 1.0
    elif np.any(s2 == 0):
        warnings.warn(_WARN_SOME_ZERO, UserWarning, stacklevel=4)

    return np.maximum(s2, VARIANCE_FLOOR_FACTOR * m)


def _logmdigamma(a: np.ndarray) -> np.ndarray:
    """
    Compute log(a) - digamma(a).

    This is a helper function used in fitFDistUnequalDF1.
    For large a, this approaches 1/(2a) asymptotically.

    Parameters
    ----------
    a : np.ndarray
        Input values (positive)

    Returns
    -------
    np.ndarray
        log(a) - digamma(a)

    Notes
    -----
    This function is numerically stable for all positive a.

    Reference: limma/R/fitFDist.R::logmdigamma
    """
    a = np.asarray(a, dtype=np.float64)
    return np.log(a) - digamma(a)


def _fit_f_dist(
    sigma_sq: np.ndarray,
    df: np.ndarray,
) -> tuple[float, float]:
    """
    Fit scaled F-distribution to observed variances.

    Parameters
    ----------
    sigma_sq : np.ndarray
        (n_genes,) observed residual variances (sigma^2)
    df : np.ndarray
        (n_genes,) residual degrees of freedom

    Returns
    -------
    s2_prior : float
        Prior variance (scale parameter)
    df_prior : float
        Prior degrees of freedom. Infinite when the variances are no more
        spread out than sampling alone predicts.

    Warns
    -----
    UserWarning
        If any variance that takes part is exactly zero. See
        _apply_variance_floor.

    Notes
    -----
    Algorithm from limma::fitFDist(), limma 3.66.0:

    1. Keep genes with finite, positive df and a finite variance that is not
       negative. Exact zeros are kept.
    2. Apply the variance floor: 1e-5 * median (see _apply_variance_floor).
    3. Moment estimation:
       - E[log(s²)] = digamma(df/2) - log(df/2) + log(s²_prior)
       - Var[log(s²)] = trigamma(df/2) + trigamma(df_prior/2)
    4. If the observed variance of log(s²) exceeds trigamma(df/2), solve for
       df_prior using trigamma_inverse, and compute s2_prior from the first
       moment.
    5. Otherwise the genes are no more variable than sampling predicts.
       df_prior is infinite and s2_prior is the mean of the floored variances,
       which is the maximum likelihood estimate of the scale in that case.

    limma has no lower limit on df_prior, and neither does this function. A
    very small df_prior is returned as it is.

    With fewer than two usable genes nothing can be estimated, and
    (nan, nan) is returned, on which squeezeVar raises. squeezeVar does not
    call this function in that case; the return is for a direct caller.

    Reference: limma/R/fitFDist.R::fitFDist
    """
    sigma_sq = np.asarray(sigma_sq, dtype=np.float64)
    df = np.asarray(df, dtype=np.float64)

    # Filter valid observations. A NaN in either array compares False.
    valid = np.isfinite(df) & (df > 0) & np.isfinite(sigma_sq) & (sigma_sq > -1e-15)
    if np.sum(valid) < 2:
        return np.nan, np.nan  # Nothing to estimate from

    d = df[valid]

    # Apply variance floor (warns if any variance is exactly zero)
    s2 = _apply_variance_floor(sigma_sq[valid])

    # Log-variance statistics
    log_s2 = np.log(s2)

    # Moment estimation
    # E[log(s²)] = ψ(d/2) - log(d/2) + log(s²_0)
    e_log_s2 = np.mean(log_s2)
    mean_digamma_term = np.mean(digamma(d / 2) - np.log(d / 2))

    # Var[log(s²)] = trigamma(d/2) + trigamma(d0/2)
    var_log_s2 = np.var(log_s2, ddof=1)
    mean_trigamma = np.mean(polygamma(1, d / 2))

    # Solve for df_prior
    target_trigamma = var_log_s2 - mean_trigamma
    if target_trigamma <= 0:
        # No excess variance: full shrinkage toward the pooled variance.
        # limma: df2 <- Inf; s20 <- mean(x)
        return float(np.mean(s2)), np.inf

    df_prior = 2 * trigamma_inverse(target_trigamma)

    # Compute s2_prior from first moment
    log_s2_prior = e_log_s2 - mean_digamma_term + digamma(df_prior / 2) - np.log(df_prior / 2)
    s2_prior = np.exp(log_s2_prior)

    return float(s2_prior), float(df_prior)


def _fit_f_dist_unequal_df1(
    x: np.ndarray,
    df1: np.ndarray,
) -> tuple[float, float]:
    """
    Fit scaled F-distribution with unequal df1 values per observation.

    This is the profile likelihood method used when residual degrees of
    freedom vary across genes (typical for LMMs with trace-based rdf).

    Parameters
    ----------
    x : np.ndarray
        (n_genes,) observed residual variances (sigma^2)
    df1 : np.ndarray
        (n_genes,) residual degrees of freedom (can vary per gene)

    Returns
    -------
    s2_prior : float
        Prior variance (scale parameter)
    df_prior : float
        Prior degrees of freedom (df2 in limma notation)

    Notes
    -----
    Algorithm from limma::fitFDistUnequalDF1():

    1. Keep genes with a finite variance that is not negative and df1 >= 0.01.
       Exact zeros are kept. At least two positive variances are needed.
    2. Apply variance floor: xpos = max(x, 1e-12 * m), where m is the median
       of the positive variances. limma gives no warning about zeros here.
    3. Compute transformed response: e = log(xpos) + logmdigamma(df1/2)
    4. Compute precision weights: w = 1 / trigamma(df1/2)
    5. Weighted mean: emean = sum(w * e) / sum(w)
    6. Optimize profile likelihood over df2:
       - Parameterize as par ∈ (0.5, 0.9998) where d2 = par / (1 - par)
       - Minimize -2 * log-likelihood of scaled F-distribution
    7. Recover scale: s20 = exp(emean - logmdigamma(d2))
    8. Return: scale = s20, df2 = 2 * d2

    The key difference from fitFDist is that this method:
    - Weights genes by 1/trigamma(df1/2) (more weight to genes with higher df)
    - Uses profile likelihood instead of moment matching
    - Properly handles varying df1 across genes

    Reference: limma/R/fitFDist.R::fitFDistUnequalDF1
    """
    x = np.asarray(x, dtype=np.float64)
    df1 = np.asarray(df1, dtype=np.float64)
    n = len(x)

    # Handle length mismatch
    if len(df1) == 1:
        df1 = np.full(n, df1[0])
    elif len(df1) != n:
        raise ValueError(f"x and df1 are different lengths: {n} vs {len(df1)}")

    # =========================================================================
    # Filter valid observations
    # =========================================================================
    # Mark invalid: NA, x < 0, df1 < 0.01. Exact zeros stay in and are floored
    # below, as in limma. Only positive variances count as informative.
    valid = np.isfinite(x) & (x >= 0) & np.isfinite(df1) & (df1 >= 0.01)
    n_informative = np.sum(valid & (x > 0))

    if n_informative < 2:
        return np.nan, np.nan

    # Work with valid subset
    x_valid = x[valid]
    df1_valid = df1[valid]

    # =========================================================================
    # Apply variance floor (matching limma)
    # =========================================================================
    # limma: m <- median(x[i]) with i the informative (positive) values;
    #        xpos <- pmax(x, 1e-12 * m)
    m = np.median(x_valid[x_valid > 0])
    xpos = np.maximum(x_valid, _UNEQUAL_DF_FLOOR_FACTOR * m)

    # =========================================================================
    # Compute transformed response and weights
    # =========================================================================
    # d1 = df1 / 2 (half degrees of freedom, used in F-distribution parameterization)
    d1 = df1_valid / 2.0

    # z = log(xpos)
    z = np.log(xpos)

    # e = log(x) + logmdigamma(d1) = log(x) + log(d1) - digamma(d1)
    # This is the "normalized" log-variance that has mean = log(s20) + logmdigamma(d2)
    e = z + _logmdigamma(d1)

    # Precision weights: w = 1 / trigamma(d1)
    # Genes with higher df1 get more weight (more precise variance estimates)
    w = 1.0 / polygamma(1, d1)

    # =========================================================================
    # Weighted mean of e
    # =========================================================================
    emean = np.sum(w * e) / np.sum(w)

    # =========================================================================
    # Precompute for likelihood
    # =========================================================================
    # d1 * xpos is used repeatedly in the likelihood
    d1x = d1 * xpos

    # =========================================================================
    # Profile likelihood optimization
    # =========================================================================
    # We parameterize d2 = par / (1 - par) where par ∈ (0, 1)
    # This ensures d2 > 0 and allows bounded optimization
    # par = 0.5 => d2 = 1 (df2 = 2)
    # par = 0.9998 => d2 ≈ 4999 (df2 ≈ 9998)

    def minus_twice_log_lik(par: float) -> float:
        """
        Compute -2 * log-likelihood as function of par.

        The scaled F-distribution has density:
        f(x; df1, df2, s0) = F(x/s0; df1, df2) / s0

        where F is the standard F-distribution density.

        Log-likelihood for observation i:
        ll_i = log(Gamma(d1_i + d2)) - log(Gamma(d1_i)) - log(Gamma(d2))
               + d1_i * log(d1_i) + d2 * log(d2)
               - d1_i * log(s20) - d2 * log(s20)
               - (d1_i + d2) * log(d1_i * x_i / s20 + d2)

        After profiling out s20 using emean, the terms involving s20 simplify.
        """
        # Transform to d2 (half of df2)
        d2 = par / (1.0 - par)

        # Profile scale parameter: s20 = exp(emean - logmdigamma(d2))
        # This is derived from setting derivative of likelihood w.r.t. log(s20) to zero
        # Combined term: d2 * s20 = d2 * exp(emean - logmdigamma(d2))
        d2s20 = d2 * np.exp(emean - _logmdigamma(d2))

        # Log-likelihood terms (dropping constants that don't depend on d2)
        # ll = sum( -(d1+d2)*log(1 + d1*x/(d2*s20)) - d1*log(d2*s20)
        #           + lgamma(d1+d2) - lgamma(d2) )
        #
        # Note: lgamma(d1) terms are constant w.r.t. d2, so omitted

        ll_terms = (
            -(d1 + d2) * np.log1p(d1x / d2s20) - d1 * np.log(d2s20) + gammaln(d1 + d2) - gammaln(d2)
        )

        return -2.0 * np.sum(ll_terms)

    # Optimize over par in (0.5, 0.9998)
    # Lower bound 0.5 => df2 >= 2 (reasonable minimum)
    # Upper bound 0.9998 => df2 <= ~10000 (practical maximum)
    try:
        result = minimize_scalar(
            minus_twice_log_lik, bounds=(0.5, 0.9998), method="bounded", options={"xatol": 1e-10}
        )
        par_opt = result.x
    except (ValueError, RuntimeError):
        # Optimization failed - return NaN
        return np.nan, np.nan

    # =========================================================================
    # Recover parameters
    # =========================================================================
    d2_opt = par_opt / (1.0 - par_opt)

    # Scale parameter: s20 = exp(emean - logmdigamma(d2))
    s20 = np.exp(emean - _logmdigamma(d2_opt))

    # df_prior = 2 * d2 (convert from half-df to full df)
    df_prior = 2.0 * d2_opt

    # =========================================================================
    # Validation
    # =========================================================================
    if not np.isfinite(s20) or s20 <= 0:
        return np.nan, np.nan
    if not np.isfinite(df_prior) or df_prior <= 0:
        return np.nan, np.nan

    return float(s20), float(df_prior)


def squeezeVar(
    sigma_sq: np.ndarray,
    df: np.ndarray,
    robust: bool = False,
) -> tuple[np.ndarray, float, float]:
    """
    Squeeze gene-wise variances toward common prior.

    Parameters
    ----------
    sigma_sq : np.ndarray
        (n_genes,) observed residual variances
    df : np.ndarray
        (n_genes,) residual degrees of freedom (can be non-integer for LMMs)
    robust : bool
        If True, use robust fitting (winsorized variances). NOT YET IMPLEMENTED.

    Returns
    -------
    s2_post : np.ndarray
        (n_genes,) posterior variance estimates
    s2_prior : float
        Estimated prior variance
    df_prior : float
        Estimated prior degrees of freedom

    Notes
    -----
    Posterior variance is:
    s²_post = (df * s² + df_prior * s²_prior) / (df + df_prior)

    This is a weighted average, with more shrinkage when:
    - df is small (uncertain observed variance)
    - df_prior is large (strong prior)

    **Dispatch logic (matching limma::squeezeVar):**
    - If all df values are identical: use legacy fitFDist (moment matching)
    - If df values vary: use fitFDistUnequalDF1 (profile likelihood)

    This matters for LMMs where trace-based rdf varies per gene.

    A gene is usable for the prior when its df is finite and above zero and
    its variance is finite and not negative. A variance of exactly zero is
    usable.

    Edge case handling, as in limma 3.66.0 unless stated:
    - Fewer than three variances in total: returned unshrunk, df_prior = 0,
      and never an error. limma returns the variances themselves as the prior
      variance; this function returns the median over the usable genes, which
      for usable input is the value limma::eBayes goes on to use, and NaN
      where no gene is usable. A gene with missing df gets NaN (see below).
    - Three or more variances, fewer than two usable genes: ValueError. This
      is stricter than limma 3.66.0 ON PURPOSE. limma raises the same error
      with no usable gene and returns the variances unshrunk, df.prior 0,
      with exactly one. One gene says nothing about how variances are spread,
      and dreampy does not hand back a result that looks like empirical Bayes
      and is not. Do not "restore" limma's behaviour here in a parity pass.
    - Two or more usable genes, but the estimator has no value: the same
      ValueError, as in limma. This is the unequal-df path with fewer than
      two positive variances.
    - df_prior = inf: every gene gets s2_prior (full shrinkage). This happens
      when the variances are no more spread out than sampling predicts.
    - Variance missing, df > 0: the gene is left out of the prior and its
      s2_post is NaN
    - Exact-zero variances are kept and floored when the prior is estimated;
      see _apply_variance_floor for the equal-df path and
      _fit_f_dist_unequal_df1 for the unequal-df path. The gene's own s2_post
      is computed from its original value.

    The two ways for a gene to be without degrees of freedom are different
    things and are treated differently:
    - df missing (NaN) means a missing or failed fit. The gene is left out of
      the prior and its s2_post is always NaN: under a finite prior, under an
      infinite prior, and among fewer than three variances. This is dreampy's
      own rule. limma has no such gene; given one, it chooses the equal-df
      estimator even when the other df differ.
    - df of zero (or below) means zero residual information. The gene is left
      out of the prior and is shrunk all the way to it: s2_post = s2_prior, as
      in limma. Among fewer than three variances nothing is shrunk, and the
      gene keeps its own variance, as in limma.

    Raises
    ------
    ValueError
        "Could not estimate prior df ...", in the two cases above.

    Warns
    -----
    UserWarning
        On the equal-df path, if any variance that takes part in the prior is
        exactly zero. The texts are limma's.

    Reference: limma/R/squeezeVar.R
    """
    sigma_sq = np.asarray(sigma_sq, dtype=np.float64)
    df = np.asarray(df, dtype=np.float64)

    if robust:
        raise NotImplementedError("Robust squeezeVar not yet implemented")

    # Usable for the prior. A NaN in either array compares False.
    usable = np.isfinite(df) & (df > 0) & np.isfinite(sigma_sq) & (sigma_sq >= 0)
    n_usable = int(np.sum(usable))

    # =========================================================================
    # Fewer than three variances: no empirical Bayes, and no error
    # =========================================================================
    # limma: if(n < 3L) return(list(var.post=var,var.prior=var,df.prior=0))
    # The count is of all the values, not only the usable ones.
    if sigma_sq.size < 3:
        s2_prior = float(np.median(sigma_sq[usable])) if n_usable > 0 else np.nan
        # Nothing is shrunk. A gene with missing df was not fitted and gets
        # no variance; any other gene keeps its own, as in limma.
        s2_post = np.where(np.isnan(df), np.nan, sigma_sq)
        return s2_post, s2_prior, 0.0

    # =========================================================================
    # Three or more variances: two usable genes are needed
    # =========================================================================
    # Stricter than limma 3.66.0 on purpose: limma returns the variances
    # unshrunk when exactly one gene is usable. See the docstring.
    if n_usable < 2:
        raise ValueError(
            f"Could not estimate prior df: {n_usable} of {sigma_sq.size} features are "
            "usable, and at least two are needed. A feature is usable when its residual "
            "degrees of freedom are finite and above zero and its variance is finite and "
            "not negative. (limma 3.66.0 returns the variances unshrunk when exactly one "
            "feature is usable; dreampy raises.)"
        )

    # =========================================================================
    # Determine whether to use legacy mode (all df identical) or unequal df1
    # =========================================================================
    # This matches limma's logic:
    #   legacy <- identical(min(dfp), max(dfp))
    # where dfp = df[df > 0]. A NaN df compares False and is left out.

    df_valid = df[df > 0]

    # Check if all df values are identical
    df_min = np.min(df_valid)
    df_max = np.max(df_valid)
    legacy = df_min == df_max  # Use exact equality like R's identical()

    # =========================================================================
    # Fit F-distribution using appropriate method
    # =========================================================================
    if legacy:
        # All df are equal - use moment matching (faster, equivalent)
        s2_prior, df_prior = _fit_f_dist(sigma_sq, df)
    else:
        # df vary - use profile likelihood method
        s2_prior, df_prior = _fit_f_dist_unequal_df1(sigma_sq, df)

    # =========================================================================
    # The estimator had no value to return
    # =========================================================================
    # limma: if(anyNA(df.prior)) stop("Could not estimate prior df")
    if np.isnan(s2_prior) or np.isnan(df_prior):
        how = (
            "the degrees of freedom are equal"
            if legacy
            else "the degrees of freedom are unequal, in which case at least two "
            "positive variances are needed"
        )
        raise ValueError(
            f"Could not estimate prior df: the estimate from {n_usable} usable features "
            f"of {sigma_sq.size} has no value ({how})."
        )

    # =========================================================================
    # Compute posterior variances
    # =========================================================================
    if np.isinf(df_prior):
        # Full shrinkage to prior, for every gene that was fitted.
        # limma's .squeezeVar fills every position; a gene with missing df was
        # not fitted and stays NaN (see the docstring).
        s2_post = np.where(np.isnan(df), np.nan, float(s2_prior))
    else:
        # Normal case: weighted average. Neither estimator returns a prior df
        # of zero, so there is no unshrunk case here.
        # s2_post = (df * s2 + df_prior * s2_prior) / (df + df_prior)
        df_safe = np.maximum(df, 0)
        s2_post = (df_safe * sigma_sq + df_prior * s2_prior) / (df_safe + df_prior)
        # For genes with df <= 0, use prior. A NaN df stays NaN.
        s2_post = np.where(df <= 0, s2_prior, s2_post)

    return s2_post, s2_prior, df_prior


def tmixture_vector(
    tstat: np.ndarray,
    stdev_unscaled: np.ndarray,
    df: np.ndarray,
    proportion: float,
    v0_lim: tuple[float, float] | None = None,
) -> float:
    """
    Estimate coefficient prior variance from t-statistics using order statistics.

    Assumes DE genes have t-stats from sqrt(1 + v0/v1) * t(df), where v1 = stdev_unscaled^2
    and v0 (var.prior) is to be estimated.

    Parameters
    ----------
    tstat : np.ndarray
        (n_genes,) t-statistics for one coefficient
    stdev_unscaled : np.ndarray
        (n_genes,) unscaled standard errors for that coefficient
    df : np.ndarray
        (n_genes,) degrees of freedom
    proportion : float
        Expected proportion of DE genes
    v0_lim : tuple of (float, float), optional
        Bounds for v0 estimate

    Returns
    -------
    v0 : float
        Estimated coefficient prior variance, or np.nan if estimation fails

    Notes
    -----
    Reference: limma/R/ebayes.R::tmixture.vector
    """
    # Remove missing values
    valid = np.isfinite(tstat) & np.isfinite(stdev_unscaled) & np.isfinite(df)
    if not np.any(valid):
        return np.nan

    tstat = np.abs(tstat[valid].copy())
    stdev_unscaled = stdev_unscaled[valid].copy()
    df = df[valid].copy()

    # ntarget t-statistics will be used for estimation
    ngenes = len(tstat)
    ntarget = int(np.ceil(proportion / 2 * ngenes))
    if ntarget < 1:
        return np.nan

    # If ntarget is very small, ensure p at least matches selected proportion
    # This ensures ptarget < 1
    p = max(ntarget / ngenes, proportion)

    # Method requires equal df - standardize to MaxDF
    MaxDF = np.max(df)
    if MaxDF <= 0:
        return np.nan

    # Transform t-stats to common df using quantile mapping
    needs_transform = df < MaxDF
    if np.any(needs_transform):
        # P(T > |t|) at original df, using log for numerical stability
        tail_log_p = t_dist.logsf(tstat[needs_transform], df[needs_transform])
        # Transform to t-stat at MaxDF with same tail probability
        tstat[needs_transform] = t_dist.isf(np.exp(tail_log_p), MaxDF)
        df[needs_transform] = MaxDF

    # Select top ntarget statistics
    order = np.argsort(tstat)[::-1]  # descending
    top_idx = order[:ntarget]
    tstat_top = tstat[top_idx]
    v1 = stdev_unscaled[top_idx] ** 2

    # Compare to order statistics
    r = np.arange(1, ntarget + 1)
    p0 = 2 * t_dist.sf(tstat_top, MaxDF)  # Two-tailed p-value under null

    # Expected quantile under mixture
    ptarget = ((r - 0.5) / ngenes - (1 - p) * p0) / p

    # Estimate v0 for each top gene
    v0 = np.zeros(ntarget)
    pos = ptarget > p0
    if np.any(pos):
        # Inverse quantile at target p
        qtarget = t_dist.isf(ptarget[pos] / 2, MaxDF)
        # v0 such that sqrt(1 + v0/v1) * t_null = t_obs
        # => v0 = v1 * ((t_obs/qtarget)^2 - 1)
        v0[pos] = v1[pos] * ((tstat_top[pos] / qtarget) ** 2 - 1)

    # Apply limits if provided
    if v0_lim is not None:
        v0 = np.clip(v0, v0_lim[0], v0_lim[1])

    # Return mean of non-negative estimates
    v0 = np.maximum(v0, 0)
    return float(np.mean(v0))


def tmixture_matrix(
    tstat: np.ndarray,
    stdev_unscaled: np.ndarray,
    df: np.ndarray,
    proportion: float,
    v0_lim: tuple[float, float] | None = None,
) -> np.ndarray:
    """
    Estimate coefficient prior variance for each coefficient column.

    Parameters
    ----------
    tstat : np.ndarray
        (n_genes, n_coef) t-statistics
    stdev_unscaled : np.ndarray
        (n_genes, n_coef) unscaled standard errors
    df : np.ndarray
        (n_genes,) degrees of freedom
    proportion : float
        Expected proportion of DE genes
    v0_lim : tuple of (float, float), optional
        Bounds for v0 estimate

    Returns
    -------
    v0 : np.ndarray
        (n_coef,) estimated coefficient prior variances

    Notes
    -----
    Reference: limma/R/ebayes.R::tmixture.matrix
    """
    _n_genes, n_coef = tstat.shape
    v0 = np.zeros(n_coef)

    for j in range(n_coef):
        v0[j] = tmixture_vector(tstat[:, j], stdev_unscaled[:, j], df, proportion, v0_lim)

    return v0


def t_statistic_and_p_value(
    estimate: np.ndarray,
    stdev_unscaled: np.ndarray,
    variance: np.ndarray,
    df: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    The t-statistic of each estimate and its two-sided p-value.

    The one place a statistic is made from an estimate: eBayes() calls it
    with the posterior variances and the total degrees of freedom.

        se = stdev_unscaled * sqrt(variance)
        t  = estimate / se
        p  = 2 * P(T_df > |t|)

    Parameters
    ----------
    estimate : np.ndarray
        (n_genes, n_columns) estimates: coefficients or contrasts.
    stdev_unscaled : np.ndarray
        (n_genes, n_columns) unscaled standard deviations.
    variance : np.ndarray
        (n_genes,) variance of each gene, or any shape that broadcasts
        against estimate. A posterior variance gives a moderated statistic,
        a residual variance an ordinary one.
    df : np.ndarray
        Degrees of freedom of each test: a scalar, (n_genes,), or
        (n_genes, n_columns).

    Returns
    -------
    t : np.ndarray
        (n_genes, n_columns). NaN where the standard error is not a positive
        finite number: zero, whatever the estimate, negative, infinite or
        NaN. limma would report an infinite t for a standard error of zero.
    p_value : np.ndarray
        (n_genes, n_columns). NaN where t is NaN, and where the degrees of
        freedom are NaN, zero or negative; t is still reported there.
        Infinite degrees of freedom give the normal distribution. The
        p-value is not floored: it is zero where it underflows.
    """
    estimate = np.asarray(estimate, dtype=np.float64)
    stdev_unscaled = np.asarray(stdev_unscaled, dtype=np.float64)
    variance = np.asarray(variance, dtype=np.float64)
    if estimate.ndim == 2 and variance.ndim == 1:
        variance = variance[:, np.newaxis]
    df = np.asarray(df, dtype=np.float64)
    if estimate.ndim == 2 and df.ndim == 1:
        df = df[:, np.newaxis]
    df = np.broadcast_to(df, estimate.shape)

    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(variance) * stdev_unscaled
        usable = (se > 0) & np.isfinite(se)
        t = np.where(usable, estimate / np.where(usable, se, 1.0), np.nan)

    # Degrees of freedom must be positive. NaN compares False, so it is excluded too.
    valid_df = df > 0
    p_value = 2.0 * t_dist.sf(np.abs(t), df=np.where(valid_df, df, 1.0))
    return t, np.where(valid_df, p_value, np.nan)


@dataclass
class EBayesResult:
    """
    Results from empirical Bayes moderation.
    """

    # Prior estimates
    s2_prior: float
    df_prior: float

    # Posterior variances
    s2_post: np.ndarray
    df_total: np.ndarray

    # Moderated statistics
    t: np.ndarray  # Moderated t-statistics
    p_value: np.ndarray  # P-values from moderated t

    # Optional additional statistics
    z_std: np.ndarray | None = None  # Standardized z-scores
    lods: np.ndarray | None = None  # Log-odds of DE (B statistic)
    var_prior: np.ndarray | None = None  # (n_coef,) coefficient prior variance for B statistic


def eBayes(
    coefficients: np.ndarray,
    stdev_unscaled: np.ndarray,
    sigma_sq: np.ndarray,
    df_resid: np.ndarray,
    df_resid_test: np.ndarray | None = None,
    robust: bool = False,
    proportion: float = 0.01,
    stdev_coef_lim: tuple[float, float] = (0.1, 4.0),
) -> EBayesResult:
    """
    Apply empirical Bayes moderation to fitted models.

    Parameters
    ----------
    coefficients : np.ndarray
        (n_genes, n_coef) coefficient estimates
    stdev_unscaled : np.ndarray
        (n_genes, n_coef) unscaled standard deviations
    sigma_sq : np.ndarray
        (n_genes,) residual variances
    df_resid : np.ndarray
        (n_genes,) residual degrees of freedom for eBayes variance shrinkage
    df_resid_test : np.ndarray, optional
        (n_genes, n_coef) residual degrees of freedom for hypothesis testing.
        If None, uses df_resid broadcast to all coefficients.
        When Satterthwaite df is available, this provides per-coefficient df.
    robust : bool
        Use robust fitting (winsorized variances)
    proportion : float
        Expected proportion of DE genes (for B statistic)
    stdev_coef_lim : tuple of (float, float)
        Limits on coefficient standard deviation for B statistic estimation.
        Default (0.1, 4.0) matches limma.

    Returns
    -------
    EBayesResult
        Contains:
        - s2_prior, df_prior: prior estimates
        - s2_post: posterior variances
        - df_total: (n_genes, n_coef) min(df_prior + df_resid_test, df_pooled)
        - t: moderated t-statistics
        - p_value: p-values from moderated t
        - z_std: standardized z-scores (for cross-assay comparison)
        - lods: log-odds of differential expression
        - var_prior: (n_coef,) coefficient prior variances

    Notes
    -----
    The moderated t-statistic is:
        t = β / (sqrt(s²_post) * stdev_unscaled)

    P-values use t-distribution with df = df_total (per gene AND coefficient).

    Reference: limma/R/ebayes.R::eBayes
    """
    _n_genes, n_coef = coefficients.shape

    # Squeeze variances (uses scalar df_resid per gene)
    s2_post, s2_prior, df_prior = squeezeVar(sigma_sq, df_resid, robust=robust)

    # Build df_resid_test if not provided
    # If provided, it's (n_genes, n_coef) with per-coefficient Satterthwaite df
    # If not provided, broadcast df_resid to all coefficients
    if df_resid_test is None:
        df_resid_test = np.tile(df_resid[:, np.newaxis], (1, n_coef))

    # Total degrees of freedom with pooled cap (Bug #23 fix)
    # limma: df.total <- pmin(df.residual + df.prior, sum(df.residual))
    # Now (n_genes, n_coef) shape
    df_total = df_resid_test + df_prior
    df_pooled = np.nansum(df_resid)  # Pool uses scalar df for shrinkage
    df_total = np.minimum(df_total, df_pooled)

    # Moderated t-statistics and their p-values: each gene AND coefficient
    # has its own df_total. No statistic without a usable standard error,
    # which covers failed genes, whose inputs are NaN.
    t, p_value = t_statistic_and_p_value(coefficients, stdev_unscaled, s2_post, df_total)

    # Compute standardized z-scores for cross-assay comparison
    z_std = _compute_z_std(t, df_total)

    # Compute coefficient prior variance for B statistic (Bug #21 fix)
    # limma: var.prior.lim <- stdev.coef.lim^2 / median(s2.prior)
    s2_prior_median = np.median(s2_prior) if np.ndim(s2_prior) > 0 else s2_prior
    if s2_prior_median > 0:
        var_prior_lim = (
            stdev_coef_lim[0] ** 2 / s2_prior_median,
            stdev_coef_lim[1] ** 2 / s2_prior_median,
        )
    else:
        var_prior_lim = None

    # For tmixture estimation, use scalar df per gene (df_resid + df_prior)
    # tmixture_matrix expects (n_genes,) df, not per-coefficient
    df_for_tmix = df_resid + df_prior
    df_for_tmix = np.minimum(df_for_tmix, df_pooled)
    var_prior = tmixture_matrix(t, stdev_unscaled, df_for_tmix, proportion, var_prior_lim)

    # Handle NA in var_prior - limma falls back to 1/s2_prior
    if np.any(np.isnan(var_prior)):
        fallback = 1.0 / s2_prior if s2_prior > 0 else 1.0
        var_prior = np.where(np.isnan(var_prior), fallback, var_prior)

    # Compute log-odds of DE (B statistic) using correct limma formula
    # Bug #54 fix: In R's variancePartition eBayes for MArrayLM2, lods is
    # computed inside limma::eBayes (Phase 2) using scalar rdf + df_prior,
    # NOT per-coefficient Satterthwaite df. The Satterthwaite df_total is
    # only used for t-statistics and p-values (Phase 3). Since lods is never
    # recomputed after Phase 3, it retains the scalar-based df.
    # df_for_tmix already holds the correct scalar df; broadcast to (n_genes, n_coef).
    df_total_lods = np.tile(df_for_tmix[:, np.newaxis], (1, n_coef))
    lods = _compute_lods(t, stdev_unscaled, df_total_lods, df_prior, proportion, var_prior)

    return EBayesResult(
        s2_prior=s2_prior,
        df_prior=df_prior,
        s2_post=s2_post,
        df_total=df_total,
        t=t,
        p_value=p_value,
        z_std=z_std,
        lods=lods,
        var_prior=var_prior,
    )


def _compute_z_std(
    t: np.ndarray,
    df: np.ndarray,
) -> np.ndarray:
    """
    Convert t-statistics to standardized z-scores.

    Each t-statistic is replaced by the standard normal quantile that has the
    same two-sided p-value, keeping the sign of t. This puts statistics with
    different degrees of freedom on one scale, so they can be compared across
    genes, coefficients and assays.

    Parameters
    ----------
    t : np.ndarray
        (n_genes, n_coef) moderated t-statistics
    df : np.ndarray
        (n_genes, n_coef) degrees of freedom (per gene AND coefficient)

    Returns
    -------
    z : np.ndarray
        (n_genes, n_coef) standardized z-scores. NaN where t is NaN, or where
        df is NaN, zero or negative.

    Notes
    -----
    p = 2 * P(T_df > |t|)
    z = sign(t) * Phi^-1(1 - max(p, 1e-300) / 2)

    The floor on p prevents an infinite z when p underflows to zero, and caps
    |z| at about 37.07. It is applied only inside this conversion; the
    p-values reported elsewhere are not floored.

    Reference: variancePartition/R/toptable.R, topTable() for MArrayLM2:
        tab$P.Value <- pmax(tab$P.Value, 1e-300)
        tab$z.std <- sign(tab$t) * qnorm(tab$P.Value / 2, lower.tail = FALSE)
    """
    t = np.asarray(t, dtype=np.float64)
    df = np.asarray(df, dtype=np.float64)

    # Degrees of freedom must be positive. NaN compares False, so it is excluded too.
    valid_df = df > 0
    df_safe = np.where(valid_df, df, 1.0)

    # Two-sided p-value. A NaN in t propagates to p and then to z.
    p = 2.0 * t_dist.sf(np.abs(t), df=df_safe)
    p = np.maximum(p, _Z_STD_P_FLOOR)

    z = np.sign(t) * norm.isf(p / 2.0)

    return np.where(valid_df, z, np.nan)


def _compute_lods(
    t: np.ndarray,
    stdev_unscaled: np.ndarray,
    df_total: np.ndarray,
    df_prior: float,
    proportion: float,
    var_prior: np.ndarray,
) -> np.ndarray:
    """
    Compute log-odds of differential expression (B statistic).

    Parameters
    ----------
    t : np.ndarray
        (n_genes, n_coef) moderated t-statistics
    stdev_unscaled : np.ndarray
        (n_genes, n_coef) unscaled standard errors
    df_total : np.ndarray
        (n_genes, n_coef) total degrees of freedom
    df_prior : float
        Prior degrees of freedom
    proportion : float
        Expected proportion of DE genes
    var_prior : np.ndarray
        (n_coef,) coefficient prior variances from tmixture_matrix

    Returns
    -------
    lods : np.ndarray
        (n_genes, n_coef) log-odds of DE

    Notes
    -----
    Implements limma's exact B statistic formula:

    r = (stdev.unscaled^2 + var.prior) / stdev.unscaled^2
    kernel = (1+df.total)/2 * log((t^2+df.total) / (t^2/r+df.total))
    lods = log(proportion/(1-proportion)) - log(r)/2 + kernel

    Special case for df.prior > 1e6 (essentially infinite):
    kernel = t^2 * (1 - 1/r) / 2

    Reference: limma/R/ebayes.R::.ebayes lines 66-86
    """
    t = np.asarray(t, dtype=np.float64)
    stdev_unscaled = np.asarray(stdev_unscaled, dtype=np.float64)
    df_total = np.asarray(df_total, dtype=np.float64)

    # Prior odds
    log_prior_odds = np.log(proportion / (1 - proportion))

    # Compute variance ratio r for each gene and coefficient
    # r = (stdev_unscaled^2 + var_prior) / stdev_unscaled^2
    # var_prior is (n_coef,), broadcast to (n_genes, n_coef)
    stdev_sq = stdev_unscaled**2
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (stdev_sq + var_prior[np.newaxis, :]) / stdev_sq
        # Handle division by zero
        r = np.where(stdev_sq > 0, r, 1.0)

        t2 = t**2

        if df_prior > 1e6:
            # df.prior essentially infinite: kernel = t^2 * (1 - 1/r) / 2
            kernel = t2 * (1 - 1 / r) / 2
        else:
            # kernel = (1+df.total)/2 * log((t^2+df.total) / (t^2/r+df.total))
            kernel = (1 + df_total) / 2 * np.log((t2 + df_total) / (t2 / r + df_total))

        # lods = log(p/(1-p)) - log(r)/2 + kernel
        lods = log_prior_odds - np.log(r) / 2 + kernel

    # Degrees of freedom must be positive. NaN compares False, so it is excluded too.
    return np.where(df_total > 0, lods, np.nan)


# =============================================================================
# High-Level Wrapper
# =============================================================================


def ebayes(
    fit: "DEFit",
    robust: bool = False,
    proportion: float = 0.01,
    stdev_coef_lim: tuple[float, float] = (0.1, 4.0),
) -> "DEFit":
    """
    Apply empirical Bayes moderation to a fitted model.

    High-level wrapper around eBayes() that accepts and returns DEFit.
    Returns a NEW DEFit object (does not modify input).

    Parameters
    ----------
    fit : DEFit
        Fitted model from fit_models(). Must have valid:
        - coefficients: (n_genes, n_coef) coefficient estimates
        - stdev_unscaled: (n_genes, n_coef) unscaled standard errors
        - sigma: (n_genes,) residual standard deviations
        - df_resid_eb: (n_genes,) residual degrees of freedom
    robust : bool, default=False
        Use robust fitting (winsorized variances).
        NOT YET IMPLEMENTED - will raise NotImplementedError.
    proportion : float, default=0.01
        Expected proportion of differentially expressed genes.
        Only affects the lods (B statistic), not t-statistics or p-values.
    stdev_coef_lim : tuple of (float, float), default=(0.1, 4.0)
        Limits on coefficient standard deviation for B statistic estimation.
        Matches limma default.

    Returns
    -------
    DEFit
        New DEFit object with empirical Bayes results populated:
        - s2_prior: Prior variance estimate
        - df_prior: Prior degrees of freedom
        - s2_post: (n_genes,) posterior variance estimates
        - df_total: (n_genes,) total df (min of df_prior + df_resid_eb, df_pooled)
        - t: (n_genes, n_coef) moderated t-statistics
        - p_value: (n_genes, n_coef) p-values from moderated t
        - z_std: (n_genes, n_coef) standardized z-scores
        - lods: (n_genes, n_coef) log-odds of DE (B statistic)
        - var_prior: (n_coef,) coefficient prior variances for B statistic

    Raises
    ------
    ValueError
        If fit has no genes, or if stdev_unscaled/df_resid_eb are all NaN
        (indicating Bug #12 fix was not applied).
        "Could not estimate prior df ...", from squeezeVar, if the fit has
        three or more genes and fewer than two of them have a variance and
        residual degrees of freedom to estimate the prior from. A fit of one
        or two genes is not an error: nothing is shrunk and df_prior is 0.
    NotImplementedError
        If robust=True (not yet implemented).

    Examples
    --------
    >>> fit = fit_models(adata, formula, metadata)
    >>> fit = ebayes(fit)
    >>> results = get_results(fit, coef="treatment")

    Notes
    -----
    The moderated t-statistic is computed as:
        t = β / (sqrt(s²_post) * stdev_unscaled)

    where s²_post is the posterior variance estimate that shrinks
    gene-wise variances toward a common prior.

    Reference: limma/R/ebayes.R::eBayes
    """
    # Import DEFit here to avoid circular imports at module load time

    # =================================================================
    # Step 1: Validate input DEFit
    # =================================================================

    n_genes = len(fit.gene_names)

    if n_genes == 0:
        raise ValueError("DEFit has no genes. Cannot apply eBayes to empty fit.")

    # Check coefficients shape
    if fit.coefficients.size == 0:
        raise ValueError("DEFit.coefficients is empty. Fit may have failed.")

    # Check stdev_unscaled has real values
    if fit.stdev_unscaled.size == 0:
        raise ValueError(
            "DEFit.stdev_unscaled is empty. "
            "Ensure Bug #12 fix is applied (fitting.py must compute stdev_unscaled)."
        )

    if np.all(np.isnan(fit.stdev_unscaled)):
        raise ValueError(
            "DEFit.stdev_unscaled is all NaN. "
            "All gene fits may have failed, or Bug #12 fix is not applied."
        )

    # Check df_resid_eb has real values
    if fit.df_resid_eb.size == 0:
        raise ValueError(
            "DEFit.df_resid_eb is empty. "
            "Ensure Bug #12 fix is applied (fitting.py must compute df_resid)."
        )

    if np.all(np.isnan(fit.df_resid_eb)):
        raise ValueError(
            "DEFit.df_resid_eb is all NaN. "
            "All gene fits may have failed, or Bug #12 fix is not applied."
        )

    # Check sigma has some finite values
    if fit.sigma.size == 0:
        raise ValueError("DEFit.sigma is empty. Fit may have failed.")

    n_finite_sigma = np.sum(np.isfinite(fit.sigma))
    if n_finite_sigma == 0:
        raise ValueError("DEFit.sigma has no finite values. All gene fits may have failed.")

    # =================================================================
    # Step 2: Extract arrays from DEFit
    # =================================================================

    # Tell the user once, with a count, when genes failed. Their statistics are
    # NaN on the returned fit. Boundary fits are valid and are not counted.
    if fit.fit_status.size == n_genes:
        n_failed = len(fit.failed_genes())
        if n_failed > 0:
            warnings.warn(
                f"{n_failed} of {n_genes} genes failed to fit and have NaN for every "
                "statistic. See fit.failed_genes() for their names and "
                "fit.fit_messages for the reasons.",
                UserWarning,
                stacklevel=2,
            )

    coefficients = fit.coefficients  # (n_genes, n_coef)
    stdev_unscaled = fit.stdev_unscaled  # (n_genes, n_coef)
    sigma_sq = fit.sigma**2  # Convert SD to variance!
    df_resid = fit.df_resid_eb  # (n_genes,) for variance shrinkage
    df_resid_test = fit.df_resid_test  # (n_genes, n_coef) for p-values

    # =================================================================
    # Step 3: Call low-level eBayes()
    # =================================================================

    result = eBayes(
        coefficients=coefficients,
        stdev_unscaled=stdev_unscaled,
        sigma_sq=sigma_sq,
        df_resid=df_resid,
        df_resid_test=df_resid_test,
        robust=robust,
        proportion=proportion,
        stdev_coef_lim=stdev_coef_lim,
    )

    # =================================================================
    # Step 4: Create NEW DEFit with results
    # =================================================================

    # Use dataclasses.replace() to create a copy with updated fields
    new_fit = replace(
        fit,
        s2_prior=result.s2_prior,
        df_prior=result.df_prior,
        s2_post=result.s2_post,
        df_total=result.df_total,
        t=result.t,
        p_value=result.p_value,
        z_std=result.z_std,
        lods=result.lods,
        var_prior=result.var_prior,  # (n_coef,) coefficient prior variances for B statistic
        eb_applied=True,
    )

    # =================================================================
    # Step 5: Return new DEFit
    # =================================================================

    return new_fit
