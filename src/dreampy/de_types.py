"""
Data structures for differential expression analysis in dreampy.

This module defines the core containers for:
- DEFit: Fitted model results for one assay (analogous to limma's MArrayLM)
- DEResult: Multi-assay container (ordered mapping from assay name → DEFit)
- FitStatus: Enum for gene-level fit outcomes
- DEControl: Configuration for fitting

These structures bridge the gap between single-gene LMM fitting (fitting.py)
and the downstream eBayes/testing pipeline.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Literal

import numpy as np
import pandas as pd

# =============================================================================
# Fit Status Enum
# =============================================================================


class FitStatus(IntEnum):
    """
    Status codes for gene-level model fits.

    Using IntEnum allows direct comparison (status == FitStatus.SUCCESS)
    and array storage as integers.
    """

    SUCCESS = 0  # Converged, every variance component above zero
    FAILED = 1  # Raised an error, did not converge, or residual variance zero or not finite
    BOUNDARY = 2  # Converged with a variance component at zero (theta ≈ 0). A valid fit
    # A mixed-model fit that ran, with fewer than one residual degree of freedom:
    # the random effects reproduce the data. Not reported: every statistic is NaN
    # and the gene takes no part in empirical Bayes, as for FAILED
    LOW_DF = 4

    @classmethod
    def from_lmm_result(cls, converged: bool, hit_boundary: bool = False) -> "FitStatus":
        """Convert LMMResult flags to FitStatus."""
        if not converged:
            return cls.FAILED
        if hit_boundary:
            return cls.BOUNDARY
        return cls.SUCCESS


# =============================================================================
# DEControl: Configuration
# =============================================================================


@dataclass
class DEControl:
    """
    Control parameters for differential expression fitting.

    Analogous to lme4::lmerControl, provides configuration for
    optimization, convergence checking, and input validation.

    No function reads it yet, and it is not exported from dreampy. The
    fitting functions take their settings as arguments.
    """

    # === Optimizer settings ===
    optimizer: str = "auto"
    # Supported: "auto" (BOBYQA if available, else L-BFGS-B), "bobyqa", "lbfgsb"

    maxiter: int = 100
    # Maximum optimizer iterations

    tol: float = 1e-8
    # Convergence tolerance (rhoend for BOBYQA, ftol/gtol for L-BFGS-B)

    # === Theta bounds (natural space) ===
    theta_lower: float = 0.0
    theta_upper: float = 100.0
    # Box constraints for θ = σ_u / σ_e

    # === Convergence checks ===
    boundary_tol: float = 1e-5
    # Theta values below this are considered "at boundary"

    # === BOBYQA-specific ===
    rhobeg: float | None = None
    # Initial trust region radius. None = auto (0.5 * theta_init)

    rhobeg_scale: float = 0.5
    # Scale factor for automatic rhobeg computation

    # === Input validation ===
    check_rank: str = "warn+drop"
    # How to handle rank-deficient designs: "ignore", "warn+drop", "stop"

    check_scale: str = "warning"
    # How to handle poorly scaled data: "ignore", "warning", "stop"

    check_formula: str = "warn+drop"
    # How to handle problematic formula terms: "ignore", "warn+drop", "stop"

    # === Parallel fitting ===
    n_jobs: int = -1
    # Number of parallel jobs (-1 = all cores)

    backend: str = "loky"
    # Joblib backend: "loky", "threading", "multiprocessing"

    blas_threads: int = 1
    # BLAS threads per worker. MUST be 1 for parallel to avoid oversubscription.

    # === Degrees of freedom ===
    df_eb_method: str = "trace"
    # Method for df_resid_eb: "trace" (LMM), "classical" (n-p for LM)

    ddf: Literal["Satterthwaite", "Kenward-Roger", "adaptive"] | None = "adaptive"
    # Denominator degrees of freedom method for hypothesis tests:
    # - None: Classical df (n - p), no adjustment
    # - "Satterthwaite": df adjustment only
    # - "Kenward-Roger": vcov AND df adjustment (small-sample correction)
    # - "adaptive": KR if n_samples < 20, else Satterthwaite (matches dreamlet, default)

    z_df_threshold: float = 30.0
    # df threshold above which t ≈ z for z_std computation

    # === Diagnostics ===
    diagnostics: bool = False
    # Enable all diagnostics (convenience flag)

    diagnostics_surface: bool = False
    # Evaluate deviance surface (expensive, for debugging)

    diagnostics_path: bool = False
    # Track optimization path (cheap)

    # === Reproducibility ===
    random_seed: int | None = None
    # Seed for deterministic optimizer initialization

    def to_fit_kwargs(self) -> dict[str, Any]:
        """
        Convert to kwargs dict for fit_lmm().

        Returns
        -------
        kwargs : dict
            Parameters compatible with fit_lmm signature
        """
        return {
            "theta_bounds": (self.theta_lower, self.theta_upper),
            "maxiter": self.maxiter,
            "tol": self.tol,
            "optimizer": self.optimizer,
            "diagnostics_surface": self.diagnostics_surface or self.diagnostics,
            "diagnostics_path": self.diagnostics_path or self.diagnostics,
        }

    def to_parallel_kwargs(self) -> dict[str, Any]:
        """
        Convert to kwargs dict for fit_models().

        Returns
        -------
        kwargs : dict
            Parameters for parallel fitting
        """
        return {
            "n_jobs": self.n_jobs,
            "backend": self.backend,
            "diagnostics_surface": self.diagnostics_surface or self.diagnostics,
            "diagnostics_path": self.diagnostics_path or self.diagnostics,
            "ddf": self.ddf,
        }


# =============================================================================
# DEFit: Single-Assay Results Container
# =============================================================================


@dataclass
class DEFit:
    """
    Container for fitted DE models from a single assay/cell type.

    Analogous to limma's MArrayLM class. This object stores all information
    needed for:
    - Empirical Bayes moderation (ebayes)
    - Hypothesis testing
    - Results extraction (get_results)

    Attributes are organized by their role in the statistical pipeline.

    Notes
    -----
    **Two degrees of freedom axes:**
    - df_resid_eb: (n_genes,) scalar per gene, for eBayes variance shrinkage
    - df_resid_test: (n_genes, n_test) per gene AND tested column, for p-values

    **Columns:**
    The per-column arrays (coefficients, stdev_unscaled, df_resid_test, t,
    p_value, z_std, lods, df_total) have one column per tested quantity,
    named by test_names. Without contrasts those are the model's
    coefficients, and test_names equals coef_names. coef_names and
    design_matrix always describe the model. model_coefficients is the
    model's own block of coefficients, for anything that computes X @ beta.

    **Failed gene handling:**
    Genes that fail to fit are marked in fit_status, NOT dropped. Every fitted
    statistic of a failed gene is NaN (coefficients, stdev_unscaled, sigma,
    sigma_u, theta and the degrees of freedom), whether or not the optimiser
    left numbers behind. Its status, its message in fit_messages and its
    ave_expr are kept. Downstream functions (ebayes, get_results) propagate
    the NaN, and ebayes warns once with the number of failed genes.

    limma has no fit status. It gives a gene whose residual variance is
    exactly zero a moderated t-statistic and warns the analyst to filter;
    dreampy marks that gene FAILED and gives it NaN. The difference is
    deliberate.

    **Boundary fits:**
    A BOUNDARY fit converged with at least one variance component estimated
    at zero. It is a valid result and is treated as a success everywhere:
    failed_genes() does not list it, and its component is reported as 0.

    Example
    -------
    >>> # After fitting
    >>> fit = fit_models(Y, formula, metadata)
    >>> fit.coefficients.shape  # (n_genes, n_test)
    >>> fit.sigma.shape  # (n_genes,)
    >>>
    >>> # After eBayes
    >>> fit = ebayes(fit)
    >>> fit.t  # moderated t-statistics
    >>> fit.p_value  # p-values
    """

    # === Identity ===
    gene_names: np.ndarray
    # (n_genes,) gene identifiers (index into rows)

    sample_names: np.ndarray
    # (n_samples,) sample identifiers

    # === Model Specification ===
    formula: str
    # Original formula string

    design_matrix: np.ndarray
    # (n_samples, n_coef) fixed effects design matrix X

    coef_names: list[str]
    # Names of coefficients (columns of design_matrix)

    contrast_matrix: np.ndarray | None = None
    # (n_coef, n_contrasts) contrast matrix L. None without contrasts

    contrast_names: list[str] | None = None
    # Names of contrasts. None without contrasts

    # === Test Space ===
    test_names: list[str] | None = None
    # (n_test,) names of the columns of the per-column arrays: the contrasts,
    # then the model's coefficients. Without contrasts, equal to coef_names,
    # which is what it is set to when not given. Always ends with coef_names
    # "coef" or "contrast" - affects interpretation of coefficients/df

    # === Point Estimates ===
    coefficients: np.ndarray = field(default_factory=lambda: np.array([]))
    # (n_genes, n_coef) or (n_genes, n_contrasts) β estimates

    stdev_unscaled: np.ndarray = field(default_factory=lambda: np.array([]))
    # (n_genes, n_coef) SE(β)/σ (unscaled standard errors)

    sigma: np.ndarray = field(default_factory=lambda: np.array([]))
    # (n_genes,) residual standard deviation σ_e

    # === Variance Components (for LMM) ===
    sigma_u: dict[str, np.ndarray] | None = None
    # Keys are RE names (e.g., "donor", "batch")
    # Values are (n_genes,) arrays of σ_u for that RE

    theta: dict[str, np.ndarray] | None = None
    # θ = σ_u / σ_e ratios, same structure as sigma_u

    # === Degrees of Freedom ===
    df_resid_eb: np.ndarray = field(default_factory=lambda: np.array([]))
    # (n_genes,) df for eBayes shrinkage (trace approximation for LMM)

    df_resid_test: np.ndarray = field(default_factory=lambda: np.array([]))
    # (n_genes, n_coef) df for hypothesis testing (Satterthwaite/KR for LMM)

    # Satterthwaite/KR df per coefficient, keyed by coef name.
    # Each value is (n_genes,) array. When available, populates df_resid_test.

    # === Empirical Bayes Results (populated by ebayes()) ===
    s2_prior: float | None = None
    # Prior variance estimate from fitFDist

    df_prior: float | None = None
    # Prior degrees of freedom

    s2_post: np.ndarray | None = None
    # (n_genes,) posterior variance estimates

    df_total: np.ndarray | None = None
    # (n_genes, n_test) the degrees of freedom of the moderated t-statistic:
    # df_prior + df_resid_test, limited as limma limits it

    var_prior: np.ndarray | None = None
    # (n_test,) the prior variance of each tested column, used for lods

    # === Test Statistics (populated by ebayes()) ===
    t: np.ndarray | None = None
    # (n_genes, n_coef) moderated t-statistics

    p_value: np.ndarray | None = None
    # (n_genes, n_coef) raw p-values

    z_std: np.ndarray | None = None
    # (n_genes, n_coef) standardized z-scores (for cross-assay comparison)

    lods: np.ndarray | None = None
    # (n_genes, n_coef) log-odds of DE (B statistic)

    F: np.ndarray | None = None
    # (n_genes,) moderated F-statistic (if multiple contrasts)

    F_p_value: np.ndarray | None = None
    # (n_genes,) F-test p-values

    # === Quality Metrics ===
    ave_expr: np.ndarray = field(default_factory=lambda: np.array([]))
    # (n_genes,) average expression (Amean from voom)

    weights: np.ndarray | None = None
    # (n_genes, n_samples) precision weights, if weighted analysis

    # === Fit Status ===
    fit_status: np.ndarray = field(default_factory=lambda: np.array([]))
    # (n_genes,) FitStatus enum values

    fit_messages: dict[str, str] = field(default_factory=dict)
    # gene_name -> error message for failed fits

    # === Diagnostics ===
    diagnostics: dict[str, Any] | None = None
    # gene_name -> OptimizationDiagnostics for mixed-model genes whose fit ran,
    # a fit that did not converge included; not for a fit that raised an error.
    # None for FE-only models. Minimal fields (theta_init_used, theta_optimal,
    # convergence_reason, n_feval, hit_lower_bound, restart_edge_triggered,
    # time_elapsed) are always populated. The path and the surface are there
    # when fit_models(keep=...) named "diagnostics_path" or "diagnostics_surface".

    # === Metadata ===
    method: str = "lmm"
    # "lm" (fixed effects only) or "lmm" (mixed model)

    reml: bool = True
    # REML vs ML estimation

    eb_applied: bool = False
    # Has ebayes() been called?

    assay_name: str | None = None
    # Name of assay/cell type (for multi-assay pipelines)

    ddf_method: str | None = None
    # The method asked for for the test degrees of freedom, resolved for the
    # assay: "Satterthwaite" or "Kenward-Roger" ("adaptive" is resolved by the
    # number of samples). None for a fixed-effects fit, and when none was
    # asked for. What each gene actually got is in ddf_method_used

    ddf_method_used: np.ndarray | None = None
    # (n_genes,) text: what produced each gene's test degrees of freedom.
    # "Satterthwaite", "Kenward-Roger", "Satterthwaite (KR ...: reason)"
    # where Kenward-Roger was asked for and not used, or "Kenward-Roger (df
    # not computed: reasons)" where it was used and a tested column has NaN
    # for its degrees of freedom. None for a gene with no fit. The whole
    # field is None where ddf_method is None

    # === The design ===
    col_to_term: tuple | None = None
    # (n_coef,) the formula term each design column belongs to; None for the
    # intercept. None when the fit was not built from a design

    design_messages: list[str] = field(default_factory=list)
    # What was rewritten or noted when the design was built, one text each.
    # About the assay, not about a gene

    grouping_index: dict[str, np.ndarray] | None = None
    # grouping variable -> (n_samples,) the position in random_effect_levels
    # of each sample's member. None for a fixed-effects fit

    random_effect_levels: dict[str, np.ndarray] | None = None
    # grouping variable -> the labels of its members. None for a
    # fixed-effects fit

    cov_unscaled: np.ndarray | None = None
    # (n_genes, n_coef, n_coef) covariance matrix of the model coefficients,
    # divided by sigma^2, for each gene. In the order of coef_names, whatever
    # test_names holds. The square roots of its diagonal are the coefficient
    # block of stdev_unscaled: it is the Kenward-Roger adjusted matrix for a
    # gene whose standard errors are adjusted (see ddf_method_used). NaN for
    # a gene with no usable fit, and for one whose cross-product could not be
    # factorized. None if no result carried a matrix

    random_effects: dict[str, np.ndarray] | None = None
    # grouping variable -> (n_genes, members): the effect of each member of
    # the grouping variable, in the order of random_effect_levels, as lme4's
    # ranef() gives them. Exactly zero where the gene's variance ratio for
    # that grouping variable is exactly zero. NaN for a gene with no usable
    # fit. None for a model without a random effect, and if no result
    # carried member effects

    # === Stored when fit_models(keep=...) names them; otherwise None ===

    residuals: np.ndarray | None = None
    # (n_genes, n_samples): the response minus the fitted values, as
    # dp.residuals(fit, response) gives them. NaN for a gene with no usable fit

    fitted_values: np.ndarray | None = None
    # (n_genes, n_samples): the fixed part plus the member effects, as
    # dp.fitted_values(fit) gives them. NaN for a gene with no usable fit

    # === Filled by later work; None ===

    random_effect_variances: dict[str, np.ndarray] | None = None
    # Reserved

    def __post_init__(self):
        """Validate dimensions after initialization."""
        # Allow empty initialization for incremental building
        if len(self.gene_names) == 0:
            return

        n_genes = len(self.gene_names)
        n_samples = len(self.sample_names)
        n_coef = len(self.coef_names)

        # The two invariants. coef_names and design_matrix describe the model;
        # test_names names the columns of the per-column arrays, which end
        # with the model's coefficients.
        if (
            self.design_matrix.ndim == 2
            and self.design_matrix.size > 0
            and n_coef != self.design_matrix.shape[1]
        ):
            raise ValueError(
                f"coef_names has {n_coef} names and design_matrix has "
                f"{self.design_matrix.shape[1]} columns"
            )
        if self.test_names is None:
            self.test_names = list(self.coef_names)
        n_test = len(self.test_names)
        if (
            self.coefficients.ndim == 2
            and self.coefficients.size > 0
            and n_test != self.coefficients.shape[1]
        ):
            raise ValueError(
                f"test_names has {n_test} names and coefficients has "
                f"{self.coefficients.shape[1]} columns"
            )
        if n_test < n_coef or list(self.test_names[n_test - n_coef :]) != list(self.coef_names):
            raise ValueError(
                f"test_names must end with coef_names: {list(self.test_names)} "
                f"against {list(self.coef_names)}"
            )
        # Contrasts, when the fit names them: the first columns, in order,
        # with one column of contrast_matrix for each.
        if self.contrast_names is not None:
            n_contrasts = len(self.contrast_names)
            if list(self.test_names[:n_contrasts]) != list(self.contrast_names) or (
                n_test != n_contrasts + n_coef
            ):
                raise ValueError(
                    f"test_names must be contrast_names followed by coef_names: "
                    f"{list(self.test_names)} against {list(self.contrast_names)} and "
                    f"{list(self.coef_names)}"
                )
            if self.contrast_matrix is None or np.shape(self.contrast_matrix) != (
                n_coef,
                n_contrasts,
            ):
                raise ValueError(
                    f"contrast_matrix shape {np.shape(self.contrast_matrix)} != "
                    f"({n_coef}, {n_contrasts}): one row for each coefficient and one column "
                    "for each contrast"
                )

        # Validate shapes if arrays are populated
        if self.coefficients.size > 0 and self.coefficients.shape != (n_genes, n_test):
            raise ValueError(
                f"coefficients shape {self.coefficients.shape} != ({n_genes}, {n_test})"
            )

        if self.cov_unscaled is not None:
            n_coef = len(self.coef_names)
            if np.shape(self.cov_unscaled) != (n_genes, n_coef, n_coef):
                raise ValueError(
                    f"cov_unscaled shape {np.shape(self.cov_unscaled)} != "
                    f"({n_genes}, {n_coef}, {n_coef}): one matrix over coef_names for each gene"
                )

        for name in ("residuals", "fitted_values"):
            stored = getattr(self, name)
            if stored is not None and np.shape(stored) != (n_genes, n_samples):
                raise ValueError(
                    f"{name} shape {np.shape(stored)} != ({n_genes}, {n_samples}): "
                    "one row for each gene and one column for each sample"
                )

        if self.random_effects is not None:
            levels = self.random_effect_levels
            if levels is not None and set(self.random_effects) != set(levels):
                raise ValueError(
                    f"random_effects has the grouping variables {sorted(self.random_effects)}, "
                    f"but random_effect_levels has {sorted(levels)}"
                )
            for name, values in self.random_effects.items():
                shape = np.shape(values)
                if len(shape) != 2 or shape[0] != n_genes:
                    raise ValueError(
                        f"random_effects[{name!r}] shape {shape} != ({n_genes}, members): "
                        "one row for each gene"
                    )
                if levels is not None and shape[1] != len(levels[name]):
                    raise ValueError(
                        f"random_effects[{name!r}] shape {shape} != "
                        f"({n_genes}, {len(levels[name])}): one column for each member in "
                        "random_effect_levels"
                    )

        if self.stdev_unscaled.size > 0 and self.stdev_unscaled.shape != (n_genes, n_test):
            raise ValueError(
                f"stdev_unscaled shape {self.stdev_unscaled.shape} != ({n_genes}, {n_test})"
            )

        if self.sigma.size > 0 and self.sigma.shape != (n_genes,):
            raise ValueError(f"sigma shape {self.sigma.shape} != ({n_genes},)")

        if self.df_resid_eb.size > 0 and self.df_resid_eb.shape != (n_genes,):
            raise ValueError(f"df_resid_eb shape {self.df_resid_eb.shape} != ({n_genes},)")

        if self.df_resid_test.size > 0 and self.df_resid_test.shape != (n_genes, n_test):
            raise ValueError(
                f"df_resid_test shape {self.df_resid_test.shape} != ({n_genes}, {n_test})"
            )

        if self.design_matrix.size > 0 and self.design_matrix.shape != (n_samples, n_coef):
            raise ValueError(
                f"design_matrix shape {self.design_matrix.shape} != ({n_samples}, {n_coef})"
            )

        if self.ave_expr.size > 0 and self.ave_expr.shape != (n_genes,):
            raise ValueError(f"ave_expr shape {self.ave_expr.shape} != ({n_genes},)")

        if self.fit_status.size > 0 and self.fit_status.shape != (n_genes,):
            raise ValueError(f"fit_status shape {self.fit_status.shape} != ({n_genes},)")

    @property
    def n_genes(self) -> int:
        """Number of genes."""
        return len(self.gene_names)

    @property
    def n_samples(self) -> int:
        """Number of samples."""
        return len(self.sample_names)

    @property
    def n_coef(self) -> int:
        """Number of coefficients in original model."""
        return len(self.coef_names)

    @property
    def n_test(self) -> int:
        """Number of tested quantities: the columns that test_names names."""
        return len(self.test_names) if self.test_names is not None else self.n_coef

    @property
    def model_coefficients(self) -> np.ndarray:
        """
        The model's own coefficients, features × p, aligned with coef_names.

        A view of the last p columns of coefficients, not a copy. Without
        contrasts it is the whole array. Anything that computes X @ beta uses
        this, because with contrasts coefficients has more columns than the
        design.
        """
        return self.coefficients[:, self.coefficients.shape[1] - self.n_coef :]

    @property
    def df_satterthwaite(self) -> dict[str, np.ndarray] | None:
        """
        The test degrees of freedom by test name, read from df_resid_test.

        None when the fit has no method for them (ddf_method is None): a
        fixed-effects fit, or a mixed-model fit asked for none. Kept so that
        code written for the stored dictionary of 0.1.2 still reads.
        """
        if self.ddf_method is None:
            return None
        return {name: self.df_resid_test[:, j] for j, name in enumerate(self.test_names)}

    def failed_genes(self) -> np.ndarray:
        """
        Return the names of genes with no usable fit.

        A fit fails when it raises an error, does not converge, or has a
        residual variance that is zero or not finite; such a gene has the
        status FAILED. A mixed-model fit with fewer than one residual degree
        of freedom is listed here too; it has the status LOW_DF. The reason
        for each gene is in ``fit_messages``. Every fitted statistic of a
        gene listed here is NaN.

        Boundary fits are not failures and are not listed here; see
        ``successful_genes``.
        """
        mask = _is_failed(self.fit_status)
        return self.gene_names[mask]

    def successful_genes(self) -> np.ndarray:
        """
        Return the names of genes with a usable fit.

        This includes boundary fits. A boundary fit converged with at least
        one variance component estimated at zero, which is a valid result: it
        says the data show no variation attributable to that random effect.
        """
        mask = ~_is_failed(self.fit_status)
        return self.gene_names[mask]

    def summary(self) -> str:
        """Return summary string."""
        n_success = np.sum(self.fit_status == FitStatus.SUCCESS)
        n_failed = np.sum(self.fit_status == FitStatus.FAILED)
        n_boundary = np.sum(self.fit_status == FitStatus.BOUNDARY)
        n_low_df = np.sum(self.fit_status == FitStatus.LOW_DF)

        # Named only when there are any, so the line reads as before otherwise.
        fit_status_line = (
            f"  Fit status: {n_success} success, {n_failed} failed, {n_boundary} boundary"
        )
        if n_low_df > 0:
            fit_status_line += f", {n_low_df} low df"

        lines = [
            f"DEFit: {self.n_genes} genes × {self.n_samples} samples",
            f"  Formula: {self.formula}",
            f"  Method: {self.method} ({'REML' if self.reml else 'ML'})",
            f"  Coefficients: {self.coef_names}",
            fit_status_line,
            f"  eBayes applied: {self.eb_applied}",
        ]

        if self.ddf_method:
            lines.append(f"  DDF method: {self.ddf_method}")

        if self.eb_applied:
            lines.append(f"  Prior df: {self.df_prior:.2f}, Prior s²: {self.s2_prior:.4f}")

        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


# =============================================================================
# DEResult: Multi-Assay Container
# =============================================================================


@dataclass
class DEResult:
    """
    Container for DE results across multiple assays/cell types.

    Provides ordered, dict-like access to DEFit objects while preserving
    insertion order (typically alphabetical by assay name).

    Example
    -------
    >>> result = DEResult(fits={"CD4_T": fit_cd4, "CD8_T": fit_cd8})
    >>> result['CD4_T']  # Access by name
    >>> for assay, fit in result:  # Iterate
    ...     print(assay, fit.n_genes)
    >>> result.summary()  # Per-assay stats
    """

    fits: dict[str, DEFit] = field(default_factory=dict)
    # Assay name -> DEFit mapping

    assay_order: list[str] = field(default_factory=list)
    # Ordered list of assay names (for reproducible iteration)

    errors_initial: dict[str, str] = field(default_factory=dict)
    # Assay name -> error message for assays that failed entirely

    def __getitem__(self, key: str) -> DEFit:
        """Access DEFit by assay name."""
        return self.fits[key]

    def __setitem__(self, key: str, value: DEFit) -> None:
        """Add/update DEFit for an assay."""
        if key not in self.fits:
            self.assay_order.append(key)
        self.fits[key] = value

    def __contains__(self, key: str) -> bool:
        """Check if assay exists."""
        return key in self.fits

    def __len__(self) -> int:
        """Number of successful assays."""
        return len(self.fits)

    def __iter__(self) -> Iterator[str]:
        """Iterate over assay names in order."""
        return iter(self.assay_order)

    def items(self) -> Iterator[tuple]:
        """Iterate over (assay_name, DEFit) pairs."""
        for assay in self.assay_order:
            yield assay, self.fits[assay]

    def keys(self) -> list[str]:
        """Return assay names in order."""
        return self.assay_order.copy()

    def values(self) -> list[DEFit]:
        """Return DEFit objects in order."""
        return [self.fits[a] for a in self.assay_order]

    def summary(self) -> pd.DataFrame:
        """
        Return summary DataFrame with per-assay statistics.

        Returns
        -------
        df : pd.DataFrame
            Columns: assay, n_genes, n_samples, n_success, n_failed,
            eb_applied, n_boundary.

            n_success counts genes with a usable fit, boundary fits included.
            n_failed counts genes with no usable fit, so n_success + n_failed
            equals n_genes. It includes mixed-model fits with fewer than one
            residual degree of freedom (status LOW_DF), which DEFit.summary()
            and fit_status tell apart from fits that failed. n_boundary says
            how many of the successes have a variance component estimated at
            zero.
        """
        rows = []
        for assay in self.assay_order:
            fit = self.fits[assay]
            rows.append(
                {
                    "assay": assay,
                    "n_genes": fit.n_genes,
                    "n_samples": fit.n_samples,
                    "n_success": int(np.sum(~_is_failed(fit.fit_status))),
                    "n_failed": int(np.sum(_is_failed(fit.fit_status))),
                    "eb_applied": fit.eb_applied,
                    "n_boundary": int(np.sum(fit.fit_status == FitStatus.BOUNDARY)),
                }
            )

        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        n_assays = len(self.fits)
        n_errors = len(self.errors_initial)
        assays_str = ", ".join(self.assay_order[:5])
        if n_assays > 5:
            assays_str += f", ... ({n_assays - 5} more)"

        return (
            f"DEResult: {n_assays} assays\n"
            f"  Assays: {assays_str}\n"
            f"  Initial errors: {n_errors} assays failed"
        )


# =============================================================================
# The result of fitting one feature
# =============================================================================


@dataclass(eq=False)
class FeatureFit:
    """
    The result of fitting one feature. A feature need not be a gene.

    fit_gene() and fit_genes_parallel() return it. It holds what the fitter
    produced. Whether the fit counts as failed is decided where the fit object
    is built, by create_de_fit_from_results(), not here.

    Attributes
    ----------
    coefficients : np.ndarray (p,)
        The fixed-effect coefficients. None only in a result converted from a
        dictionary that had none.
    stdev_unscaled : np.ndarray (p,)
        Their standard errors divided by sigma.
    cov_unscaled : np.ndarray (p, p) or None
        Their covariance matrix divided by sigma squared: the matrix that
        stdev_unscaled is the square root of the diagonal of. The
        Kenward-Roger adjusted matrix where that method gave the standard
        errors. NaN in every entry where the cross-product of the design
        could not be factorized. None in a result with no fit, and in one
        converted from a dictionary that had none.
    sigma : float
        The residual standard deviation.
    df_resid : float
        The residual degrees of freedom.
    converged : bool
        Whether the fit converged.
    message : str or None
        The optimiser's message. None for a fixed-effects fit.
    ave_expr : float
        The mean of the response.
    theta, sigma_u : dict of str to float, or None
        Per grouping variable. None for a fixed-effects fit; empty for a
        mixed-model fit that raised an error.
    hit_boundary : dict of str to bool, or None
        Per grouping variable, whether its theta is at zero.
    at_boundary : bool
        Whether any theta is at zero.
    df_test : np.ndarray (p,) or None
        Degrees of freedom for testing each coefficient. None when none were
        asked for, for a fixed-effects fit, and for a fit that did not
        converge or has no usable residual variance.
    ddf_method : str or None
        The method asked for, or the one used in its place. None where
        df_test is None for one of the reasons above.
    fitted_values : np.ndarray (n,) or None
        One per sample.
    diagnostics : OptimizationDiagnostics or None
        The record of the optimiser's run. None for a fixed-effects fit.
    error : str or None
        The text of an error the fitter raised, or the reason fit_models()
        did not fit or set aside the feature.
    low_df : bool
        Set by fit_models() for a fit with fewer than one residual degree of
        freedom.
    random_effects : dict of str to np.ndarray (members,), or None
        For each grouping variable, the effect of each of its members, in
        the order of the members' columns of Z. None for a model without a
        random effect, and for a fit that raised an error.
    residuals, random_effect_variances
        Reserved. None.
    """

    coefficients: np.ndarray | None
    stdev_unscaled: np.ndarray | None
    sigma: float
    df_resid: float
    converged: bool
    message: str | None = None
    ave_expr: float = np.nan
    theta: dict[str, float] | None = None
    sigma_u: dict[str, float] | None = None
    hit_boundary: dict[str, bool] | None = None
    at_boundary: bool = False
    df_test: np.ndarray | None = None
    ddf_method: str | None = None
    fitted_values: np.ndarray | None = None
    diagnostics: Any = None
    error: str | None = None
    low_df: bool = False
    cov_unscaled: np.ndarray | None = None
    random_effects: dict[str, np.ndarray] | None = None
    residuals: np.ndarray | None = None
    random_effect_variances: dict[str, np.ndarray] | None = None

    @classmethod
    def from_dict(cls, result: "FeatureFit | dict") -> "FeatureFit":
        """
        Convert a per-feature result in the dictionary form of 0.1.2.

        This is the one place that knows the old keys. A FeatureFit is
        returned as it is. A key that is missing takes the value the fit
        object used for it in 0.1.2. A variance parameter given as a bare
        number is held under the name "group".
        """
        if isinstance(result, cls):
            return result

        def named(value):
            if value is None or isinstance(value, dict):
                return value
            return {"group": float(value)}

        error = result.get("error")
        return cls(
            coefficients=result.get("beta"),
            stdev_unscaled=result.get("stdev_unscaled"),
            sigma=result.get("sigma", np.nan),
            df_resid=result.get("df_resid", np.nan),
            converged=bool(result.get("converged", False)),
            message=result.get("message"),
            ave_expr=result.get("Amean", np.nan),
            theta=named(result.get("theta")),
            sigma_u=named(result.get("sigma_u")),
            hit_boundary=result.get("hit_lower_bound_per_re"),
            at_boundary=bool(result.get("hit_lower_bound", False)),
            df_test=result.get("df_satterthwaite"),
            ddf_method=result.get("ddf_method"),
            fitted_values=result.get("fitted_values"),
            diagnostics=result.get("diagnostics"),
            error=str(error) if error else None,
            low_df=bool(result.get("low_df", False)),
            cov_unscaled=result.get("cov_unscaled"),
            random_effects=result.get("random_effects"),
        )


# =============================================================================
# Factory Functions
# =============================================================================


def _is_failed(fit_status: np.ndarray) -> np.ndarray:
    """
    Boolean mask of genes whose fit failed.

    Every status other than SUCCESS and BOUNDARY counts as failed, so a status
    added later is treated as a failure until it is given a rule of its own.
    """
    status = np.asarray(fit_status)
    return (status != FitStatus.SUCCESS) & (status != FitStatus.BOUNDARY)


def _failure_message(result: FeatureFit, converged: bool, sigma: float) -> str:
    """
    Say why a gene's fit failed.

    An error message from the fitter is used as it is. Otherwise the message
    names the first condition that applies: no convergence, a residual
    variance that is not finite, or a residual variance of zero.
    """
    if result.error:
        return str(result.error)
    if not converged:
        return "Fit did not converge"
    if not np.isfinite(sigma):
        return "Residual variance is not finite"
    return "Residual variance is zero"


def create_de_fit_from_results(
    gene_results: "list[FeatureFit | dict]",
    gene_names: np.ndarray,
    sample_names: np.ndarray,
    formula: str,
    design_matrix: np.ndarray,
    coef_names: list[str],
    *,
    method: str = "lmm",
    reml: bool = True,
    weights: np.ndarray | None = None,
    assay_name: str | None = None,
    design: Any = None,
    ddf_method: str | None = None,
    contrast_matrix: np.ndarray | None = None,
    contrast_names: list[str] | None = None,
) -> DEFit:
    """
    Create DEFit from the per-feature results of fit_genes_parallel().

    This is where a fit is decided to have failed, and why. The fitter says
    what it produced; the status, the message and the masking of a failed
    feature are set here, once.

    Parameters
    ----------
    gene_results : list of FeatureFit
        One per gene. A result in the dictionary form of 0.1.2 is accepted
        and converted by FeatureFit.from_dict().
    gene_names : np.ndarray
        Gene identifiers (must match order of gene_results)
    sample_names : np.ndarray
        Sample identifiers
    formula : str
        Original formula string
    design_matrix : np.ndarray
        (n_samples, n_coef) design matrix X
    coef_names : List[str]
        Coefficient names
    method : str
        "lm" or "lmm"
    reml : bool
        REML or ML estimation
    weights : np.ndarray, optional
        (n_genes, n_samples) precision weights
    design : Design, optional
        The design the fit was made from. Its term of each column, its
        messages, and the members of its grouping variables are stored on the
        fit. Without it those fields are None, and there are no messages.
    ddf_method : str, optional
        The method asked for for the test degrees of freedom, resolved for
        the assay. Without it, the first method a result names is used.
    assay_name : str, optional
        Name of assay/cell type for multi-assay pipelines

    Returns
    -------
    fit : DEFit
        Assembled container ready for ebayes
    """
    gene_results = [FeatureFit.from_dict(result) for result in gene_results]
    n_genes = len(gene_results)
    n_coef = len(coef_names)

    # The tested columns: the contrasts, if any, then the coefficients.
    if (contrast_matrix is None) != (contrast_names is None):
        raise ValueError("contrast_matrix and contrast_names are given together or not at all.")
    if contrast_matrix is not None:
        contrast_matrix = np.array(contrast_matrix, dtype=np.float64)
        contrast_names = [str(name) for name in contrast_names]
        if contrast_matrix.shape != (n_coef, len(contrast_names)):
            raise ValueError(
                f"contrast_matrix has shape {contrast_matrix.shape}; with {n_coef} coefficients "
                f"and {len(contrast_names)} contrast names it needs ({n_coef}, "
                f"{len(contrast_names)})."
            )
    test_names = [*(contrast_names or []), *coef_names]
    n_test = len(test_names)

    # Allocate arrays. Numeric arrays start as NaN, so a position that no
    # result fills can never be read as a number.
    coefficients = np.full((n_genes, n_test), np.nan)
    stdev_unscaled = np.full((n_genes, n_test), np.nan)
    sigma = np.full(n_genes, np.nan)
    ave_expr = np.full(n_genes, np.nan)
    fit_status = np.zeros(n_genes, dtype=np.int32)
    fit_messages = {}
    df_resid_eb = np.full(n_genes, np.nan)

    # The unscaled covariance of the coefficients: an array if any result
    # carries a matrix, with NaN for a result that carries none.
    cov_unscaled = None
    if any(result.cov_unscaled is not None for result in gene_results):
        cov_unscaled = np.full((n_genes, n_coef, n_coef), np.nan)

    # The member effects of each grouping variable: arrays if any result
    # carries them, with NaN for a result that carries none.
    random_effects = None
    for result in gene_results:
        if result.random_effects is not None:
            random_effects = {
                name: np.full((n_genes, len(values)), np.nan)
                for name, values in result.random_effects.items()
            }
            break

    # For LMM, collect variance components
    sigma_u_dict: dict[str, np.ndarray] = {}
    theta_dict: dict[str, np.ndarray] = {}
    diagnostics_dict: dict[str, Any] = {}

    for i, result in enumerate(gene_results):
        gene = gene_names[i]

        sigma[i] = result.sigma
        ave_expr[i] = result.ave_expr

        beta = result.coefficients
        if beta is not None:
            coefficients[i, : len(beta)] = beta

        su = result.stdev_unscaled
        if su is not None and len(su) > 0:
            # su shorter than n_test should not happen; what is missing stays NaN
            n_to_copy = min(len(su), n_test)
            stdev_unscaled[i, :n_to_copy] = su[:n_to_copy]

        if cov_unscaled is not None and result.cov_unscaled is not None:
            cov_unscaled[i] = result.cov_unscaled

        if random_effects is not None and result.random_effects is not None:
            if set(result.random_effects) != set(random_effects):
                raise ValueError(
                    f"random_effects of gene {gene!r} has the grouping variables "
                    f"{sorted(result.random_effects)}, expected {sorted(random_effects)}"
                )
            for name, values in result.random_effects.items():
                random_effects[name][i] = values

        df_resid_eb[i] = result.df_resid

        # The status, in one place, with the precedence of _failure_message
        converged = result.converged
        if result.low_df:
            # The fit ran, and fit_models() set it aside: fewer than one
            # residual degree of freedom. Masked below like a failed fit.
            fit_status[i] = FitStatus.LOW_DF
            fit_messages[gene] = _failure_message(result, converged, sigma[i])
        elif not converged or not np.isfinite(sigma[i]) or sigma[i] <= 0:
            fit_status[i] = FitStatus.FAILED
            fit_messages[gene] = _failure_message(result, converged, sigma[i])
        elif result.at_boundary:
            fit_status[i] = FitStatus.BOUNDARY
        else:
            fit_status[i] = FitStatus.SUCCESS

        # The record of the optimiser's run: kept for every mixed-model fit
        # that has one, a fit that did not converge included
        if result.diagnostics is not None:
            diagnostics_dict[gene] = result.diagnostics

        # Variance parameters, by grouping variable
        if method == "lmm":
            for collected, values in ((sigma_u_dict, result.sigma_u), (theta_dict, result.theta)):
                for re_name, value in (values or {}).items():
                    if re_name not in collected:
                        collected[re_name] = np.full(n_genes, np.nan)
                    collected[re_name][i] = value

    # Test degrees of freedom from the results that have them
    df_satterthwaite_dict: dict[str, np.ndarray] | None = None
    if any(result.df_test is not None for result in gene_results):
        df_satterthwaite_dict = {test_names[j]: np.full(n_genes, np.nan) for j in range(n_test)}
        for i, result in enumerate(gene_results):
            if result.df_test is not None:
                for j in range(min(len(result.df_test), n_test)):
                    df_satterthwaite_dict[test_names[j]][i] = result.df_test[j]

    # The method for the assay. fit_models() gives the one asked for. A
    # caller that gives none gets the first one a result names, as in 0.1.2.
    if ddf_method is None:
        for result in gene_results:
            if result.ddf_method is not None:
                ddf_method = result.ddf_method
                break

    # What each gene got. None for a gene with no fit, and for the whole
    # assay when there is no method
    ddf_method_used = None
    if ddf_method is not None:
        ddf_method_used = np.array([result.ddf_method for result in gene_results], dtype=object)

    # df_resid_test: the test degrees of freedom if there are any, else df_resid_eb
    if df_satterthwaite_dict is not None:
        df_resid_test = np.column_stack([df_satterthwaite_dict[name] for name in test_names])
    else:
        df_resid_test = np.tile(df_resid_eb[:, np.newaxis], (1, n_test))

    # Mask failed genes. A fit that did not converge, or that has no usable
    # residual variance, can still carry numbers. They are not estimates, so
    # they are removed here, in one place, for every fitted quantity. The
    # status, the message and the average expression are kept: the first two
    # say what happened, and the last describes the data, not the fit.
    failed = _is_failed(fit_status)
    if np.any(failed):
        coefficients[failed, :] = np.nan
        stdev_unscaled[failed, :] = np.nan
        if cov_unscaled is not None:
            cov_unscaled[failed] = np.nan
        if random_effects is not None:
            for values in random_effects.values():
                values[failed] = np.nan
        sigma[failed] = np.nan
        df_resid_eb[failed] = np.nan
        df_resid_test[failed, :] = np.nan
        if df_satterthwaite_dict is not None:
            for values in df_satterthwaite_dict.values():
                values[failed] = np.nan
        for values in sigma_u_dict.values():
            values[failed] = np.nan
        for values in theta_dict.values():
            values[failed] = np.nan
        if ddf_method_used is not None:
            ddf_method_used[failed] = None

    return DEFit(
        gene_names=gene_names,
        sample_names=sample_names,
        formula=formula,
        design_matrix=design_matrix,
        coef_names=coef_names,
        test_names=test_names,
        contrast_matrix=contrast_matrix,
        contrast_names=contrast_names,
        coefficients=coefficients,
        stdev_unscaled=stdev_unscaled,
        cov_unscaled=cov_unscaled,
        random_effects=random_effects,
        sigma=sigma,
        sigma_u=sigma_u_dict if sigma_u_dict else None,
        theta=theta_dict if theta_dict else None,
        df_resid_eb=df_resid_eb,
        df_resid_test=df_resid_test,
        ave_expr=ave_expr,
        weights=weights,
        fit_status=fit_status,
        fit_messages=fit_messages,
        diagnostics=diagnostics_dict if diagnostics_dict else None,
        method=method,
        reml=reml,
        assay_name=assay_name,
        ddf_method=ddf_method,
        ddf_method_used=ddf_method_used,
        col_to_term=None if design is None else tuple(design.term_of_column),
        design_messages=[] if design is None else list(design.messages),
        grouping_index=_copied(None if design is None else design.grouping_index),
        random_effect_levels=_copied(None if design is None else design.grouping_levels),
    )


def _copied(mapping) -> dict[str, np.ndarray] | None:
    """A plain dictionary of the arrays of a design's mapping, or None."""
    if mapping is None:
        return None
    return {name: np.asarray(values) for name, values in mapping.items()}


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    "DEControl",
    "DEFit",
    "DEResult",
    "FeatureFit",
    "FitStatus",
    "create_de_fit_from_results",
]
