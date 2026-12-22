"""
dreampy: pseudobulk mixed-model differential expression in Python
=================================================================

A Python port of the R dreamlet workflow for differential expression
analysis of pseudobulk single-cell RNA-seq data.

Quick start
-----------
>>> import anndata
>>> import dreampy as dp
>>>
>>> adata = anndata.read_h5ad("my_data.h5ad")
>>>
>>> # Pseudobulk aggregation; the first groupby column defines the assays
>>> pb = dp.aggregate_pseudobulk(adata, groupby=["celltype", "donor_id", "site"])
>>>
>>> # Preprocessing
>>> pb = dp.filter_samples(pb, min_cells=5, min_samples=3)
>>> pb = dp.compute_tmm_factors(pb, assay_col="assays")
>>> assays = dp.filter_by_expr(pb, assay_col="assays")  # dict: assay name -> AnnData
>>>
>>> # Differential expression, one assay (cell type) at a time
>>> formula = "~ condition + (1|site)"
>>> for name, assay_pb in assays.items():
...     assay_pb = dp.log2cpm(assay_pb)
...     assay_pb = dp.estimate_weights(assay_pb, formula=formula)
...     fit = dp.fit_models(assay_pb, formula=formula)
...     fit = dp.ebayes(fit)
...     # One tested column to a table. coef can be left out only when the
...     # model has one coefficient besides the intercept;
...     # dp.coef_names(formula, assay_pb.obs) lists the names.
...     results = dp.get_results(fit, coef="condition_treated", assay_name=name)

See ``notebooks/tutorial.ipynb`` for a complete walkthrough, and
``notebooks/tutorial_contrasts.ipynb`` for a factor of three levels compared
with contrasts.

Public API
----------
Pseudobulk:
    aggregate_pseudobulk     Sum single-cell counts into pseudobulk samples

Preprocessing:
    filter_samples           Filter pseudobulk samples by cell count
    compute_tmm_factors      TMM normalization factors
    filter_by_expr           Expression-based gene filtering
    log2cpm                  log2 counts-per-million transformation
    estimate_weights         voom-style precision weights

Model fitting:
    fit_models               Fit gene-wise linear (mixed) models
    fit_genes_parallel       Lower-level parallel fitting on prebuilt matrices
    ebayes                   Empirical Bayes moderation

Model outputs:
    fitted_values            Fitted values of a fit, with or without member effects
    residuals                Residuals of a fit, given the response
    partial_residuals        Residuals plus one term's contribution

Variance explained:
    variance_explained       Share of each feature's variance from each part of the model

Results:
    get_results              Results table for one fit
    get_results_multi_assay  Combined results across assays, study-wide adjustment
    summarize_fits           One row for each assay of a dictionary of fits

Formula and design:
    Formula                  A parsed formula
    Term                     One term of a formula
    validate_formula         Check a formula against metadata, as fitting would
    build_design             Build the design of a model from a formula and metadata
    Design                   The design: matrices, column names, grouping members
    DesignWarning            Warning category for a rewritten or weak design

Contrasts:
    coef_names               The coefficient names of a model, before any fit
    make_contrasts           Build a matrix of contrasts for a model
    ContrastWarning          Warning category for a contrast that may not be meant

Types:
    DEFit                    Fitted model container
    FeatureFit               The result of fitting one feature
    FitStatus                Per-gene fit status codes
"""

__version__ = "0.2.0"

from .contrasts import ContrastWarning, coef_names, make_contrasts
from .de_types import DEFit, FeatureFit, FitStatus
from .design import Design, DesignWarning, build_design
from .ebayes import ebayes
from .fitting import fit_genes_parallel, fit_models
from .formula import Formula, Term, validate_formula
from .model_outputs import fitted_values, partial_residuals, residuals
from .preprocessing import (
    compute_tmm_factors,
    estimate_weights,
    filter_by_expr,
    filter_samples,
    log2cpm,
)
from .pseudobulk import aggregate_pseudobulk
from .results import get_results, get_results_multi_assay, summarize_fits
from .variance_partition import variance_explained

__all__ = [
    "ContrastWarning",
    "DEFit",
    "Design",
    "DesignWarning",
    "FeatureFit",
    "FitStatus",
    "Formula",
    "Term",
    "__version__",
    "aggregate_pseudobulk",
    "build_design",
    "coef_names",
    "compute_tmm_factors",
    "ebayes",
    "estimate_weights",
    "filter_by_expr",
    "filter_samples",
    "fit_genes_parallel",
    "fit_models",
    "fitted_values",
    "get_results",
    "get_results_multi_assay",
    "log2cpm",
    "make_contrasts",
    "partial_residuals",
    "residuals",
    "summarize_fits",
    "validate_formula",
    "variance_explained",
]
