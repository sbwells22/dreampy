# reference_cd4_treg.R
#
# R references for three validations of dreampy on the cd4_treg assay of
# Wells 2025: contrasts, residuals, and Kenward-Roger degrees of freedom.
#
# It reads the pseudobulk counts and the sample metadata written by
# validation/python/export_cd4_treg_inputs.py, repeats in R the steps dreamlet
# takes before a fit (normalisation factors and the gene filter), and stops
# unless they reproduce the dreamlet reference of the assay that is already in
# validation/data/wells2025/r_ref/. Then it computes observation weights with
# voomWithDreamWeights and fits with variancePartition::dream directly. dreamlet
# is not used: it is not in the R environment of 0.2.0.
#
# Two models:
#
#   tissue_age   ~ 0 + tissue_age + (1 | donor_id)
#                tissue_age is tissue_abbrev, an underscore and age_groups
#                ("spl_0", "spl_1", ...): one coefficient for each tissue and
#                age group, no intercept. Eleven contrasts: old minus young
#                (age group 1 minus age group 0) in each tissue, and the
#                average of those over the tissues, every tissue with the
#                same weight.
#   sex_age      ~ sex + age_groups + (1 | donor_id) + (1 | tissue_abbrev)
#                no contrasts. Its residuals are the reference for residuals.
#
# Four runs of dream, each followed by eBayes:
#
#   tissue_age_satterthwaite    every gene that passes the filter
#   tissue_age_kenward_roger    the genes of the subset
#   sex_age_satterthwaite       the genes of the subset; residuals
#   sex_age_kenward_roger       the genes of the subset
#
# The subset is the list of genes in cd4_treg_gene_subset.csv, drawn by the
# export script. The weights of a model are computed once, on every gene that
# passes the filter, and the runs on the subset take their rows of them.
# eBayes is applied to the genes of the run, so on the subset its prior is
# that of the subset.
#
# As dreamlet does it (its processOneAssay): DGEList(remove.zeros = TRUE),
# calcNormFactors(method = "TMM") on every gene, filterByExpr without a design
# (min.count 5, min.prop 0.4, min.total.count 15), voomWithDreamWeights on the
# genes kept with unit prior weights and span 0.5. voomWithDreamWeights fits
# by maximum likelihood (its default); dream fits by REML.
#
# The script stops when:
#   - variancePartition or lme4 is not the version named below;
#   - an input file is missing, or the samples of the counts, the metadata and
#     the dreamlet reference are not the same in the same order;
#   - the normalisation factors, the effective library sizes, the genes kept
#     by the filter or the log2 counts per million differ from the dreamlet
#     reference;
#   - a gene of the subset does not pass the filter;
#   - a design is rank deficient, or the contrast matrix made by
#     makeContrastsDream is not the one written by hand;
#   - dream, eBayes or voomWithDreamWeights raises an error, or returns
#     something that is not laid out as expected.
# It does not stop when voomWithDreamWeights or dream leaves genes out, when a
# value is not finite, or when the direct lmer fit of a gene fails: these are
# written to cd4_treg_conditions.csv and to the console.
#
# For every gene of the subset and each model, the gene is also fitted
# directly with lme4::lmer, by REML with the weights dream uses. From that fit
# come theta, the residuals that are compared with dream's, and the quantities
# of the rule by which dream leaves Kenward-Roger for Satterthwaite: it goes
# back when kappa() of the adjusted covariance matrix is above 1e6 or an
# eigenvalue is not above 1e-8 (its eval_contrasts).
#
# Files written (all cd4_treg_*):
#
#   design.csv                  one row per sample: the metadata, the library
#                               size and the normalisation factor
#   genes.csv                   one row per gene that passes the filter:
#                               in_subset, and whether each step returned it
#   contrasts.csv               contrast, coefficient, weight: the contrast
#                               matrix of the tissue_age model
#   fit_<run>.csv               one row per gene and column: kind (contrast or
#                               coefficient), estimate, stdev_unscaled,
#                               df_residual, df_total, t, p_value, lods. The
#                               contrast columns are written for every gene of
#                               the run, the coefficient columns for the genes
#                               of the subset.
#   gene_<run>.csv              one row per gene: sigma, rdf, s2_post, the
#                               variance components, and for a Kenward-Roger
#                               run which covariance matrix dream used
#   lmer_<model>.csv            one row per gene of the subset: theta, sigma,
#                               singular, and the Kenward-Roger quantities,
#                               from the direct fit
#   logcpm_subset.csv           log2 counts per million, genes of the subset
#   weights_<model>_subset.csv  observation weights, genes of the subset
#   residuals_sex_age.csv       residuals of sex_age_satterthwaite
#   scalars.csv                 run, key, value: s2_prior, df_prior, counts
#                               and the results of the checks
#   conditions.csv              step, kind, message: every warning and note
#   provenance.csv              versions and settings
#   session_info.txt            sessionInfo()
#
# Numbers are written with 17 significant digits. No date or timing is
# written, so a rerun in the same environment should leave the files
# unchanged.
#
# Environment: envs/r_reference_0_2_0.yml (R 4.5.2, variancePartition 1.40.2,
# lme4 2.0-6, edgeR 4.8.2). The versions of variancePartition and lme4 are
# enforced; the others are recorded.
#
# Usage, from the repository root, with the R environment active, after
# validation/python/export_cd4_treg_inputs.py:
#
#   Rscript validation/R/reference_cd4_treg.R
#
#   # with four worker processes for voomWithDreamWeights and dream:
#   Rscript validation/R/reference_cd4_treg.R --workers=4
#
# Other folders can be given: the output folder as the first argument that is
# not an option, the folder of the inputs as the second.

suppressPackageStartupMessages({
  library(variancePartition)
  library(lme4)
  library(limma)
  library(edgeR)
})

expected_vp <- "1.40.2"
expected_lme4 <- "2.0.6"  # lme4 2.0-6; R writes package versions with dots

found_vp <- as.character(packageVersion("variancePartition"))
found_lme4 <- as.character(packageVersion("lme4"))
if (packageVersion("variancePartition") != expected_vp) {
  stop("variancePartition ", expected_vp, " is required, found ", found_vp)
}
if (packageVersion("lme4") != expected_lme4) {
  stop("lme4 ", expected_lme4, " is required, found ", found_lme4)
}
if (!requireNamespace("pbkrtest", quietly = TRUE)) {
  stop("pbkrtest is required, for the Kenward-Roger adjusted covariance matrix.")
}

assay <- "cd4_treg"
data_dir <- file.path("validation", "data", "wells2025")
ref_dir <- file.path(data_dir, "r_ref")

args <- commandArgs(trailingOnly = TRUE)
is_option <- grepl("^--", args)
options_given <- args[is_option]
positional <- args[!is_option]
workers <- 1L
for (option in options_given) {
  if (grepl("^--workers=[0-9]+$", option)) {
    workers <- as.integer(sub("^--workers=", "", option))
  } else {
    stop("Unknown option '", option, "'. The only option is --workers=<number>.")
  }
}
if (is.na(workers) || workers < 1L) stop("--workers needs a number of at least 1.")
out_dir <- if (length(positional) >= 1) positional[1] else file.path(data_dir, assay, "r_ref")
in_dir <- if (length(positional) >= 2) positional[2] else file.path(data_dir, assay, "inputs")

if (!dir.exists(ref_dir)) {
  stop("Folder '", ref_dir, "' was not found. Run this script from the repository root.")
}
if (!dir.exists(in_dir)) {
  stop("Folder '", in_dir, "' was not found. Run ",
       "validation/python/export_cd4_treg_inputs.py first.")
}
if (normalizePath(out_dir, mustWork = FALSE) == normalizePath(ref_dir)) {
  stop("The output folder is the folder of the dreamlet reference.")
}
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
if (!dir.exists(out_dir)) stop("The output folder '", out_dir, "' could not be created.")

bp <- if (workers > 1L) {
  BiocParallel::MulticoreParam(workers)
} else {
  BiocParallel::SerialParam()
}

cat("variancePartition ", found_vp, ", lme4 ", found_lme4, ", ", R.version.string, "\n", sep = "")
cat("workers: ", workers, "\n", sep = "")

# The settings of the dreamlet reference (validation/R/reference_wells2025.R).
min_count <- 5
min_prop <- 0.4
min_total_count <- 15
span <- 0.5

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# A numeric vector as text with 17 significant digits.
num17 <- function(x) sprintf("%.17g", as.numeric(x))

condition_rows <- list()
record_condition <- function(step, kind, message) {
  condition_rows[[length(condition_rows) + 1]] <<- data.frame(
    step = step, kind = kind, message = message, stringsAsFactors = FALSE
  )
}

# Evaluate an expression, collecting warnings instead of letting them print.
# Stops the script on an error, after printing which step failed. With
# quiet = TRUE a step without warnings prints nothing.
run_step <- function(step, expr, quiet = FALSE) {
  warns <- character(0)
  value <- tryCatch(
    withCallingHandlers(
      expr,
      warning = function(w) {
        warns <<- c(warns, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) {
      stop("Step '", step, "' failed: ", conditionMessage(e), call. = FALSE)
    }
  )
  warns <- unique(warns)
  if (length(warns) == 0) {
    if (!quiet) cat("  ", step, ": no warnings\n", sep = "")
  } else {
    for (w in warns) {
      cat("  ", step, ": WARNING: ", w, "\n", sep = "")
      record_condition(step, "warning", w)
    }
  }
  value
}

# The same for a step that is allowed to fail: an error is recorded and NULL
# is returned. Warnings are recorded without being printed, since this is run
# once for every gene.
try_step <- function(step, expr) {
  warns <- character(0)
  value <- tryCatch(
    withCallingHandlers(
      expr,
      warning = function(w) {
        warns <<- c(warns, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) {
      record_condition(step, "error", conditionMessage(e))
      NULL
    }
  )
  for (w in unique(warns)) record_condition(step, "warning", w)
  value
}

note <- function(step, kind, message_text) {
  cat("  ", step, ": ", toupper(kind), ": ", message_text, "\n", sep = "")
  record_condition(step, kind, message_text)
}

# A component of a fit as a matrix of genes by columns, in the order asked
# for.
gene_by_column <- function(x, name, gene_names, col_names) {
  if (is.null(x)) stop("The fit has no '", name, "'.")
  n_row <- length(gene_names)
  if (is.null(dim(x))) {
    x <- as.numeric(x)
    if (length(x) != n_row) {
      stop("'", name, "' has length ", length(x), ", expected ", n_row, ".")
    }
    return(matrix(x, nrow = n_row, ncol = length(col_names),
                  dimnames = list(gene_names, col_names)))
  }
  x <- as.matrix(x)
  if (nrow(x) != n_row) stop("'", name, "' has ", nrow(x), " rows, expected ", n_row, ".")
  missing_cols <- setdiff(col_names, colnames(x))
  if (length(missing_cols) > 0) {
    stop("'", name, "' lacks the columns: ", paste(missing_cols, collapse = ", "),
         ". It has: ", paste(colnames(x), collapse = ", "))
  }
  x <- x[, col_names, drop = FALSE]
  if (!is.numeric(x)) stop("'", name, "' is not numeric.")
  dimnames(x) <- list(gene_names, col_names)
  x
}

require_vector <- function(x, name, n) {
  if (is.null(x)) stop("The fit has no '", name, "'.")
  x <- as.numeric(x)
  if (length(x) != n) stop("'", name, "' has length ", length(x), ", expected ", n, ".")
  x
}

count_not_finite <- function(x) sum(!is.finite(as.numeric(x)))

# The largest absolute value, ignoring values that are not finite; 0 if there
# is none.
max_abs <- function(x) {
  x <- abs(as.numeric(x))
  x <- x[is.finite(x)]
  if (length(x) == 0) 0 else max(x)
}

scalar_rows <- list()
add_scalar <- function(run, key, value) {
  scalar_rows[[length(scalar_rows) + 1]] <<- data.frame(
    run = run, key = key, value = as.character(value), stringsAsFactors = FALSE
  )
}

# A matrix of genes by samples as a data frame with the gene in front.
matrix_frame <- function(m) {
  frame <- data.frame(gene = rownames(m), stringsAsFactors = FALSE, check.names = FALSE)
  for (s in colnames(m)) frame[[s]] <- num17(m[, s])
  frame
}

out_file <- function(name) file.path(out_dir, paste0(assay, "_", name))

need_file <- function(path) {
  if (!file.exists(path)) stop("The file '", path, "' was not found.")
  path
}

# Levels in the order of the bytes, whatever the locale, so that the first
# level is the same wherever this runs.
plain_factor <- function(x) {
  x <- as.character(x)
  factor(x, levels = sort(unique(x), method = "radix"))
}

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

cat("\nInputs\n")
counts_df <- read.csv(need_file(file.path(in_dir, paste0(assay, "_counts.csv"))),
                      row.names = 1, check.names = FALSE)
counts <- as.matrix(counts_df)
rm(counts_df)
if (!is.numeric(counts)) stop("The counts are not numeric.")
if (anyNA(counts) || any(counts < 0) || any(counts != round(counts))) {
  stop("The counts are not all whole numbers that are not negative.")
}
if (anyDuplicated(rownames(counts)) > 0) stop("A gene name occurs twice in the counts.")
storage.mode(counts) <- "double"

metadata_in <- read.csv(need_file(file.path(in_dir, paste0(assay, "_metadata.csv"))),
                        colClasses = "character", check.names = FALSE)
needed <- c("sample", "donor_id", "tissue_abbrev", "age_groups", "sex", "tissue_age", "n_cells")
if (!all(needed %in% names(metadata_in))) {
  stop("The metadata lacks: ", paste(setdiff(needed, names(metadata_in)), collapse = ", "))
}
sample_names <- metadata_in$sample
if (anyDuplicated(sample_names) > 0) stop("A sample occurs twice in the metadata.")
if (!identical(colnames(counts), sample_names)) {
  stop("The columns of the counts are not the samples of the metadata, in its order.")
}
if (anyNA(metadata_in[, needed]) || any(metadata_in[, needed] == "")) {
  stop("A value of the metadata is missing.")
}
if (!setequal(unique(metadata_in$age_groups), c("0", "1"))) {
  stop("age_groups is meant to have the values 0 and 1. Found: ",
       paste(sort(unique(metadata_in$age_groups)), collapse = ", "))
}
if (!identical(metadata_in$tissue_age,
               paste(metadata_in$tissue_abbrev, metadata_in$age_groups, sep = "_"))) {
  stop("tissue_age is not tissue_abbrev, an underscore and age_groups.")
}
n_samples <- length(sample_names)

metadata <- data.frame(
  donor_id = plain_factor(metadata_in$donor_id),
  tissue_abbrev = plain_factor(metadata_in$tissue_abbrev),
  age_groups = factor(metadata_in$age_groups, levels = c("0", "1")),
  sex = plain_factor(metadata_in$sex),
  tissue_age = plain_factor(metadata_in$tissue_age),
  row.names = sample_names,
  stringsAsFactors = FALSE
)
tissues <- levels(metadata$tissue_abbrev)
if (nlevels(metadata$sex) < 2) stop("sex has one value only.")
if (nlevels(metadata$tissue_age) != 2 * length(tissues)) {
  stop("Not every tissue has samples of both age groups: ", nlevels(metadata$tissue_age),
       " levels of tissue_age for ", length(tissues), " tissues.")
}
ages_per_donor <- tapply(metadata_in$age_groups, metadata_in$donor_id,
                         function(a) length(unique(a)))
if (any(ages_per_donor != 1)) stop("A donor has samples in both age groups.")

subset_genes <- read.csv(need_file(file.path(in_dir, paste0(assay, "_gene_subset.csv"))),
                         colClasses = "character")$gene
if (length(subset_genes) == 0 || anyDuplicated(subset_genes) > 0) {
  stop("The gene subset is empty or names a gene twice.")
}

cat("  ", nrow(counts), " genes, ", n_samples, " samples, ", nlevels(metadata$donor_id),
    " donors, ", length(tissues), " tissues, ", length(subset_genes),
    " genes in the subset\n", sep = "")
cat("  sex: ", paste(names(table(metadata$sex)), table(metadata$sex), collapse = ", "), "\n",
    sep = "")
cat("  smallest number of samples at a level of tissue_age: ",
    min(table(metadata$tissue_age)), "\n", sep = "")

# ---------------------------------------------------------------------------
# Normalisation and gene filter, against the dreamlet reference
# ---------------------------------------------------------------------------

cat("\nNormalisation and gene filter\n")
dge <- run_step("DGEList", suppressMessages(DGEList(counts, remove.zeros = TRUE)))
dge <- run_step("calcNormFactors", calcNormFactors(dge, method = "TMM"))
keep <- suppressMessages(suppressWarnings(
  filterByExpr(dge, min.count = min_count, min.prop = min_prop,
               min.total.count = min_total_count)
))
kept_genes <- rownames(dge)[keep]
lib_size <- dge$samples$lib.size
norm_factors <- dge$samples$norm.factors
effective_lib_size <- lib_size * norm_factors

ref_factors <- read.csv(need_file(file.path(ref_dir, paste0(assay, "_ref_tmm_factors.csv"))),
                        colClasses = c(sample_id = "character"))
if (!identical(ref_factors$sample_id, sample_names)) {
  stop("The samples are not those of the dreamlet reference, in its order.")
}
factor_gap <- max(abs(norm_factors / ref_factors$norm_factors - 1))
lib_gap <- max(abs(effective_lib_size / ref_factors$effective_lib_size - 1))
cat("  normalisation factors against the dreamlet reference, largest relative difference: ",
    num17(factor_gap), "\n", sep = "")
cat("  effective library sizes, largest relative difference: ", num17(lib_gap), "\n", sep = "")
if (!is.finite(factor_gap) || factor_gap > 1e-10 || !is.finite(lib_gap) || lib_gap > 1e-10) {
  stop("The normalisation factors or the library sizes are not those of the dreamlet ",
       "reference: the counts are not the counts dreamlet aggregated.")
}

ref_mask <- read.csv(need_file(file.path(ref_dir, paste0(assay, "_ref_filter_mask.csv"))),
                     colClasses = c(gene = "character"))
ref_kept <- ref_mask$gene[as.logical(ref_mask$keep)]
only_here <- setdiff(kept_genes, ref_kept)
only_ref <- setdiff(ref_kept, kept_genes)
cat("  genes kept by the filter: ", length(kept_genes), " here, ", length(ref_kept),
    " in the dreamlet reference\n", sep = "")
if (length(only_here) > 0 || length(only_ref) > 0) {
  stop("The gene filter is not that of the dreamlet reference. Kept only here (",
       length(only_here), "): ", paste(head(only_here, 10), collapse = ", "),
       ". Kept only in the reference (", length(only_ref), "): ",
       paste(head(only_ref, 10), collapse = ", "),
       ". The reference lists the genes voomWithDreamWeights returned, so a gene kept only ",
       "here may be one it left out.")
}
if (!identical(kept_genes, ref_kept)) {
  note("filter", "note", "the genes kept are those of the reference in another order")
}
if (!all(subset_genes %in% kept_genes)) {
  stop("Genes of the subset do not pass the filter: ",
       paste(head(setdiff(subset_genes, kept_genes), 10), collapse = ", "))
}
dge_kept <- dge[keep, ]
n_kept <- length(kept_genes)

# ---------------------------------------------------------------------------
# The two models
# ---------------------------------------------------------------------------

models <- list(
  tissue_age = list(
    formula_text = "~ 0 + tissue_age + (1 | donor_id)",
    fixed_text = "~ 0 + tissue_age",
    grouping = "donor_id"
  ),
  sex_age = list(
    formula_text = "~ sex + age_groups + (1 | donor_id) + (1 | tissue_abbrev)",
    fixed_text = "~ sex + age_groups",
    grouping = c("donor_id", "tissue_abbrev")
  )
)
for (model_name in names(models)) {
  X <- model.matrix(as.formula(models[[model_name]]$fixed_text), metadata)
  if (qr(X)$rank < ncol(X)) stop("The design of the model '", model_name, "' is rank deficient.")
  models[[model_name]]$coef_names <- colnames(X)
}
stopifnot(identical(models$tissue_age$coef_names,
                    paste0("tissue_age", levels(metadata$tissue_age))))
cat("\nModels\n")
for (model_name in names(models)) {
  cat("  ", model_name, ": ", models[[model_name]]$formula_text, "\n    coefficients: ",
      paste(models[[model_name]]$coef_names, collapse = ", "), "\n", sep = "")
}

# The contrasts of the tissue_age model: old minus young in each tissue, and
# their average with the same weight for every tissue.
old_name <- function(tissue) paste0("tissue_age", tissue, "_1")
young_name <- function(tissue) paste0("tissue_age", tissue, "_0")
tissue_contrasts <- setNames(
  paste(old_name(tissues), "-", young_name(tissues)),
  paste0(tissues, "_old_minus_young")
)
average_contrast <- paste0(
  "(", paste(old_name(tissues), collapse = " + "), ") / ", length(tissues),
  " - (", paste(young_name(tissues), collapse = " + "), ") / ", length(tissues)
)
contrast_expressions <- c(tissue_contrasts, average_old_minus_young = average_contrast)
contrast_names <- names(contrast_expressions)

coef_tissue_age <- models$tissue_age$coef_names
expected_L <- matrix(0, nrow = length(coef_tissue_age), ncol = length(contrast_names),
                     dimnames = list(coef_tissue_age, contrast_names))
for (tissue in tissues) {
  expected_L[old_name(tissue), paste0(tissue, "_old_minus_young")] <- 1
  expected_L[young_name(tissue), paste0(tissue, "_old_minus_young")] <- -1
  expected_L[old_name(tissue), "average_old_minus_young"] <- 1 / length(tissues)
  expected_L[young_name(tissue), "average_old_minus_young"] <- -1 / length(tissues)
}

cat("\nContrasts\n")
L <- run_step("makeContrastsDream", makeContrastsDream(
  as.formula(models$tissue_age$fixed_text), metadata, contrasts = contrast_expressions
))
if (is.null(L)) stop("makeContrastsDream returned NULL.")
L <- as.matrix(L)
if (!identical(rownames(L), coef_tissue_age)) {
  stop("The rows of the contrast matrix are: ", paste(rownames(L), collapse = ", "))
}
if (!identical(colnames(L), contrast_names)) {
  stop("The columns of the contrast matrix are: ", paste(colnames(L), collapse = ", "))
}
L_gap <- max(abs(unname(L) - unname(expected_L)))
if (L_gap > 1e-12) {
  stop("The contrast matrix is not the one written by hand: largest difference ", L_gap)
}
dimnames(L) <- list(coef_tissue_age, contrast_names)
cat("  ", length(contrast_names), " contrasts: ", paste(contrast_names, collapse = ", "), "\n",
    sep = "")

# ---------------------------------------------------------------------------
# Observation weights, one set for each model
# ---------------------------------------------------------------------------

gene_status <- data.frame(
  gene = kept_genes,
  in_subset = as.character(kept_genes %in% subset_genes),
  stringsAsFactors = FALSE
)

cat("\nObservation weights\n")
voom_objects <- list()
for (model_name in names(models)) {
  started <- proc.time()[["elapsed"]]
  form <- as.formula(models[[model_name]]$formula_text)
  vobj <- run_step(paste0("voomWithDreamWeights:", model_name), voomWithDreamWeights(
    dge_kept, form, metadata, weights = rep(1, n_samples), span = span,
    save.plot = FALSE, BPPARAM = bp
  ))
  E <- as.matrix(vobj$E)
  W <- as.matrix(vobj$weights)
  if (is.null(rownames(E)) || !identical(colnames(E), sample_names)) {
    stop(model_name, ": the log2 counts per million have no gene names, or their columns ",
         "are not the samples.")
  }
  if (!identical(dim(W), dim(E))) stop(model_name, ": the weights are not shaped as E.")
  dimnames(W) <- dimnames(E)
  returned <- rownames(E)
  if (!identical(returned, kept_genes[kept_genes %in% returned])) {
    stop(model_name, ": the genes returned are not the genes given, in their order.")
  }
  lost <- setdiff(kept_genes, returned)
  if (length(lost) > 0) {
    note(paste0("voomWithDreamWeights:", model_name), "warning",
         paste0("returned ", length(returned), " of ", n_kept, " genes. Left out: ",
                paste(lost, collapse = ", ")))
  }
  if (any(!is.finite(W)) || any(W <= 0)) {
    stop(model_name, ": a weight is not finite or is not positive.")
  }
  if (any(!is.finite(E))) stop(model_name, ": a log2 count per million is not finite.")
  gene_status[[paste0("weights_", model_name)]] <- as.character(kept_genes %in% returned)
  add_scalar(model_name, "n_genes_with_weights", length(returned))
  add_scalar(model_name, "genes_voom_left_out", paste(lost, collapse = ";"))
  voom_objects[[model_name]] <- list(E = E, W = W)
  cat("  ", model_name, ": weights for ", length(returned), " genes, from ",
      num17(min(W)), " to ", num17(max(W)), "; ",
      round(proc.time()[["elapsed"]] - started), " s\n", sep = "")
}

# The log2 counts per million do not depend on the model. Checked between the
# two models and against the dreamlet reference.
common <- intersect(rownames(voom_objects$tissue_age$E), rownames(voom_objects$sex_age$E))
between_models <- max_abs(voom_objects$tissue_age$E[common, ] - voom_objects$sex_age$E[common, ])
if (between_models > 0) {
  stop("The log2 counts per million differ between the two models by up to ", between_models)
}
ref_logcpm <- as.matrix(read.csv(
  need_file(file.path(ref_dir, paste0(assay, "_ref_log2cpm.csv"))),
  row.names = 1, check.names = FALSE
))
if (!identical(colnames(ref_logcpm), sample_names)) {
  stop("The columns of the reference log2 counts per million are not the samples.")
}
common_ref <- intersect(common, rownames(ref_logcpm))
logcpm_gap <- max_abs(voom_objects$tissue_age$E[common_ref, ] - ref_logcpm[common_ref, ])
cat("  log2 counts per million against the dreamlet reference, ", length(common_ref),
    " genes, largest difference: ", num17(logcpm_gap), "\n", sep = "")
if (length(common_ref) < length(common) || logcpm_gap > 1e-9) {
  stop("The log2 counts per million are not those of the dreamlet reference: ",
       length(common) - length(common_ref), " genes are not in it, largest difference ",
       logcpm_gap)
}
rm(ref_logcpm)
add_scalar("inputs", "max_relative_norm_factor_minus_reference", num17(factor_gap))
add_scalar("inputs", "max_relative_library_size_minus_reference", num17(lib_gap))
add_scalar("inputs", "max_logcpm_minus_reference", num17(logcpm_gap))
add_scalar("inputs", "n_genes_kept", n_kept)

# ---------------------------------------------------------------------------
# The direct lmer fit of every gene of the subset, once for each model
# ---------------------------------------------------------------------------

# The settings variancePartition gives lmer (its vpcontrol).
control <- lme4::lmerControl(
  calc.derivs = FALSE,
  check.rankX = "stop.deficient",
  check.conv.singular = lme4::.makeCC("ignore", tol = 1e-4)
)

# dream rescales the weights of a gene to mean one, and fits a second time
# from the first optimum.
fit_one_gene <- function(y, w, formula_text, md) {
  data <- md
  data$y.local <- as.numeric(y)
  data$w.local <- as.numeric(w) / mean(as.numeric(w))
  form <- as.formula(paste("y.local", formula_text))
  fit <- lme4::lmer(form, data, weights = w.local, REML = TRUE, control = control)
  lme4::refit(fit, control = control)
}

cat("\nDirect lmer fits of the genes of the subset\n")
direct <- list()
for (model_name in names(models)) {
  started <- proc.time()[["elapsed"]]
  model <- models[[model_name]]
  coef_names <- model$coef_names
  E <- voom_objects[[model_name]]$E
  W <- voom_objects[[model_name]]$W
  genes <- rownames(E)[rownames(E) %in% subset_genes]
  n_g <- length(genes)

  blank <- function() setNames(rep(NA_real_, n_g), genes)
  theta <- matrix(NA_real_, nrow = n_g, ncol = length(model$grouping),
                  dimnames = list(genes, model$grouping))
  lmer_sigma <- blank()
  lmer_singular <- setNames(rep(NA, n_g), genes)
  check_kappa <- blank()
  kr_kappa <- blank()
  kr_kappa_correlation <- blank()
  kr_cond2_correlation <- blank()
  kr_min_eigenvalue <- blank()
  kr_fallback <- setNames(rep(NA, n_g), genes)
  status <- setNames(rep("fitted", n_g), genes)
  beta <- matrix(NA_real_, nrow = n_g, ncol = length(coef_names),
                 dimnames = list(genes, coef_names))
  se_unadjusted <- beta
  se_adjusted <- beta
  residual <- matrix(NA_real_, nrow = n_g, ncol = n_samples,
                     dimnames = list(genes, sample_names))

  for (gene in genes) {
    step <- paste0("lmer:", model_name, ":", gene)
    gene_fit <- try_step(step, fit_one_gene(E[gene, ], W[gene, ], model$formula_text, metadata))
    if (is.null(gene_fit)) {
      status[gene] <- "lmer_error"
      next
    }
    theta_g <- lme4::getME(gene_fit, "theta")
    for (name in model$grouping) {
      key <- paste0(name, ".(Intercept)")
      if (!key %in% names(theta_g)) {
        stop(step, ": no theta named '", key, "'. Found: ", paste(names(theta_g), collapse = ", "))
      }
      theta[gene, name] <- theta_g[[key]]
    }
    lmer_sigma[gene] <- stats::sigma(gene_fit)
    lmer_singular[gene] <- lme4::isSingular(gene_fit, tol = 1e-4)
    b <- lme4::fixef(gene_fit)
    if (!identical(names(b), coef_names)) {
      stop(step, ": the coefficients are: ", paste(names(b), collapse = ", "))
    }
    beta[gene, ] <- b
    r <- stats::residuals(gene_fit, type = "response")
    if (length(r) != n_samples) stop(step, ": ", length(r), " residuals.")
    residual[gene, ] <- as.numeric(r)

    V <- as.matrix(stats::vcov(gene_fit))
    se_unadjusted[gene, ] <- sqrt(diag(V))
    # The number dream's own check computes, and refuses the fit on above 1e8
    # (variancePartition, run_model_check_mixed).
    check_kappa[gene] <- tryCatch(kappa(stats::cov2cor(V)), error = function(e) NA_real_)

    V_adj <- try_step(paste0(step, ":vcovAdj"),
                      as.matrix(pbkrtest::vcovAdj(gene_fit, details = 0)))
    if (is.null(V_adj)) {
      status[gene] <- "vcov_adj_error"
      next
    }
    # The rule dream applies to the adjusted matrix (its eval_contrasts): back
    # to Satterthwaite when kappa() is above 1e6 or an eigenvalue is not above
    # 1e-8.
    kr_kappa[gene] <- kappa(V_adj)
    R_adj <- tryCatch(stats::cov2cor(V_adj), warning = function(w) NULL,
                      error = function(e) NULL)
    if (!is.null(R_adj) && all(is.finite(R_adj))) {
      kr_kappa_correlation[gene] <- kappa(R_adj)
      kr_cond2_correlation[gene] <- kappa(R_adj, exact = TRUE)
    }
    eigenvalues <- Re(eigen(V_adj, only.values = TRUE)$values)
    kr_min_eigenvalue[gene] <- min(eigenvalues)
    kr_fallback[gene] <- isTRUE(kr_kappa[gene] > 1e6) || !isTRUE(all(eigenvalues > 1e-8))
    se_adjusted[gene, ] <- suppressWarnings(sqrt(diag(V_adj)))
  }

  frame <- data.frame(model = model_name, gene = genes, status = unname(status),
                      stringsAsFactors = FALSE)
  for (name in model$grouping) frame[[paste0("theta_", name)]] <- num17(theta[, name])
  frame$lmer_sigma <- num17(lmer_sigma)
  frame$lmer_singular <- as.character(lmer_singular)
  frame$dream_check_kappa <- num17(check_kappa)
  frame$kr_kappa <- num17(kr_kappa)
  frame$kr_kappa_correlation <- num17(kr_kappa_correlation)
  frame$kr_cond2_correlation <- num17(kr_cond2_correlation)
  frame$kr_min_eigenvalue <- num17(kr_min_eigenvalue)
  frame$kr_fallback_by_rule <- as.character(kr_fallback)
  write.csv(frame, out_file(paste0("lmer_", model_name, ".csv")), row.names = FALSE)

  n_failed <- sum(status != "fitted")
  add_scalar(model_name, "n_subset_genes", n_g)
  add_scalar(model_name, "n_direct_fits_failed", n_failed)
  add_scalar(model_name, "n_direct_fits_singular", sum(lmer_singular, na.rm = TRUE))
  add_scalar(model_name, "n_kr_fallback_by_rule", sum(kr_fallback, na.rm = TRUE))
  add_scalar(model_name, "max_kr_kappa", num17(max_abs(kr_kappa)))
  add_scalar(model_name, "max_dream_check_kappa", num17(max_abs(check_kappa)))
  cat("  ", model_name, ": ", n_g, " genes, ", n_failed, " failed, ",
      sum(lmer_singular, na.rm = TRUE), " singular; by dream's rule ",
      sum(kr_fallback, na.rm = TRUE), " leave Kenward-Roger; largest kappa of an adjusted ",
      "matrix ", num17(max_abs(kr_kappa)), "; ",
      round(proc.time()[["elapsed"]] - started), " s\n", sep = "")

  direct[[model_name]] <- list(
    genes = genes, beta = beta, sigma = lmer_sigma, residual = residual,
    se_unadjusted = se_unadjusted, se_adjusted = se_adjusted, kr_fallback = kr_fallback
  )
}

# ---------------------------------------------------------------------------
# The four runs of dream
# ---------------------------------------------------------------------------

runs <- list(
  list(name = "tissue_age_satterthwaite", model = "tissue_age", ddf = "Satterthwaite",
       all_genes = TRUE),
  list(name = "tissue_age_kenward_roger", model = "tissue_age", ddf = "Kenward-Roger",
       all_genes = FALSE),
  list(name = "sex_age_satterthwaite", model = "sex_age", ddf = "Satterthwaite",
       all_genes = FALSE),
  list(name = "sex_age_kenward_roger", model = "sex_age", ddf = "Kenward-Roger",
       all_genes = FALSE)
)
run_names <- vapply(runs, function(r) r$name, character(1))
kept_runs <- list()

for (run in runs) {
  started <- proc.time()[["elapsed"]]
  model <- models[[run$model]]
  coef_names <- model$coef_names
  has_contrasts <- identical(run$model, "tissue_age")
  run_contrasts <- if (has_contrasts) contrast_names else character(0)
  column_names <- c(run_contrasts, coef_names)
  column_kind <- c(rep("contrast", length(run_contrasts)),
                   rep("coefficient", length(coef_names)))
  E_all <- voom_objects[[run$model]]$E
  W_all <- voom_objects[[run$model]]$W
  gene_names <- if (run$all_genes) {
    rownames(E_all)
  } else {
    rownames(E_all)[rownames(E_all) %in% subset_genes]
  }
  n_genes <- length(gene_names)
  n_given <- n_genes
  Y <- E_all[gene_names, , drop = FALSE]
  W <- W_all[gene_names, , drop = FALSE]
  form <- as.formula(model$formula_text)

  cat("\n", run$name, ": ", n_genes, " genes, ", n_samples, " samples, ", model$formula_text,
      ", ", run$ddf, "\n", sep = "")

  # The object dream is given: an EList that carries the weights, which is how
  # voom hands them on.
  expr_object <- new("EList", list(E = Y, weights = W))
  fit <- if (has_contrasts) {
    run_step(paste0(run$name, ":dream"), dream(
      expr_object, form, metadata, L = L, ddf = run$ddf, REML = TRUE, BPPARAM = bp
    ))
  } else {
    run_step(paste0(run$name, ":dream"), dream(
      expr_object, form, metadata, ddf = run$ddf, REML = TRUE, BPPARAM = bp
    ))
  }
  fit_eb <- run_step(paste0(run$name, ":eBayes"), eBayes(fit))

  returned_genes <- rownames(fit$coefficients)
  lost <- setdiff(gene_names, returned_genes)
  if (!identical(returned_genes, gene_names)) {
    in_order <- identical(returned_genes, gene_names[gene_names %in% returned_genes])
    if (!in_order || length(returned_genes) == 0) {
      stop(run$name, ": the fitted genes are not the input genes in the input order: ",
           length(returned_genes), " of ", n_genes, " returned.")
    }
    dream_errors <- attr(fit, "errors")
    first_error <- if (length(dream_errors) > 0) {
      gsub("\\s+", " ", as.character(dream_errors[[1]]))
    } else {
      "no message"
    }
    note(paste0(run$name, ":dream"), "warning",
         paste0("dream returned ", length(returned_genes), " of ", n_genes,
                " genes. Left out: ", paste(lost, collapse = ", "),
                ". Its first message: ", first_error))
    gene_names <- returned_genes
    n_genes <- length(gene_names)
    Y <- Y[gene_names, , drop = FALSE]
    W <- W[gene_names, , drop = FALSE]
  }
  gene_status[[paste0("fit_", run$name)]] <- ifelse(
    kept_genes %in% gene_names, "TRUE",
    ifelse(kept_genes %in% lost, "FALSE", NA_character_)
  )
  add_scalar(run$name, "genes_dream_left_out", paste(lost, collapse = ";"))
  if (!identical(rownames(fit_eb$coefficients), gene_names)) {
    stop(run$name, ": eBayes did not return the input genes in the input order.")
  }
  # The layout: the contrasts, then the coefficients.
  if (!identical(colnames(fit$coefficients), column_names)) {
    stop(run$name, ": the columns of the fit are: ",
         paste(colnames(fit$coefficients), collapse = ", "), ". Expected: ",
         paste(column_names, collapse = ", "))
  }

  estimate <- gene_by_column(fit$coefficients, "coefficients", gene_names, column_names)
  stdev_unscaled <- gene_by_column(fit$stdev.unscaled, "stdev.unscaled", gene_names, column_names)
  df_residual <- gene_by_column(fit$df.residual, "df.residual", gene_names, column_names)
  sigma <- require_vector(fit$sigma, "sigma", n_genes)
  rdf <- require_vector(fit$rdf, "rdf", n_genes)
  df_total <- gene_by_column(fit_eb$df.total, "df.total", gene_names, column_names)
  t_stat <- gene_by_column(fit_eb$t, "t", gene_names, column_names)
  p_value <- gene_by_column(fit_eb$p.value, "p.value", gene_names, column_names)
  lods <- gene_by_column(fit_eb$lods, "lods", gene_names, column_names)
  s2_post <- require_vector(fit_eb$s2.post, "s2.post", n_genes)
  s2_prior <- require_vector(fit_eb$s2.prior, "s2.prior", 1)
  df_prior <- require_vector(fit_eb$df.prior, "df.prior", 1)
  names(sigma) <- gene_names

  not_finite <- c(
    estimate = count_not_finite(estimate),
    stdev_unscaled = count_not_finite(stdev_unscaled),
    df_residual = count_not_finite(df_residual),
    sigma = count_not_finite(sigma),
    rdf = count_not_finite(rdf),
    df_total = count_not_finite(df_total),
    t = count_not_finite(t_stat),
    p_value = count_not_finite(p_value),
    s2_post = count_not_finite(s2_post),
    s2_prior = count_not_finite(s2_prior)
  )
  n_not_finite <- sum(not_finite)
  if (n_not_finite > 0) {
    bad <- not_finite[not_finite > 0]
    note(paste0(run$name, ":extract"), "warning",
         paste0("values that are not finite: ", paste(names(bad), bad, sep = " ", collapse = "; ")))
  }
  if (!is.finite(df_prior)) {
    note(paste0(run$name, ":eBayes"), "note", paste0("df.prior is ", num17(df_prior)))
  }

  # A contrast must be the stated combination of the coefficients.
  estimate_gap <- NA_real_
  if (has_contrasts) {
    from_coefficients <- estimate[, coef_names, drop = FALSE] %*% L
    estimate_gap <- max_abs(from_coefficients - estimate[, run_contrasts, drop = FALSE])
    cat("  largest difference between a contrast and the same combination of the ",
        "coefficients: ", num17(estimate_gap), "\n", sep = "")
    if (estimate_gap > 1e-8) {
      stop(run$name, ": a contrast is not the stated combination of the coefficients.")
    }
  }

  # Written: the contrast columns for every gene, the coefficient columns for
  # the genes of the subset.
  in_subset <- gene_names %in% subset_genes
  fit_frames <- list()
  for (j in seq_along(column_names)) {
    rows <- if (column_kind[j] == "contrast") rep(TRUE, n_genes) else in_subset
    if (!any(rows)) next
    fit_frames[[length(fit_frames) + 1]] <- data.frame(
      run = run$name,
      gene = gene_names[rows],
      column = column_names[j],
      kind = column_kind[j],
      estimate = num17(estimate[rows, j]),
      stdev_unscaled = num17(stdev_unscaled[rows, j]),
      df_residual = num17(df_residual[rows, j]),
      df_total = num17(df_total[rows, j]),
      t = num17(t_stat[rows, j]),
      p_value = num17(p_value[rows, j]),
      lods = num17(lods[rows, j]),
      stringsAsFactors = FALSE
    )
  }
  write.csv(do.call(rbind, fit_frames), out_file(paste0("fit_", run$name, ".csv")),
            row.names = FALSE)

  var_comp <- attr(fit, "varComp")
  if (is.null(var_comp)) stop(run$name, ": attr(fit, 'varComp') is NULL.")
  if (!identical(rownames(var_comp), gene_names)) {
    stop(run$name, ": the rows of varComp are not the input genes in the input order.")
  }
  var_comp <- gene_by_column(var_comp, "varComp", gene_names, c(model$grouping, "resid"))

  gene_df <- data.frame(
    run = run$name, gene = gene_names, in_subset = as.character(in_subset),
    sigma = num17(sigma), rdf = num17(rdf), s2_post = num17(s2_post),
    stringsAsFactors = FALSE
  )
  for (name in colnames(var_comp)) gene_df[[paste0("varcomp_", name)]] <- num17(var_comp[, name])

  # Against the direct fits of the subset.
  d <- direct[[run$model]]
  shared <- intersect(gene_names, d$genes[is.finite(d$sigma)])
  coef_gap <- max_abs(estimate[shared, coef_names, drop = FALSE] -
                        d$beta[shared, coef_names, drop = FALSE])
  sigma_gap <- max_abs(sigma[shared] - d$sigma[shared])
  cat("  against the direct fits of ", length(shared), " genes: largest difference in a ",
      "coefficient ", num17(coef_gap), ", in sigma ", num17(sigma_gap), "\n", sep = "")
  add_scalar(run$name, "n_genes_compared_with_direct_fits", length(shared))
  add_scalar(run$name, "max_coefficient_minus_direct_fit", num17(coef_gap))
  add_scalar(run$name, "max_sigma_minus_direct_fit", num17(sigma_gap))
  if (coef_gap > 1e-4 || sigma_gap > 1e-4) {
    note(paste0(run$name, ":direct"), "warning",
         paste0("the direct fits are not dream's fits: coefficient ", num17(coef_gap),
                ", sigma ", num17(sigma_gap)))
  }

  # Which covariance matrix gives the standard deviations dream returned for
  # the coefficients.
  dream_sd <- stdev_unscaled[shared, coef_names, drop = FALSE] * sigma[shared]
  relative_gap <- function(se) {
    apply(abs(se[shared, coef_names, drop = FALSE] - dream_sd) / dream_sd, 1, function(v) {
      if (all(is.finite(v))) max(v) else NA_real_
    })
  }
  gap_unadjusted <- relative_gap(d$se_unadjusted)
  gap_adjusted <- relative_gap(d$se_adjusted)
  used <- ifelse(
    is.na(gap_unadjusted), "not_finite",
    ifelse(!is.na(gap_adjusted) & gap_adjusted <= 1e-4 & gap_adjusted <= gap_unadjusted,
           "adjusted",
           ifelse(gap_unadjusted <= 1e-4, "unadjusted", "neither"))
  )
  names(used) <- shared
  gene_df$covariance_dream_used <- NA_character_
  gene_df$covariance_dream_used[match(shared, gene_names)] <- used
  used_table <- table(factor(used, levels = c("adjusted", "unadjusted", "neither", "not_finite")))
  cat("  covariance matrix behind dream's standard deviations: ",
      paste(names(used_table), used_table, collapse = ", "), "\n", sep = "")
  for (name in names(used_table)) {
    add_scalar(run$name, paste0("n_covariance_", name), used_table[[name]])
  }
  if (identical(run$ddf, "Kenward-Roger")) {
    # The rule says which matrix only where the adjusted matrix was computed.
    by_rule <- d$kr_fallback[shared]
    has_rule <- !is.na(by_rule)
    disagree <- sum((used[has_rule] == "adjusted") == by_rule[has_rule])
    cat("  genes where the matrix used is not the one the rule gives: ", disagree, "\n", sep = "")
    add_scalar(run$name, "n_matrix_used_against_rule", disagree)
    if (disagree > 0) {
      note(paste0(run$name, ":rule"), "warning",
           paste0(disagree, " genes where the matrix dream used is not the one its rule gives"))
    }
  }
  write.csv(gene_df, out_file(paste0("gene_", run$name, ".csv")), row.names = FALSE)

  # Residuals: dream's, against those of the direct fits.
  if (identical(run$name, "sex_age_satterthwaite")) {
    res <- fit$residuals
    if (is.null(res)) stop(run$name, ": the fit has no residuals.")
    res <- as.matrix(res)
    if (!identical(dim(res), c(n_genes, n_samples))) {
      stop(run$name, ": the residuals are ", nrow(res), " by ", ncol(res), ".")
    }
    if (!is.null(rownames(res)) && !identical(rownames(res), gene_names)) {
      stop(run$name, ": the rows of the residuals are not the genes.")
    }
    if (is.null(colnames(res))) {
      note(paste0(run$name, ":residuals"), "note",
           "the residuals have no column names; the order of the samples is assumed")
    } else if (!identical(colnames(res), sample_names)) {
      stop(run$name, ": the columns of the residuals are not the samples.")
    }
    dimnames(res) <- list(gene_names, sample_names)
    residual_gap <- max_abs(res[shared, , drop = FALSE] - d$residual[shared, , drop = FALSE])
    cat("  residuals against those of the direct fits, largest difference: ",
        num17(residual_gap), "\n", sep = "")
    add_scalar(run$name, "max_residual_minus_direct_fit", num17(residual_gap))
    add_scalar(run$name, "n_residuals_not_finite", count_not_finite(res))
    if (residual_gap > 1e-4) {
      note(paste0(run$name, ":residuals"), "warning",
           paste0("dream's residuals are not those of the direct fits: ", num17(residual_gap)))
    }
    write.csv(matrix_frame(res), out_file("residuals_sex_age.csv"), row.names = FALSE)
  }

  add_scalar(run$name, "formula", model$formula_text)
  add_scalar(run$name, "ddf", run$ddf)
  add_scalar(run$name, "n_samples", n_samples)
  add_scalar(run$name, "n_genes_given", n_given)
  add_scalar(run$name, "n_genes_returned", n_genes)
  add_scalar(run$name, "s2_prior", num17(s2_prior))
  add_scalar(run$name, "df_prior", num17(df_prior))
  add_scalar(run$name, "n_not_finite", n_not_finite)
  if (has_contrasts) {
    add_scalar(run$name, "max_contrast_minus_combination", num17(estimate_gap))
  }
  cat("  s2.prior ", num17(s2_prior), ", df.prior ", num17(df_prior), "; ",
      round(proc.time()[["elapsed"]] - started), " s\n", sep = "")

  kept_runs[[run$name]] <- list(
    estimate = estimate, stdev = stdev_unscaled * sigma, df = df_residual,
    genes = gene_names, columns = column_names
  )
}

# ---------------------------------------------------------------------------
# Between the runs of a model
# ---------------------------------------------------------------------------

# The two runs of a model fit the same genes by REML with the same weights, so
# their estimates should agree to the precision of the optimiser. The standard
# deviations and the degrees of freedom differ where Kenward-Roger was kept.
cat("\nKenward-Roger against Satterthwaite\n")
for (model_name in names(models)) {
  sat <- kept_runs[[paste0(model_name, "_satterthwaite")]]
  kr <- kept_runs[[paste0(model_name, "_kenward_roger")]]
  genes <- intersect(kr$genes, sat$genes)
  columns <- kr$columns
  estimate_gap <- max_abs(kr$estimate[genes, columns] - sat$estimate[genes, columns])
  stdev_ratio <- kr$stdev[genes, columns] / sat$stdev[genes, columns]
  df_difference <- kr$df[genes, columns] - sat$df[genes, columns]
  cat("  ", model_name, ", ", length(genes), " genes: largest difference in an estimate ",
      num17(estimate_gap), "\n    standard deviation, Kenward-Roger over Satterthwaite: ",
      "median ", num17(stats::median(stdev_ratio, na.rm = TRUE)), ", from ",
      num17(min(stdev_ratio, na.rm = TRUE)), " to ", num17(max(stdev_ratio, na.rm = TRUE)),
      "\n    degrees of freedom, Kenward-Roger minus Satterthwaite: median ",
      num17(stats::median(df_difference, na.rm = TRUE)), ", from ",
      num17(min(df_difference, na.rm = TRUE)), " to ", num17(max(df_difference, na.rm = TRUE)),
      "\n", sep = "")
  run_name <- paste0(model_name, "_kenward_roger")
  add_scalar(run_name, "max_estimate_minus_satterthwaite", num17(estimate_gap))
  add_scalar(run_name, "median_stdev_over_satterthwaite",
             num17(stats::median(stdev_ratio, na.rm = TRUE)))
  add_scalar(run_name, "median_df_minus_satterthwaite",
             num17(stats::median(df_difference, na.rm = TRUE)))
  if (estimate_gap > 1e-4) {
    note(paste0(run_name, ":check"), "warning",
         paste0("estimates differ from the Satterthwaite run by up to ", num17(estimate_gap)))
  }
}

# ---------------------------------------------------------------------------
# Write the rest
# ---------------------------------------------------------------------------

design_df <- data.frame(
  sample = sample_names,
  donor_id = metadata_in$donor_id,
  tissue_abbrev = metadata_in$tissue_abbrev,
  age_groups = metadata_in$age_groups,
  sex = metadata_in$sex,
  tissue_age = metadata_in$tissue_age,
  n_cells = metadata_in$n_cells,
  lib_size = num17(lib_size),
  norm_factors = num17(norm_factors),
  stringsAsFactors = FALSE
)
write.csv(design_df, out_file("design.csv"), row.names = FALSE)
write.csv(gene_status, out_file("genes.csv"), row.names = FALSE)

write.csv(data.frame(
  contrast = rep(colnames(L), each = nrow(L)),
  coefficient = rep(rownames(L), times = ncol(L)),
  weight = num17(L),
  stringsAsFactors = FALSE
), out_file("contrasts.csv"), row.names = FALSE)

subset_rows <- function(m) m[rownames(m) %in% subset_genes, , drop = FALSE]
write.csv(matrix_frame(subset_rows(voom_objects$tissue_age$E)), out_file("logcpm_subset.csv"),
          row.names = FALSE)
for (model_name in names(models)) {
  write.csv(matrix_frame(subset_rows(voom_objects[[model_name]]$W)),
            out_file(paste0("weights_", model_name, "_subset.csv")), row.names = FALSE)
}

write.csv(do.call(rbind, scalar_rows), out_file("scalars.csv"), row.names = FALSE)

conditions <- if (length(condition_rows) > 0) {
  do.call(rbind, condition_rows)
} else {
  data.frame(step = character(0), kind = character(0), message = character(0),
             stringsAsFactors = FALSE)
}
write.csv(conditions, out_file("conditions.csv"), row.names = FALSE)

package_version <- function(name) as.character(packageVersion(name))
provenance <- data.frame(
  key = c("variancepartition_version", "lme4_version", "lmertest_version",
          "pbkrtest_version", "matrix_version", "limma_version", "edger_version",
          "r_version", "platform", "script", "environment_file", "assay",
          "min_count", "min_prop", "min_total_count", "span", "prior_weights",
          "weights_estimator", "dream_estimator", "n_samples", "n_genes_in_counts",
          "n_genes_kept", "n_genes_subset", "models", "runs", "contrasts",
          "direct_fit_second_run", "direct_fit_weights_rescaled_to_mean_one"),
  value = c(
    found_vp,
    found_lme4,
    package_version("lmerTest"),
    package_version("pbkrtest"),
    package_version("Matrix"),
    package_version("limma"),
    package_version("edgeR"),
    paste(R.version$major, R.version$minor, sep = "."),
    R.version$platform,
    "validation/R/reference_cd4_treg.R",
    "envs/r_reference_0_2_0.yml",
    assay,
    as.character(min_count),
    as.character(min_prop),
    as.character(min_total_count),
    as.character(span),
    "1 for every sample",
    "maximum likelihood (the default of voomWithDreamWeights)",
    "REML",
    as.character(n_samples),
    as.character(nrow(counts)),
    as.character(n_kept),
    as.character(length(subset_genes)),
    paste(vapply(models, function(m) m$formula_text, character(1)), collapse = ";"),
    paste(run_names, collapse = ";"),
    paste(contrast_names, collapse = ";"),
    "refit(fit, control = control)",
    "TRUE"
  ),
  stringsAsFactors = FALSE
)
stopifnot(length(provenance$key) == length(provenance$value))
write.csv(provenance, out_file("provenance.csv"), row.names = FALSE)

# sessionInfo(), with the environment's own folder replaced by a placeholder so
# that no path from the machine that ran this is written.
session_lines <- capture.output(sessionInfo())
env_prefix <- Sys.getenv("CONDA_PREFIX")
if (nzchar(env_prefix)) {
  session_lines <- gsub(env_prefix, "<environment>", session_lines, fixed = TRUE)
}
writeLines(session_lines, out_file("session_info.txt"))

n_warnings <- sum(conditions$kind == "warning")
n_errors <- sum(conditions$kind == "error")
cat("\n", nrow(conditions), " conditions recorded in ", assay, "_conditions.csv: ",
    n_warnings, " warnings, ", n_errors, " errors, ",
    nrow(conditions) - n_warnings - n_errors, " notes\n", sep = "")
cat("Wrote the files to ", out_dir, "\n", sep = "")
