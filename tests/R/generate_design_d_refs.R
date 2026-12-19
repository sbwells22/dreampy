# Reference values for contrasts in dreampy (Design D).
#
# Simulates a small repeated-measures dataset with a three-level factor and a
# numeric covariate, fits it with variancePartition::dream with a matrix of
# contrasts from makeContrastsDream, applies eBayes, and records the inputs
# and every result. The files it writes are the reference that dreampy's
# tests of contrasts read.
#
# The data: 200 genes. 12 donors with 3 samples each (36 samples); every donor
# has one sample at each stage, "control", "early" and "late", so the stage
# varies within every donor. 4 batches, labelled "1" to "4", crossed with
# donor and with stage: every batch holds every stage. Every donor has a
# different age, the same in its three samples. The first 18 samples are the
# 6 first donors, and are the small dataset. The donor standard deviation
# cycles through 0, 0.3, 0.6 and 1.0 and the batch standard deviation through
# 0, 0.4, 0.8, 0 and 0.6, so fits at the boundary are expected.
#
# Eleven configurations:
#
#   fixed_unweighted        36 samples  ~ stage + age
#   fixed_weighted          36 samples  the same, with precision weights
#   fixed_no_intercept      36 samples  ~ 0 + stage + age
#   one_sat_unweighted      36 samples  ~ stage + age + (1 | donor)
#   one_sat_weighted        36 samples  the same, with precision weights
#   two_sat_unweighted      36 samples  ~ stage + age + (1 | donor) + (1 | batch)
#   one_kr_unweighted       18 samples  ~ stage + age + (1 | donor)
#   one_kr_weighted         18 samples  the same, with precision weights
#   two_kr_unweighted       18 samples  ~ stage + age + (1 | donor) + (1 | batch)
#   one_kr_collinear        18 samples  ~ age + age_shadow + (1 | donor)
#   one_kr_months           18 samples  ~ stage + age_months + (1 | donor)
#
# The last two are there to make dream go back from Kenward-Roger to
# Satterthwaite, each for a different reason.
#
# one_kr_collinear: age_shadow is age plus noise of two parts in a thousand of
# its spread, a different value in every sample, so the two coefficients are
# almost perfectly correlated. The noise is chosen to fall between two limits.
# dream refuses a mixed model whose coefficient correlation matrix has a
# kappa() above 1e8 (its checkModelStatus): with noise of one part in ten
# thousand that was 7e9 and every gene was refused. dream leaves
# Kenward-Roger where the adjusted covariance matrix has a kappa() above 1e6.
# With this noise the correlation matrix is expected between about 2e5 and
# 2e7, rising with the donor variance, so some genes keep Kenward-Roger and
# others do not. It is fitted for the 40 first genes only, without weights,
# with two contrasts of its own: age_sum, age + age_shadow, which the data
# determine well, and age_difference, age - age_shadow, which they do not. A
# gene dream refuses is recorded and left out; the script does not stop.
#
# one_kr_months: one_kr_unweighted again, the same genes and samples, with age
# in months (age_months = 12 * age) in place of age in years. The model is the
# same model and every test statistic of a contrast should be the same. The
# correlation matrix of the coefficients does not change with the unit; the
# covariance matrix does, and dream's rule is applied to the covariance
# matrix. From the adjusted matrices of one_kr_unweighted, rescaled, kappa()
# is expected between about 2.6e6 and 4.4e6 for every gene, above dream's
# limit of 1e6, where in years it is between 1.9e4 and 3.2e4. The comparison
# of the two configurations is printed and recorded.
#
# Why months and not days: lme4 warns when a numeric column of the design has
# a standard deviation above 1e3 or below 1e-3 (its checkScaleX), and dream
# stops on that warning ("Initial model failed"). Age in days has a standard
# deviation of about 6,900 here and was refused; in months it is about 226.
#
# The mixed models are fitted by REML. Those of 36 samples ask dream for
# Satterthwaite degrees of freedom and those of 18 for Kenward-Roger; the
# method is given to dream by name each time and is never left to its
# "adaptive" rule.
#
# Three contrasts for the nine first configurations and for one_kr_months. With
# an intercept the coefficients are (Intercept), stageearly, stagelate and
# age:
#
#   late_vs_early        stagelate - stageearly
#   disease_vs_control   (stageearly + stagelate) / 2
#   late_vs_ten_years    stagelate - 10 * age
#
# Without an intercept they are stagecontrol, stageearly, stagelate and age,
# and the same three comparisons are written against stagecontrol:
#
#   late_vs_early        stagelate - stageearly
#   disease_vs_control   (stageearly + stagelate) / 2 - stagecontrol
#   late_vs_ten_years    stagelate - stagecontrol - 10 * age
#
# In one_kr_months the third is written stagelate - 120 * age_months, which
# is the same quantity.
#
# dream returns the contrasts first and then every coefficient, each with its
# own estimate, unscaled standard deviation and degrees of freedom.
#
# What a reader of the files should know about R:
#
#   - For a fixed-effects fit dream calls limma's lmFit and contrasts.fit.
#     With precision weights and a design that is not orthogonal, the unscaled
#     standard deviation contrasts.fit gives a contrast is approximate
#     (limma's own documentation): it combines each gene's weighted standard
#     deviations with one correlation matrix, that of the unweighted design.
#     The estimate is exact. In fixed_weighted the standard deviations of the
#     three contrast columns are therefore R's approximation, and those of
#     the coefficient columns are exact.
#   - With Kenward-Roger, dream uses the adjusted covariance matrix of
#     pbkrtest::vcovAdj, and goes back to Satterthwaite for a gene whose
#     adjusted matrix has kappa() above 1e6 or an eigenvalue at or below 1e-8.
#     Both are computed on the matrix in the units of the data. This script
#     computes that rule itself for every gene, and also records which of the
#     two matrices reproduces the standard deviations dream returned, and the
#     condition number of the correlation matrix of the adjusted matrix,
#     which does not depend on units.
#   - dream refuses a mixed-model fit whose coefficient correlation matrix,
#     cov2cor(vcov(fit)), has a kappa() above 1e8. That number is recorded for
#     every gene of a mixed configuration.
#
# Each mixed-model gene is also fitted here with lme4::lmer directly, with the
# settings variancePartition gives it (its vpcontrol; weights divided by their
# mean; a second run of the optimiser with refit), to record what dream does
# not return: theta, and the whole covariance matrix of the coefficients,
# unadjusted and Kenward-Roger adjusted. How far that fit is from dream's own
# is recorded for every gene.
#
# Files written, in tests/data/dream_reference/:
#   design_d_expression.csv    genes in rows, the 36 samples in columns
#   design_d_weights.csv       the same shape: the precision weights as given
#   design_d_metadata.csv      sample, donor, batch, stage, age, age_months, age_shadow,
#                              in_small
#   design_d_contrasts.csv     model, contrast, coefficient, weight: the
#                              contrast matrix of each of the three models, as
#                              makeContrastsDream made it
#   design_d_fit.csv           one row per configuration, gene and column:
#                              kind (contrast or coefficient), estimate,
#                              stdev_unscaled, df_residual, df_total, t,
#                              p_value, lods
#   design_d_gene.csv          one row per configuration and gene: sigma, rdf,
#                              s2_post, and for a mixed model the variance
#                              components, theta, the number dream's model
#                              check computes, and the Kenward-Roger checks
#   design_d_cov.csv           one row per configuration, gene and kind (vcov
#                              or vcov_adj): the upper triangle of the
#                              covariance matrix of the coefficients, from the
#                              direct lmer fit, in columns named by the two
#                              coefficients. Mixed models only. A column that
#                              is not of a configuration's model is NA there
#   design_d_scalars.csv       configuration, key, value
#   design_d_conditions.csv    one row per warning: step, kind, message
#   design_d_provenance.csv    key and value
#   design_d_session_info.txt  sessionInfo(), for people to read
#
# Values are written with 17 significant digits, which recovers each double
# exactly. Python reads the expression matrix and the weights from the files,
# so it is given the same numbers that R fitted.
#
# Environment: envs/r_reference_0_2_0.yml (R 4.5.2, variancePartition 1.40.2,
# lme4 2.0-6).
#
# The versions of variancePartition and lme4 are enforced: this script stops
# if either is not the one named below. The versions of lmerTest, pbkrtest,
# Matrix and limma are recorded and not enforced.
#
# The seed is fixed and no date is written, so a rerun in the same environment
# should leave the files unchanged.
#
# Usage, from the repository root, with the R environment active:
#
#   Rscript tests/R/generate_design_d_refs.R
#
# A different output folder can be given as the first argument.

suppressPackageStartupMessages({
  library(variancePartition)
  library(lme4)
  library(limma)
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

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[1] else file.path("tests", "data", "dream_reference")
if (!dir.exists(dirname(out_dir))) {
  stop("Folder '", dirname(out_dir), "' was not found. Run this script from the ",
       "repository root, or give the output folder as the first argument.")
}
dir.create(out_dir, showWarnings = FALSE)
if (!dir.exists(out_dir)) {
  stop("The output folder '", out_dir, "' could not be created.")
}

cat("variancePartition ", found_vp, ", lme4 ", found_lme4, ", ", R.version.string, "\n", sep = "")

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
# quiet = TRUE a step without warnings prints nothing, for steps run once for
# every gene.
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

# A component of a fit as a matrix of genes by columns, in the order asked
# for. A vector with one value for each gene, which limma returns for a
# fixed-effects fit where dream returns a matrix for a mixed model, is
# repeated across the columns.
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

# ---------------------------------------------------------------------------
# The design
# ---------------------------------------------------------------------------

seed <- 11
set.seed(seed)

n_donors <- 12
n_per_donor <- 3
n_samples <- n_donors * n_per_donor
n_genes <- 200
n_donors_small <- 6
n_samples_small <- n_donors_small * n_per_donor

donor_levels <- sprintf("donor_%02d", seq_len(n_donors))
# In alphabetical order, so that R and anything else that sorts the labels
# take "control" as the reference level.
stage_levels <- c("control", "early", "late")
batch_levels <- as.character(1:4)
n_batches <- length(batch_levels)

# Every donor has a different age, constant across its samples, and the six
# first donors span the range.
age_by_donor <- c(23, 58, 36, 71, 27, 62, 40, 49, 31, 67, 44, 53)
stopifnot(length(age_by_donor) == n_donors, !anyDuplicated(age_by_donor))

sample_names <- sprintf("sample_%02d", seq_len(n_samples))
donor_index <- rep(seq_len(n_donors), each = n_per_donor)
within_donor <- rep(seq_len(n_per_donor), times = n_donors)
# Each donor has one sample at each stage; which sample is which stage rotates
# from donor to donor. The batch follows another pattern, so that every batch
# holds every stage, among all 36 samples and among the first 18.
stage_index <- (donor_index + within_donor) %% 3 + 1
batch_index <- (2 * donor_index + within_donor) %% 4 + 1

metadata <- data.frame(
  donor = donor_levels[donor_index],
  batch = batch_levels[batch_index],
  stage = stage_levels[stage_index],
  age = age_by_donor[donor_index],
  row.names = sample_names,
  stringsAsFactors = FALSE
)
in_small <- donor_index <= n_donors_small
stopifnot(sum(in_small) == n_samples_small, all(in_small[seq_len(n_samples_small)]))

# Check that the design is the one described above, for all the samples and
# for the small dataset, so that a later edit cannot quietly turn it into
# another case.
check_design <- function(md, label, n_donors_expected) {
  stages_per_donor <- tapply(md$stage, md$donor, function(s) length(unique(s)))
  if (length(stages_per_donor) != n_donors_expected) {
    stop(label, ": expected ", n_donors_expected, " donors, found ", length(stages_per_donor))
  }
  if (!all(stages_per_donor == length(stage_levels))) {
    stop(label, ": every donor is meant to have every stage.")
  }
  stages_per_batch <- tapply(md$stage, md$batch, function(s) length(unique(s)))
  if (length(stages_per_batch) != n_batches || !all(stages_per_batch == length(stage_levels))) {
    stop(label, ": every batch is meant to hold every stage. Stages per batch: ",
         paste(names(stages_per_batch), stages_per_batch, sep = "=", collapse = ", "))
  }
  batches_per_stage <- tapply(md$batch, md$stage, function(b) length(unique(b)))
  if (!all(batches_per_stage == n_batches)) {
    stop(label, ": every stage is meant to be seen in every batch.")
  }
  batches_per_donor <- tapply(md$batch, md$donor, function(b) length(unique(b)))
  if (!all(batches_per_donor > 1)) {
    stop(label, ": every donor is meant to be seen in more than one batch.")
  }
  donors_per_batch <- tapply(md$donor, md$batch, function(d) length(unique(d)))
  if (!all(donors_per_batch > 1)) {
    stop(label, ": every batch is meant to hold more than one donor.")
  }
  # No level of one grouping variable coincides with a level of the other.
  for (d in unique(md$donor)) {
    for (b in unique(md$batch)) {
      if (identical(md$donor == d, md$batch == b)) {
        stop(label, ": donor ", d, " and batch ", b, " are the same samples.")
      }
    }
  }
  if (length(unique(md$age)) != n_donors_expected) {
    stop(label, ": every donor is meant to have its own age.")
  }
  # The fixed-effect columns are of full rank, with and without an intercept.
  for (f in list(~ stage + age, ~ 0 + stage + age)) {
    X <- model.matrix(f, md)
    if (qr(X)$rank != ncol(X)) {
      stop(label, ": the design of ", paste(deparse(f), collapse = ""), " is not of full rank.")
    }
  }
  invisible(TRUE)
}
check_design(metadata, "all 36 samples", n_donors)
check_design(metadata[in_small, , drop = FALSE], "the first 18 samples", n_donors_small)

# ---------------------------------------------------------------------------
# Simulated data
# ---------------------------------------------------------------------------

gene_names <- sprintf("gene_%03d", seq_len(n_genes))
# Cycles of different lengths, so that the settings do not move together
# across the genes.
donor_sd <- rep(c(0, 0.3, 0.6, 1.0), length.out = n_genes)
batch_sd <- rep(c(0, 0.4, 0.8, 0, 0.6), length.out = n_genes)
early_effect <- rep(c(0, 0.5, -0.4), length.out = n_genes)
late_effect <- rep(c(0, 1.0, 0.3, -0.8, 0, 0.6, -0.5), length.out = n_genes)
age_slope <- rep(c(0, 0.02, -0.03, 0.01, 0, -0.015, 0.025, 0, 0.03, -0.01, 0),
                 length.out = n_genes)
intercept <- runif(n_genes, min = 4, max = 10)
resid_sd <- runif(n_genes, min = 0.4, max = 1.2)
stage_effect <- cbind(0, early_effect, late_effect)

expression <- matrix(NA_real_, nrow = n_genes, ncol = n_samples,
                     dimnames = list(gene_names, sample_names))
for (g in seq_len(n_genes)) {
  donor_effect <- rnorm(n_donors, mean = 0, sd = 1) * donor_sd[g]
  batch_effect <- rnorm(n_batches, mean = 0, sd = 1) * batch_sd[g]
  noise <- rnorm(n_samples, mean = 0, sd = resid_sd[g])
  expression[g, ] <- intercept[g] + stage_effect[g, stage_index] +
    age_slope[g] * metadata$age +
    donor_effect[donor_index] + batch_effect[batch_index] + noise
}
stopifnot(all(is.finite(expression)))
# dream stops a gene whose variance is below 1e-5; none should be near that,
# among all the samples or among the first 18.
stopifnot(all(apply(expression, 1, var) > 1e-3))
stopifnot(all(apply(expression[, in_small, drop = FALSE], 1, var) > 1e-3))

# Precision weights, positive, with a mean that is not 1.
weights <- matrix(runif(n_genes * n_samples, min = 0.5, max = 2.5),
                  nrow = n_genes, ncol = n_samples,
                  dimnames = list(gene_names, sample_names))
stopifnot(all(is.finite(weights)), all(weights > 0))

# Age in months: the same covariate in another unit. No random number is
# drawn. lme4 warns, and dream then stops, when a numeric column has a
# standard deviation above 1e3; checked here so that the reason is plain.
months_per_year <- 12
metadata$age_months <- months_per_year * metadata$age
sd_age_months <- stats::sd(metadata$age_months[in_small])
if (!(sd_age_months < 1e3 && sd_age_months > 1e-3)) {
  stop("The standard deviation of age_months in the small dataset is ",
       sprintf("%.6g", sd_age_months), ": lme4's scale check would refuse it.")
}

# A second covariate that is almost age: age plus noise of two parts in a
# thousand of the spread of age, different in every sample. Drawn after
# everything else, so that the values above do not depend on it. The header
# says why this size.
shadow_relative_noise <- 2e-3
metadata$age_shadow <- metadata$age +
  shadow_relative_noise * stats::sd(metadata$age) * rnorm(n_samples, mean = 0, sd = 1)
shadow_correlation <- stats::cor(metadata$age[in_small], metadata$age_shadow[in_small])
if (!(shadow_correlation > 0.9999 && shadow_correlation < 1)) {
  stop("age_shadow is meant to be almost, and not exactly, age. Correlation: ",
       sprintf("%.17g", shadow_correlation))
}
X_shadow <- model.matrix(~ age + age_shadow, metadata[in_small, , drop = FALSE])
if (qr(X_shadow, tol = 1e-7)$rank != ncol(X_shadow)) {
  stop("The design of ~ age + age_shadow is meant to be of full rank at a tolerance of 1e-7.")
}
n_genes_collinear <- 40

# ---------------------------------------------------------------------------
# The configurations and the contrasts
# ---------------------------------------------------------------------------

configurations <- list(
  list(name = "fixed_unweighted", formula_text = "~ stage + age",
       small = FALSE, weighted = FALSE, ddf = NA_character_, model = "intercept"),
  list(name = "fixed_weighted", formula_text = "~ stage + age",
       small = FALSE, weighted = TRUE, ddf = NA_character_, model = "intercept"),
  list(name = "fixed_no_intercept", formula_text = "~ 0 + stage + age",
       small = FALSE, weighted = FALSE, ddf = NA_character_, model = "no_intercept"),
  list(name = "one_sat_unweighted", formula_text = "~ stage + age + (1 | donor)",
       small = FALSE, weighted = FALSE, ddf = "Satterthwaite", model = "intercept"),
  list(name = "one_sat_weighted", formula_text = "~ stage + age + (1 | donor)",
       small = FALSE, weighted = TRUE, ddf = "Satterthwaite", model = "intercept"),
  list(name = "two_sat_unweighted", formula_text = "~ stage + age + (1 | donor) + (1 | batch)",
       small = FALSE, weighted = FALSE, ddf = "Satterthwaite", model = "intercept"),
  list(name = "one_kr_unweighted", formula_text = "~ stage + age + (1 | donor)",
       small = TRUE, weighted = FALSE, ddf = "Kenward-Roger", model = "intercept"),
  list(name = "one_kr_weighted", formula_text = "~ stage + age + (1 | donor)",
       small = TRUE, weighted = TRUE, ddf = "Kenward-Roger", model = "intercept"),
  list(name = "two_kr_unweighted", formula_text = "~ stage + age + (1 | donor) + (1 | batch)",
       small = TRUE, weighted = FALSE, ddf = "Kenward-Roger", model = "intercept"),
  list(name = "one_kr_collinear", formula_text = "~ age + age_shadow + (1 | donor)",
       small = TRUE, weighted = FALSE, ddf = "Kenward-Roger", model = "collinear",
       n_genes = n_genes_collinear, may_lose_genes = TRUE),
  list(name = "one_kr_months", formula_text = "~ stage + age_months + (1 | donor)",
       small = TRUE, weighted = FALSE, ddf = "Kenward-Roger", model = "intercept_months")
)
config_names <- vapply(configurations, function(config) config$name, character(1))
stopifnot(!anyDuplicated(config_names))

models <- list(
  intercept = list(
    formula_text = "~ stage + age",
    coef_names = c("(Intercept)", "stageearly", "stagelate", "age"),
    expressions = c(
      late_vs_early = "stagelate - stageearly",
      disease_vs_control = "(stageearly + stagelate) / 2",
      late_vs_ten_years = "stagelate - 10 * age"
    ),
    expected = cbind(
      late_vs_early = c(0, -1, 1, 0),
      disease_vs_control = c(0, 0.5, 0.5, 0),
      late_vs_ten_years = c(0, 0, 1, -10)
    )
  ),
  no_intercept = list(
    formula_text = "~ 0 + stage + age",
    coef_names = c("stagecontrol", "stageearly", "stagelate", "age"),
    expressions = c(
      late_vs_early = "stagelate - stageearly",
      disease_vs_control = "(stageearly + stagelate) / 2 - stagecontrol",
      late_vs_ten_years = "stagelate - stagecontrol - 10 * age"
    ),
    expected = cbind(
      late_vs_early = c(0, -1, 1, 0),
      disease_vs_control = c(-1, 0.5, 0.5, 0),
      late_vs_ten_years = c(-1, 0, 1, -10)
    )
  ),
  intercept_months = list(
    formula_text = "~ stage + age_months",
    coef_names = c("(Intercept)", "stageearly", "stagelate", "age_months"),
    expressions = c(
      late_vs_early = "stagelate - stageearly",
      disease_vs_control = "(stageearly + stagelate) / 2",
      late_vs_ten_years = "stagelate - 120 * age_months"
    ),
    expected = cbind(
      late_vs_early = c(0, -1, 1, 0),
      disease_vs_control = c(0, 0.5, 0.5, 0),
      late_vs_ten_years = c(0, 0, 1, -10 * months_per_year)
    )
  ),
  collinear = list(
    formula_text = "~ age + age_shadow",
    coef_names = c("(Intercept)", "age", "age_shadow"),
    expressions = c(
      age_sum = "age + age_shadow",
      age_difference = "age - age_shadow"
    ),
    expected = cbind(
      age_sum = c(0, 1, 1),
      age_difference = c(0, 1, -1)
    )
  )
)
# The contrasts of the nine first configurations, by name.
contrast_names <- c("late_vs_early", "disease_vs_control", "late_vs_ten_years")
stopifnot(identical(names(models$intercept$expressions), contrast_names),
          identical(names(models$no_intercept$expressions), contrast_names),
          identical(names(models$intercept_months$expressions), contrast_names))

# The contrast matrix of each model, made once by makeContrastsDream from the
# fixed-effects formula of the model and checked against the weights written
# out by hand above. The same matrix is given to every configuration of its
# model: the coefficients of a mixed model are those of its fixed part.
cat("Contrasts\n")
contrast_matrices <- list()
for (model_name in names(models)) {
  model <- models[[model_name]]
  model_contrast_names <- names(model$expressions)
  L <- run_step(
    paste0("makeContrastsDream:", model_name),
    makeContrastsDream(as.formula(model$formula_text), metadata, contrasts = model$expressions)
  )
  if (is.null(L)) stop("makeContrastsDream returned NULL for the model '", model_name, "'.")
  L <- as.matrix(L)
  if (!identical(rownames(L), model$coef_names)) {
    stop("The rows of the contrast matrix of '", model_name, "' are: ",
         paste(rownames(L), collapse = ", "), ". Expected: ",
         paste(model$coef_names, collapse = ", "))
  }
  if (!identical(colnames(L), model_contrast_names)) {
    stop("The columns of the contrast matrix of '", model_name, "' are: ",
         paste(colnames(L), collapse = ", "))
  }
  difference <- max(abs(unname(L) - unname(model$expected)))
  if (difference > 1e-12) {
    stop("The contrast matrix of '", model_name, "' is not the one written by hand: ",
         "largest difference ", difference)
  }
  dimnames(L) <- list(model$coef_names, model_contrast_names)
  contrast_matrices[[model_name]] <- L
}

# ---------------------------------------------------------------------------
# The direct lmer fit of one gene
# ---------------------------------------------------------------------------

# The settings variancePartition gives lmer (its vpcontrol).
control <- lme4::lmerControl(
  calc.derivs = FALSE,
  check.rankX = "stop.deficient",
  check.conv.singular = lme4::.makeCC("ignore", tol = 1e-4)
)

fit_one_gene <- function(y, w, formula_text, md) {
  data <- md
  data$y.local <- as.numeric(y)
  form <- as.formula(paste("y.local", formula_text))
  if (is.null(w)) {
    fit <- lme4::lmer(form, data, REML = TRUE, control = control)
  } else {
    data$w.local <- as.numeric(w) / mean(as.numeric(w))
    fit <- lme4::lmer(form, data, weights = w.local, REML = TRUE, control = control)
  }
  lme4::refit(fit, control = control)
}

# The upper triangle of a p x p matrix, row by row, with its names.
upper_names <- function(names) {
  out <- character(0)
  for (i in seq_along(names)) {
    for (j in i:length(names)) out <- c(out, paste0(names[i], "|", names[j]))
  }
  out
}
upper_values <- function(m) {
  out <- numeric(0)
  for (i in seq_len(nrow(m))) {
    for (j in i:ncol(m)) out <- c(out, m[i, j])
  }
  out
}

# Stack data frames whose columns differ: every column of any of them, NA
# where a frame does not have it.
rbind_fill <- function(frames) {
  all_names <- unique(unlist(lapply(frames, names)))
  filled <- lapply(frames, function(frame) {
    for (name in setdiff(all_names, names(frame))) frame[[name]] <- NA_character_
    frame[, all_names, drop = FALSE]
  })
  do.call(rbind, filled)
}

# ---------------------------------------------------------------------------
# Fit every configuration
# ---------------------------------------------------------------------------

fit_rows <- list()
gene_rows <- list()
cov_rows <- list()
scalar_rows <- list()
add_scalar <- function(configuration, key, value) {
  scalar_rows[[length(scalar_rows) + 1]] <<- data.frame(
    configuration = configuration, key = key, value = as.character(value),
    stringsAsFactors = FALSE
  )
}
kept <- list()  # estimates and standard deviations, for the checks after the loop

n_genes_all <- n_genes
gene_names_all <- gene_names

for (config in configurations) {
  model <- models[[config$model]]
  coef_names <- model$coef_names
  L <- contrast_matrices[[config$model]]
  # Inside this loop the contrasts and the genes are those of the
  # configuration: the last one has its own contrasts and fewer genes.
  contrast_names <- colnames(L)
  column_names <- c(contrast_names, coef_names)
  column_kind <- c(rep("contrast", length(contrast_names)), rep("coefficient", length(coef_names)))
  is_mixed <- !is.na(config$ddf)
  n_genes <- if (is.null(config$n_genes)) n_genes_all else config$n_genes
  gene_names <- gene_names_all[seq_len(n_genes)]
  keep_samples <- if (config$small) in_small else rep(TRUE, n_samples)
  md <- metadata[keep_samples, , drop = FALSE]
  Y <- expression[gene_names, keep_samples, drop = FALSE]
  W <- if (config$weighted) weights[gene_names, keep_samples, drop = FALSE] else NULL
  form <- as.formula(config$formula_text)

  cat("\n", config$name, ": ", n_genes, " genes, ", ncol(Y), " samples, ",
      config$formula_text, if (config$weighted) ", weighted" else "",
      if (is_mixed) paste0(", ", config$ddf) else "", "\n", sep = "")

  # The object dream is given: the matrix itself, or an EList that carries the
  # weights, which is how voom hands them on.
  expr_object <- if (config$weighted) new("EList", list(E = Y, weights = W)) else Y

  fit <- if (is_mixed) {
    run_step(paste0(config$name, ":dream"), dream(
      expr_object, form, md, L = L,
      ddf = config$ddf, REML = TRUE,
      BPPARAM = BiocParallel::SerialParam()
    ))
  } else {
    run_step(paste0(config$name, ":dream"), dream(
      expr_object, form, md, L = L,
      BPPARAM = BiocParallel::SerialParam()
    ))
  }
  fit_eb <- run_step(paste0(config$name, ":eBayes"), eBayes(fit))

  returned_genes <- rownames(fit$coefficients)
  if (!identical(returned_genes, gene_names)) {
    in_order <- identical(returned_genes, gene_names[gene_names %in% returned_genes])
    if (!isTRUE(config$may_lose_genes) || !in_order || length(returned_genes) == 0) {
      stop(config$name, ": the fitted genes are not the input genes in the input order: ",
           length(returned_genes), " of ", n_genes, " returned.")
    }
    # dream left genes out: it refuses a fit whose coefficient correlation
    # matrix has a kappa() above 1e8. They are recorded, and the rest of this
    # configuration is about the genes that came back.
    lost <- setdiff(gene_names, returned_genes)
    dream_errors <- attr(fit, "errors")
    first_error <- if (length(dream_errors) > 0) {
      gsub("\\s+", " ", as.character(dream_errors[[1]]))
    } else {
      "no message"
    }
    message_text <- paste0("dream returned ", length(returned_genes), " of ", n_genes,
                           " genes. Left out: ", paste(lost, collapse = ", "),
                           ". Its first message: ", first_error)
    cat("  dream: WARNING: ", message_text, "\n", sep = "")
    record_condition(paste0(config$name, ":dream"), "warning", message_text)
    add_scalar(config$name, "genes_dream_left_out", paste(lost, collapse = ";"))
    gene_names <- returned_genes
    n_genes <- length(gene_names)
    Y <- Y[gene_names, , drop = FALSE]
    if (!is.null(W)) W <- W[gene_names, , drop = FALSE]
  }
  add_scalar(config$name, "n_genes_returned", n_genes)
  if (!identical(rownames(fit_eb$coefficients), gene_names)) {
    stop(config$name, ": eBayes did not return the input genes in the input order.")
  }
  # The layout this reference is about: the contrasts, then the coefficients.
  if (!identical(colnames(fit$coefficients), column_names)) {
    stop(config$name, ": the columns of the fit are: ",
         paste(colnames(fit$coefficients), collapse = ", "), ". Expected: ",
         paste(column_names, collapse = ", "))
  }

  estimate <- gene_by_column(fit$coefficients, "coefficients", gene_names, column_names)
  stdev_unscaled <- gene_by_column(fit$stdev.unscaled, "stdev.unscaled", gene_names, column_names)
  # The test degrees of freedom: one for each gene and column from a mixed
  # model, one for each gene from limma.
  df_residual <- gene_by_column(fit$df.residual, "df.residual", gene_names, column_names)
  sigma <- require_vector(fit$sigma, "sigma", n_genes)
  # The residual degrees of freedom of a gene, which eBayes uses.
  rdf <- if (is_mixed) {
    require_vector(fit$rdf, "rdf", n_genes)
  } else {
    require_vector(fit$df.residual, "df.residual", n_genes)
  }

  df_total <- gene_by_column(fit_eb$df.total, "df.total", gene_names, column_names)
  t_stat <- gene_by_column(fit_eb$t, "t", gene_names, column_names)
  p_value <- gene_by_column(fit_eb$p.value, "p.value", gene_names, column_names)
  lods <- gene_by_column(fit_eb$lods, "lods", gene_names, column_names)
  s2_post <- require_vector(fit_eb$s2.post, "s2.post", n_genes)
  s2_prior <- require_vector(fit_eb$s2.prior, "s2.prior", 1)
  df_prior <- require_vector(fit_eb$df.prior, "df.prior", 1)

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
    message_text <- paste0("values that are not finite: ",
                           paste(names(bad), bad, sep = " ", collapse = "; "))
    cat("  extract: WARNING: ", message_text, "\n", sep = "")
    record_condition(paste0(config$name, ":extract"), "warning", message_text)
  }
  if (!is.finite(df_prior)) {
    cat("  eBayes: df.prior is ", num17(df_prior), "\n", sep = "")
    record_condition(paste0(config$name, ":eBayes"), "note", paste0("df.prior is ", num17(df_prior)))
  }

  # A unit contrast must repeat its coefficient: the coefficient columns of a
  # fit with contrasts are those of the same fit without. Checked on the
  # estimates through the contrast matrix.
  from_coefficients <- estimate[, coef_names, drop = FALSE] %*% L
  estimate_gap <- max_abs(from_coefficients - estimate[, contrast_names, drop = FALSE])
  cat("  largest difference between a contrast and the same combination of the coefficients: ",
      num17(estimate_gap), "\n", sep = "")
  if (estimate_gap > 1e-8) {
    stop(config$name, ": a contrast is not the stated combination of the coefficients.")
  }

  fit_rows[[length(fit_rows) + 1]] <- data.frame(
    configuration = config$name,
    gene = rep(gene_names, times = length(column_names)),
    column = rep(column_names, each = n_genes),
    kind = rep(column_kind, each = n_genes),
    estimate = num17(estimate),
    stdev_unscaled = num17(stdev_unscaled),
    df_residual = num17(df_residual),
    df_total = num17(df_total),
    t = num17(t_stat),
    p_value = num17(p_value),
    lods = num17(lods),
    stringsAsFactors = FALSE
  )

  gene_df <- data.frame(
    configuration = config$name,
    gene = gene_names,
    sigma = num17(sigma),
    rdf = num17(rdf),
    s2_post = num17(s2_post),
    varcomp_donor = NA_character_,
    varcomp_batch = NA_character_,
    varcomp_resid = NA_character_,
    theta_donor = NA_character_,
    theta_batch = NA_character_,
    lmer_sigma = NA_character_,
    lmer_singular = NA_character_,
    lmer_max_coef_diff = NA_character_,
    dream_check_kappa = NA_character_,
    kr_kappa = NA_character_,
    kr_kappa_correlation = NA_character_,
    kr_cond2_correlation = NA_character_,
    kr_min_eigenvalue = NA_character_,
    kr_fallback_by_rule = NA_character_,
    kr_matrix_dream_used = NA_character_,
    stringsAsFactors = FALSE
  )

  add_scalar(config$name, "formula", config$formula_text)
  add_scalar(config$name, "n_samples", ncol(Y))
  add_scalar(config$name, "n_genes", n_genes)
  add_scalar(config$name, "weighted", config$weighted)
  add_scalar(config$name, "ddf", if (is_mixed) config$ddf else "none")
  add_scalar(config$name, "s2_prior", num17(s2_prior))
  add_scalar(config$name, "df_prior", num17(df_prior))
  add_scalar(config$name, "n_not_finite", n_not_finite)
  add_scalar(config$name, "max_contrast_minus_combination", num17(estimate_gap))
  cat("  s2.prior ", num17(s2_prior), ", df.prior ", num17(df_prior), "\n", sep = "")

  if (is_mixed) {
    grouping_names <- if (grepl("batch", config$formula_text, fixed = TRUE)) {
      c("donor", "batch")
    } else {
      "donor"
    }
    var_comp <- attr(fit, "varComp")
    if (is.null(var_comp)) stop(config$name, ": attr(fit, 'varComp') is NULL.")
    if (!identical(rownames(var_comp), gene_names)) {
      stop(config$name, ": the rows of varComp are not the input genes in the input order.")
    }
    var_comp <- gene_by_column(var_comp, "varComp", gene_names, c(grouping_names, "resid"))
    gene_df$varcomp_donor <- num17(var_comp[, "donor"])
    if ("batch" %in% grouping_names) gene_df$varcomp_batch <- num17(var_comp[, "batch"])
    gene_df$varcomp_resid <- num17(var_comp[, "resid"])

    is_kr <- identical(config$ddf, "Kenward-Roger")
    theta <- matrix(NA_real_, nrow = n_genes, ncol = length(grouping_names),
                    dimnames = list(gene_names, grouping_names))
    lmer_sigma <- rep(NA_real_, n_genes)
    lmer_singular <- rep(NA, n_genes)
    coef_diff <- rep(NA_real_, n_genes)
    check_kappa <- rep(NA_real_, n_genes)
    kr_kappa <- rep(NA_real_, n_genes)
    kr_kappa_correlation <- rep(NA_real_, n_genes)
    kr_cond2_correlation <- rep(NA_real_, n_genes)
    kr_min_eigenvalue <- rep(NA_real_, n_genes)
    kr_fallback <- rep(NA, n_genes)
    kr_used <- rep(NA_character_, n_genes)
    cov_values <- list()

    for (g in seq_len(n_genes)) {
      step <- paste0(config$name, ":lmer:", gene_names[g])
      w <- if (config$weighted) W[g, ] else NULL
      gene_fit <- run_step(step, fit_one_gene(Y[g, ], w, config$formula_text, md), quiet = TRUE)

      theta_g <- lme4::getME(gene_fit, "theta")
      # One theta for each grouping variable, named "<grouping>.(Intercept)".
      for (name in grouping_names) {
        key <- paste0(name, ".(Intercept)")
        if (!key %in% names(theta_g)) {
          stop(step, ": no theta named '", key, "'. Found: ", paste(names(theta_g), collapse = ", "))
        }
        theta[g, name] <- theta_g[[key]]
      }
      lmer_sigma[g] <- stats::sigma(gene_fit)
      lmer_singular[g] <- lme4::isSingular(gene_fit, tol = 1e-4)

      beta <- lme4::fixef(gene_fit)
      if (!identical(names(beta), coef_names)) {
        stop(step, ": the coefficients are: ", paste(names(beta), collapse = ", "))
      }
      coef_diff[g] <- max(abs(beta - estimate[g, coef_names]))

      V <- as.matrix(stats::vcov(gene_fit))
      if (!identical(rownames(V), coef_names)) {
        stop(step, ": the rows of vcov are: ", paste(rownames(V), collapse = ", "))
      }
      cov_values[[length(cov_values) + 1]] <- data.frame(
        configuration = config$name, gene = gene_names[g], kind = "vcov",
        t(setNames(num17(upper_values(V)), upper_names(coef_names))),
        stringsAsFactors = FALSE, check.names = FALSE
      )
      # The number dream's own check computes for this fit, and refuses the
      # fit on above 1e8 (variancePartition, run_model_check_mixed).
      check_kappa[g] <- tryCatch(kappa(stats::cov2cor(V)), error = function(e) NA_real_)

      if (is_kr) {
        # An adjusted matrix that cannot be computed is recorded and is not a
        # reason to stop: the collinear configuration is there to strain it.
        V_adj <- tryCatch(
          as.matrix(pbkrtest::vcovAdj(gene_fit, details = 0)),
          error = function(e) {
            record_condition(paste0(step, ":vcovAdj"), "error", conditionMessage(e))
            NULL
          }
        )
        if (is.null(V_adj)) {
          kr_used[g] <- "vcov_adj_error"
        } else {
          dimnames(V_adj) <- list(coef_names, coef_names)
          cov_values[[length(cov_values) + 1]] <- data.frame(
            configuration = config$name, gene = gene_names[g], kind = "vcov_adj",
            t(setNames(num17(upper_values(V_adj)), upper_names(coef_names))),
            stringsAsFactors = FALSE, check.names = FALSE
          )
          # The rule dream applies to the adjusted matrix (its eval_contrasts):
          # back to Satterthwaite when kappa() is above 1e6 or an eigenvalue is
          # not above 1e-8.
          kr_kappa[g] <- kappa(V_adj)
          # The same for the correlation matrix of the adjusted matrix, which
          # does not change with the units of a covariate: R's estimate, and
          # the exact ratio of the largest to the smallest singular value.
          R_adj <- tryCatch(stats::cov2cor(V_adj), warning = function(w) NULL,
                            error = function(e) NULL)
          if (!is.null(R_adj) && all(is.finite(R_adj))) {
            kr_kappa_correlation[g] <- kappa(R_adj)
            kr_cond2_correlation[g] <- kappa(R_adj, exact = TRUE)
          }
          eigenvalues <- Re(eigen(V_adj, only.values = TRUE)$values)
          kr_min_eigenvalue[g] <- min(eigenvalues)
          kr_fallback[g] <- isTRUE(kr_kappa[g] > 1e6) || !isTRUE(all(eigenvalues > 1e-8))
          # Which matrix gives the standard deviations dream returned for the
          # coefficients.
          dream_sd <- stdev_unscaled[g, coef_names] * sigma[g]
          gap_adjusted <- suppressWarnings(max(abs(sqrt(diag(V_adj)) - dream_sd) / dream_sd))
          gap_unadjusted <- max(abs(sqrt(diag(V)) - dream_sd) / dream_sd)
          kr_used[g] <- if (!is.finite(gap_unadjusted)) {
            "not_finite"
          } else if (is.finite(gap_adjusted) && gap_adjusted <= 1e-4 &&
                     gap_adjusted <= gap_unadjusted) {
            "adjusted"
          } else if (gap_unadjusted <= 1e-4) {
            "unadjusted"
          } else {
            "neither"
          }
        }
      }
    }

    gene_df$theta_donor <- num17(theta[, "donor"])
    if ("batch" %in% grouping_names) gene_df$theta_batch <- num17(theta[, "batch"])
    gene_df$lmer_sigma <- num17(lmer_sigma)
    gene_df$lmer_singular <- as.character(lmer_singular)
    gene_df$lmer_max_coef_diff <- num17(coef_diff)
    gene_df$dream_check_kappa <- num17(check_kappa)
    finite_check <- check_kappa[is.finite(check_kappa)]
    largest_check <- if (length(finite_check) > 0) max(finite_check) else NA_real_
    add_scalar(config$name, "max_dream_check_kappa", num17(largest_check))
    cat("  largest kappa of a coefficient correlation matrix, which dream refuses above 1e8: ",
        num17(largest_check), "\n", sep = "")
    if (is_kr) {
      gene_df$kr_kappa <- num17(kr_kappa)
      gene_df$kr_kappa_correlation <- num17(kr_kappa_correlation)
      gene_df$kr_cond2_correlation <- num17(kr_cond2_correlation)
      gene_df$kr_min_eigenvalue <- num17(kr_min_eigenvalue)
      gene_df$kr_fallback_by_rule <- as.character(kr_fallback)
      gene_df$kr_matrix_dream_used <- kr_used
    }
    cov_rows[[length(cov_rows) + 1]] <- do.call(rbind, cov_values)

    n_zero_donor <- sum(theta[, "donor"] == 0)
    n_zero_batch <- if ("batch" %in% grouping_names) sum(theta[, "batch"] == 0) else NA
    sigma_gap <- max_abs(lmer_sigma - sigma)
    add_scalar(config$name, "n_theta_donor_zero", n_zero_donor)
    add_scalar(config$name, "n_theta_batch_zero", n_zero_batch)
    add_scalar(config$name, "n_singular", sum(lmer_singular))
    add_scalar(config$name, "n_rdf_below_one", sum(rdf < 1, na.rm = TRUE))
    add_scalar(config$name, "max_lmer_minus_dream_coefficient", num17(max_abs(coef_diff)))
    add_scalar(config$name, "max_lmer_minus_dream_sigma", num17(sigma_gap))
    cat("  genes with a donor theta of exactly zero: ", n_zero_donor, "\n", sep = "")
    if ("batch" %in% grouping_names) {
      cat("  genes with a batch theta of exactly zero: ", n_zero_batch, "\n", sep = "")
    }
    cat("  genes lme4 calls singular at 1e-4: ", sum(lmer_singular), "\n", sep = "")
    cat("  genes with fewer than one residual degree of freedom: ",
        sum(rdf < 1, na.rm = TRUE), "\n", sep = "")
    cat("  the direct lmer fit against dream: largest difference in a coefficient ",
        num17(max_abs(coef_diff)), ", in sigma ", num17(sigma_gap), "\n", sep = "")
    if (max_abs(coef_diff) > 1e-4 || sigma_gap > 1e-4) {
      message_text <- paste0(
        "the direct lmer fit is further from dream's than 1e-4: coefficient ",
        num17(max_abs(coef_diff)), ", sigma ", num17(sigma_gap),
        ". theta and the covariance matrices of this configuration may not be dream's."
      )
      cat("  WARNING: ", message_text, "\n", sep = "")
      record_condition(paste0(config$name, ":lmer"), "warning", message_text)
    }
    if (is_kr) {
      used_levels <- c("adjusted", "unadjusted", "neither", "not_finite", "vcov_adj_error")
      used <- vapply(used_levels, function(level) sum(kr_used == level, na.rm = TRUE), numeric(1))
      n_fallback <- sum(kr_fallback, na.rm = TRUE)
      finite_kappa <- kr_kappa[is.finite(kr_kappa)]
      known_eigenvalue <- kr_min_eigenvalue[is.finite(kr_min_eigenvalue)]
      largest_kappa <- if (length(finite_kappa) > 0) max(finite_kappa) else NA_real_
      smallest_eigenvalue <- if (length(known_eigenvalue) > 0) min(known_eigenvalue) else NA_real_
      add_scalar(config$name, "n_kr_fallback_by_rule", n_fallback)
      for (level in used_levels) {
        add_scalar(config$name, paste0("n_kr_dream_used_", level), used[[level]])
      }
      add_scalar(config$name, "n_kr_kappa_not_finite", sum(!is.finite(kr_kappa)))
      add_scalar(config$name, "max_finite_kr_kappa", num17(largest_kappa))
      add_scalar(config$name, "min_kr_eigenvalue", num17(smallest_eigenvalue))
      cat("  Kenward-Roger: back to Satterthwaite by dream's rule for ", n_fallback,
          " genes; dream's standard deviations are those of the adjusted matrix for ",
          used[["adjusted"]], ", of the unadjusted for ", used[["unadjusted"]],
          ", of neither for ", used[["neither"]], "; no adjusted matrix for ",
          used[["vcov_adj_error"]], "\n", sep = "")
      finite_cond2 <- kr_cond2_correlation[is.finite(kr_cond2_correlation)]
      n_above <- sum(finite_cond2 > 1e6)
      add_scalar(config$name, "n_kr_correlation_cond2_above_1e6", n_above)
      add_scalar(config$name, "min_kr_correlation_cond2",
                 num17(if (length(finite_cond2) > 0) min(finite_cond2) else NA_real_))
      add_scalar(config$name, "max_kr_correlation_cond2",
                 num17(if (length(finite_cond2) > 0) max(finite_cond2) else NA_real_))
      cat("  correlation matrix of the adjusted matrix: exact condition number above 1e6 for ",
          n_above, " genes; smallest ",
          num17(if (length(finite_cond2) > 0) min(finite_cond2) else NA_real_), ", largest ",
          num17(if (length(finite_cond2) > 0) max(finite_cond2) else NA_real_), "\n", sep = "")
      cat("  largest finite kappa of an adjusted matrix ", num17(largest_kappa),
          " (", sum(!is.finite(kr_kappa)), " not finite), smallest eigenvalue ",
          num17(smallest_eigenvalue), "\n", sep = "")
      # Where the rule computed here says one thing and the standard
      # deviations dream returned say another.
      known <- !is.na(kr_fallback) & kr_used %in% c("adjusted", "unadjusted")
      disagree <- sum((kr_used[known] == "unadjusted") != kr_fallback[known])
      add_scalar(config$name, "n_kr_rule_and_dream_disagree", disagree)
      if (disagree > 0) {
        message_text <- paste0(disagree, " genes where the rule computed here and the matrix ",
                               "dream used do not agree")
        cat("  WARNING: ", message_text, "\n", sep = "")
        record_condition(paste0(config$name, ":kenward_roger"), "warning", message_text)
      }
    }
  }

  gene_rows[[length(gene_rows) + 1]] <- gene_df
  kept[[config$name]] <- list(estimate = estimate, stdev_unscaled = stdev_unscaled,
                              df_residual = df_residual, sigma = sigma, p_value = p_value)
}

# Outside the loop the names mean what they meant before it.
n_genes <- n_genes_all
gene_names <- gene_names_all
contrast_names <- names(models$intercept$expressions)

# ---------------------------------------------------------------------------
# Checks across configurations
# ---------------------------------------------------------------------------

cat("\nAcross configurations\n")

# The weights were used: a weighted fit is not the unweighted one.
for (pair in list(c("fixed_unweighted", "fixed_weighted"),
                  c("one_sat_unweighted", "one_sat_weighted"),
                  c("one_kr_unweighted", "one_kr_weighted"))) {
  gap <- max_abs(kept[[pair[1]]]$estimate - kept[[pair[2]]]$estimate)
  cat("  ", pair[2], " against ", pair[1], ": largest difference in an estimate ",
      num17(gap), "\n", sep = "")
  add_scalar(pair[2], "max_estimate_minus_unweighted", num17(gap))
  if (gap < 1e-6) {
    stop("The estimates of ", pair[2], " are those of ", pair[1],
         ": the weights were not used.")
  }
}

# The same three comparisons from the model with an intercept and the model
# without are the same numbers.
with_intercept <- kept[["fixed_unweighted"]]
without <- kept[["fixed_no_intercept"]]
estimate_gap <- max_abs(with_intercept$estimate[, contrast_names] - without$estimate[, contrast_names])
stdev_gap <- max_abs(with_intercept$stdev_unscaled[, contrast_names] -
                       without$stdev_unscaled[, contrast_names])
cat("  the contrasts with and without an intercept: largest difference in an estimate ",
    num17(estimate_gap), ", in an unscaled standard deviation ", num17(stdev_gap), "\n", sep = "")
add_scalar("fixed_no_intercept", "max_contrast_estimate_minus_intercept_model", num17(estimate_gap))
add_scalar("fixed_no_intercept", "max_contrast_stdev_minus_intercept_model", num17(stdev_gap))
if (estimate_gap > 1e-8 || stdev_gap > 1e-8) {
  message_text <- paste0("the contrasts of the model without an intercept differ from those ",
                         "of the model with one: estimate ", num17(estimate_gap),
                         ", unscaled standard deviation ", num17(stdev_gap))
  cat("  WARNING: ", message_text, "\n", sep = "")
  record_condition("fixed_no_intercept:check", "warning", message_text)
}

# Age in months against age in years: the same model, the same genes and
# samples. The contrasts are the same quantities, so whatever differs here
# differs because of the unit. The estimates and sigma should agree to the
# precision of the optimiser. Where dream kept Kenward-Roger for one and went
# back to Satterthwaite for the other, the standard deviations, the degrees
# of freedom and the p-values differ. Recorded, and not a reason to stop.
years <- kept[["one_kr_unweighted"]]
months <- kept[["one_kr_months"]]
months_estimate_gap <- max_abs(months$estimate[, contrast_names] - years$estimate[, contrast_names])
months_sigma_gap <- max_abs(months$sigma - years$sigma)
months_stdev_relative <- abs(months$stdev_unscaled[, contrast_names] -
                             years$stdev_unscaled[, contrast_names]) /
  years$stdev_unscaled[, contrast_names]
months_df_gap <- abs(months$df_residual[, contrast_names] - years$df_residual[, contrast_names])
months_p_relative <- abs(months$p_value[, contrast_names] - years$p_value[, contrast_names]) /
  years$p_value[, contrast_names]
n_p_moved <- sum(months_p_relative > 0.01, na.rm = TRUE)
add_scalar("one_kr_months", "max_contrast_estimate_minus_years", num17(months_estimate_gap))
add_scalar("one_kr_months", "max_sigma_minus_years", num17(months_sigma_gap))
add_scalar("one_kr_months", "max_relative_contrast_stdev_minus_years",
           num17(max(months_stdev_relative, na.rm = TRUE)))
add_scalar("one_kr_months", "median_relative_contrast_stdev_minus_years",
           num17(stats::median(months_stdev_relative, na.rm = TRUE)))
add_scalar("one_kr_months", "max_contrast_df_minus_years", num17(max(months_df_gap, na.rm = TRUE)))
add_scalar("one_kr_months", "median_contrast_df_minus_years",
           num17(stats::median(months_df_gap, na.rm = TRUE)))
add_scalar("one_kr_months", "max_relative_contrast_p_minus_years",
           num17(max(months_p_relative, na.rm = TRUE)))
add_scalar("one_kr_months", "n_contrast_p_values_moved_by_more_than_one_percent", n_p_moved)
cat("  age in months against age in years, the three contrasts of ", nrow(months$estimate),
    " genes:\n", sep = "")
cat("    largest difference in an estimate ", num17(months_estimate_gap), ", in sigma ",
    num17(months_sigma_gap), "\n", sep = "")
cat("    unscaled standard deviation: largest relative difference ",
    num17(max(months_stdev_relative, na.rm = TRUE)), ", median ",
    num17(stats::median(months_stdev_relative, na.rm = TRUE)), "\n", sep = "")
cat("    test degrees of freedom: largest difference ", num17(max(months_df_gap, na.rm = TRUE)),
    ", median ", num17(stats::median(months_df_gap, na.rm = TRUE)), "\n", sep = "")
cat("    moderated p-value: largest relative difference ",
    num17(max(months_p_relative, na.rm = TRUE)), "; ", n_p_moved, " of ",
    length(months_p_relative), " moved by more than 1%\n", sep = "")

# How far limma's approximation is from the exact value, for the weighted
# fixed-effects fit: the unscaled standard deviation of each contrast from
# the inverse of X'WX of each gene, against what dream returned.
X <- model.matrix(~ stage + age, metadata)
L <- contrast_matrices[["intercept"]]
exact <- matrix(NA_real_, nrow = n_genes, ncol = length(contrast_names),
                dimnames = list(gene_names, contrast_names))
for (g in seq_len(n_genes)) {
  XtWX_inverse <- solve(crossprod(X * sqrt(weights[g, ])))
  exact[g, ] <- sqrt(diag(t(L) %*% XtWX_inverse %*% L))
}
returned <- kept[["fixed_weighted"]]$stdev_unscaled[, contrast_names]
relative <- abs(returned - exact) / exact
cat("  fixed_weighted, contrasts: dream's unscaled standard deviation against the exact one: ",
    "largest relative difference ", num17(max(relative)), ", median ",
    num17(stats::median(relative)), "\n", sep = "")
add_scalar("fixed_weighted", "max_relative_contrast_stdev_minus_exact", num17(max(relative)))
add_scalar("fixed_weighted", "median_relative_contrast_stdev_minus_exact",
           num17(stats::median(relative)))
# The same for the unweighted fit, where contrasts.fit is exact.
XtX_inverse <- solve(crossprod(X))
exact_unweighted <- sqrt(diag(t(L) %*% XtX_inverse %*% L))
returned_unweighted <- kept[["fixed_unweighted"]]$stdev_unscaled[, contrast_names]
relative_unweighted <- abs(sweep(returned_unweighted, 2, exact_unweighted)) /
  matrix(exact_unweighted, nrow = n_genes, ncol = length(contrast_names), byrow = TRUE)
cat("  fixed_unweighted, contrasts: the same: largest relative difference ",
    num17(max(relative_unweighted)), "\n", sep = "")
add_scalar("fixed_unweighted", "max_relative_contrast_stdev_minus_exact",
           num17(max(relative_unweighted)))

# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

matrix_frame <- function(m) {
  frame <- data.frame(gene = rownames(m), stringsAsFactors = FALSE)
  for (s in colnames(m)) frame[[s]] <- num17(m[, s])
  frame
}
write.csv(matrix_frame(expression), file.path(out_dir, "design_d_expression.csv"),
          row.names = FALSE)
write.csv(matrix_frame(weights), file.path(out_dir, "design_d_weights.csv"),
          row.names = FALSE)

metadata_df <- data.frame(
  sample = sample_names, donor = metadata$donor, batch = metadata$batch,
  stage = metadata$stage, age = num17(metadata$age),
  age_months = num17(metadata$age_months),
  age_shadow = num17(metadata$age_shadow),
  in_small = as.character(in_small),
  stringsAsFactors = FALSE
)
write.csv(metadata_df, file.path(out_dir, "design_d_metadata.csv"), row.names = FALSE)

contrast_frames <- list()
for (model_name in names(contrast_matrices)) {
  L <- contrast_matrices[[model_name]]
  contrast_frames[[length(contrast_frames) + 1]] <- data.frame(
    model = model_name,
    contrast = rep(colnames(L), each = nrow(L)),
    coefficient = rep(rownames(L), times = ncol(L)),
    weight = num17(L),
    stringsAsFactors = FALSE
  )
}
write.csv(do.call(rbind, contrast_frames), file.path(out_dir, "design_d_contrasts.csv"),
          row.names = FALSE)

write.csv(do.call(rbind, fit_rows), file.path(out_dir, "design_d_fit.csv"), row.names = FALSE)
write.csv(do.call(rbind, gene_rows), file.path(out_dir, "design_d_gene.csv"), row.names = FALSE)
write.csv(rbind_fill(cov_rows), file.path(out_dir, "design_d_cov.csv"), row.names = FALSE)
write.csv(do.call(rbind, scalar_rows), file.path(out_dir, "design_d_scalars.csv"),
          row.names = FALSE)

conditions <- if (length(condition_rows) > 0) {
  do.call(rbind, condition_rows)
} else {
  data.frame(step = character(0), kind = character(0), message = character(0),
             stringsAsFactors = FALSE)
}
write.csv(conditions, file.path(out_dir, "design_d_conditions.csv"), row.names = FALSE)

package_version <- function(name) as.character(packageVersion(name))
provenance <- data.frame(
  key = c("variancepartition_version", "lme4_version", "lmertest_version",
          "pbkrtest_version", "matrix_version", "limma_version", "r_version",
          "platform", "script", "environment_file", "reml", "seed",
          "n_genes", "n_samples", "n_samples_small", "n_genes_collinear",
          "age_shadow_relative_noise", "age_shadow_correlation_with_age_small",
          "months_per_year", "reference_stage",
          "configurations", "contrasts", "direct_fit_second_run",
          "direct_fit_weights_rescaled_to_mean_one"),
  value = c(
    found_vp,
    found_lme4,
    package_version("lmerTest"),
    package_version("pbkrtest"),
    package_version("Matrix"),
    package_version("limma"),
    paste(R.version$major, R.version$minor, sep = "."),
    R.version$platform,
    "tests/R/generate_design_d_refs.R",
    "envs/r_reference_0_2_0.yml",
    "TRUE",
    as.character(seed),
    as.character(n_genes),
    as.character(n_samples),
    as.character(n_samples_small),
    as.character(n_genes_collinear),
    sprintf("%.17g", shadow_relative_noise),
    sprintf("%.17g", shadow_correlation),
    sprintf("%.17g", months_per_year),
    stage_levels[1],
    paste(config_names, collapse = ";"),
    paste(contrast_names, collapse = ";"),
    "refit(fit, control = control)",
    "TRUE"
  ),
  stringsAsFactors = FALSE
)
stopifnot(length(provenance$key) == length(provenance$value))
write.csv(provenance, file.path(out_dir, "design_d_provenance.csv"), row.names = FALSE)

# sessionInfo(), with the environment's own folder replaced by a placeholder so
# that no path from the machine that ran this is written.
session_lines <- capture.output(sessionInfo())
env_prefix <- Sys.getenv("CONDA_PREFIX")
if (nzchar(env_prefix)) {
  session_lines <- gsub(env_prefix, "<environment>", session_lines, fixed = TRUE)
}
writeLines(session_lines, file.path(out_dir, "design_d_session_info.txt"))

cat("\n", length(condition_rows), " warnings recorded in design_d_conditions.csv\n", sep = "")
cat("Wrote 11 files to ", out_dir, "\n", sep = "")
