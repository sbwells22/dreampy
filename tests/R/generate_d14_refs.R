# Reference values for dreampy item D14 (two random intercepts, where one level
# of one grouping variable coincides with one level of the other).
#
# Simulates a small repeated-measures dataset in which donors are nested in
# cohorts and one cohort holds exactly one donor, fits
# ~ age + (1 | donor) + (1 | cohort) to each gene with
# variancePartition::dream, applies eBayes, and records the inputs and every
# result. The files it writes are the reference that a dreampy test reads.
#
# Why this design: dreampy 0.1.2 compared the indicator columns of the two
# grouping variables one by one. The column of the single-donor cohort equals
# the column of its donor, so 0.1.2 removed a whole random effect, and which
# one depended on the order of the terms. Both variances are identifiable from
# the other levels, and lme4 fits the model as written.
#
# The data: 12 donors with 3 samples each (36 samples), 60 genes, 4 cohorts.
# Cohorts 1 and 2 hold four donors each, cohort 3 holds three, and cohort 4
# holds donor 12 alone. Every donor has a different age, and the ages are
# spread across the cohorts. The donor standard deviation cycles through
# 0, 0.3, 0.6 and 1.0 and the cohort standard deviation through 0, 0.4, 0.8,
# 0 and 0.6, so some genes have no donor effect, some no cohort effect and
# some neither, and fits at the boundary are expected. The fit is unweighted:
# the expression matrix is passed as it is, with no voom step.
#
# Files written, in tests/data/dream_reference/:
#   d14_expression.csv    genes in rows, samples in columns
#   d14_metadata.csv      sample, donor, cohort, age
#   d14_fit.csv           one row per gene: the dream fit and the eBayes results
#   d14_scalars.csv       key and value: s2_prior, df_prior, counts
#   d14_conditions.csv    one row per warning: step, kind, message
#   d14_provenance.csv    key and value: package versions, R version, platform,
#                         this script, the environment file, the seed, and
#                         which donor and cohort coincide
#   d14_session_info.txt  sessionInfo(), for people to read
#
# Values are written with 17 significant digits, which recovers each double
# exactly. Python reads the expression matrix from the file, so it is given
# the same numbers that R fitted.
#
# Environment: envs/r_reference_0_2_0.yml (R 4.5.2, variancePartition 1.40.2,
# lme4 2.0-6).
#
# The versions of variancePartition and lme4 are enforced: this script stops
# if either is not the one named below, and the Python test is expected to
# fail if d14_provenance.csv names another. The versions of lmerTest,
# pbkrtest, Matrix and limma are recorded and not enforced. To move to a new
# version, change it here and in the test file in the same commit, and review
# every value that changes.
#
# The seed is fixed and no date is written, so a rerun in the same environment
# should leave the files unchanged. After a rerun,
# "git status tests/data/dream_reference" showing no changes means the
# references were reproduced exactly.
#
# Usage, from the repository root, with the R environment active:
#
#   Rscript tests/R/generate_d14_refs.R
#
# A different output folder can be given as the first argument.

suppressPackageStartupMessages({
  library(variancePartition)
  library(lme4)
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
# Stops the script on an error, after printing which step failed.
run_step <- function(step, expr) {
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
    cat("  ", step, ": no warnings\n", sep = "")
  } else {
    for (w in warns) {
      cat("  ", step, ": WARNING: ", w, "\n", sep = "")
      record_condition(step, "warning", w)
    }
  }
  value
}

# Stop unless a component of the fit is present with the expected shape and
# holds no missing or infinite value.
require_matrix <- function(x, name, n_row, col_names) {
  if (is.null(x)) stop("The fit has no '", name, "'.")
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

# How many values of x are not finite. Reported, not hidden: a value that is
# not finite is written to the file as R prints it, and the count is printed.
count_not_finite <- function(x) sum(!is.finite(as.numeric(x)))

# ---------------------------------------------------------------------------
# The design
# ---------------------------------------------------------------------------

seed <- 11
set.seed(seed)

n_donors <- 12
n_per_donor <- 3
n_samples <- n_donors * n_per_donor
n_genes <- 60

donor_levels <- sprintf("donor_%02d", seq_len(n_donors))
cohort_levels <- sprintf("cohort_%d", 1:4)
n_cohorts <- length(cohort_levels)

# Donors are nested in cohorts. Cohort 4 holds donor 12 and nobody else.
cohort_by_donor <- c(rep("cohort_1", 4), rep("cohort_2", 4), rep("cohort_3", 3), "cohort_4")
stopifnot(length(cohort_by_donor) == n_donors, all(cohort_by_donor %in% cohort_levels))

# Every donor has a different age, and the ages are spread across the cohorts
# so that age does not follow the cohort.
age_by_donor <- c(23, 58, 36, 71, 27, 62, 40, 49, 31, 67, 44, 53)
stopifnot(length(age_by_donor) == n_donors, !anyDuplicated(age_by_donor))

sample_names <- sprintf("sample_%02d", seq_len(n_samples))
donor_index <- rep(seq_len(n_donors), each = n_per_donor)
metadata <- data.frame(
  donor = donor_levels[donor_index],
  cohort = cohort_by_donor[donor_index],
  age = age_by_donor[donor_index],
  row.names = sample_names,
  stringsAsFactors = FALSE
)
cohort_index <- match(metadata$cohort, cohort_levels)

# Check that the design is the one described above, so that a later edit
# cannot quietly turn it into another case.
donors_per_cohort <- tapply(metadata$donor, metadata$cohort, function(d) length(unique(d)))
cohorts_per_donor <- tapply(metadata$cohort, metadata$donor, function(k) length(unique(k)))
single_donor_cohorts <- names(donors_per_cohort)[donors_per_cohort == 1]
if (!all(cohorts_per_donor == 1)) {
  stop("A donor appears in more than one cohort; the design is meant to be nested.")
}
if (!identical(single_donor_cohorts, "cohort_4")) {
  stop("Exactly one cohort, cohort_4, is meant to hold a single donor. Found: ",
       paste(single_donor_cohorts, collapse = ", "))
}
coincident_cohort <- "cohort_4"
coincident_donor <- unique(metadata$donor[metadata$cohort == coincident_cohort])
if (!identical(coincident_donor, "donor_12")) {
  stop("cohort_4 is meant to hold donor_12, found: ", paste(coincident_donor, collapse = ", "))
}
# The two indicator columns are the same column: this is the case under test.
if (!identical(metadata$cohort == coincident_cohort, metadata$donor == coincident_donor)) {
  stop("The indicator of ", coincident_cohort, " does not equal that of ", coincident_donor, ".")
}
# No other level of one variable coincides with a level of the other.
n_coincident <- 0
for (d in donor_levels) {
  for (k in cohort_levels) {
    if (identical(metadata$donor == d, metadata$cohort == k)) n_coincident <- n_coincident + 1
  }
}
if (n_coincident != 1) {
  stop("Expected exactly one coincident pair of levels, found ", n_coincident, ".")
}
# The two grouping variables are not the same grouping.
stopifnot(length(unique(metadata$donor)) == n_donors,
          length(unique(metadata$cohort)) == n_cohorts,
          n_cohorts < n_donors, n_donors < n_samples)

# ---------------------------------------------------------------------------
# Simulated data
# ---------------------------------------------------------------------------

gene_names <- sprintf("gene_%03d", seq_len(n_genes))
# Cycles of length 4, 5 and 3, so the three settings do not move together
# across the 60 genes. The cohort cycle has zero twice: 24 genes have no
# cohort effect, 15 no donor effect, and 6 neither.
donor_sd <- rep(c(0, 0.3, 0.6, 1.0), length.out = n_genes)
cohort_sd <- rep(c(0, 0.4, 0.8, 0, 0.6), length.out = n_genes)
age_slope <- rep(c(0, 0.02, -0.03), length.out = n_genes)
intercept <- runif(n_genes, min = 4, max = 10)
resid_sd <- runif(n_genes, min = 0.4, max = 1.2)

expression <- matrix(NA_real_, nrow = n_genes, ncol = n_samples,
                     dimnames = list(gene_names, sample_names))
for (g in seq_len(n_genes)) {
  donor_effect <- rnorm(n_donors, mean = 0, sd = 1) * donor_sd[g]
  cohort_effect <- rnorm(n_cohorts, mean = 0, sd = 1) * cohort_sd[g]
  noise <- rnorm(n_samples, mean = 0, sd = resid_sd[g])
  expression[g, ] <- intercept[g] + age_slope[g] * metadata$age +
    donor_effect[donor_index] + cohort_effect[cohort_index] + noise
}
stopifnot(all(is.finite(expression)))
# dream stops a gene whose variance is below 1e-5; none should be near that.
stopifnot(all(apply(expression, 1, var) > 1e-3))

# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

form <- ~ age + (1 | donor) + (1 | cohort)
form_text <- "~ age + (1 | donor) + (1 | cohort)"
coef_names <- c("(Intercept)", "age")
varcomp_names <- c("donor", "cohort", "resid")

cat("Fitting ", n_genes, " genes, ", n_samples, " samples, formula ",
    paste(deparse(form), collapse = ""), "\n", sep = "")

fit <- run_step("dream", dream(
  expression, form, metadata,
  ddf = "Satterthwaite", REML = TRUE,
  BPPARAM = BiocParallel::SerialParam()
))
fit_eb <- run_step("eBayes", eBayes(fit))

# ---------------------------------------------------------------------------
# Extract, checking that every component is where it is expected
# ---------------------------------------------------------------------------

if (!identical(rownames(fit$coefficients), gene_names)) {
  stop("The fitted genes are not the input genes in the input order: ",
       length(rownames(fit$coefficients)), " of ", n_genes, " returned. ",
       "Some gene may have failed to fit.")
}
if (!identical(rownames(fit_eb$coefficients), gene_names)) {
  stop("eBayes did not return the input genes in the input order.")
}

# From the dream fit, before eBayes.
coefficients <- require_matrix(fit$coefficients, "coefficients", n_genes, coef_names)
stdev_unscaled <- require_matrix(fit$stdev.unscaled, "stdev.unscaled", n_genes, coef_names)
# Satterthwaite denominator degrees of freedom, one per gene and coefficient.
df_residual <- require_matrix(fit$df.residual, "df.residual", n_genes, coef_names)
sigma <- require_vector(fit$sigma, "sigma", n_genes)
# Residual degrees of freedom per gene, which eBayes uses.
rdf <- require_vector(fit$rdf, "rdf", n_genes)

# From eBayes.
df_total <- require_matrix(fit_eb$df.total, "df.total", n_genes, coef_names)
t_stat <- require_matrix(fit_eb$t, "t", n_genes, coef_names)
p_value <- require_matrix(fit_eb$p.value, "p.value", n_genes, coef_names)
lods <- require_matrix(fit_eb$lods, "lods", n_genes, coef_names)
s2_post <- require_vector(fit_eb$s2.post, "s2.post", n_genes)
s2_prior <- require_vector(fit_eb$s2.prior, "s2.prior", 1)
df_prior <- require_vector(fit_eb$df.prior, "df.prior", 1)

var_comp <- attr(fit, "varComp")
if (is.null(var_comp)) stop("attr(fit, 'varComp') is NULL.")
cat("  varComp columns: ", paste(colnames(var_comp), collapse = ", "), "\n", sep = "")
if (!identical(rownames(var_comp), gene_names)) {
  stop("The rows of varComp are not the input genes in the input order.")
}
var_comp <- require_matrix(var_comp, "varComp", n_genes, varcomp_names)

# Values that are not finite are a finding, not something to drop.
not_finite <- c(
  coefficients = count_not_finite(coefficients),
  stdev_unscaled = count_not_finite(stdev_unscaled),
  df_residual = count_not_finite(df_residual),
  sigma = count_not_finite(sigma),
  rdf = count_not_finite(rdf),
  varComp = count_not_finite(var_comp),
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
  record_condition("extract", "warning", message_text)
}
# df.prior may be infinite when the variances do not vary; say so if it is.
if (!is.finite(df_prior)) {
  cat("  eBayes: df.prior is ", num17(df_prior), "\n", sep = "")
  record_condition("eBayes", "note", paste0("df.prior is ", num17(df_prior)))
}

n_boundary_donor <- sum(var_comp[, "donor"] == 0, na.rm = TRUE)
n_boundary_cohort <- sum(var_comp[, "cohort"] == 0, na.rm = TRUE)
n_boundary_both <- sum(var_comp[, "donor"] == 0 & var_comp[, "cohort"] == 0, na.rm = TRUE)
n_rdf_below_one <- sum(rdf < 1, na.rm = TRUE)
cat("  genes with a donor variance of exactly zero:  ", n_boundary_donor, " of ", n_genes, "\n", sep = "")
cat("  genes with a cohort variance of exactly zero: ", n_boundary_cohort, " of ", n_genes, "\n", sep = "")
cat("  genes with both at exactly zero:              ", n_boundary_both, " of ", n_genes, "\n", sep = "")
cat("  genes with fewer than one residual degree of freedom: ", n_rdf_below_one, "\n", sep = "")
cat("  s2.prior ", num17(s2_prior), ", df.prior ", num17(df_prior), "\n", sep = "")

# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

expression_df <- data.frame(gene = gene_names, stringsAsFactors = FALSE)
for (s in sample_names) expression_df[[s]] <- num17(expression[, s])
write.csv(expression_df, file.path(out_dir, "d14_expression.csv"), row.names = FALSE)

metadata_df <- data.frame(
  sample = sample_names, donor = metadata$donor, cohort = metadata$cohort,
  age = num17(metadata$age),
  stringsAsFactors = FALSE
)
write.csv(metadata_df, file.path(out_dir, "d14_metadata.csv"), row.names = FALSE)

fit_df <- data.frame(
  gene = gene_names,
  sigma = num17(sigma),
  rdf = num17(rdf),
  varcomp_donor = num17(var_comp[, "donor"]),
  varcomp_cohort = num17(var_comp[, "cohort"]),
  varcomp_resid = num17(var_comp[, "resid"]),
  s2_post = num17(s2_post),
  stringsAsFactors = FALSE, check.names = FALSE
)
for (cn in coef_names) {
  fit_df[[paste0("coef_", cn)]] <- num17(coefficients[, cn])
  fit_df[[paste0("stdev_unscaled_", cn)]] <- num17(stdev_unscaled[, cn])
  fit_df[[paste0("df_residual_", cn)]] <- num17(df_residual[, cn])
  fit_df[[paste0("df_total_", cn)]] <- num17(df_total[, cn])
  fit_df[[paste0("t_", cn)]] <- num17(t_stat[, cn])
  fit_df[[paste0("p_", cn)]] <- num17(p_value[, cn])
  fit_df[[paste0("lods_", cn)]] <- num17(lods[, cn])
}
write.csv(fit_df, file.path(out_dir, "d14_fit.csv"), row.names = FALSE)

scalars <- data.frame(
  key = c("s2_prior", "df_prior", "n_genes", "n_samples", "n_donors", "n_cohorts",
          "n_boundary_donor", "n_boundary_cohort", "n_boundary_both",
          "n_rdf_below_one", "n_not_finite"),
  value = c(num17(s2_prior), num17(df_prior), n_genes, n_samples, n_donors, n_cohorts,
            n_boundary_donor, n_boundary_cohort, n_boundary_both,
            n_rdf_below_one, n_not_finite),
  stringsAsFactors = FALSE
)
write.csv(scalars, file.path(out_dir, "d14_scalars.csv"), row.names = FALSE)

conditions <- if (length(condition_rows) > 0) {
  do.call(rbind, condition_rows)
} else {
  data.frame(step = character(0), kind = character(0), message = character(0),
             stringsAsFactors = FALSE)
}
write.csv(conditions, file.path(out_dir, "d14_conditions.csv"), row.names = FALSE)

package_version <- function(name) as.character(packageVersion(name))
provenance <- data.frame(
  key = c("variancepartition_version", "lme4_version", "lmertest_version",
          "pbkrtest_version", "matrix_version", "limma_version", "r_version",
          "platform", "script", "environment_file", "formula", "ddf", "reml", "seed",
          "coincident_donor", "coincident_cohort"),
  value = c(
    found_vp,
    found_lme4,
    package_version("lmerTest"),
    package_version("pbkrtest"),
    package_version("Matrix"),
    package_version("limma"),
    paste(R.version$major, R.version$minor, sep = "."),
    R.version$platform,
    "tests/R/generate_d14_refs.R",
    "envs/r_reference_0_2_0.yml",
    form_text,
    "Satterthwaite",
    "TRUE",
    as.character(seed),
    coincident_donor,
    coincident_cohort
  ),
  stringsAsFactors = FALSE
)
stopifnot(length(provenance$key) == length(provenance$value))
write.csv(provenance, file.path(out_dir, "d14_provenance.csv"), row.names = FALSE)

# sessionInfo(), with the environment's own folder replaced by a placeholder so
# that no path from the machine that ran this is written.
session_lines <- capture.output(sessionInfo())
env_prefix <- Sys.getenv("CONDA_PREFIX")
if (nzchar(env_prefix)) {
  session_lines <- gsub(env_prefix, "<environment>", session_lines, fixed = TRUE)
}
writeLines(session_lines, file.path(out_dir, "d14_session_info.txt"))

cat("Wrote 7 files to ", out_dir, "\n", sep = "")
