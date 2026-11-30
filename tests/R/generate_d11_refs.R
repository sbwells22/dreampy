# Reference values for dreampy item D11 (a random intercept beside a numeric
# covariate).
#
# Simulates a small repeated-measures dataset in which every donor has a
# different age, fits ~ age + (1 | donor) to each gene with
# variancePartition::dream, applies eBayes, and records the inputs and every
# result. The files it writes are the reference that
# tests/python/test_random_effect_numeric_covariate.py reads.
#
# Why this design: dreampy 0.1.1 dropped the donor term from exactly this
# formula, as "collinear with fixed effect 'age'", whenever every donor had a
# different age, and fitted a fixed-effects model. lme4 fits the mixed model.
#
# The data: 12 donors with 3 samples each (36 samples), 60 genes. The donor
# standard deviation cycles through 0, 0.3, 0.6 and 1.0, so some genes have no
# donor effect and are expected to be fitted at the boundary. The fit is
# unweighted: the expression matrix is passed as it is, with no voom step.
#
# Files written, in tests/data/dream_reference/:
#   d11_expression.csv    genes in rows, samples in columns
#   d11_metadata.csv      sample, donor, age
#   d11_fit.csv           one row per gene: the dream fit and the eBayes results
#   d11_scalars.csv       key and value: s2_prior, df_prior, counts
#   d11_conditions.csv    one row per warning or error: step, kind, message
#   d11_provenance.csv    key and value: package versions, R version, platform,
#                         this script, the environment file, the seed
#   d11_session_info.txt  sessionInfo(), for people to read
#
# Values are written with 17 significant digits, which recovers each double
# exactly. Python reads the expression matrix from the file, so it is given
# the same numbers that R fitted.
#
# Environment: envs/r_reference_0_1_2.yml (R 4.5.2, variancePartition 1.40.2).
#
# The variancePartition version is enforced twice. This script stops if it is
# not 1.40.2, and the Python tests fail if d11_provenance.csv names another
# version. The versions of lme4, lmerTest, pbkrtest, Matrix and limma are
# recorded and not enforced. To move to a new variancePartition, change
# expected_vp here and EXPECTED_VARIANCEPARTITION in the test file in the same
# commit, and review every value that changes.
#
# The seed is fixed and no date is written, so a rerun in the same environment
# should leave the files unchanged. After a rerun,
# "git status tests/data/dream_reference" showing no changes means the
# references were reproduced exactly.
#
# Usage, from the repository root, with the R environment active:
#
#   Rscript tests/R/generate_d11_refs.R
#
# A different output folder can be given as the first argument.

suppressPackageStartupMessages({
  library(variancePartition)
  library(lme4)
})

expected_vp <- "1.40.2"
found_vp <- as.character(packageVersion("variancePartition"))
if (!identical(found_vp, expected_vp)) {
  stop("variancePartition ", expected_vp, " is required, found ", found_vp)
}

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[1] else file.path("tests", "data", "dream_reference")
if (!dir.exists(dirname(out_dir))) {
  stop("Folder '", dirname(out_dir), "' was not found. Run this script from the ",
       "repository root, or give the output folder as the first argument.")
}
dir.create(out_dir, showWarnings = FALSE)

cat("variancePartition ", found_vp, ", lme4 ", as.character(packageVersion("lme4")),
    ", ", R.version.string, "\n", sep = "")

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

# Stop unless a component of the fit is present with the expected shape.
require_matrix <- function(x, name, n_row, col_names) {
  if (is.null(x)) stop("The fit has no '", name, "'.")
  x <- as.matrix(x)
  if (nrow(x) != n_row) stop("'", name, "' has ", nrow(x), " rows, expected ", n_row, ".")
  missing_cols <- setdiff(col_names, colnames(x))
  if (length(missing_cols) > 0) {
    stop("'", name, "' lacks the columns: ", paste(missing_cols, collapse = ", "))
  }
  x[, col_names, drop = FALSE]
}

require_vector <- function(x, name, n) {
  if (is.null(x)) stop("The fit has no '", name, "'.")
  x <- as.numeric(x)
  if (length(x) != n) stop("'", name, "' has length ", length(x), ", expected ", n, ".")
  x
}

# ---------------------------------------------------------------------------
# Simulated data
# ---------------------------------------------------------------------------

seed <- 20261130
set.seed(seed)

n_donors <- 12
n_per_donor <- 3
n_samples <- n_donors * n_per_donor
n_genes <- 60

donor_levels <- sprintf("donor_%02d", seq_len(n_donors))
# Every donor has a different age. This is the condition under which
# dreampy 0.1.1 dropped the donor term.
age_by_donor <- c(23, 27, 31, 36, 40, 44, 49, 53, 58, 62, 67, 71)
stopifnot(length(age_by_donor) == n_donors, !anyDuplicated(age_by_donor))

sample_names <- sprintf("sample_%02d", seq_len(n_samples))
metadata <- data.frame(
  donor = rep(donor_levels, each = n_per_donor),
  age = rep(age_by_donor, each = n_per_donor),
  row.names = sample_names,
  stringsAsFactors = FALSE
)
donor_index <- rep(seq_len(n_donors), each = n_per_donor)

gene_names <- sprintf("gene_%03d", seq_len(n_genes))
donor_sd <- rep(c(0, 0.3, 0.6, 1.0), length.out = n_genes)
age_slope <- rep(c(0, 0.02, -0.03), length.out = n_genes)
intercept <- runif(n_genes, min = 4, max = 10)
resid_sd <- runif(n_genes, min = 0.4, max = 1.2)

expression <- matrix(NA_real_, nrow = n_genes, ncol = n_samples,
                     dimnames = list(gene_names, sample_names))
for (g in seq_len(n_genes)) {
  donor_effect <- rnorm(n_donors, mean = 0, sd = 1) * donor_sd[g]
  noise <- rnorm(n_samples, mean = 0, sd = resid_sd[g])
  expression[g, ] <- intercept[g] + age_slope[g] * metadata$age +
    donor_effect[donor_index] + noise
}
stopifnot(all(is.finite(expression)))

# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

form <- ~ age + (1 | donor)
coef_names <- c("(Intercept)", "age")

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
  stop("The fitted genes are not the input genes in the input order. ",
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
var_comp <- require_matrix(var_comp, "varComp", n_genes, c("donor", "resid"))
if (!identical(rownames(var_comp), gene_names)) {
  stop("The rows of varComp are not the input genes in the input order.")
}

n_boundary <- sum(var_comp[, "donor"] == 0)
cat("  genes with a donor variance of exactly zero: ", n_boundary, " of ", n_genes, "\n", sep = "")
cat("  s2.prior ", num17(s2_prior), ", df.prior ", num17(df_prior), "\n", sep = "")

# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

expression_df <- data.frame(gene = gene_names, stringsAsFactors = FALSE)
for (s in sample_names) expression_df[[s]] <- num17(expression[, s])
write.csv(expression_df, file.path(out_dir, "d11_expression.csv"), row.names = FALSE)

metadata_df <- data.frame(
  sample = sample_names, donor = metadata$donor, age = num17(metadata$age),
  stringsAsFactors = FALSE
)
write.csv(metadata_df, file.path(out_dir, "d11_metadata.csv"), row.names = FALSE)

fit_df <- data.frame(
  gene = gene_names,
  sigma = num17(sigma),
  rdf = num17(rdf),
  varcomp_donor = num17(var_comp[, "donor"]),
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
write.csv(fit_df, file.path(out_dir, "d11_fit.csv"), row.names = FALSE)

scalars <- data.frame(
  key = c("s2_prior", "df_prior", "n_genes", "n_samples", "n_donors", "n_boundary"),
  value = c(num17(s2_prior), num17(df_prior), n_genes, n_samples, n_donors, n_boundary),
  stringsAsFactors = FALSE
)
write.csv(scalars, file.path(out_dir, "d11_scalars.csv"), row.names = FALSE)

conditions <- if (length(condition_rows) > 0) {
  do.call(rbind, condition_rows)
} else {
  data.frame(step = character(0), kind = character(0), message = character(0),
             stringsAsFactors = FALSE)
}
write.csv(conditions, file.path(out_dir, "d11_conditions.csv"), row.names = FALSE)

package_version <- function(name) as.character(packageVersion(name))
provenance <- data.frame(
  key = c("variancepartition_version", "lme4_version", "lmertest_version",
          "pbkrtest_version", "matrix_version", "limma_version", "r_version",
          "platform", "script", "environment_file", "formula", "ddf", "reml", "seed"),
  value = c(
    found_vp,
    package_version("lme4"),
    package_version("lmerTest"),
    package_version("pbkrtest"),
    package_version("Matrix"),
    package_version("limma"),
    paste(R.version$major, R.version$minor, sep = "."),
    R.version$platform,
    "tests/R/generate_d11_refs.R",
    "envs/r_reference_0_1_2.yml",
    "~ age + (1 | donor)",
    "Satterthwaite",
    "TRUE",
    as.character(seed)
  ),
  stringsAsFactors = FALSE
)
write.csv(provenance, file.path(out_dir, "d11_provenance.csv"), row.names = FALSE)

# sessionInfo(), with the environment's own folder replaced by a placeholder so
# that no path from the machine that ran this is written.
session_lines <- capture.output(sessionInfo())
env_prefix <- Sys.getenv("CONDA_PREFIX")
if (nzchar(env_prefix)) {
  session_lines <- gsub(env_prefix, "<environment>", session_lines, fixed = TRUE)
}
writeLines(session_lines, file.path(out_dir, "d11_session_info.txt"))

cat("Wrote 7 files to ", out_dir, "\n", sep = "")
