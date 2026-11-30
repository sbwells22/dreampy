# Reference values for dreampy item D6 (empirical Bayes variance shrinkage).
#
# Runs limma::squeezeVar on constructed inputs, and limma::eBayes on one, and
# records every input, every result, every warning and every error. The files
# it writes are the reference that tests/python/test_ebayes_limma_reference.py
# reads. The same information is printed, so a run can be read as it happens.
#
# Cases 01 to 10: infinite prior, the variance floor, exact zeros, fewer than
#   three values.
# Cases 11 to 17: one gene with zero residual degrees of freedom or a missing
#   variance, on both paths and under an infinite prior.
# Cases 18 and 19: one gene with missing degrees of freedom. These are recorded
#   for information only. limma never produces such a gene itself; dreampy uses
#   it for a failed fit and treats it differently on purpose.
#
# Files written, in tests/data/limma_reference/:
#   d6_cases.csv         one row per case: case, fn, description
#   d6_values.csv        one row per number: case, quantity, position, value
#   d6_conditions.csv    one row per warning or error: case, kind, message
#   d6_provenance.csv    key and value: limma version, R version, platform,
#                        this script, the environment file
#   d6_session_info.txt  sessionInfo(), for people to read
#
# Values are written with 17 significant digits, which recovers each double
# exactly. Missing values are written as NA and infinity as Inf.
#
# Environment: envs/r_reference_0_1_2.yml (R 4.5.2, limma 3.66.0).
#
# The limma version is enforced twice. This script stops if limma is not
# 3.66.0, and the Python tests fail if d6_provenance.csv names another version.
# To move to a new limma, change expected_limma here and EXPECTED_LIMMA in the
# test file in the same commit, and review every value that changes.
#
# No date is written, so a rerun in the same environment leaves the files
# unchanged. After a rerun, "git status tests/data/limma_reference" showing no
# changes means the references were reproduced exactly.
#
# Usage, from the repository root, with the R environment active:
#
#   Rscript tests/R/generate_d6_refs.R
#
# A different output folder can be given as the first argument.
# There is no randomness in this script, so it sets no seed.

suppressPackageStartupMessages(library(limma))

expected_limma <- "3.66.0"
found_limma <- as.character(packageVersion("limma"))
if (!identical(found_limma, expected_limma)) {
  stop("limma ", expected_limma, " is required, found ", found_limma)
}

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[1] else file.path("tests", "data", "limma_reference")
if (!dir.exists(dirname(out_dir))) {
  stop("Folder '", dirname(out_dir), "' was not found. Run this script from the ",
       "repository root, or give the output folder as the first argument.")
}
dir.create(out_dir, showWarnings = FALSE)

# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

# A numeric vector as text with 17 significant digits.
num17 <- function(x) sprintf("%.17g", as.numeric(x))
fmt <- function(x) paste(num17(x), collapse = ", ")

case_rows <- list()
value_rows <- list()
condition_rows <- list()

record_case <- function(case, fn, description) {
  case_rows[[length(case_rows) + 1]] <<- data.frame(
    case = case, fn = fn, description = description, stringsAsFactors = FALSE
  )
}

record_values <- function(case, quantity, x) {
  x <- as.numeric(x)
  value_rows[[length(value_rows) + 1]] <<- data.frame(
    case = rep(case, length(x)),
    quantity = rep(quantity, length(x)),
    position = seq_along(x),
    value = num17(x),
    stringsAsFactors = FALSE
  )
}

record_condition <- function(case, kind, message) {
  condition_rows[[length(condition_rows) + 1]] <<- data.frame(
    case = case, kind = kind, message = message, stringsAsFactors = FALSE
  )
}

# Evaluate an expression, collecting warnings instead of letting them print.
# Returns list(value, warnings, error); value is NULL if the call failed.
capture <- function(expr) {
  warns <- character(0)
  err <- NA_character_
  value <- tryCatch(
    withCallingHandlers(
      expr,
      warning = function(w) {
        warns <<- c(warns, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) {
      err <<- conditionMessage(e)
      NULL
    }
  )
  list(value = value, warnings = warns, error = err)
}

# Record and print the warnings and the error of one call.
handle_conditions <- function(case, res) {
  if (length(res$warnings) == 0) {
    cat("  warnings  : none\n")
  } else {
    for (w in res$warnings) {
      record_condition(case, "warning", w)
      cat("  warning   : ", w, "\n", sep = "")
    }
  }
  if (!is.na(res$error)) {
    record_condition(case, "error", res$error)
    cat("  ERROR     : ", res$error, "\n", sep = "")
  }
}

# Record and print one named result vector.
emit <- function(case, quantity, x) {
  record_values(case, quantity, x)
  cat(sprintf("  %-21s: %s\n", quantity, fmt(x)))
}

run_squeeze_case <- function(case, description, var, df) {
  cat("\n== ", case, " ", description, "\n", sep = "")
  record_case(case, "squeezeVar", description)
  emit(case, "input_sigma_sq", var)
  emit(case, "input_df", df)
  res <- capture(squeezeVar(var, df))
  handle_conditions(case, res)
  if (!is.null(res$value)) {
    emit(case, "df_prior", res$value$df.prior)
    emit(case, "s2_prior", res$value$var.prior)
    emit(case, "s2_post", res$value$var.post)
  }
  invisible(res)
}

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

low_spread <- c(0.8, 0.9, 1.0, 1.0, 1.1, 1.6)
base <- c(0.2, 0.35, 0.5, 0.7, 0.9, 1.0, 1.1, 1.4, 1.8, 2.5, 3.6, 5.0)
base_tiny <- replace(base, 1, 1e-9)
base_zero <- replace(base, 1, 0)
df_equal_6 <- rep(10, 6)
df_equal_12 <- rep(10, 12)
df_unequal_12 <- rep(c(8, 12), times = 6)

# One gene altered, for cases 11 to 19. Gene 1 is the altered gene.
base_na <- replace(base, 1, NA_real_)
df_equal_12_zero <- replace(df_equal_12, 1, 0)
df_unequal_12_zero <- replace(df_unequal_12, 1, 0)
df_equal_12_na <- replace(df_equal_12, 1, NA_real_)
df_unequal_12_na <- replace(df_unequal_12, 1, NA_real_)

cat("dreampy D6 reference values\n")
cat("limma ", found_limma, ", ", R.version.string, "\n", sep = "")
cat("writing to ", out_dir, "\n", sep = "")

# ---------------------------------------------------------------------------
# squeezeVar cases
# ---------------------------------------------------------------------------

run_squeeze_case("c01", "low spread, equal df", low_spread, df_equal_6)
run_squeeze_case("c02", "six identical values", rep(1.0, 6), df_equal_6)
# Case c03 is the eBayes case below; it uses the input of case c01.
run_squeeze_case("c04", "base vector, equal df", base, df_equal_12)
run_squeeze_case("c05", "base with one tiny value (1e-9), equal df", base_tiny, df_equal_12)
run_squeeze_case("c06", "base with one exact zero, equal df", base_zero, df_equal_12)
run_squeeze_case("c07", "base with one exact zero, unequal df", base_zero, df_unequal_12)
run_squeeze_case("c08", "more than half zero, equal df", c(0, 0, 0, 0, 1, 2), df_equal_6)
run_squeeze_case("c09", "six zeros, equal df", rep(0, 6), df_equal_6)
run_squeeze_case("c10", "two values", c(1.0, 2.0), rep(10, 2))

# Zero residual degrees of freedom, and missing variances
run_squeeze_case("c11", "gene 1 has df 0, equal df elsewhere", base, df_equal_12_zero)
run_squeeze_case("c12", "gene 1 has df 0 and a missing variance, equal df elsewhere",
                 base_na, df_equal_12_zero)
run_squeeze_case("c13", "gene 1 has a missing variance, equal df", base_na, df_equal_12)
run_squeeze_case("c14", "gene 1 has df 0, unequal df elsewhere", base, df_unequal_12_zero)
run_squeeze_case("c15", "gene 1 has df 0 and a missing variance, unequal df elsewhere",
                 base_na, df_unequal_12_zero)
run_squeeze_case("c16", "gene 1 has a missing variance, unequal df", base_na, df_unequal_12)
run_squeeze_case("c17", "low spread plus a seventh gene with df 0",
                 c(low_spread, 1.0), c(df_equal_6, 0))

# Missing degrees of freedom: for information only
run_squeeze_case("c18", "gene 1 has missing df, equal df elsewhere (information only)",
                 base, df_equal_12_na)
run_squeeze_case("c19", "gene 1 has missing df, unequal df elsewhere (information only)",
                 base, df_unequal_12_na)

# ---------------------------------------------------------------------------
# Case c03: eBayes with an infinite prior
# ---------------------------------------------------------------------------
# A minimal fit object: one coefficient, six genes, the residual variances of
# case c01. eBayes reads coefficients, stdev.unscaled, sigma and df.residual.

coefficients <- matrix(c(0.5, -1.0, 0.2, 1.5, -0.3, 0.0), ncol = 1,
                       dimnames = list(paste0("gene", 1:6), "condition"))
stdev_unscaled <- matrix(0.4, nrow = 6, ncol = 1, dimnames = dimnames(coefficients))

fit <- new("MArrayLM", list(
  coefficients = coefficients,
  stdev.unscaled = stdev_unscaled,
  sigma = sqrt(low_spread),
  df.residual = df_equal_6
))

cat("\n== c03 eBayes on the input of case c01\n")
record_case("c03", "eBayes", "eBayes on the input of case c01, one coefficient")
emit("c03", "input_coefficients", coefficients)
emit("c03", "input_stdev_unscaled", stdev_unscaled)
emit("c03", "input_sigma_sq", low_spread)
emit("c03", "input_df", df_equal_6)
res <- capture(eBayes(fit))
handle_conditions("c03", res)
if (!is.null(res$value)) {
  eb <- res$value
  emit("c03", "df_prior", eb$df.prior)
  emit("c03", "s2_prior", eb$s2.prior)
  emit("c03", "s2_post", eb$s2.post)
  emit("c03", "df_total", eb$df.total)
  emit("c03", "t", eb$t)
  emit("c03", "p_value", eb$p.value)
  # limma calls this var.prior: the prior variance of the coefficient.
  emit("c03", "coef_var_prior", eb$var.prior)
  emit("c03", "lods", eb$lods)
}

# ---------------------------------------------------------------------------
# Write the files
# ---------------------------------------------------------------------------

cases <- do.call(rbind, case_rows)
cases <- cases[order(cases$case), ]
values <- do.call(rbind, value_rows)
if (length(condition_rows) > 0) {
  conditions <- do.call(rbind, condition_rows)
} else {
  conditions <- data.frame(case = character(0), kind = character(0),
                           message = character(0), stringsAsFactors = FALSE)
}

write.csv(cases, file.path(out_dir, "d6_cases.csv"), row.names = FALSE)
write.csv(values, file.path(out_dir, "d6_values.csv"), row.names = FALSE)
write.csv(conditions, file.path(out_dir, "d6_conditions.csv"), row.names = FALSE)

provenance <- data.frame(
  key = c("limma_version", "r_version", "platform", "script", "environment_file"),
  value = c(
    found_limma,
    paste(R.version$major, R.version$minor, sep = "."),
    R.version$platform,
    "tests/R/generate_d6_refs.R",
    "envs/r_reference_0_1_2.yml"
  ),
  stringsAsFactors = FALSE
)
write.csv(provenance, file.path(out_dir, "d6_provenance.csv"), row.names = FALSE)

# Session information, with the environment's own folder replaced by a
# placeholder so that no path from this machine is written to the repository.
session_lines <- capture.output(sessionInfo())
env_prefix <- Sys.getenv("CONDA_PREFIX")
if (nzchar(env_prefix)) {
  session_lines <- gsub(env_prefix, "<environment>", session_lines, fixed = TRUE)
}
writeLines(session_lines, file.path(out_dir, "d6_session_info.txt"))

cat("\n== written\n")
cat("  cases      : ", nrow(cases), "\n", sep = "")
cat("  values     : ", nrow(values), "\n", sep = "")
cat("  conditions : ", nrow(conditions), "\n", sep = "")
cat("  folder     : ", out_dir, "\n", sep = "")
cat("  limma at   : ", find.package("limma"), "\n", sep = "")
