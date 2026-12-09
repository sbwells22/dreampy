# Reference values for the mixed-model outputs of dreampy: the member effects
# of each random intercept (lme4's ranef), the fitted values and the
# residuals.
#
# Simulates a small repeated-measures dataset, fits each gene with lme4::lmer
# under four configurations, and records the inputs and the results. The
# files it writes are the reference that a dreampy test reads.
#
# The four configurations:
#
#   one_unweighted   ~ condition + x + (1 | donor)
#   one_weighted     the same, with precision weights
#   two_unweighted   ~ condition + x + (1 | donor) + (1 | batch)
#   two_weighted     the same, with precision weights
#
# All four are fitted by REML to the same expression matrix.
#
# How each gene is fitted. As variancePartition fits it inside dream()
# (R/fitMixedModel.R, read at the development head 67a22e9; version 1.40.2 of
# the recorded environment was not read):
#
#   - lmer() with calc.derivs = FALSE, check.rankX = "stop.deficient" and the
#     singular-fit check set to "ignore";
#   - weights divided by their mean, so that they average 1;
#   - then refit(fit, control = control), a second run of the optimiser from
#     where the first stopped.
#
# variancePartition itself is not loaded: dream() returns no member effects,
# so lme4 is called directly, with those settings written out below.
#
# The data: 12 donors with 3 samples each (36 samples), 40 genes, 4 batches.
# The condition, with levels a and b, varies within every donor and within
# every batch. Each donor's
# samples are in three different batches and each batch holds nine samples
# from nine donors, so donor and batch are crossed and no level of one
# coincides with a level of the other. The batch labels are numbers stored as
# text ("1", "2", "9", "10"), which sort differently as text than as numbers:
# the member effects are written by label, and the test matches them by
# label. The donor standard deviation cycles through 0, 0.3, 0.6 and 1.0 and
# the batch standard deviation through 0, 0.4, 0.8, 0 and 0.6, so some genes
# have no donor effect, some no batch effect and some neither, and fits with
# a variance of exactly zero are expected.
#
# Files written, in tests/data/lme4_reference/:
#   member_effects_expression.csv   genes in rows, samples in columns
#   member_effects_weights.csv      genes in rows, samples in columns: the
#                                   weights as given, before they are divided
#                                   by their mean
#   member_effects_metadata.csv     sample, donor, batch, condition, x
#   member_effects_fit.csv          one row per configuration and gene: theta
#                                   and the standard deviation of each random
#                                   effect, sigma, the fixed effects, whether
#                                   lme4 calls the fit singular
#   member_effects_ranef.csv        one row per configuration, gene, grouping
#                                   variable and member: the member effect
#   member_effects_fitted.csv       one row per configuration, gene and
#                                   sample: the fitted value, its fixed part,
#                                   and the residual
#   member_effects_scalars.csv      key and value: counts
#   member_effects_conditions.csv   one row per warning: step, kind, message
#   member_effects_provenance.csv   key and value: package versions, R
#                                   version, platform, this script, the
#                                   environment file, the seed, the settings
#   member_effects_session_info.txt sessionInfo(), for people to read
#
# Values are written with 17 significant digits, which recovers each double
# exactly. Python reads the expression matrix and the weights from the files,
# so it is given the same numbers that R fitted.
#
# Environment: envs/r_reference_0_2_0.yml (R 4.5.2, lme4 2.0-6).
#
# The version of lme4 is enforced: this script stops if it is not the one
# named below, and the Python test is expected to fail if
# member_effects_provenance.csv names another. The version of Matrix is
# recorded and not enforced. To move to a new version, change it here and in
# the test file in the same commit, and review every value that changes.
#
# The seed is fixed and no date is written, so a rerun in the same environment
# should leave the files unchanged. After a rerun,
# "git status tests/data/lme4_reference" showing no changes means the
# references were reproduced exactly.
#
# Usage, from the repository root, with the R environment active:
#
#   Rscript tests/R/generate_member_effects_refs.R
#
# A different output folder can be given as the first argument.

suppressPackageStartupMessages({
  library(lme4)
})

expected_lme4 <- "2.0.6"  # lme4 2.0-6; R writes package versions with dots

found_lme4 <- as.character(packageVersion("lme4"))
if (packageVersion("lme4") != expected_lme4) {
  stop("lme4 ", expected_lme4, " is required, found ", found_lme4)
}

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[1] else file.path("tests", "data", "lme4_reference")
if (!dir.exists(dirname(out_dir))) {
  stop("Folder '", dirname(out_dir), "' was not found. Run this script from the ",
       "repository root, or give the output folder as the first argument.")
}
dir.create(out_dir, showWarnings = FALSE)
if (!dir.exists(out_dir)) {
  stop("The output folder '", out_dir, "' could not be created.")
}

cat("lme4 ", found_lme4, ", ", R.version.string, "\n", sep = "")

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
# Stops the script on an error, after saying which step failed.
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
  for (w in unique(warns)) record_condition(step, "warning", w)
  value
}

# ---------------------------------------------------------------------------
# The design
# ---------------------------------------------------------------------------

seed <- 11
set.seed(seed)

n_donors <- 12
n_per_donor <- 3
n_samples <- n_donors * n_per_donor
n_genes <- 40

donor_levels <- sprintf("donor_%02d", seq_len(n_donors))
# Numbers stored as text. As text they sort "1", "10", "2", "9".
batch_levels <- c("1", "2", "9", "10")
n_batches <- length(batch_levels)

sample_names <- sprintf("sample_%02d", seq_len(n_samples))
donor_index <- rep(seq_len(n_donors), each = n_per_donor)
within_donor <- rep(seq_len(n_per_donor), times = n_donors)

# Each donor's three samples are in three different batches, and the batches
# rotate from donor to donor.
batch_index <- ((donor_index + within_donor - 2) %% n_batches) + 1

# The condition varies within every donor, one sample at level b and two at
# level a, and every batch holds three samples at b and six at a, so the
# condition follows neither grouping variable.
condition_is_b <- (donor_index + 2 * within_donor) %% 3 == 0
condition <- ifelse(condition_is_b, "b", "a")

x <- rnorm(n_samples)

metadata <- data.frame(
  donor = donor_levels[donor_index],
  batch = batch_levels[batch_index],
  condition = factor(condition, levels = c("a", "b")),
  x = x,
  row.names = sample_names,
  stringsAsFactors = FALSE
)

# Check that the design is the one described above, so that a later edit
# cannot quietly turn it into another case.
stopifnot(
  length(unique(metadata$donor)) == n_donors,
  length(unique(metadata$batch)) == n_batches,
  all(table(metadata$donor) == n_per_donor),
  all(table(metadata$batch) == n_samples / n_batches)
)
batches_per_donor <- tapply(metadata$batch, metadata$donor, function(b) length(unique(b)))
if (!all(batches_per_donor == n_per_donor)) {
  stop("Each donor is meant to have its samples in ", n_per_donor, " different batches.")
}
conditions_per_donor <- tapply(as.character(metadata$condition), metadata$donor,
                               function(k) length(unique(k)))
if (!all(conditions_per_donor == 2)) {
  stop("The condition is meant to vary within every donor.")
}
conditions_per_batch <- tapply(as.character(metadata$condition), metadata$batch,
                               function(k) length(unique(k)))
if (!all(conditions_per_batch == 2)) {
  stop("The condition is meant to vary within every batch.")
}
b_per_batch <- tapply(metadata$condition == "b", metadata$batch, sum)
if (!all(b_per_batch == 3)) {
  stop("Every batch is meant to hold three samples at condition b.")
}
# No level of one grouping variable coincides with a level of the other.
for (d in donor_levels) {
  for (b in batch_levels) {
    if (identical(metadata$donor == d, metadata$batch == b)) {
      stop("The indicator of donor ", d, " equals that of batch ", b, ".")
    }
  }
}

# ---------------------------------------------------------------------------
# Simulated data
# ---------------------------------------------------------------------------

gene_names <- sprintf("gene_%03d", seq_len(n_genes))
# Cycles of length 4, 5 and 3, so the settings do not move together across
# the genes.
donor_sd <- rep(c(0, 0.3, 0.6, 1.0), length.out = n_genes)
batch_sd <- rep(c(0, 0.4, 0.8, 0, 0.6), length.out = n_genes)
condition_effect <- rep(c(0, 0.5, -0.8), length.out = n_genes)
x_slope <- rep(c(0, 0.3, -0.2), length.out = n_genes)
intercept <- runif(n_genes, min = 4, max = 10)
resid_sd <- runif(n_genes, min = 0.4, max = 1.2)

expression <- matrix(NA_real_, nrow = n_genes, ncol = n_samples,
                     dimnames = list(gene_names, sample_names))
for (g in seq_len(n_genes)) {
  donor_effect <- rnorm(n_donors, mean = 0, sd = 1) * donor_sd[g]
  batch_effect <- rnorm(n_batches, mean = 0, sd = 1) * batch_sd[g]
  noise <- rnorm(n_samples, mean = 0, sd = resid_sd[g])
  expression[g, ] <- intercept[g] + condition_effect[g] * condition_is_b +
    x_slope[g] * x + donor_effect[donor_index] + batch_effect[batch_index] + noise
}
stopifnot(all(is.finite(expression)))
stopifnot(all(apply(expression, 1, var) > 1e-3))

# Precision weights, positive, with a mean that is not 1.
weights <- matrix(runif(n_genes * n_samples, min = 0.5, max = 2.5),
                  nrow = n_genes, ncol = n_samples,
                  dimnames = list(gene_names, sample_names))
stopifnot(all(is.finite(weights)), all(weights > 0))

# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

# The settings variancePartition gives lmer (its vpcontrol).
control <- lme4::lmerControl(
  calc.derivs = FALSE,
  check.rankX = "stop.deficient",
  check.conv.singular = lme4::.makeCC("ignore", tol = 1e-4)
)

coef_names <- c("(Intercept)", "conditionb", "x")

configurations <- list(
  one_unweighted = list(
    formula_text = "~ condition + x + (1 | donor)",
    groupings = c("donor"), weighted = FALSE
  ),
  one_weighted = list(
    formula_text = "~ condition + x + (1 | donor)",
    groupings = c("donor"), weighted = TRUE
  ),
  two_unweighted = list(
    formula_text = "~ condition + x + (1 | donor) + (1 | batch)",
    groupings = c("donor", "batch"), weighted = FALSE
  ),
  two_weighted = list(
    formula_text = "~ condition + x + (1 | donor) + (1 | batch)",
    groupings = c("donor", "batch"), weighted = TRUE
  )
)

# One gene under one configuration: lmer, then a second run of the optimiser.
fit_one_gene <- function(y, w, formula_text) {
  data <- metadata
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

fit_rows <- list()
ranef_rows <- list()
fitted_rows <- list()
n_fits <- 0
n_theta_zero <- 0
n_singular <- 0
largest_residual_gap <- 0

for (config_name in names(configurations)) {
  config <- configurations[[config_name]]
  cat("Fitting ", n_genes, " genes: ", config_name, ", ", config$formula_text, "\n", sep = "")

  for (g in seq_len(n_genes)) {
    step <- paste0(config_name, " ", gene_names[g])
    y <- expression[g, ]
    w <- if (config$weighted) weights[g, ] else NULL
    fit <- run_step(step, fit_one_gene(y, w, config$formula_text))
    n_fits <- n_fits + 1

    # Fixed effects, by name.
    beta <- lme4::fixef(fit)
    if (!setequal(names(beta), coef_names)) {
      stop(step, ": the fixed effects are ", paste(names(beta), collapse = ", "),
           ", expected ", paste(coef_names, collapse = ", "))
    }
    beta <- beta[coef_names]

    # Theta, by name: lme4 orders the random terms itself.
    theta_all <- lme4::getME(fit, "theta")
    sigma_e <- stats::sigma(fit)
    theta <- c(donor = NA_real_, batch = NA_real_)
    for (grouping in config$groupings) {
      theta_name <- paste0(grouping, ".(Intercept)")
      if (!theta_name %in% names(theta_all)) {
        stop(step, ": theta has no entry '", theta_name, "'. It has: ",
             paste(names(theta_all), collapse = ", "))
      }
      theta[grouping] <- theta_all[[theta_name]]
    }
    if (length(theta_all) != length(config$groupings)) {
      stop(step, ": theta has ", length(theta_all), " entries, expected ",
           length(config$groupings))
    }
    n_theta_zero <- n_theta_zero + sum(theta[config$groupings] == 0)
    singular <- lme4::isSingular(fit, tol = 1e-4)
    n_singular <- n_singular + as.integer(singular)

    row <- data.frame(
      configuration = config_name,
      gene = gene_names[g],
      theta_donor = num17(theta[["donor"]]),
      theta_batch = num17(theta[["batch"]]),
      sd_donor = num17(theta[["donor"]] * sigma_e),
      sd_batch = num17(theta[["batch"]] * sigma_e),
      sigma = num17(sigma_e),
      is_singular = as.character(singular),
      stringsAsFactors = FALSE, check.names = FALSE
    )
    for (cn in coef_names) row[[paste0("coef_", cn)]] <- num17(beta[[cn]])
    fit_rows[[length(fit_rows) + 1]] <- row

    # Member effects, by label.
    member_effects <- lme4::ranef(fit)
    for (grouping in config$groupings) {
      table_g <- member_effects[[grouping]]
      if (is.null(table_g)) stop(step, ": ranef has no entry for '", grouping, "'.")
      if (!identical(colnames(table_g), "(Intercept)")) {
        stop(step, ": ranef of '", grouping, "' has the columns ",
             paste(colnames(table_g), collapse = ", "))
      }
      members <- rownames(table_g)
      if (!setequal(members, unique(metadata[[grouping]]))) {
        stop(step, ": the members of '", grouping, "' in ranef are not those of the metadata.")
      }
      values <- table_g[["(Intercept)"]]
      if (!all(is.finite(values))) stop(step, ": a member effect of '", grouping, "' is not finite.")
      ranef_rows[[length(ranef_rows) + 1]] <- data.frame(
        configuration = config_name,
        gene = gene_names[g],
        grouping = grouping,
        member = members,
        effect = num17(values),
        stringsAsFactors = FALSE
      )
    }

    # Fitted values, their fixed part, and residuals on the scale of the
    # response.
    fitted_full <- as.numeric(stats::fitted(fit))
    design <- lme4::getME(fit, "X")
    if (!identical(colnames(design), names(lme4::fixef(fit)))) {
      stop(step, ": the columns of the fixed-effect design are not the fixed effects.")
    }
    fitted_fixed <- as.numeric(design %*% lme4::fixef(fit))
    residual <- as.numeric(y) - fitted_full
    if (length(fitted_full) != n_samples || !all(is.finite(fitted_full)) ||
        !all(is.finite(fitted_fixed))) {
      stop(step, ": the fitted values are not ", n_samples, " finite numbers.")
    }
    # lme4's own residuals of type "response" should be the same numbers.
    gap <- max(abs(as.numeric(stats::residuals(fit, type = "response")) - residual))
    largest_residual_gap <- max(largest_residual_gap, gap)
    fitted_rows[[length(fitted_rows) + 1]] <- data.frame(
      configuration = config_name,
      gene = gene_names[g],
      sample = sample_names,
      fitted = num17(fitted_full),
      fitted_fixed = num17(fitted_fixed),
      residual = num17(residual),
      stringsAsFactors = FALSE
    )
  }
}

if (largest_residual_gap > 1e-8) {
  stop("lme4's response residuals differ from the response minus the fitted values by up to ",
       num17(largest_residual_gap), ".")
}

n_warnings <- length(condition_rows)
cat("  fits: ", n_fits, "\n", sep = "")
cat("  variance parameters of exactly zero: ", n_theta_zero, "\n", sep = "")
cat("  fits lme4 calls singular (tol 1e-4):  ", n_singular, "\n", sep = "")
cat("  warnings recorded: ", n_warnings, "\n", sep = "")
cat("  largest gap between lme4's residuals and response minus fitted: ",
    num17(largest_residual_gap), "\n", sep = "")

# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

matrix_frame <- function(m) {
  frame <- data.frame(gene = rownames(m), stringsAsFactors = FALSE)
  for (s in colnames(m)) frame[[s]] <- num17(m[, s])
  frame
}
write.csv(matrix_frame(expression), file.path(out_dir, "member_effects_expression.csv"),
          row.names = FALSE)
write.csv(matrix_frame(weights), file.path(out_dir, "member_effects_weights.csv"),
          row.names = FALSE)

metadata_df <- data.frame(
  sample = sample_names,
  donor = metadata$donor,
  batch = metadata$batch,
  condition = as.character(metadata$condition),
  x = num17(metadata$x),
  stringsAsFactors = FALSE
)
write.csv(metadata_df, file.path(out_dir, "member_effects_metadata.csv"), row.names = FALSE)

write.csv(do.call(rbind, fit_rows), file.path(out_dir, "member_effects_fit.csv"),
          row.names = FALSE)
write.csv(do.call(rbind, ranef_rows), file.path(out_dir, "member_effects_ranef.csv"),
          row.names = FALSE)
write.csv(do.call(rbind, fitted_rows), file.path(out_dir, "member_effects_fitted.csv"),
          row.names = FALSE)

scalars <- data.frame(
  key = c("n_genes", "n_samples", "n_donors", "n_batches", "n_configurations", "n_fits",
          "n_theta_zero", "n_singular", "n_warnings", "largest_residual_gap"),
  value = c(n_genes, n_samples, n_donors, n_batches, length(configurations), n_fits,
            n_theta_zero, n_singular, n_warnings, num17(largest_residual_gap)),
  stringsAsFactors = FALSE
)
write.csv(scalars, file.path(out_dir, "member_effects_scalars.csv"), row.names = FALSE)

conditions <- if (length(condition_rows) > 0) {
  do.call(rbind, condition_rows)
} else {
  data.frame(step = character(0), kind = character(0), message = character(0),
             stringsAsFactors = FALSE)
}
write.csv(conditions, file.path(out_dir, "member_effects_conditions.csv"), row.names = FALSE)

provenance <- data.frame(
  key = c("lme4_version", "matrix_version", "r_version", "platform", "script",
          "environment_file", "reml", "seed", "second_fit", "weights_rescaled_to_mean_one",
          "control", "configurations", "batch_labels"),
  value = c(
    found_lme4,
    as.character(packageVersion("Matrix")),
    paste(R.version$major, R.version$minor, sep = "."),
    R.version$platform,
    "tests/R/generate_member_effects_refs.R",
    "envs/r_reference_0_2_0.yml",
    "TRUE",
    as.character(seed),
    "refit(fit, control = control)",
    "TRUE",
    "calc.derivs = FALSE; check.rankX = stop.deficient; check.conv.singular = ignore, tol 1e-4",
    paste(names(configurations), collapse = "; "),
    paste(batch_levels, collapse = "; ")
  ),
  stringsAsFactors = FALSE
)
stopifnot(length(provenance$key) == length(provenance$value))
write.csv(provenance, file.path(out_dir, "member_effects_provenance.csv"), row.names = FALSE)

# sessionInfo(), with the environment's own folder replaced by a placeholder so
# that no path from the machine that ran this is written.
session_lines <- capture.output(sessionInfo())
env_prefix <- Sys.getenv("CONDA_PREFIX")
if (nzchar(env_prefix)) {
  session_lines <- gsub(env_prefix, "<environment>", session_lines, fixed = TRUE)
}
writeLines(session_lines, file.path(out_dir, "member_effects_session_info.txt"))

cat("Wrote 10 files to ", out_dir, "\n", sep = "")
