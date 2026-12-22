# Reference values for dreampy's variance_explained, from variancePartition.
#
# variance_explained(fit) gives, for each feature of a fit, the share of its
# variance that each term explains, as variancePartition's
# fitExtractVarPartModel does. This script simulates a design, fits it in R in
# six ways and writes what R gives, so that a dreampy test can compare its
# table with R's: at R's own estimates, and fit against fit.
#
# The design: 48 samples, 12 donors with 4 samples each, 4 batches, every
# donor once in every batch. age is in years, one value per donor. score is
# one value per sample, made to correlate with age at about 0.6, so that the
# two fixed effects share variance and the split across columns has something
# to split. cond has three levels, a, b and c, 16 samples each. 50 genes: a
# response on the log scale with fixed effects of age, score and cond, a donor
# effect and a batch effect whose standard deviations cycle through values
# that include 0, so that some fits are at the boundary, and residual noise.
# Weights for the weighted runs are drawn per gene and sample from a gamma
# distribution with shape 2 and scale 0.5: positive, with mean 1.
#
# The six runs:
#   mixed_unweighted_reml   ~ age + score + (1 | donor) + (1 | batch), by REML
#   mixed_unweighted_ml     the same, by maximum likelihood (ML)
#   mixed_weighted_reml     the same with the weights, by REML
#   mixed_weighted_ml       the same with the weights, by ML
#   lm_unweighted           ~ cond + age, a fixed-effects fit
#   lm_weighted             the same with the weights
#
# The factor cond is in the fixed-effects runs only: variancePartition 1.40.2
# refuses a categorical fixed effect in a mixed model (checkModelStatus,
# run_model_check_mixed), so every run here goes through its public function
# as a user calls it.
#
# Each run is made by two routes:
#   1. fitExtractVarPartModel, which returns the fractions;
#   2. fitVarPartModel, with a function that keeps of each fit calcVarPart
#      with fractions and without, sigma, the standard deviation of each
#      random effect, the fixed effects, the residual degrees of freedom of a
#      fixed-effects fit, whether the fit is by REML, whether it is singular,
#      and the weights the fit used.
# The script stops unless the fractions of the two routes agree to 1e-12 on
# every gene both have. That would catch weights lost on the way to the fit:
# the EList method of fitExtractVarPartModel passes a useWeights that is not
# among its own arguments, which was read in the source and not run.
#
# The weights a fit used. variancePartition divides a gene's weights by their
# mean before the fit, for lm as for lmer (run_lmm_on_gene, read in the
# source of 1.40.2). Each fit's weights are put in one of three kinds:
#   rescaled    the given weights divided by their mean
#   unchanged   the given weights
#   ones        every weight 1
# A weighted run with a fit of the kind "ones" lost its weights, and the
# script stops; so it does for weights of no kind. "unchanged" is recorded
# and the script goes on: whether dreampy should then follow is for the
# author of dreampy to decide.
#
# A gene that R refuses or fails on is written with R's message and the
# route, and left out of the results of that run. While it fits,
# variancePartition turns warnings into errors, so a gene whose fit warns is
# among them.
#
# Files written, in tests/data/variance_explained/:
#   variance_explained_metadata.csv     sample, donor, batch, cond, age, score
#   variance_explained_response.csv     gene, then one column per sample
#   variance_explained_weights.csv      gene, then one column per sample: the
#                                       weights given to the weighted runs
#   variance_explained_results.csv      run, gene, quantity, name, value. The
#                                       quantities: fraction and component
#                                       (calcVarPart with fractions and
#                                       without), fraction_extract (route 1),
#                                       fixef, sd_random, sigma, rdf
#   variance_explained_fits.csv         run, gene, is_reml, is_singular,
#                                       weights_kind
#   variance_explained_fit_weights.csv  run, gene, then one column per sample:
#                                       the weights each fit used
#   variance_explained_failures.csv     run, route, gene, message
#   variance_explained_scalars.csv      key and value: counts and checks
#   variance_explained_conditions.csv   one row per warning: step, message
#   variance_explained_provenance.csv   key and value: versions, the
#                                       environment file, the seed, the
#                                       formulas and the settings
#   variance_explained_session_info.txt sessionInfo(), for people to read
#
# Values are written with 17 significant digits, which recovers each double
# exactly. The seed is fixed and no date is written, so a rerun in the same
# environment should leave the files unchanged: "git status
# tests/data/variance_explained" showing no changes means the references
# were reproduced exactly.
#
# Environment: envs/r_reference_0_2_0.yml (R 4.5.2, variancePartition 1.40.2,
# lme4 2.0-6). The versions of variancePartition and lme4 are enforced: this
# script stops if either is not the one named below, and the Python test is
# expected to fail if variance_explained_provenance.csv names another.
#
# Usage, from the repository root, with the R environment active:
#
#   Rscript tests/R/generate_variance_explained_refs.R
#
# A different output folder can be given as the first argument.

suppressPackageStartupMessages({
  library(variancePartition)
  library(lme4)
  library(limma)
  library(BiocParallel)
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
out_dir <- if (length(args) >= 1) args[1] else file.path("tests", "data", "variance_explained")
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

# A numeric vector as text with 17 significant digits. NA stays NA.
num17 <- function(x) {
  x <- as.numeric(x)
  out <- sprintf("%.17g", x)
  out[is.na(x)] <- NA_character_
  out
}

# A numeric matrix as a data frame of text, with a leading column of row names.
matrix17 <- function(m, first_name) {
  df <- data.frame(rownames(m), stringsAsFactors = FALSE)
  names(df) <- first_name
  for (j in seq_len(ncol(m))) {
    df[[colnames(m)[j]]] <- num17(m[, j])
  }
  df
}

# The largest of |a - b| / max(|b|, tiny), NA if there is nothing to compare.
max_rel <- function(a, b) {
  if (length(a) == 0) return(NA_real_)
  max(abs(a - b) / pmax(abs(b), .Machine$double.xmin))
}

condition_rows <- list()
record_condition <- function(step, message) {
  condition_rows[[length(condition_rows) + 1]] <<- data.frame(
    step = step, message = message, stringsAsFactors = FALSE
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
  for (w in unique(warns)) {
    cat("  ", step, ": WARNING: ", w, "\n", sep = "")
    record_condition(step, w)
  }
  value
}

scalar_rows <- list()
add_scalar <- function(key, value) {
  value <- if (is.numeric(value) && !is.integer(value)) num17(value) else as.character(value)
  scalar_rows[[length(scalar_rows) + 1]] <<- data.frame(
    key = key, value = value, stringsAsFactors = FALSE
  )
}

# The genes a route failed on, with R's messages, from the "errors" attribute.
failures_of <- function(result, run, route) {
  errors <- attr(result, "errors")
  if (is.null(errors) || length(errors) == 0) {
    return(data.frame(run = character(0), route = character(0), gene = character(0),
                      message = character(0), stringsAsFactors = FALSE))
  }
  genes <- names(errors)
  if (is.null(genes)) genes <- rep(NA_character_, length(errors))
  data.frame(
    run = run, route = route, gene = genes,
    message = vapply(errors, function(e) paste(as.character(e), collapse = " "), character(1)),
    stringsAsFactors = FALSE
  )
}

# ---------------------------------------------------------------------------
# The design
# ---------------------------------------------------------------------------

seed <- 11
set.seed(seed)

n_donors <- 12
n_per_donor <- 4
n_batches <- 4
n_samples <- n_donors * n_per_donor
n_genes <- 50
target_correlation <- 0.6
residual_sd <- 0.5
gamma_shape <- 2
gamma_scale <- 0.5

donor_index <- rep(seq_len(n_donors), each = n_per_donor)
within_donor <- rep(seq_len(n_per_donor), times = n_donors)
# Sample k of donor d is in batch ((d + k - 2) mod 4) + 1: each donor is in
# every batch once.
batch_index <- ((donor_index + within_donor - 2) %% n_batches) + 1
# And has level ((d + k) mod 3) + 1 of cond: 16 samples at each level.
cond_index <- ((donor_index + within_donor) %% 3) + 1

sample_names <- sprintf("sample_%02d", seq_len(n_samples))
gene_names <- sprintf("gene_%02d", seq_len(n_genes))

donor_age <- round(runif(n_donors, min = 25, max = 75))
age <- donor_age[donor_index]
age_standardised <- (age - mean(age)) / sd(age)
score <- target_correlation * age_standardised +
  sqrt(1 - target_correlation^2) * rnorm(n_samples)

metadata <- data.frame(
  donor = factor(sprintf("donor_%02d", donor_index)),
  batch = factor(sprintf("batch_%d", batch_index)),
  cond = factor(c("a", "b", "c")[cond_index], levels = c("a", "b", "c")),
  age = age,
  score = score,
  row.names = sample_names
)

stopifnot(all(table(metadata$donor, metadata$batch) == 1))
stopifnot(all(table(metadata$cond) == 16))
age_score_correlation <- cor(metadata$age, metadata$score)
cat("Design: ", n_samples, " samples, ", n_donors, " donors, ", n_batches,
    " batches; correlation of age and score ", format(age_score_correlation, digits = 3),
    "\n", sep = "")

# ---------------------------------------------------------------------------
# The response and the weights
# ---------------------------------------------------------------------------

donor_sd <- rep(c(0, 0.3, 0.6, 1.0), length.out = n_genes)
batch_sd <- rep(c(0, 0.4, 0.8, 0, 0.2), length.out = n_genes)
age_effect <- rep(c(0, 0.01, 0.03), length.out = n_genes)          # per year
score_effect <- rep(c(0, 0.3, 0.6, -0.3, 0.1, 0), length.out = n_genes)
cond_b_effect <- rep(c(0, 0.5, 1.0, 0, -0.5), length.out = n_genes)
cond_c_effect <- rep(c(0, 1.0, 0, -0.8), length.out = n_genes)
base_level <- runif(n_genes, min = 4, max = 10)

response <- matrix(0, nrow = n_genes, ncol = n_samples,
                   dimnames = list(gene_names, sample_names))
for (g in seq_len(n_genes)) {
  donor_effect <- rnorm(n_donors, mean = 0, sd = donor_sd[g])
  batch_effect <- rnorm(n_batches, mean = 0, sd = batch_sd[g])
  response[g, ] <- base_level[g] +
    age_effect[g] * (age - mean(age)) +
    score_effect[g] * score +
    cond_b_effect[g] * (cond_index == 2) +
    cond_c_effect[g] * (cond_index == 3) +
    donor_effect[donor_index] + batch_effect[batch_index] +
    rnorm(n_samples, mean = 0, sd = residual_sd)
}

weights <- matrix(rgamma(n_genes * n_samples, shape = gamma_shape, scale = gamma_scale),
                  nrow = n_genes, ncol = n_samples, dimnames = list(gene_names, sample_names))
if (!all(is.finite(weights)) || !all(weights > 0)) {
  stop("A simulated weight is not positive and finite.")
}
add_scalar("weights_mean", mean(weights))
add_scalar("weights_min", min(weights))
add_scalar("weights_max", max(weights))

# ---------------------------------------------------------------------------
# The runs
# ---------------------------------------------------------------------------

formula_mixed <- ~ age + score + (1 | donor) + (1 | batch)
formula_lm <- ~ cond + age

runs <- list(
  mixed_unweighted_reml = list(formula = formula_mixed, weighted = FALSE, reml = TRUE),
  mixed_unweighted_ml   = list(formula = formula_mixed, weighted = FALSE, reml = FALSE),
  mixed_weighted_reml   = list(formula = formula_mixed, weighted = TRUE,  reml = TRUE),
  mixed_weighted_ml     = list(formula = formula_mixed, weighted = TRUE,  reml = FALSE),
  lm_unweighted         = list(formula = formula_lm,    weighted = FALSE, reml = FALSE),
  lm_weighted           = list(formula = formula_lm,    weighted = TRUE,  reml = FALSE)
)

# What is kept of each fit by the second route.
fit_summary <- function(fit) {
  is_mixed <- is(fit, "merMod")
  list(
    fraction = calcVarPart(fit),
    component = calcVarPart(fit, returnFractions = FALSE),
    sigma = sigma(fit),
    sd_random = if (is_mixed) {
      vapply(lme4::VarCorr(fit), function(v) unname(attr(v, "stddev"))[1], numeric(1))
    } else numeric(0),
    fixef = if (is_mixed) lme4::fixef(fit) else stats::coef(fit),
    rdf = if (is_mixed) NA_real_ else fit$df.residual,
    is_reml = if (is_mixed) lme4::isREML(fit) else NA,
    is_singular = if (is_mixed) lme4::isSingular(fit) else NA,
    weights = {
      w <- stats::weights(fit)
      if (is.null(w)) rep(1, nrow(stats::model.frame(fit))) else unname(as.numeric(w))
    }
  )
}

# The kind of weights a fit used, against the weights given.
weights_kind <- function(used, given, tol = 1e-12) {
  if (length(used) != length(given)) return("other")
  if (max_rel(used, given / mean(given)) <= tol) {
    # Unit weights are both "rescaled" and "ones"; an unweighted run gives these.
    if (all(given == 1)) return("ones")
    return("rescaled")
  }
  if (max_rel(used, given) <= tol) return("unchanged")
  if (all(abs(used - 1) <= tol)) return("ones")
  "other"
}

result_rows <- list()
fit_rows <- list()
fit_weight_rows <- list()
failure_rows <- list()

add_results <- function(run, gene, quantity, values) {
  if (length(values) == 0) return(invisible(NULL))
  nm <- names(values)
  if (is.null(nm)) nm <- rep(NA_character_, length(values))
  result_rows[[length(result_rows) + 1]] <<- data.frame(
    run = run, gene = gene, quantity = quantity, name = nm, value = num17(values),
    stringsAsFactors = FALSE
  )
}

for (run in names(runs)) {
  spec <- runs[[run]]
  cat("\n", run, "\n", sep = "")
  given <- if (spec$weighted) weights else matrix(1, n_genes, n_samples,
                                                  dimnames = dimnames(response))
  expr_obj <- if (spec$weighted) {
    new("EList", list(E = response, weights = weights))
  } else {
    response
  }

  # Route 1: as a user calls it.
  extract <- run_step(paste0(run, ", fitExtractVarPartModel"), fitExtractVarPartModel(
    expr_obj, spec$formula, metadata,
    REML = spec$reml,
    hideErrorsInBackend = TRUE,
    BPPARAM = SerialParam()
  ))
  failure_rows[[length(failure_rows) + 1]] <- failures_of(extract, run, "fitExtractVarPartModel")
  extract <- as.data.frame(extract)

  # Route 2: every quantity of each fit.
  fits <- run_step(paste0(run, ", fitVarPartModel"), fitVarPartModel(
    expr_obj, spec$formula, metadata,
    REML = spec$reml,
    fxn = fit_summary,
    hideErrorsInBackend = TRUE,
    BPPARAM = SerialParam()
  ))
  failure_rows[[length(failure_rows) + 1]] <- failures_of(fits, run, "fitVarPartModel")

  genes_extract <- rownames(extract)
  genes_fits <- names(fits)
  if (is.null(genes_fits)) genes_fits <- character(0)
  add_scalar(paste0(run, "_n_genes_extract"), length(genes_extract))
  add_scalar(paste0(run, "_n_genes_fits"), length(genes_fits))
  if (!setequal(genes_extract, genes_fits)) {
    cat("  the two routes fit different genes: ",
        length(setdiff(genes_extract, genes_fits)), " in route 1 only, ",
        length(setdiff(genes_fits, genes_extract)), " in route 2 only\n", sep = "")
  }

  # The two routes must agree where both have a gene.
  common <- intersect(genes_extract, genes_fits)
  route_diff <- 0
  for (gene in common) {
    a <- unlist(extract[gene, , drop = TRUE])
    b <- fits[[gene]]$fraction
    if (!setequal(names(a), names(b))) {
      stop(run, ", ", gene, ": the two routes name different components: ",
           paste(names(a), collapse = ", "), " against ", paste(names(b), collapse = ", "), ".")
    }
    route_diff <- max(route_diff, abs(a[names(b)] - b))
  }
  add_scalar(paste0(run, "_route_max_abs_diff"), route_diff)
  if (length(common) > 0 && !(route_diff <= 1e-12)) {
    stop(run, ": the fractions of the two routes differ by up to ", format(route_diff, digits = 3),
         ". The weights may not have reached one of them.")
  }

  kinds <- character(0)
  for (gene in genes_fits) {
    f <- fits[[gene]]
    add_results(run, gene, "fraction", f$fraction)
    add_results(run, gene, "component", f$component)
    add_results(run, gene, "sigma", c(sigma = f$sigma))
    add_results(run, gene, "sd_random", f$sd_random)
    add_results(run, gene, "fixef", f$fixef)
    if (!is.na(f$rdf)) add_results(run, gene, "rdf", c(rdf = f$rdf))
    if (gene %in% genes_extract) {
      add_results(run, gene, "fraction_extract", unlist(extract[gene, , drop = TRUE]))
    }
    kind <- weights_kind(f$weights, given[gene, ])
    kinds[[gene]] <- kind
    fit_rows[[length(fit_rows) + 1]] <- data.frame(
      run = run, gene = gene, is_reml = f$is_reml, is_singular = f$is_singular,
      weights_kind = kind, stringsAsFactors = FALSE
    )
    used <- matrix(f$weights, nrow = 1, dimnames = list(gene, sample_names))
    fit_weight_rows[[length(fit_weight_rows) + 1]] <- cbind(
      data.frame(run = run, stringsAsFactors = FALSE), matrix17(used, "gene")
    )
  }
  for (kind in c("rescaled", "unchanged", "ones", "other")) {
    add_scalar(paste0(run, "_weights_", kind), sum(kinds == kind))
  }
  if (spec$weighted && any(kinds %in% c("ones", "other"))) {
    stop(run, ": ", sum(kinds == "ones"), " fit(s) used weights of 1 and ",
         sum(kinds == "other"), " used weights of no known kind. The weights did not reach the fit.")
  }
  if (!spec$weighted && any(kinds != "ones")) {
    stop(run, ": an unweighted fit used weights other than 1.")
  }
  if (any(kinds == "unchanged")) {
    cat("  ", sum(kinds == "unchanged"), " fit(s) used the weights unchanged, not rescaled\n",
        sep = "")
  }

  reml_flags <- vapply(fits, function(f) f$is_reml, logical(1))
  if (grepl("^mixed", run)) {
    if (spec$reml && !all(reml_flags)) stop(run, ": REML = TRUE did not reach every fit.")
    if (!spec$reml && any(reml_flags)) stop(run, ": REML = FALSE gave a REML fit.")
    add_scalar(paste0(run, "_n_singular"),
               sum(vapply(fits, function(f) isTRUE(f$is_singular), logical(1))))
  }
  cat("  ", length(genes_fits), " genes; routes agree to ", format(route_diff, digits = 3),
      "; weights: ", paste(names(table(kinds)), table(kinds), sep = " ", collapse = ", "),
      "\n", sep = "")
}

# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

write.csv(data.frame(
  sample = sample_names,
  donor = as.character(metadata$donor),
  batch = as.character(metadata$batch),
  cond = as.character(metadata$cond),
  age = num17(metadata$age),
  score = num17(metadata$score),
  stringsAsFactors = FALSE
), file.path(out_dir, "variance_explained_metadata.csv"), row.names = FALSE)

write.csv(matrix17(response, "gene"),
          file.path(out_dir, "variance_explained_response.csv"), row.names = FALSE)
write.csv(matrix17(weights, "gene"),
          file.path(out_dir, "variance_explained_weights.csv"), row.names = FALSE)

results <- do.call(rbind, result_rows)
rownames(results) <- NULL
write.csv(results, file.path(out_dir, "variance_explained_results.csv"), row.names = FALSE)

fits_df <- do.call(rbind, fit_rows)
rownames(fits_df) <- NULL
write.csv(fits_df, file.path(out_dir, "variance_explained_fits.csv"), row.names = FALSE)

fit_weights <- do.call(rbind, fit_weight_rows)
rownames(fit_weights) <- NULL
write.csv(fit_weights, file.path(out_dir, "variance_explained_fit_weights.csv"), row.names = FALSE)

failures <- do.call(rbind, failure_rows)
rownames(failures) <- NULL
write.csv(failures, file.path(out_dir, "variance_explained_failures.csv"), row.names = FALSE)

add_scalar("n_genes", n_genes)
add_scalar("n_samples", n_samples)
add_scalar("n_donors", n_donors)
add_scalar("n_batches", n_batches)
add_scalar("age_score_correlation", age_score_correlation)
add_scalar("n_failures", nrow(failures))
scalars <- do.call(rbind, scalar_rows)
write.csv(scalars, file.path(out_dir, "variance_explained_scalars.csv"), row.names = FALSE)

conditions <- if (length(condition_rows) > 0) {
  do.call(rbind, condition_rows)
} else {
  data.frame(step = character(0), message = character(0), stringsAsFactors = FALSE)
}
write.csv(conditions, file.path(out_dir, "variance_explained_conditions.csv"), row.names = FALSE)

package_version <- function(name) as.character(packageVersion(name))
provenance <- data.frame(
  key = c("variancepartition_version", "lme4_version", "limma_version", "matrix_version",
          "biocparallel_version", "r_version", "platform", "script", "environment_file",
          "seed", "formula_mixed", "formula_lm", "weights_distribution",
          "target_age_score_correlation", "residual_sd"),
  value = c(
    found_vp, found_lme4, package_version("limma"), package_version("Matrix"),
    package_version("BiocParallel"), paste(R.version$major, R.version$minor, sep = "."),
    R.version$platform, "tests/R/generate_variance_explained_refs.R",
    "envs/r_reference_0_2_0.yml", as.character(seed),
    paste(deparse(formula_mixed), collapse = " "), paste(deparse(formula_lm), collapse = " "),
    paste0("gamma(shape = ", gamma_shape, ", scale = ", gamma_scale, ")"),
    as.character(target_correlation), as.character(residual_sd)
  ),
  stringsAsFactors = FALSE
)
write.csv(provenance, file.path(out_dir, "variance_explained_provenance.csv"), row.names = FALSE)

# sessionInfo(), with the environment's own folder replaced by a placeholder so
# that no path from the machine that ran this is written.
session_lines <- capture.output(sessionInfo())
env_prefix <- Sys.getenv("CONDA_PREFIX")
if (nzchar(env_prefix)) {
  session_lines <- gsub(env_prefix, "<environment>", session_lines, fixed = TRUE)
}
writeLines(session_lines, file.path(out_dir, "variance_explained_session_info.txt"))

cat("\nWrote 11 files to ", out_dir, "; ", nrow(failures), " failure(s) recorded\n", sep = "")
