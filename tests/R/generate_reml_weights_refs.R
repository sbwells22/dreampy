# Reference values for the precision weights of a mixed model when the first
# fit is made by restricted maximum likelihood (REML).
#
# dreampy's estimate_weights() fits its first model by REML unless told
# otherwise. dreamlet fits it by maximum likelihood (ML), so every reference
# for the weights so far was made with ML. This script makes one for the
# default: it simulates counts, runs variancePartition::voomWithDreamWeights
# with REML = TRUE and with REML = FALSE, and records the inputs and the
# weights of both. The files it writes are the reference that a dreampy test
# reads.
#
# How REML reaches the fit: voomWithDreamWeights passes its extra arguments to
# fitVarPartModel, whose REML argument defaults to FALSE and is handed to
# lmer. That was read in the source of a later version than the one used
# here, so this script does not rely on it. It checks it twice and stops if
# either check fails:
#   1. the same first fits are made again through fitVarPartModel, with the
#      arguments voomWithDreamWeights gives it, and lme4::isREML() is asked of
#      each fitted model;
#   2. the weights of the two estimators must differ.
#
# The data: 8 donors with 4 samples each (32 samples), 4 batches, 200 genes.
# Every donor has one sample in every batch, so donor and batch are crossed.
# Within a donor two samples are "control" and two are "treated", and every
# batch holds four of each. Counts are negative binomial. The mean count of a
# gene runs from about 20 to about 2000, so that the mean-variance trend has
# something to follow. On the log scale the donor standard deviation cycles
# through 0, 0.15, 0.3 and 0.5 and the batch standard deviation through 0,
# 0.2, 0.4, 0 and 0.1, so some genes have no donor effect, some no batch
# effect and some neither, and fits at the boundary are expected. The first
# 20 genes have a treatment effect. Library sizes differ between samples.
#
# Two models are fitted to the same counts:
#   one   ~ condition + (1 | donor)
#   two   ~ condition + (1 | donor) + (1 | batch)
#
# The steps, for each model and each estimator, are those of dreamlet's
# processOneAssay without its gene filter: TMM normalisation factors from
# edgeR, then voomWithDreamWeights on the DGEList with unit input weights and
# span = 0.5. No gene is filtered: the simulated counts are high enough, and
# a filter would be one more thing for the comparison to depend on.
#
# Files written, in tests/data/dream_reference/:
#   reml_weights_counts.csv       genes in rows, samples in columns
#   reml_weights_metadata.csv     sample, donor, batch, condition, lib_size,
#                                 norm_factors, effective_lib_size
#   reml_weights_log2cpm.csv      the response voomWithDreamWeights fitted,
#                                 genes in rows, samples in columns
#   reml_weights_weights.csv      config, estimator, gene, then one column per
#                                 sample: the precision weights
#   reml_weights_first_fit.csv    config, estimator, gene: Amean, sigma, the
#                                 variance parameters and whether the fit is
#                                 REML and singular, from the first fits made
#                                 again through fitVarPartModel
#   reml_weights_scalars.csv      key and value: counts, and how far the
#                                 weights of the two estimators are apart
#   reml_weights_conditions.csv   one row per warning: step, kind, message
#   reml_weights_provenance.csv   key and value: package versions, R version,
#                                 platform, this script, the environment
#                                 file, the seed, the formulas, the span
#   reml_weights_session_info.txt sessionInfo(), for people to read
#
# Values are written with 17 significant digits, which recovers each double
# exactly. Python reads the response, the library sizes and the normalisation
# factors from the files, so it is given the same numbers that R fitted.
#
# Environment: envs/r_reference_0_2_0.yml (R 4.5.2, variancePartition 1.40.2,
# lme4 2.0-6, edgeR 4.8.2).
#
# The versions of variancePartition and lme4 are enforced: this script stops
# if either is not the one named below, and the Python test is expected to
# fail if reml_weights_provenance.csv names another. The versions of edgeR,
# limma, lmerTest, Matrix and BiocParallel are recorded and not enforced. To
# move to a new version, change it here and in the test file in the same
# commit, and review every value that changes.
#
# The seed is fixed and no date is written, so a rerun in the same environment
# should leave the files unchanged. After a rerun,
# "git status tests/data/dream_reference" showing no changes means the
# references were reproduced exactly.
#
# Usage, from the repository root, with the R environment active:
#
#   Rscript tests/R/generate_reml_weights_refs.R
#
# A different output folder can be given as the first argument.

suppressPackageStartupMessages({
  library(edgeR)
  library(limma)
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

# ---------------------------------------------------------------------------
# The design
# ---------------------------------------------------------------------------

seed <- 11
set.seed(seed)

n_donors <- 8
n_per_donor <- 4
n_batches <- 4
n_samples <- n_donors * n_per_donor
n_genes <- 200
span <- 0.5
dispersion <- 0.05

donor_index <- rep(seq_len(n_donors), each = n_per_donor)
within_donor <- rep(seq_len(n_per_donor), times = n_donors)
# Sample k of donor d is in batch ((d + k - 2) mod 4) + 1: each donor is in
# every batch once, and each batch holds four control and four treated samples.
batch_index <- ((donor_index + within_donor - 2) %% n_batches) + 1
condition_text <- ifelse(within_donor %% 2 == 1, "control", "treated")

sample_names <- sprintf("sample_%02d", seq_len(n_samples))
gene_names <- sprintf("gene_%03d", seq_len(n_genes))

metadata <- data.frame(
  sample = sample_names,
  donor = factor(sprintf("donor_%02d", donor_index)),
  batch = factor(sprintf("batch_%d", batch_index)),
  condition = factor(condition_text, levels = c("control", "treated")),
  stringsAsFactors = FALSE
)
rownames(metadata) <- sample_names

stopifnot(all(table(metadata$donor, metadata$batch) == 1))
stopifnot(all(table(metadata$batch, metadata$condition) == 4))
stopifnot(all(table(metadata$donor, metadata$condition) == 2))

# ---------------------------------------------------------------------------
# The counts
# ---------------------------------------------------------------------------

base_mean <- sample(exp(seq(log(20), log(2000), length.out = n_genes)))
donor_sd <- rep(c(0, 0.15, 0.3, 0.5), length.out = n_genes)
batch_sd <- rep(c(0, 0.2, 0.4, 0, 0.1), length.out = n_genes)
treatment_effect <- c(rep(0.5, 20), rep(0, n_genes - 20))
library_factor <- runif(n_samples, min = 0.6, max = 1.6)

counts <- matrix(0, nrow = n_genes, ncol = n_samples,
                 dimnames = list(gene_names, sample_names))
for (g in seq_len(n_genes)) {
  donor_effect <- rnorm(n_donors, mean = 0, sd = donor_sd[g])
  batch_effect <- rnorm(n_batches, mean = 0, sd = batch_sd[g])
  log_mean <- log(base_mean[g]) + log(library_factor) +
    treatment_effect[g] * (condition_text == "treated") +
    donor_effect[donor_index] + batch_effect[batch_index]
  counts[g, ] <- rnbinom(n_samples, mu = exp(log_mean), size = 1 / dispersion)
}
storage.mode(counts) <- "double"

if (any(rowSums(counts) == 0)) {
  stop("A simulated gene has no counts at all; the design assumes none does.")
}
n_zero_counts <- sum(counts == 0)
cat("Counts: ", n_genes, " genes x ", n_samples, " samples; smallest count ",
    min(counts), ", zeros ", n_zero_counts, "\n", sep = "")

# ---------------------------------------------------------------------------
# Normalisation factors
# ---------------------------------------------------------------------------

dge <- DGEList(counts = counts)
dge <- run_step("TMM factors", calcNormFactors(dge, method = "TMM"))
lib_size <- dge$samples$lib.size
norm_factors <- dge$samples$norm.factors
effective_lib_size <- lib_size * norm_factors
stopifnot(all(is.finite(effective_lib_size)), all(effective_lib_size > 0))

# The response as voomWithDreamWeights computes it, for the comparison below.
log2cpm_by_formula <- t(log2(t(counts + 0.5) / (effective_lib_size + 1) * 1e6))

# ---------------------------------------------------------------------------
# The weights, and the first fits made again
# ---------------------------------------------------------------------------

formulas <- list(
  one = ~ condition + (1 | donor),
  two = ~ condition + (1 | donor) + (1 | batch)
)
formula_text <- vapply(formulas, function(f) paste(deparse(f), collapse = " "), character(1))
grouping_names <- c("donor", "batch")
estimators <- c(REML = TRUE, ML = FALSE)

# What is kept of each first fit.
first_fit_summary <- function(fit) {
  list(
    sigma = sigma(fit),
    amean = mean(fit@frame[, 1], na.rm = TRUE),
    theta = lme4::getME(fit, "theta"),
    is_reml = lme4::isREML(fit),
    is_singular = lme4::isSingular(fit)
  )
}

weights_by_run <- list()
log2cpm_by_run <- list()
first_fit_rows <- list()

for (config in names(formulas)) {
  form <- formulas[[config]]
  for (estimator in names(estimators)) {
    use_reml <- estimators[[estimator]]
    run <- paste(config, estimator, sep = "_")

    v <- run_step(
      paste0("voomWithDreamWeights, ", run),
      voomWithDreamWeights(
        dge, form, metadata,
        weights = rep(1, n_samples),
        span = span,
        save.plot = FALSE,
        BPPARAM = BiocParallel::SerialParam(),
        REML = use_reml
      )
    )

    if (!identical(rownames(v$E), gene_names)) {
      missing_genes <- setdiff(gene_names, rownames(v$E))
      stop("Run ", run, ": voomWithDreamWeights did not return every gene in order. ",
           length(missing_genes), " missing: ",
           paste(utils::head(missing_genes, 10), collapse = ", "))
    }
    if (!identical(colnames(v$E), sample_names)) {
      stop("Run ", run, ": the samples of the result are not those of the counts, in order.")
    }
    w <- v$weights
    if (length(dim(w)) != 2 || nrow(w) != n_genes || ncol(w) != n_samples) {
      stop("Run ", run, ": the weights have shape ", paste(dim(w), collapse = " x "), ".")
    }
    if (!all(is.finite(w)) || !all(w > 0)) {
      stop("Run ", run, ": a weight is not positive and finite.")
    }
    dimnames(w) <- list(gene_names, sample_names)
    weights_by_run[[run]] <- w
    log2cpm_by_run[[run]] <- v$E

    # The first fits again, with the arguments voomWithDreamWeights gives
    # fitVarPartModel: the response with unit weights, and rescaleWeights.
    unit_weights <- matrix(1, nrow = n_genes, ncol = n_samples,
                           dimnames = list(gene_names, sample_names))
    first_input <- new("EList", list(E = v$E, weights = unit_weights))
    fits <- run_step(
      paste0("fitVarPartModel, ", run),
      fitVarPartModel(
        first_input, form, metadata,
        rescaleWeights = TRUE,
        REML = use_reml,
        fxn = first_fit_summary,
        BPPARAM = BiocParallel::SerialParam()
      )
    )
    if (is.null(names(fits)) || !identical(names(fits), gene_names)) {
      stop("Run ", run, ": fitVarPartModel did not return one named result per gene, in order. ",
           "It returned ", length(fits), " results.")
    }

    is_reml <- vapply(fits, function(x) isTRUE(x$is_reml), logical(1))
    if (use_reml && !all(is_reml)) {
      stop("Run ", run, ": REML = TRUE did not reach lmer for ", sum(!is_reml), " genes.")
    }
    if (!use_reml && any(is_reml)) {
      stop("Run ", run, ": REML = FALSE gave a REML fit for ", sum(is_reml), " genes.")
    }

    theta_of <- function(x, grouping) {
      theta <- x$theta
      groups <- sub("\\.\\(Intercept\\)$", "", names(theta))
      if (grouping %in% groups) unname(theta[groups == grouping][1]) else NA_real_
    }
    first_fit_rows[[run]] <- data.frame(
      config = config,
      estimator = estimator,
      gene = gene_names,
      amean = num17(vapply(fits, function(x) x$amean, numeric(1))),
      sigma = num17(vapply(fits, function(x) x$sigma, numeric(1))),
      theta_donor = num17(vapply(fits, theta_of, numeric(1), grouping = "donor")),
      theta_batch = num17(vapply(fits, theta_of, numeric(1), grouping = "batch")),
      is_reml = is_reml,
      is_singular = vapply(fits, function(x) isTRUE(x$is_singular), logical(1)),
      stringsAsFactors = FALSE
    )
  }
}

# ---------------------------------------------------------------------------
# Checks across the runs
# ---------------------------------------------------------------------------

run_names <- names(weights_by_run)
log2cpm <- log2cpm_by_run[[run_names[1]]]
for (run in run_names) {
  if (!identical(log2cpm_by_run[[run]], log2cpm)) {
    stop("The response of run ", run, " differs from that of run ", run_names[1],
         "; it should not depend on the model or the estimator.")
  }
}
log2cpm_formula_diff <- max(abs(log2cpm - log2cpm_by_formula))
cat("Response against log2((count + 0.5) / (effective library size + 1) * 1e6): ",
    "largest difference ", format(log2cpm_formula_diff, digits = 3), "\n", sep = "")

relative_difference <- list()
for (config in names(formulas)) {
  w_reml <- weights_by_run[[paste(config, "REML", sep = "_")]]
  w_ml <- weights_by_run[[paste(config, "ML", sep = "_")]]
  rel <- abs(w_reml - w_ml) / w_ml
  relative_difference[[config]] <- c(max = max(rel), median = stats::median(rel))
  cat("Weights, ", config, ": REML against ML, largest relative difference ",
      format(max(rel), digits = 3), ", median ", format(stats::median(rel), digits = 3),
      "\n", sep = "")
  if (max(rel) < 1e-8) {
    stop("Config ", config, ": the weights are the same under REML and ML. ",
         "REML did not reach the first fit, or changed nothing.")
  }
}

first_fit <- do.call(rbind, first_fit_rows)
rownames(first_fit) <- NULL
count_singular <- function(config, estimator) {
  sum(first_fit$is_singular[first_fit$config == config & first_fit$estimator == estimator])
}
for (config in names(formulas)) {
  for (estimator in names(estimators)) {
    cat("First fits, ", config, " ", estimator, ": ", count_singular(config, estimator),
        " of ", n_genes, " singular\n", sep = "")
  }
}

# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

write.csv(matrix17(counts, "gene"),
          file.path(out_dir, "reml_weights_counts.csv"), row.names = FALSE)

metadata_df <- data.frame(
  sample = sample_names,
  donor = as.character(metadata$donor),
  batch = as.character(metadata$batch),
  condition = as.character(metadata$condition),
  lib_size = num17(lib_size),
  norm_factors = num17(norm_factors),
  effective_lib_size = num17(effective_lib_size),
  stringsAsFactors = FALSE
)
write.csv(metadata_df, file.path(out_dir, "reml_weights_metadata.csv"), row.names = FALSE)

write.csv(matrix17(log2cpm, "gene"),
          file.path(out_dir, "reml_weights_log2cpm.csv"), row.names = FALSE)

weights_rows <- list()
for (config in names(formulas)) {
  for (estimator in names(estimators)) {
    run <- paste(config, estimator, sep = "_")
    block <- matrix17(weights_by_run[[run]], "gene")
    weights_rows[[run]] <- cbind(
      data.frame(config = config, estimator = estimator, stringsAsFactors = FALSE),
      block
    )
  }
}
weights_df <- do.call(rbind, weights_rows)
rownames(weights_df) <- NULL
write.csv(weights_df, file.path(out_dir, "reml_weights_weights.csv"), row.names = FALSE)

write.csv(first_fit, file.path(out_dir, "reml_weights_first_fit.csv"), row.names = FALSE)

scalars <- data.frame(
  key = c(
    "n_genes", "n_samples", "n_donors", "n_batches", "n_zero_counts",
    "log2cpm_max_abs_diff_from_formula",
    "one_weights_max_rel_diff_reml_vs_ml", "one_weights_median_rel_diff_reml_vs_ml",
    "two_weights_max_rel_diff_reml_vs_ml", "two_weights_median_rel_diff_reml_vs_ml",
    "one_reml_n_singular", "one_ml_n_singular",
    "two_reml_n_singular", "two_ml_n_singular"
  ),
  value = c(
    n_genes, n_samples, n_donors, n_batches, n_zero_counts,
    num17(log2cpm_formula_diff),
    num17(relative_difference[["one"]][["max"]]), num17(relative_difference[["one"]][["median"]]),
    num17(relative_difference[["two"]][["max"]]), num17(relative_difference[["two"]][["median"]]),
    count_singular("one", "REML"), count_singular("one", "ML"),
    count_singular("two", "REML"), count_singular("two", "ML")
  ),
  stringsAsFactors = FALSE
)
stopifnot(length(scalars$key) == length(scalars$value))
write.csv(scalars, file.path(out_dir, "reml_weights_scalars.csv"), row.names = FALSE)

conditions <- if (length(condition_rows) > 0) {
  do.call(rbind, condition_rows)
} else {
  data.frame(step = character(0), kind = character(0), message = character(0),
             stringsAsFactors = FALSE)
}
write.csv(conditions, file.path(out_dir, "reml_weights_conditions.csv"), row.names = FALSE)

package_version <- function(name) as.character(packageVersion(name))
provenance <- data.frame(
  key = c("variancepartition_version", "lme4_version", "edger_version", "limma_version",
          "lmertest_version", "matrix_version", "biocparallel_version", "r_version",
          "platform", "script", "environment_file", "formula_one", "formula_two",
          "span", "normalisation", "gene_filter", "seed"),
  value = c(
    found_vp,
    found_lme4,
    package_version("edgeR"),
    package_version("limma"),
    package_version("lmerTest"),
    package_version("Matrix"),
    package_version("BiocParallel"),
    paste(R.version$major, R.version$minor, sep = "."),
    R.version$platform,
    "tests/R/generate_reml_weights_refs.R",
    "envs/r_reference_0_2_0.yml",
    formula_text[["one"]],
    formula_text[["two"]],
    as.character(span),
    "TMM",
    "none",
    as.character(seed)
  ),
  stringsAsFactors = FALSE
)
stopifnot(length(provenance$key) == length(provenance$value))
write.csv(provenance, file.path(out_dir, "reml_weights_provenance.csv"), row.names = FALSE)

# sessionInfo(), with the environment's own folder replaced by a placeholder so
# that no path from the machine that ran this is written.
session_lines <- capture.output(sessionInfo())
env_prefix <- Sys.getenv("CONDA_PREFIX")
if (nzchar(env_prefix)) {
  session_lines <- gsub(env_prefix, "<environment>", session_lines, fixed = TRUE)
}
writeLines(session_lines, file.path(out_dir, "reml_weights_session_info.txt"))

cat("Wrote 9 files to ", out_dir, "\n", sep = "")
