#!/usr/bin/env Rscript
# voom_trend_perez2022.R
# ----------------------
# R's precision weights for four assays of Perez 2022, with what lies between
# the counts and the weights, so that dreampy's weights can be compared with
# R's one step at a time.
#
# dreampy's weights differ from R's on the plasmablast (PB), pDC and Prolif
# assays of Perez 2022; B is an assay whose weights agree, and is here as a
# baseline. R's weights come from variancePartition::voomWithDreamWeights,
# called by dreamlet's processAssays. Between the counts and the weights there
# are three steps: a first fit of every gene, a lowess trend of the square
# root of each fit's residual standard deviation against its mean, and the
# trend read off at each fitted value. This script writes the result of each.
#
# The recorded R environment has neither dreamlet nor zellkonverter, so the
# pseudobulk counts are made by
# validation/python/export_perez2022_weight_inputs.py, and the steps of
# dreamlet's processOneAssay (dreamlet 1.8.0, read in its source) are made
# here, in its order:
#   1. DGEList(remove.zeros = TRUE), then TMM normalisation factors on every
#      gene that is left;
#   2. removeConstantTerms and dropRedundantTerms, which may change the
#      formula. They are not in this environment. This script finds the
#      cases they act on, by their own rules, and stops if there is one,
#      since the formula dreamlet used would then not be the one given here;
#   3. filterByExpr(min.count = 5, min.prop = 0.4, min.total.count = 15), with
#      no design, as processAssays was called for the reference;
#   4. voomWithDreamWeights on the genes kept, with input weights of 1,
#      span = 0.5, rescaleWeightsAfter = FALSE, save.plot = TRUE,
#      quiet = TRUE and hideErrorsInBackend = TRUE. The first fits are by
#      maximum likelihood (ML), fitVarPartModel's default.
#
# The stored R reference (validation/data/perez2022/r_ref/) was made with
# dreamlet 1.8.0, variancePartition 1.40.0, lme4 1.1-38 and edgeR 4.8.0
# (validation/R/session_info.txt). This environment has variancePartition
# 1.40.2, lme4 2.0-6 and edgeR 4.8.2. So the script checks its inputs and
# measures R against itself before anything else:
#   - it stops unless the samples, the normalisation factors, the effective
#     library sizes and the log2 counts per million (CPM) are those of the
#     stored reference. These depend on the counts and edgeR alone, so a
#     difference means the inputs are not the reference's;
#   - it stops unless every gene the stored reference returned passes the
#     gene filter here;
#   - it reports, and does not stop on, the weights against the stored
#     weights, and the genes returned here and not there or there and not
#     here. A difference there belongs to R: the first fits are lme4's.
#
# Then the first fits are made again, through fitVarPartModel with the
# arguments voomWithDreamWeights gives it, to keep what voomWithDreamWeights
# does not return: the fitted values of each gene and its variance
# parameters. The script checks that these fits give back the points of the
# trend that voomWithDreamWeights saved, and that the saved trend line, read
# off at these fitted values, gives back its weights. If either check fails,
# the files are still written, the summary says so, and the script ends with
# an error: the fitted values would not be those behind the weights.
#
# Files written, in the output folder, for each assay:
#   <assay>_genes.csv              gene, kept_by_filter, returned_by_voom,
#                                  in_stored_reference: every gene left after
#                                  remove.zeros
#   <assay>_weights.csv            gene, then one column per sample
#   <assay>_weights_vs_stored.csv  gene, max_abs_diff, max_rel_diff: these
#                                  weights against the stored ones, for the
#                                  genes in both
#   <assay>_first_fit.csv          gene, amean, sigma, theta_donor_id,
#                                  theta_Processing_Cohort, is_singular,
#                                  is_reml, convergence_message
#   <assay>_fitted.csv             gene, then one column per sample: the
#                                  fitted values of the first fits, random
#                                  effects included, on the log2 CPM scale
#   <assay>_voom_xy.csv            position, gene, x, y: the points of the
#                                  trend, as voomWithDreamWeights saved them
#   <assay>_voom_line.csv          position, x, y: the lowess line, as saved
# and once:
#   voom_trend_summary.csv         assay, key, value: counts, the checks and
#                                  the differences from the stored reference
#   voom_trend_provenance.csv      key and value: versions, settings and the
#                                  MD5 checksums of the inputs
#   voom_trend_conditions.csv      one row per warning: assay, step, message
#   voom_trend_session_info.txt    sessionInfo(), for people to read
#
# Values are written with 17 significant digits, which recovers each double
# exactly.
#
# The versions of variancePartition and lme4 are enforced. The others are
# recorded.
#
# Usage, from the repository root, with the R environment active
# (envs/r_reference_0_2_0.yml), after the export script:
#
#   Rscript validation/R/voom_trend_perez2022.R
#
# Three folders can be given, in this order: the inputs (default
# validation/data/perez2022/weights_inputs), the stored reference (default
# validation/data/perez2022/r_ref) and the output (default
# validation/data/perez2022/weights_diagnosis). An output folder that already
# holds a summary is refused unless VOOM_TREND_OVERWRITE=1 is set.
#
# VOOM_TREND_WORKERS sets the number of worker processes (default: every
# core). The fits should not depend on it: in variancePartition 1.40.2 every
# gene's fit starts from one fit to a made-up response, made before the genes
# are shared out (run_lmm, read in its source; not run here).

suppressPackageStartupMessages({
  library(edgeR)
  library(limma)
  library(variancePartition)
  library(lme4)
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
data_root <- file.path("validation", "data", "perez2022")
in_dir <- if (length(args) >= 1) args[1] else file.path(data_root, "weights_inputs")
ref_dir <- if (length(args) >= 2) args[2] else file.path(data_root, "r_ref")
out_dir <- if (length(args) >= 3) args[3] else file.path(data_root, "weights_diagnosis")

for (d in c(in_dir, ref_dir)) {
  if (!dir.exists(d)) {
    stop("Folder '", d, "' was not found. Run this script from the repository root, ",
         "after validation/python/export_perez2022_weight_inputs.py.")
  }
}
if (normalizePath(out_dir, mustWork = FALSE) %in%
    normalizePath(c(in_dir, ref_dir), mustWork = FALSE)) {
  stop("The output folder '", out_dir, "' is the folder of the inputs or of the stored reference.")
}
if (file.exists(file.path(out_dir, "voom_trend_summary.csv")) &&
    Sys.getenv("VOOM_TREND_OVERWRITE") != "1") {
  stop("The output folder '", out_dir, "' already holds a run. Give another folder, ",
       "or set VOOM_TREND_OVERWRITE=1 to replace it.")
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
if (!dir.exists(out_dir)) {
  stop("The output folder '", out_dir, "' could not be created.")
}

workers_text <- Sys.getenv("VOOM_TREND_WORKERS")
workers <- if (nzchar(workers_text)) suppressWarnings(as.integer(workers_text)) else parallel::detectCores()
if (is.na(workers) || workers < 1) {
  stop("VOOM_TREND_WORKERS must be a whole number of at least 1, found '", workers_text, "'.")
}
param <- if (workers == 1) SerialParam() else MulticoreParam(workers)

cat("variancePartition ", found_vp, ", lme4 ", found_lme4, ", edgeR ",
    as.character(packageVersion("edgeR")), ", ", R.version.string, ", ",
    workers, " worker(s)\n", sep = "")

# ---------------------------------------------------------------------------
# Settings, as reference_perez2022.R called processAssays
# ---------------------------------------------------------------------------

assays <- c("B", "PB", "pDC", "Prolif")
formula <- ~ sle + (1 | donor_id) + (1 | Processing_Cohort)
grouping_names <- c("donor_id", "Processing_Cohort")
min_cells <- 20
min_count <- 5
min_prop <- 0.4
min_total_count <- 15
span <- 0.5
prior_count <- 0.5

# Tolerances of the checks. The stored reference was written by write.csv,
# with 15 significant digits.
tol_tmm <- 1e-12       # relative: normalisation factors, effective library sizes
tol_log2cpm <- 1e-9    # absolute
tol_refit <- 1e-10     # relative: the first fits made again, and the weights rebuilt
threshold_reported <- 1e-6  # relative: a gene whose weights differ more is counted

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
record_condition <- function(assay, step, message) {
  condition_rows[[length(condition_rows) + 1]] <<- data.frame(
    assay = assay, step = step, message = message, stringsAsFactors = FALSE
  )
}

# Evaluate an expression, collecting warnings instead of letting them print.
# Stops the script on an error, after saying which step failed.
run_step <- function(assay, step, expr) {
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
      stop(assay, ": step '", step, "' failed: ", conditionMessage(e), call. = FALSE)
    }
  )
  for (w in unique(warns)) {
    cat("  ", assay, ", ", step, ": WARNING: ", w, "\n", sep = "")
    record_condition(assay, step, w)
  }
  value
}

summary_rows <- list()
add_summary <- function(assay, key, value) {
  value <- if (is.numeric(value) && !is.integer(value)) num17(value) else as.character(value)
  summary_rows[[length(summary_rows) + 1]] <<- data.frame(
    assay = assay, key = key, value = value, stringsAsFactors = FALSE
  )
}

# ---------------------------------------------------------------------------
# The inputs, checked against the checksums the export wrote
# ---------------------------------------------------------------------------

checksums_path <- file.path(in_dir, "weights_inputs_checksums.csv")
if (!file.exists(checksums_path)) {
  stop("'", checksums_path, "' was not found. Run the export script first.")
}
checksums <- read.csv(checksums_path, colClasses = "character")
if (!all(c("file", "md5") %in% names(checksums))) {
  stop("'", checksums_path, "' needs the columns 'file' and 'md5'.")
}
input_files <- as.vector(rbind(paste0(assays, "_counts.csv"), paste0(assays, "_metadata.csv")))
input_md5 <- character(0)
for (f in input_files) {
  path <- file.path(in_dir, f)
  if (!file.exists(path)) stop("The input '", path, "' was not found.")
  expected <- checksums$md5[checksums$file == f]
  if (length(expected) != 1) stop("'", checksums_path, "' has no single checksum for '", f, "'.")
  found <- unname(tools::md5sum(path))
  if (!identical(found, expected)) {
    stop("'", path, "' has MD5 ", found, " and the export wrote ", expected,
         ". It was changed after the export; run the export again.")
  }
  input_md5[[f]] <- found
}
cat("Inputs: ", length(input_files), " files, checksums as the export wrote them\n", sep = "")

read_metadata <- function(assay) {
  path <- file.path(in_dir, paste0(assay, "_metadata.csv"))
  md <- read.csv(path, colClasses = c(sample_id = "character", sle = "integer",
                                      donor_id = "character", Processing_Cohort = "character",
                                      n_cells = "integer"))
  needed <- c("sample_id", "sle", "donor_id", "Processing_Cohort", "n_cells")
  if (!all(needed %in% names(md))) {
    stop(assay, ": '", path, "' needs the columns ", paste(needed, collapse = ", "), ".")
  }
  if (anyNA(md[, needed])) stop(assay, ": the metadata has a missing value.")
  if (anyDuplicated(md$sample_id)) stop(assay, ": the metadata names a sample twice.")
  if (!all(md$sle %in% c(0L, 1L))) stop(assay, ": sle has a value other than 0 and 1.")
  if (any(md$n_cells < min_cells)) {
    stop(assay, ": a sample has fewer than ", min_cells, " cells; processAssays would drop it.")
  }
  # As zellkonverter gave them to dreamlet for the reference: sle an integer,
  # the grouping variables labels.
  data <- data.frame(
    sle = md$sle,
    donor_id = factor(md$donor_id),
    Processing_Cohort = factor(md$Processing_Cohort),
    row.names = md$sample_id
  )
  data
}

read_counts <- function(assay, samples) {
  path <- file.path(in_dir, paste0(assay, "_counts.csv"))
  counts <- as.matrix(read.csv(path, row.names = 1, check.names = FALSE))
  if (!identical(colnames(counts), samples)) {
    stop(assay, ": the samples of the counts are not those of the metadata, in order.")
  }
  if (!is.numeric(counts) || anyNA(counts) || any(!is.finite(counts))) {
    stop(assay, ": a count is missing or not a finite number.")
  }
  if (any(counts < 0) || any(counts != round(counts))) {
    stop(assay, ": a count is negative or not a whole number.")
  }
  storage.mode(counts) <- "double"
  counts
}

read_stored <- function(assay, name, row_names = TRUE) {
  path <- file.path(ref_dir, paste0(assay, "_ref_", name, ".csv"))
  if (!file.exists(path)) stop(assay, ": the stored reference '", path, "' was not found.")
  if (row_names) {
    as.matrix(read.csv(path, row.names = 1, check.names = FALSE))
  } else {
    read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
  }
}

# The cases on which dreamlet's removeConstantTerms and dropRedundantTerms
# (dreamlet 1.8.0) change a formula, found by their rules. Returns a
# description of each case found; none means they leave the formula alone.
formula_changes <- function(formula, data) {
  vars <- unique(all.vars(formula))
  d <- droplevels(data[, intersect(colnames(data), vars), drop = FALSE])
  found <- character(0)
  for (v in names(d)) {
    x <- d[[v]]
    x <- x[!is.na(x)]
    if (all(x == x[1L])) found <- c(found, paste0(v, " is constant"))
    if (is.factor(x) || is.character(x)) {
      tab <- table(x)
      if (length(tab) == 1 || max(tab) == 1) {
        found <- c(found, paste0(v, " has one level, or no level seen more than once"))
      }
    }
  }
  fixed <- reformulas::nobars(formula)
  dsgn <- model.matrix(fixed, d)
  dsgn <- dsgn[, colnames(dsgn) != "(Intercept)", drop = FALSE]
  if (ncol(dsgn) >= 2) {
    r <- suppressWarnings(cor(dsgn))
    r[is.na(r)] <- 0
    r[lower.tri(r, diag = TRUE)] <- 0
    pairs <- which(1 - abs(r) < 1e-3, arr.ind = TRUE)
    for (k in seq_len(nrow(pairs))) {
      found <- c(found, paste0(colnames(dsgn)[pairs[k, 1]], " and ",
                               colnames(dsgn)[pairs[k, 2]], " are redundant"))
    }
  }
  unique(found)
}

# What is kept of each first fit made again.
first_fit_summary <- function(fit) {
  messages <- fit@optinfo$conv$lme4$messages
  list(
    sd = sigma(fit),
    Amean = mean(fit@frame[, 1], na.rm = TRUE),
    fitted.values = predict(fit),
    theta = lme4::getME(fit, "theta"),
    is_singular = lme4::isSingular(fit),
    is_reml = lme4::isREML(fit),
    convergence = if (length(messages) == 0) "" else paste(messages, collapse = "; ")
  )
}

theta_of <- function(x, grouping) {
  theta <- x$theta
  groups <- sub("\\.\\(Intercept\\)$", "", names(theta))
  if (grouping %in% groups) unname(theta[groups == grouping][1]) else NA_real_
}

# ---------------------------------------------------------------------------
# Each assay
# ---------------------------------------------------------------------------

reproduced <- logical(0)

for (assay in assays) {
  cat("\n", assay, "\n", sep = "")
  out <- function(name) file.path(out_dir, paste0(assay, "_", name, ".csv"))

  data <- read_metadata(assay)
  samples <- rownames(data)
  counts <- read_counts(assay, samples)
  add_summary(assay, "n_samples", length(samples))
  add_summary(assay, "n_genes_dataset", nrow(counts))

  # -- The samples and normalisation factors against the stored reference --
  stored_tmm <- read_stored(assay, "tmm_factors", row_names = FALSE)
  if (!identical(as.character(stored_tmm$sample_id), samples)) {
    stop(assay, ": the samples are not those of the stored reference, in order.")
  }

  y <- suppressMessages(DGEList(counts, remove.zeros = TRUE))
  y <- run_step(assay, "TMM factors", calcNormFactors(y, method = "TMM"))
  effective_lib_size <- y$samples$lib.size * y$samples$norm.factors
  add_summary(assay, "n_genes_after_remove_zeros", nrow(y))

  nf_diff <- max_rel(y$samples$norm.factors, stored_tmm$norm_factors)
  lib_diff <- max_rel(effective_lib_size, stored_tmm$effective_lib_size)
  add_summary(assay, "norm_factors_max_rel_diff", nf_diff)
  add_summary(assay, "effective_lib_size_max_rel_diff", lib_diff)
  if (!(nf_diff <= tol_tmm && lib_diff <= tol_tmm)) {
    stop(assay, ": the normalisation factors or effective library sizes are not those of the ",
         "stored reference (largest relative differences ", format(nf_diff, digits = 3), " and ",
         format(lib_diff, digits = 3), "). The inputs are not the reference's.")
  }

  # -- The formula --
  changes <- formula_changes(formula, data)
  if (length(changes) > 0) {
    stop(assay, ": dreamlet would have changed the formula: ", paste(changes, collapse = "; "),
         ". This script does not rebuild that change.")
  }

  # -- The gene filter --
  keep <- suppressWarnings(filterByExpr(y, min.count = min_count, min.prop = min_prop,
                                        min.total.count = min_total_count))
  kept_genes <- rownames(y)[keep]
  stored_mask <- read_stored(assay, "filter_mask", row_names = FALSE)
  stored_keep <- toupper(as.character(stored_mask$keep)) == "TRUE"
  stored_genes <- as.character(stored_mask$gene)[stored_keep]
  not_kept <- setdiff(stored_genes, kept_genes)
  if (length(not_kept) > 0) {
    stop(assay, ": ", length(not_kept), " gene(s) the stored reference returned do not pass ",
         "the gene filter here, for example ", paste(head(not_kept, 5), collapse = ", "), ".")
  }
  add_summary(assay, "n_genes_kept_by_filter", length(kept_genes))
  add_summary(assay, "n_genes_stored_reference", length(stored_genes))

  # -- The weights --
  prec_weights <- matrix(1, nrow = length(kept_genes), ncol = length(samples),
                         dimnames = list(kept_genes, samples))
  v <- run_step(assay, "voomWithDreamWeights", voomWithDreamWeights(
    y[keep, ], formula, data,
    weights = prec_weights,
    rescaleWeightsAfter = FALSE,
    BPPARAM = param,
    save.plot = TRUE,
    quiet = TRUE,
    span = span,
    hideErrorsInBackend = TRUE
  ))
  returned <- rownames(v$E)
  w <- v$weights
  if (is.null(returned) || length(dim(w)) != 2 || nrow(w) != length(returned) ||
      ncol(w) != length(samples)) {
    stop(assay, ": voomWithDreamWeights returned weights of shape ",
         paste(dim(w), collapse = " x "), " for ", length(returned), " genes.")
  }
  if (!identical(colnames(v$E), samples)) {
    stop(assay, ": the samples of the result are not those of the counts, in order.")
  }
  dimnames(w) <- list(returned, samples)
  add_summary(assay, "n_genes_returned", length(returned))
  add_summary(assay, "n_genes_failed_first_fit", length(kept_genes) - length(returned))
  add_summary(assay, "n_returned_not_in_stored", length(setdiff(returned, stored_genes)))
  add_summary(assay, "n_stored_not_returned", length(setdiff(stored_genes, returned)))
  add_summary(assay, "max_weight", max(w))
  add_summary(assay, "min_weight", min(w))

  write.csv(data.frame(
    gene = rownames(y),
    kept_by_filter = keep,
    returned_by_voom = rownames(y) %in% returned,
    in_stored_reference = rownames(y) %in% stored_genes,
    stringsAsFactors = FALSE
  ), out("genes"), row.names = FALSE)
  write.csv(matrix17(w, "gene"), out("weights"), row.names = FALSE)

  # -- The log2 CPM against the stored reference: they depend on edgeR alone --
  stored_log2cpm <- read_stored(assay, "log2cpm")
  common <- intersect(returned, rownames(stored_log2cpm))
  if (!identical(colnames(stored_log2cpm), samples)) {
    stop(assay, ": the samples of the stored log2 CPM are not those of the counts, in order.")
  }
  log2cpm_diff <- if (length(common) > 0) {
    max(abs(v$E[common, , drop = FALSE] - stored_log2cpm[common, , drop = FALSE]))
  } else NA_real_
  add_summary(assay, "log2cpm_max_abs_diff_vs_stored", log2cpm_diff)
  if (is.na(log2cpm_diff) || log2cpm_diff > tol_log2cpm) {
    stop(assay, ": the log2 CPM are not those of the stored reference (largest difference ",
         format(log2cpm_diff, digits = 3), " on ", length(common), " genes in both).")
  }

  # -- R against itself: these weights against the stored ones (reported) --
  stored_weights <- read_stored(assay, "voom_weights")
  if (!identical(colnames(stored_weights), samples)) {
    stop(assay, ": the samples of the stored weights are not those of the counts, in order.")
  }
  a <- w[common, , drop = FALSE]
  b <- stored_weights[common, , drop = FALSE]
  abs_diff <- abs(a - b)
  rel_diff <- abs_diff / pmax(abs(b), .Machine$double.xmin)
  per_gene_rel <- if (length(common) > 0) apply(rel_diff, 1, max) else numeric(0)
  write.csv(data.frame(
    gene = common,
    max_abs_diff = num17(if (length(common) > 0) apply(abs_diff, 1, max) else numeric(0)),
    max_rel_diff = num17(per_gene_rel),
    stringsAsFactors = FALSE
  ), out("weights_vs_stored"), row.names = FALSE)
  add_summary(assay, "n_genes_compared_with_stored", length(common))
  add_summary(assay, "weights_max_abs_diff_vs_stored", if (length(common)) max(abs_diff) else NA_real_)
  add_summary(assay, "weights_max_rel_diff_vs_stored", if (length(common)) max(rel_diff) else NA_real_)
  add_summary(assay, "weights_median_rel_diff_vs_stored",
              if (length(common)) stats::median(rel_diff) else NA_real_)
  add_summary(assay, paste0("n_genes_rel_diff_above_", format(threshold_reported)),
              sum(per_gene_rel > threshold_reported))
  cat("  against the stored weights: ", length(common), " genes, largest relative difference ",
      format(if (length(common)) max(rel_diff) else NA_real_, digits = 3), ", ",
      sum(per_gene_rel > threshold_reported), " genes above ", format(threshold_reported),
      "\n", sep = "")

  # -- The trend, as saved --
  xy <- v$voom.xy
  line <- v$voom.line
  if (is.null(xy) || is.null(line)) {
    stop(assay, ": voomWithDreamWeights did not save the trend.")
  }
  xy_genes <- if (is.null(names(xy$x))) rep(NA_character_, length(xy$x)) else names(xy$x)
  write.csv(data.frame(
    position = seq_along(xy$x), gene = xy_genes, x = num17(xy$x), y = num17(xy$y),
    stringsAsFactors = FALSE
  ), out("voom_xy"), row.names = FALSE)
  write.csv(data.frame(
    position = seq_along(line$x), x = num17(line$x), y = num17(line$y),
    stringsAsFactors = FALSE
  ), out("voom_line"), row.names = FALSE)
  add_summary(assay, "n_voom_xy", length(xy$x))
  add_summary(assay, "n_voom_xy_missing", sum(is.na(xy$x) | is.na(xy$y)))
  add_summary(assay, "n_voom_line", length(line$x))
  add_summary(assay, "mean_log2_effective_lib_size_plus_1", mean(log2(effective_lib_size + 1)))

  # -- The first fits made again, on every gene voomWithDreamWeights was given --
  # The response as voomWithDreamWeights makes it, for every gene kept, so
  # that the genes that fail here can be compared with those that failed there.
  # variancePartition turns warnings into errors while it fits, so a gene
  # whose fit warns is one that failed.
  counts_aug <- variancePartition::augmentPriorCount(y$counts[keep, , drop = FALSE],
                                                    effective_lib_size, prior_count, FALSE)
  E_all <- t(log2(t(counts_aug) / (effective_lib_size + 1) * 1e6))
  response_diff <- max(abs(E_all[returned, , drop = FALSE] - v$E))
  add_summary(assay, "response_max_abs_diff_vs_voom", response_diff)
  if (!(response_diff <= 1e-12)) {
    stop(assay, ": the response made here is not the one voomWithDreamWeights fitted ",
         "(largest difference ", format(response_diff, digits = 3), ").")
  }
  unit_weights <- matrix(1, nrow = nrow(E_all), ncol = ncol(E_all), dimnames = dimnames(E_all))
  fits <- run_step(assay, "fitVarPartModel, first fits again", fitVarPartModel(
    new("EList", list(E = E_all, weights = unit_weights)), formula, data,
    rescaleWeights = TRUE,
    quiet = TRUE,
    hideErrorsInBackend = TRUE,
    fxn = first_fit_summary,
    BPPARAM = param
  ))
  if (!identical(names(fits), returned)) {
    stop(assay, ": the first fits made again succeed on other genes than voomWithDreamWeights' (",
         length(fits), " against ", length(returned), ").")
  }

  sd_again <- vapply(fits, function(x) x$sd, numeric(1))
  amean_again <- vapply(fits, function(x) x$Amean, numeric(1))
  fitted <- do.call(rbind, lapply(fits, function(x) x$fitted.values))
  dimnames(fitted) <- list(returned, samples)

  write.csv(data.frame(
    gene = returned,
    amean = num17(amean_again),
    sigma = num17(sd_again),
    theta_donor_id = num17(vapply(fits, theta_of, numeric(1), grouping = "donor_id")),
    theta_Processing_Cohort = num17(vapply(fits, theta_of, numeric(1),
                                           grouping = "Processing_Cohort")),
    is_singular = vapply(fits, function(x) isTRUE(x$is_singular), logical(1)),
    is_reml = vapply(fits, function(x) isTRUE(x$is_reml), logical(1)),
    convergence_message = vapply(fits, function(x) x$convergence, character(1)),
    stringsAsFactors = FALSE
  ), out("first_fit"), row.names = FALSE)
  write.csv(matrix17(fitted, "gene"), out("fitted"), row.names = FALSE)
  add_summary(assay, "n_singular_first_fits", sum(vapply(fits, function(x) isTRUE(x$is_singular), logical(1))))
  add_summary(assay, "n_reml_first_fits", sum(vapply(fits, function(x) isTRUE(x$is_reml), logical(1))))
  add_summary(assay, "n_first_fits_with_convergence_message",
              sum(vapply(fits, function(x) nzchar(x$convergence), logical(1))))

  # The fits made again must give back the saved points of the trend, and the
  # saved line, read off at their fitted values, the weights.
  ok <- TRUE
  if (length(xy$x) != length(returned)) {
    cat("  the trend has ", length(xy$x), " points for ", length(returned), " genes\n", sep = "")
    sx_diff <- NA_real_
    sy_diff <- NA_real_
    ok <- FALSE
  } else {
    sx_again <- amean_again + mean(log2(effective_lib_size + 1)) - log2(1e6)
    sy_again <- sqrt(sd_again)
    sx_diff <- max_rel(sx_again, unname(xy$x))
    sy_diff <- max_rel(sy_again, unname(xy$y))
  }
  trend <- approxfun(line, rule = 2)
  fitted_logcount <- log2(1e-6 * t(t(2^fitted) * (effective_lib_size + 1)))
  w_again <- 1 / trend(fitted_logcount)^4
  dim(w_again) <- dim(fitted_logcount)
  w_diff <- max_rel(w_again, w)
  add_summary(assay, "refit_trend_x_max_rel_diff", sx_diff)
  add_summary(assay, "refit_trend_y_max_rel_diff", sy_diff)
  add_summary(assay, "rebuilt_weights_max_rel_diff", w_diff)
  ok <- ok && isTRUE(sx_diff <= tol_refit) && isTRUE(sy_diff <= tol_refit) &&
    isTRUE(w_diff <= tol_refit)
  add_summary(assay, "refit_reproduces_weights", ok)
  reproduced[[assay]] <- ok
  cat("  first fits made again: trend points ", format(sx_diff, digits = 3), " and ",
      format(sy_diff, digits = 3), ", weights rebuilt ", format(w_diff, digits = 3),
      if (ok) " (reproduced)" else " (NOT REPRODUCED)", "\n", sep = "")
}

# ---------------------------------------------------------------------------
# Write what covers every assay
# ---------------------------------------------------------------------------

summary_df <- do.call(rbind, summary_rows)
write.csv(summary_df, file.path(out_dir, "voom_trend_summary.csv"), row.names = FALSE)

conditions <- if (length(condition_rows) > 0) {
  do.call(rbind, condition_rows)
} else {
  data.frame(assay = character(0), step = character(0), message = character(0),
             stringsAsFactors = FALSE)
}
write.csv(conditions, file.path(out_dir, "voom_trend_conditions.csv"), row.names = FALSE)

package_version <- function(name) as.character(packageVersion(name))
provenance <- data.frame(
  key = c("variancepartition_version", "lme4_version", "edger_version", "limma_version",
          "matrix_version", "reformulas_version", "biocparallel_version", "r_version",
          "platform", "script", "environment_file",
          "stored_reference_versions", "formula", "assays", "min_cells", "min_count",
          "min_prop", "min_total_count", "span", "first_fit_estimator",
          "tol_tmm", "tol_log2cpm", "tol_refit",
          paste0("md5_", names(input_md5))),
  value = c(
    found_vp, found_lme4, package_version("edgeR"), package_version("limma"),
    package_version("Matrix"), package_version("reformulas"), package_version("BiocParallel"),
    paste(R.version$major, R.version$minor, sep = "."), R.version$platform,
    "validation/R/voom_trend_perez2022.R", "envs/r_reference_0_2_0.yml",
    "dreamlet 1.8.0, variancePartition 1.40.0, lme4 1.1-38, edgeR 4.8.0",
    paste(deparse(formula), collapse = " "), paste(assays, collapse = ";"),
    min_cells, min_count, min_prop, min_total_count, span, "ML",
    tol_tmm, tol_log2cpm, tol_refit,
    unname(input_md5)
  ),
  stringsAsFactors = FALSE
)
write.csv(provenance, file.path(out_dir, "voom_trend_provenance.csv"), row.names = FALSE)

# sessionInfo(), with the environment's own folder replaced by a placeholder so
# that no path from the machine that ran this is written.
session_lines <- capture.output(sessionInfo())
env_prefix <- Sys.getenv("CONDA_PREFIX")
if (nzchar(env_prefix)) {
  session_lines <- gsub(env_prefix, "<environment>", session_lines, fixed = TRUE)
}
writeLines(session_lines, file.path(out_dir, "voom_trend_session_info.txt"))

cat("\nWrote ", 7 * length(assays) + 4, " files to ", out_dir, "\n", sep = "")
if (!all(reproduced)) {
  stop("The first fits made again did not reproduce the weights of: ",
       paste(names(reproduced)[!reproduced], collapse = ", "),
       ". Their fitted values are not those behind the weights; see voom_trend_summary.csv.")
}
