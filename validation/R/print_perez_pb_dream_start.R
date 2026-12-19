# The theta from which dream starts every gene of the Perez 2022 plasmablast
# assay.
#
# dream does not start each gene's fit from lme4's default. It fits the model
# once to a made-up response, the normal quantiles qnorm(1:n / (n + 1)) in the
# order of the samples, with unit weights, and then fits every gene by
# refit() of that object. refit() starts the optimiser at the theta the object
# holds. So every gene starts from one common theta, which this script prints.
# (Read in variancePartition, R/fitMixedModel.R, run_lmm() and
# run_lmm_on_gene(), and in lme4, R/lmer.R, refit.merMod().)
#
# The script makes that initial fit twice: by the same steps written out
# (lmer, then refit, with variancePartition's control), and, where the
# installed variancePartition still has the internal function, by calling
# variancePartition:::run_lmm_on_gene() itself. The two are compared.
#
# Inputs
#   PB_ref_log2cpm.csv       for the samples and their order, which is the
#                            order dreamlet gave dream
#   PB_sample_metadata.csv   sample_id, sle, donor_id, Processing_Cohort;
#                            in validation/data/perez2022/pb_starts/
#
# Output
#   PB_dream_start.csv       one row for each way the fit was made: the theta
#                            of each random effect, sigma, the REML criterion
#
# Usage, from the root of the repository, in the 0.2.0 R environment:
#   Rscript validation/R/print_perez_pb_dream_start.R \
#       [--ref-dir=validation/data/perez2022/r_ref] \
#       [--metadata=validation/data/perez2022/pb_starts/PB_sample_metadata.csv] \
#       [--out=validation/data/perez2022/pb_starts]
#
# Written without R at hand: not run by its author.

suppressPackageStartupMessages({
  library(lme4)
  library(variancePartition)
})

# ── Arguments ──────────────────────────────────────────────────────────────

arg_value <- function(name, default) {
  args <- commandArgs(trailingOnly = TRUE)
  hit <- grep(paste0("^--", name, "="), args, value = TRUE)
  if (length(hit) == 0) {
    return(default)
  }
  sub(paste0("^--", name, "="), "", hit[length(hit)])
}

ref_dir <- arg_value("ref-dir", file.path("validation", "data", "perez2022", "r_ref"))
metadata_path <- arg_value(
  "metadata",
  file.path("validation", "data", "perez2022", "pb_starts", "PB_sample_metadata.csv")
)
out_dir <- arg_value("out", file.path("validation", "data", "perez2022", "pb_starts"))

logcpm_path <- file.path(ref_dir, "PB_ref_log2cpm.csv")
for (path in c(logcpm_path, metadata_path)) {
  if (!file.exists(path)) {
    stop("Not found: ", path, call. = FALSE)
  }
}

# ── The samples, in dream's order ──────────────────────────────────────────

header <- read.csv(logcpm_path, nrows = 1, check.names = FALSE, row.names = 1)
samples <- colnames(header)

metadata <- read.csv(metadata_path, check.names = FALSE, stringsAsFactors = FALSE,
                     colClasses = c(donor_id = "character"))
needed <- c("sample_id", "sle", "donor_id", "Processing_Cohort")
missing <- setdiff(needed, colnames(metadata))
if (length(missing) > 0) {
  stop("The metadata has no column(s): ", paste(missing, collapse = ", "), call. = FALSE)
}
metadata <- unique(metadata[, needed])
if (anyDuplicated(metadata$sample_id) > 0) {
  stop("A sample has more than one row in the metadata.", call. = FALSE)
}
absent <- setdiff(samples, metadata$sample_id)
if (length(absent) > 0) {
  stop(length(absent), " sample(s) of the log2 CPM file are not in the metadata, e.g. ",
       absent[1], call. = FALSE)
}
data <- metadata[match(samples, metadata$sample_id), ]
rownames(data) <- data$sample_id
if (anyNA(data)) {
  stop("The metadata of the assay's samples has a missing value.", call. = FALSE)
}
data$sle <- as.numeric(data$sle)
data$donor_id <- factor(data$donor_id)
data$Processing_Cohort <- factor(data$Processing_Cohort)

n <- nrow(data)
cat("Samples:", n, "\n")
cat("Levels: donor_id", nlevels(data$donor_id),
    "; Processing_Cohort", nlevels(data$Processing_Cohort), "\n")

# ── The initial fit, written out ───────────────────────────────────────────

formula <- ~ sle + (1 | donor_id) + (1 | Processing_Cohort)
control <- variancePartition:::vpcontrol

values <- qnorm(seq(n) / (n + 1))

describe <- function(fit, how) {
  theta <- getME(fit, "theta")
  out <- data.frame(how = how, stringsAsFactors = FALSE)
  for (name in names(theta)) {
    out[[paste0("theta_", sub("\\.\\(Intercept\\)$", "", name))]] <- unname(theta[name])
  }
  out$sigma <- sigma(fit)
  out$reml_criterion <- as.numeric(REMLcrit(fit))
  out$optimizer <- fit@optinfo$optimizer
  out$n_evaluations <- as.integer(fit@optinfo$feval)[1]
  out
}

fit_by_hand <- function() {
  local <- data
  local$y.local <- values
  local$w.local <- rep(1, n)
  local$w.local <- local$w.local / mean(local$w.local)
  form.local <- update(formula, y.local ~ .)
  first <- lmer(form.local, local, weights = w.local, control = control,
                na.action = stats::na.exclude, REML = TRUE)
  second <- refit(first, control = control)
  list(first = first, second = second)
}

rows <- list()
messages <- character(0)
by_hand <- withCallingHandlers(
  fit_by_hand(),
  warning = function(w) {
    messages <<- c(messages, conditionMessage(w))
    invokeRestart("muffleWarning")
  },
  message = function(m) {
    messages <<- c(messages, conditionMessage(m))
    invokeRestart("muffleMessage")
  }
)
rows[[1]] <- describe(by_hand$first, "by hand: lmer")
rows[[2]] <- describe(by_hand$second, "by hand: lmer then refit (dream's start)")

# ── The initial fit, by variancePartition's own function ───────────────────

internal <- tryCatch(
  {
    run_on_gene <- get("run_lmm_on_gene", envir = asNamespace("variancePartition"))
    obj <- list(E = matrix(values, nrow = 1), weights = matrix(1, nrow = 1, ncol = n))
    run_on_gene(obj, formula, data,
                control = control, na.action = stats::na.exclude, REML = TRUE,
                fxn = identity)
  },
  error = function(e) {
    cat("\nvariancePartition:::run_lmm_on_gene could not be called as written here:\n  ",
        conditionMessage(e), "\nThe fit by hand is what is reported.\n")
    NULL
  },
  warning = function(w) {
    cat("\nvariancePartition:::run_lmm_on_gene gave a warning:\n  ",
        conditionMessage(w), "\nThe fit by hand is what is reported.\n")
    NULL
  }
)
if (!is.null(internal) && is(internal, "merMod")) {
  rows[[3]] <- describe(internal, "variancePartition:::run_lmm_on_gene")
}

# ── Report ─────────────────────────────────────────────────────────────────

all_columns <- unique(unlist(lapply(rows, colnames)))
table <- do.call(rbind, lapply(rows, function(r) {
  r[setdiff(all_columns, colnames(r))] <- NA
  r[, all_columns]
}))

cat("\nOrder of the random effects in lme4:",
    paste(names(getME(by_hand$second, "cnms")), collapse = ", "), "\n\n")
print(table, digits = 15, row.names = FALSE)

if (length(messages) > 0) {
  cat("\nWarnings and messages of the fit by hand:\n")
  for (m in unique(messages)) cat("  ", m, "\n")
}

theta_columns <- grep("^theta_", colnames(table), value = TRUE)
if (nrow(table) == 3) {
  gap <- max(abs(as.numeric(table[2, theta_columns]) - as.numeric(table[3, theta_columns])))
  cat("\nLargest difference in theta between the fit by hand and variancePartition's own:",
      format(gap, digits = 3), "\n")
}

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
out_path <- file.path(out_dir, "PB_dream_start.csv")
write.csv(table, out_path, row.names = FALSE)
cat("\nWritten:", out_path, "\n")

cat("\nvariancePartition", as.character(packageVersion("variancePartition")),
    "; lme4", as.character(packageVersion("lme4")),
    ";", R.version.string, "\n")
