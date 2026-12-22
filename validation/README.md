# Validation

Real-data validation of dreampy against R dreamlet. Reproduces the full pipeline — pseudobulk aggregation through eBayes — on two published datasets and compares every intermediate quantity against R reference outputs.

For the synthetic test suite (CI, no external data), see `tests/`.

## Datasets

**Wells et al. 2025** — T cell subset from the Immune Aging study. 13 T cell types, ~135 pseudobulk samples (donor × tissue), formula `~ age_groups + (1|donor_id) + (1|tissue_abbrev)`. Primary cross-language validation dataset.

**Perez et al. 2022** — SLE lupus (GSE174188). 10 immune cell types, ~336 pseudobulk samples, 261 donors, formula `~ sle + (1|donor_id) + (1|Processing_Cohort)`. Scaling validation and biological reanalysis. Includes ImmVar sensitivity analysis.

## Directory Structure

```
validation/
├── data/
│   ├── perez2022/
│   │   ├── r_ref/          # R reference CSVs (gitignored)
│   │   ├── v0_1_2/         # stored outputs of 0.1.2; never written to
│   │   ├── v0_2_0/         # outputs of 0.2.0
│   │   ├── comparisons/    # reports of compare_runs.py, one folder for each pair of runs
│   │   ├── pb_at_r_inputs/ # the plasmablast probes (see "The Perez plasmablast assay")
│   │   ├── pb_starts/
│   │   ├── pdc_at_r_inputs/  prolif_at_r_inputs/  hessian_counts/   # gitignored (see below)
│   │   └── timing/
│   ├── wells2025/
│   │   ├── r_ref/  v0_1_2/  v0_2_0/  comparisons/  timing/
│   │   └── cd4_treg/       # the cd4_treg validation: inputs/, r_ref/, v0_2_0/,
│   │                       # comparisons/; any other folder is a development run (gitignored)
│   └── simulation/
│       ├── weight_bank/              # empirical weights from the tutorial dataset
│       └── reml_variance_fractions/  # the REML and ML simulation (see below)
├── python/
│   ├── preprocess_perez2022.py
│   ├── preprocess_wells2025.py
│   ├── validate_perez2022.py
│   ├── validate_wells2025.py
│   ├── compare_runs.py
│   ├── run_folders.py      # the check every validation script makes before it writes
│   ├── export_cd4_treg_inputs.py
│   ├── validate_cd4_treg.py
│   ├── sensitivity_perez2022.py
│   ├── satterthwaite_sensitivity.py
│   ├── probe_perez_pb_at_r_inputs.py
│   ├── probe_perez_pb_starts.py
│   ├── count_hessian_eigenvalues.py
│   ├── build_tutorial_weight_bank.py
│   ├── simulate_reml_variance_fractions.py
│   └── limma_contrast_approximation.py
├── R/
│   ├── reference_perez2022.R
│   ├── reference_wells2025.R
│   ├── reference_cd4_treg.R
│   └── print_perez_pb_dream_start.R
├── sh/
│   ├── download_perez2022.sh
│   └── download_wells2025.sh
└── README.md
```

The h5ad downloads, the R reference CSVs of Perez, and the per-gene outputs of a run are gitignored; the scripts regenerate them from the public data sources. What is committed under `data/`: each run's validation metrics, fit status summary and run information; the comparison reports; the timing files; and the whole of `wells2025/cd4_treg/`, which needs nothing else to run.

A run writes into a folder of its own. `v0_1_2/` holds the stored outputs of 0.1.2 and is never written to; `v0_2_0/` holds those of 0.2.0. See "Output folders and the guard" below.

**Sample names.** From 0.2.0, `aggregate_pseudobulk` names a pseudobulk sample by its groupby values joined with `:`, for example `cd4_treg:582C:spl`. R names the same sample `582C_spl`. The validation scripts convert the first to the second.

## Output folders and the guard

Each validation script writes into one output folder, and checks it before it writes anything, timing files included. The check is `validation/python/run_folders.py`, shared by the three scripts; its tests are in `tests/tooling/` and need none of the scientific packages (`pytest tests/tooling`).

| Script | Output folder, set by | Default | Switch |
|---|---|---|---|
| `validate_wells2025.py` | `WELLS2025_OUT` | `data/wells2025/<config>/`: `baseline_check`, `proposed` or `two_start`, with `reml_weights/` inside when the weights are fitted by REML | `WELLS2025_OVERWRITE` |
| `validate_perez2022.py` | `PEREZ2022_OUT` | `data/perez2022/<config>/`, as for Wells | `PEREZ2022_OVERWRITE` |
| `validate_cd4_treg.py` | `CD4_TREG_OUT` | `data/wells2025/cd4_treg/v<installed version>/` (see Step 6) | `CD4_TREG_OVERWRITE` |

An empty `*_OUT`, or an empty `WELLS2025_REF` or `PEREZ2022_REF`, is taken as unset, not as the current folder.

**The stored outputs of a release.** A folder named `v` and three numbers joined by underscores, such as `v0_2_0`, holds the outputs of a release once it exists and holds anything (a hidden file or an empty folder counts). A run refuses such a folder as its output folder, and any folder inside one, below the dataset's data folder. A new or empty release folder is written to, so a release's folder is made by its first run. To write into a release's folder that holds outputs, set the script's switch to `1`:

```bash
WELLS2025_OVERWRITE=1 WELLS2025_OUT=validation/data/wells2025/v0_2_1 \
    pytest validation/python/validate_wells2025.py -v
```

The switch is off when unset or empty, and on at `1`. Any other value, `true` or `0` included, stops the run with an error that names the variable, whatever the folder.

**Never written, whatever the switch.** The dataset's data folder itself, and the folders a script names as refused, with anything inside them: for Wells and Perez, `v0_1_2/`, `r_ref/` and `timing/`; for cd4_treg, its `inputs/` and `r_ref/` and the R references of Wells 2025.

Paths are compared once symbolic links are followed, so a link to a stored folder is refused like the folder. The check creates, changes and removes nothing. Not handled: a run interrupted after it began writing into a new release folder leaves a folder that holds outputs, which the next run refuses; the switch is the way out. Nothing stops a folder being written into by hand.

## Prerequisites

**Python:** dreampy installed with its dependencies. The scripts read `.h5ad` files with anndata, one of them.

**R:** dreamlet, variancePartition, SingleCellExperiment, edgeR, limma, lme4, zellkonverter, BiocParallel.

## Workflow

Run all commands from the repository root.

### Step 1: Download data

```bash
bash validation/sh/download_wells2025.sh
bash validation/sh/download_perez2022.sh
```

Downloads h5ad files from CellxGene into `validation/data/{dataset}/`. Skips if file already exists. Verifies SHA256 checksum after download.

### Step 2: Preprocess

```bash
python validation/python/preprocess_wells2025.py
python validation/python/preprocess_perez2022.py
```

Loads raw counts from the `.raw` slot, applies gene filtering (11 categories of technical artifacts + protein-coding whitelist), encodes derived covariates, and writes a filtered h5ad consumed by both R and Python pipelines. This ensures both languages start from identical gene-filtered input.

Preprocessing reports are printed to stdout. To save:

```bash
python validation/python/preprocess_wells2025.py > validation/python/wells2025_preprocess_report.txt
python validation/python/preprocess_perez2022.py > validation/python/perez2022_preprocess_report.txt
```

### Step 3: Generate R references

```bash
Rscript validation/R/reference_wells2025.R
Rscript validation/R/reference_perez2022.R
```

Loads the filtered h5ad, pseudobulks via `aggregateToPseudoBulk`, runs `processAssays` + `dreamlet` with Satterthwaite df, and exports per-assay CSVs with all intermediate quantities (TMM factors, filter masks, log2CPM, voom weights, coefficients, variance components, Satterthwaite df, eBayes outputs). Uses all available cores.

### Step 4: Run Python validation

```bash
pytest validation/python/validate_wells2025.py -v
pytest validation/python/validate_perez2022.py -v
```

Runs the full dreampy pipeline on the same filtered input and compares against the R reference CSVs at every stage. Produces a validation metrics CSV (`{dataset}_validation_metrics.csv`) and a timing file.

Results of 0.2.0, from the metrics files in `v0_2_0/` (runs of 15 Dec 2026; a re-run on 16 Dec, after the sample names changed, gave identical values):
- Wells: of the 253 comparisons with R that have a pass/fail gate, 236 pass and 17 fail, in four assays: cd8_mait (8), cd4_temra (4), cd8_cm (3) and cd8_temra (2).
- Perez: nine assays are gated. Of their 177 comparisons, 171 pass and 6 fail: 3 in Prolif and 3 in pDC, each a near miss in the degrees of freedom or in what follows from them. Four of the six come down to one gene in each assay: see "The failing gates of pDC and Prolif" below. The tenth assay, the plasmablasts (PB), is **reported and not gated**: see "The Perez plasmablast assay" below.

Against 0.1.2 no gate changes state in either dataset.

A run's test total includes checks that are not comparisons with R, and the tests of a reported assay end as skipped. The gated comparisons are the ones to read; each run writes them to its validation metrics CSV, with a column `gated`.

Two runs are compared with `validation/python/compare_runs.py`, which writes a report into `data/{dataset}/comparisons/`. It counts gated comparisons and lists reported ones apart. See "Comparing two runs" below.

### Step 5 (Perez only): ImmVar sensitivity analysis

```bash
python validation/python/sensitivity_perez2022.py
```

Re-runs the full dreampy pipeline excluding the 50 ImmVar control donors, then computes per-celltype concordance metrics (logFC correlation, t-stat correlation, Jaccard overlap of FDR < 0.05 gene sets) against the full-cohort results from Step 4. Produces `sensitivity_concordance_report.csv`.

### Step 6 (Wells only): the cd4_treg validation

```bash
python validation/python/export_cd4_treg_inputs.py     # needs the filtered h5ad; its outputs are committed
Rscript validation/R/reference_cd4_treg.R --workers=4  # needs R; its outputs are committed
CD4_TREG_OUT=validation/data/wells2025/cd4_treg/dev \
    pytest validation/python/validate_cd4_treg.py -v -s   # needs only the repository
```

The run writes by default into `cd4_treg/v<version>/`, the version being that of the installed dreampy: `v0_2_1/` for 0.2.1. That folder is the one committed for a release. Between releases the installed version is still that of the last release, whose folder holds its outputs and is refused (see "Output folders and the guard"), and a development version such as 0.2.1.dev0 names no folder at all. So a development run sets `CD4_TREG_OUT`, as above; `dev/` is not tracked. `CD4_TREG_JOBS` sets the number of worker processes for the fits (default: all).

Three things the two main validations do not cover, on the cd4_treg assay of Wells 2025 (135 samples, 24 donors, 10 tissues), each against an R reference made by calling `dream` directly:

- **Contrasts:** `~ 0 + tissue_age + (1|donor_id)`, eleven contrasts, old against young in each tissue and their average, on all 8,139 genes.
- **Residuals:** `~ sex + age_groups + (1|donor_id) + (1|tissue_abbrev)`, on 500 genes.
- **Kenward-Roger degrees of freedom,** forced, on both models, on the same 500 genes.

The comparison has two layers. Layer A gives dreampy R's own log2 CPM and weights and holds every quantity to 1e-4. Layer B starts from the counts and uses the gates of `validate_wells2025.py`. Result with 0.2.0: 151 passed, 4 skipped by design; no gene differs from R in boundary status or in leaving Kenward-Roger.

## Comparing two runs

```bash
python validation/python/compare_runs.py --dataset wells2025 --a v0_2_0 --b proposed
python validation/python/compare_runs.py --dataset perez2022 --a proposed/reml_weights --b two_start/reml_weights
python validation/python/compare_runs.py --dataset cd4_treg --a v0_2_0 --b dev
```

`--a` and `--b` are folder names under the dataset's folder, or paths. `--dataset cd4_treg` names `data/wells2025/cd4_treg/`. The report goes to `<dataset folder>/comparisons/<A>_vs_<B>/` unless `--out` names another folder, which may not be inside either run; `--alpha` sets the threshold for crossings (default 0.05). The tool runs no model and judges nothing: it reports what differs.

The report folder holds `report.md`, `gates.csv` (every gate of either run, side by side, and which change state), `differences.csv` (one row per unit, file and column), `status_changes.csv`, `significance_changes.csv` and `priors.csv`.

The wall-clock time of each side is that run's own, from the `seconds` of its `run_info.json`: preprocessing, model fitting, total and each assay's fitting for Wells and Perez, each layer and their total for cd4_treg, with B's over A's. It is never taken from `timing/`, where every run of a configuration has the same label. A run without those seconds, such as `v0_1_2/`, shows its times as not recorded.

**Units.** For Wells and Perez a unit is an assay. For cd4_treg it is a layer and a run of the comparison, such as `layer_a/sex_age_satterthwaite`, and the tables have a column `unit` where those of a dataset have `assay`. For cd4_treg:

- Every quantity of the fit table is compared, named `quantity[column]`, and every number of the gene table. The weights of a model are compared once, with layer B's Satterthwaite run of that model, and the residuals with the Satterthwaite run of `sex_age` in each layer.
- A gene's status is success, boundary, failed or `low_df`.
- A gene crosses the threshold on its raw p-value, except in `layer_b/tissue_age_satterthwaite`, the run that fits every gene that passes the filter (8,139), where it crosses on its Benjamini-Hochberg adjusted p-value, within its column, over the genes with a finite p-value. The column `tested_on` says which, and `significance_changes.csv` has the same columns in every unit.
- The prior of each run is read from `cd4_treg_py_priors.csv`, and the time from the `seconds` of `run_info.json`. The committed `v0_2_0/` has neither, nor the weights and residuals, which 0.2.1 added: the report lists such files as absent from that run, and shows its priors and times as not recorded. A file absent from one run is not an error.

**Refused,** with exit status 2: a dataset or run folder not found; A and B the same folder, links followed; a folder that is not a run of the dataset's layout, a run of Wells or Perez given as cd4_treg or the reverse included; no unit with outputs in both runs. Otherwise the exit status is 0, whether or not the runs agree.

## The Perez plasmablast assay

The plasmablast assay (PB) is run and compared with R like the others, and **its comparisons are reported, not gated.** The tests that make them end as skipped, with what each found; its rows of the metrics file have `gated` false; and a summary is written to `perez2022_reported_PB.csv`: counts by status, agreement with R on the genes both report and on the non-collapsed ones among them, the prior, and the genes significant for `sle`. Its other tests (shapes, the inputs against R, the check that the genes dreampy sets aside are genes R drops) are asserted as for any assay.

**Why.** The assay has 11 samples of 10 donors, and two random effects. One donor is the only within-donor comparison, so a donor effect can absorb nearly all the variation: the REML criterion has more than one basin, and for some genes it has no minimum and only falls as the variance ratio grows. This is a property of the design. It was looked into on 16 Dec 2026 with three diagnostic scripts:

```bash
python validation/python/probe_perez_pb_at_r_inputs.py   # dreampy on R's own log2 CPM and weights
Rscript validation/R/print_perez_pb_dream_start.R
python validation/python/probe_perez_pb_starts.py        # where a fit ends, by where it starts
```

They need the R reference CSVs of PB. The second also needs a table of the assay's samples (`sample_id`, `sle`, `donor_id`, `Processing_Cohort`), which is committed as `validation/data/perez2022/pb_starts/PB_sample_metadata.csv`; the two Python scripts read the same columns from the cell table of the filtered h5ad, or from that file with `--metadata`. What they found:

- **The two programs minimise the same function.** At R's variance parameters, on R's arrays, dreampy's criterion gives back R's residual standard deviation and coefficients for all 794 genes R has.
- **At R's inputs, dreampy ends at R's point for 745 of the 794 genes,** and agrees with R there inside every gate tolerance.
- **The other genes end in a different basin.** In 25 dreampy's criterion is the lower, in 17 R's. In all of them dreampy has the variance on the donor and R on the cohort. The lower points are collapsed fits, at or below one residual degree of freedom.
- **R is not exempt.** It drops 231 of the 1,025 genes without a message, because their fits fell below one residual degree of freedom, and 44 of the fits it keeps are within 0.01 of that line.
- **Neither the weights nor the start is the cause.** The correlations with R are the same with R's weights as with dreampy's own. R starts every gene from one common point (the fit of a made-up response, which depends on the order of the samples); from that point dreampy reaches R's result in 2 of the 42 genes. Started at R's result, dreampy stays there: R's results are local optima. The two optimisers take different paths.

So the two programs give different, equally defensible answers for about 5% of this assay's genes, and a failed comparison there says nothing about either. `boundary_check="two_start"` brings dreampy to R's result in 15 of the 17 genes where R's criterion is lower; it is not the default.

Up to 0.1.2 dreampy removed the cohort random effect in this assay, which was a defect and is corrected in 0.2.0. A fit with fewer than one residual degree of freedom has the status `low_df` and is not reported, as dreamlet drops it.

## The failing gates of pDC and Prolif

Six gated comparisons of Perez fail, three in pDC (101 samples) and three in Prolif (134). They were looked into on 17 Dec 2026 by giving dreampy R's own log2 CPM and weights for those two assays, with the first plasmablast probe, which takes any assay:

```bash
python validation/python/probe_perez_pb_at_r_inputs.py --assay pDC
python validation/python/probe_perez_pb_at_r_inputs.py --assay Prolif
```

It needs the R reference CSVs of the assay, and writes into `data/perez2022/<assay>_at_r_inputs/`, which is gitignored. What it found:

- **Given R's inputs, dreampy is at R's point.** Of the 2,098 genes of pDC, 2,085 end at R's variance parameters, 12 at R's value of the criterion with other parameters, and for one dreampy's criterion is lower by 2e-6; of the 3,297 genes of Prolif, 3,269, 27 and one, lower by 1e-6. For no gene of either assay is R's criterion the lower.
- **Four of the six failures are one gene each.** The gates on the test and total degrees of freedom of the intercept in pDC fail on SNAP23, and those of `sle` in Prolif on LCMT1: with the gene left out, the correlation with R is 1.000000 in pDC and 0.999965 in Prolif. End to end the two programs put these genes at different variance components; given R's inputs, dreampy puts each where R does.
- **So the difference is made before the final fit, in the precision weights,** and not by the fit.

Where the weights part from R's was looked into on 22 Dec 2026, step by step, from R's log2 CPM (`R` makes its side with `validation/R/voom_trend_perez2022.R`, in the environment `envs/r_reference_0_2_0.yml`):

```bash
python validation/python/probe_perez2022_weights.py
```

- **The trend and its reading are R's** to rounding. The weights part at the first fits, the fits by maximum likelihood (ML) from which the trend is made: the two programs minimise the same criterion, and for some genes stop at different points of it.
- **In pDC and Prolif dreampy stops short of R's point in 2 and 4 first fits** (pDC: CMPK1 and SNAP23; Prolif: CD59, FBXO7, MECP2 and NFKBIZ). LCMT1 is not among them. R stops short in more (48 and 5); those do not change dreampy's fits and are not a defect of dreampy's.
- **The two failures on a share of the genes,** the t-statistics of the intercept in pDC and the p-values of `sle` in Prolif, pass when the final fit is given R's weights: 2.67% and 2.46% of the genes past the tolerance with dreampy's weights, 0.24% and 0% with R's.
- **How much of each failing gate the genes where dreampy stops short account for is not measured,** and nor is why LCMT1 differs.
- **This is a difference to be fixed:** the starting points of the first fits in `estimate_weights`. A fix moves numbers, so it is for 0.3.0, not for a patch release; until then these six comparisons fail as they did in 0.2.0.

## The count of Hessian eigenvalues

```bash
python validation/python/count_hessian_eigenvalues.py --dataset perez2022
python validation/python/count_hessian_eigenvalues.py --dataset wells2025
```

The Satterthwaite degrees of freedom need the inverse of a Hessian, which dreampy takes as lmerTest does, over the eigenvalues above 1e-8 only. Every fit records how many eigenvalues that leaves out. This script runs the validation pipeline and tallies those counts; it computes nothing itself and compares nothing with R. It needs the filtered h5ad of the dataset and writes into `data/<dataset>/hessian_counts/`, which is gitignored.

Run on 17 Dec 2026: in the 13 assays of Wells and the nine gated assays of Perez, 150,774 fitted features, the rule leaves out no eigenvalue of any feature. In the plasmablast assay it does so for 192 of 1,025 features: 191 with the status `low_df`, which report nothing, and one that is reported, BSG.

## REML and ML in the variance-explained table

`dp.variance_explained(fit)` reads the variance components of a fit as they are. `fit_models` fits by REML by default, and variancePartition's `fitExtractVarPartModel` by ML (`REML = FALSE`), so a table from a default fit is not variancePartition's. This simulation measures how far each estimator is from the truth, and how far apart they are.

```bash
python validation/python/build_tutorial_weight_bank.py --jobs -1
python validation/python/simulate_reml_variance_fractions.py --jobs -1
```

The first script makes a bank of real precision weights from the tutorial dataset (`data/tutorial/`), by the tutorial's own steps, one assay per cell type, and writes them to `data/simulation/weight_bank/`; the weights themselves are gitignored, and the manifest with their checksums and the provenance are committed. It needs anndata and scikit-misc. The second checks the bank against the manifest and writes to `data/simulation/reml_variance_fractions/`; its per-gene table, `genes.csv`, is gitignored, and the counts, the two summaries and `run_info.json` are committed. Both refuse a folder that already holds their outputs unless given `--overwrite`.

**The design.** 24 cells: n = 20, 50 or 150 samples, in donors of 5; 1 or 3 fixed-effect covariates, drawn from a standard normal once per cell; a random intercept for donor, or for donor and batch, with 4 batches and sample j of donor d in batch (d + j) mod 4; unweighted, or with the weights of a gene of the bank resampled to n and rescaled to mean 1. The truth: a fixed share of 0.2, divided equally between the covariates; donor 0.3, or donor 0.2 and batch 0.1; residual 0.5. Each cell has 100 genes, seed 11, fitted by REML and by ML with `ddf=None`. Each gene's true table is the table's own rule at the true parameters and the gene's weights, so that an error is the estimator's and not the design's. Each fit's criterion is checked against a search of its own: a grid, polished, and with two random intercepts a refit from two starts.

**Run on 22 Dec 2026**, once, in 154 s: 1,794 genes in the bank, from four cell types of 24 samples each. No fit failed or had fewer than one residual degree of freedom, and every fit was at the optimum, so each comparison below is over all 100 genes of a cell. A fit with a component at zero is kept: at n = 20 with two random intercepts, 45 to 54 of 100 REML fits and 54 to 64 ML fits have one, and at n = 150 none to 10.

Mean signed error, estimate minus truth, the range over the four cells of each row (1 or 3 covariates, unweighted or weighted):

| n | Random intercepts | Donor component, REML | ML | Donor fraction, REML | ML | Donor fraction, REML − ML |
|---|---|---|---|---|---|---|
| 20 | 1 | −0.052 to +0.043 | −0.147 to −0.060 | −0.095 to −0.034 | −0.149 to −0.086 | +0.038 to +0.057 |
| 20 | 2 | −0.017 to +0.032 | −0.077 to −0.039 | −0.050 to −0.024 | −0.079 to −0.056 | +0.026 to +0.047 |
| 50 | 1 | −0.014 to −0.009 | −0.052 to −0.045 | −0.033 to −0.020 | −0.055 to −0.043 | +0.015 to +0.024 |
| 50 | 2 | −0.009 to +0.026 | −0.027 to +0.004 | −0.020 to +0.004 | −0.027 to −0.005 | +0.005 to +0.012 |
| 150 | 1 | −0.003 to +0.010 | −0.016 to −0.004 | −0.012 to −0.003 | −0.020 to −0.009 | +0.006 to +0.009 |
| 150 | 2 | −0.010 to +0.009 | −0.014 to +0.002 | −0.014 to +0.011 | −0.011 to +0.012 | −0.003 to −0.001 |

The true donor component is 0.3 with one random intercept and 0.2 with two. What the run shows, counting a cell's error as a bias where it is more than 2.8 standard errors from zero:

- **ML underestimates the random effects and the residual; REML is close to unbiased.** The donor component is biased in 8 of 24 cells under ML and none under REML; the residual in 10 under ML and 1 under REML. The batch component, with 4 batches at every n, stays biased under ML at n = 150 (−0.040 to −0.022), where REML's is −0.021 to +0.004.
- **The fixed component is too large under both estimators alike,** by up to +0.117, the most at n = 20 with 3 covariates (−0.003 to +0.117 over the 24 cells, below zero in one): the variance of the fitted fixed part includes the error of its coefficients. That comes from the table's rule, which variancePartition's is, and not from the estimator.
- **The fractions are biased under both,** the fixed part's excess being in every denominator, and less under REML: the donor fraction in 12 of 24 cells under ML and 4 under REML, the fixed fraction in 15 and 7.
- **REML minus ML**, gene by gene, so that the truth cancels: in the donor fraction at most +0.057, at n = 20, and under 0.01 at n = 150; in the batch fraction about +0.02 at every n.
- **Weights change none of this:** weighted and unweighted cells agree in direction and size.

So in this grid a table from a default fit, by REML, is the closer to the truth, and the difference from variancePartition's is at most about 0.06 in a fraction. variancePartition's documentation says the reverse, that ML "produced unbiased estimates" and REML "can show substantial bias"; this simulation does not bear that out for these designs. It covers random intercepts only, Gaussian errors, one set of true variances and 4 batches, and says nothing outside them. The 12 unweighted cells, which do not use the bank, gave the same counts and the same errors to 1e-7 on a second machine.

## Standalone scripts

These need no data and no R, and are not part of the workflow above.

### Contrast standard errors with weights: limma and the exact value

```bash
python validation/python/limma_contrast_approximation.py
```

Needs numpy only; it does not import dreampy. For a fixed-effects model with precision weights, limma's `contrasts.fit` (which dream uses for fixed-effects models) gives the standard error of a contrast from each feature's own coefficient standard errors and one correlation matrix shared by all features, that of the design without weights. limma's help page describes the result as approximate when there are weights and the design is not orthogonal. dreampy computes the value from each feature's own weighted design, which is exact. The estimate of a contrast is the same in both; its standard error, and so its t-statistic and p-value, can differ.

The script prints how far limma's value is from the exact one for the design `~ stage + age` (36 samples) and random weights of increasing range. Output with seed 11, 200 features and three contrasts:

| Weights | Median | 95th percentile | Largest |
|---|---|---|---|
| equal | 0.00% | 0.00% | 0.0% |
| uniform, 0.9 to 1.1 | 0.17% | 0.71% | 1.6% |
| uniform, 0.5 to 2.5 | 1.17% | 4.76% | 15.4% |
| log-uniform, 0.1 to 10 | 3.78% | 14.50% | 49.1% |
| log-uniform, 0.01 to 100 | 6.04% | 25.77% | 187.5% |

The script's version of `contrasts.fit` was checked against R once, on weights uniform between 0.5 and 2.5: R gave a median of 1.19% and a largest of 15.1%. The weights are random draws, not voom weights; the size of the difference on real data has not been measured. Without weights the two agree to rounding. Contrasts for mixed models do not go through `contrasts.fit` and are not affected.

## Validation Strategy

Quantities are validated in two tiers:

**Tier 1 (exact match):** TMM normalization factors and log2CPM values involve no optimization or smoothing — they should match R to floating-point precision. Validated with `assert_allclose`.

**Tier 2 (agreement):** Voom weights through eBayes outputs involve lowess smoothing and mixed-model optimization where cross-language differences are expected. Validated with a 7-metric report (mean ratio, median ratio, ratio range, mean % difference, max |% difference|, RMSE, Pearson correlation) plus pass/fail gates (correlation floor + fraction-based tolerance).

## Known Discrepancies
The most significant for validation:

1. **filterByExpr floating-point tie-break** — ~1–2 genes per assay at exact CPM boundary. Validation uses shared gene intersection.
2. **Optimizer divergence** — Cold-start (dreampy) vs warm-start (R dreamlet) on multimodal likelihood surfaces. Both solutions statistically valid.
3. **The Perez plasmablast assay (PB)** — a degenerate design, reported and not gated. See "The Perez plasmablast assay" above.
