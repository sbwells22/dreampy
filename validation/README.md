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
│   ├── perez2022/          # Generated CSVs and downloaded h5ad (gitignored)
│   └── wells2025/          # Generated CSVs and downloaded h5ad (gitignored)
├── python/
│   ├── preprocess_perez2022.py
│   ├── preprocess_wells2025.py
│   ├── validate_perez2022.py
│   ├── validate_wells2025.py
│   ├── sensitivity_perez2022.py
│   └── limma_contrast_approximation.py
├── R/
│   ├── reference_perez2022.R
│   └── reference_wells2025.R
├── sh/
│   ├── download_perez2022.sh
│   └── download_wells2025.sh
└── README.md
```

All files under `data/` (h5ad downloads and generated CSVs) are gitignored. The scripts regenerate everything from the public data sources.

## Prerequisites

**Python:** dreampy installed with dependencies, plus scanpy for h5ad loading.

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

Results on the branch `release/0.2.0`, runs of 6 Dec 2026:
- Wells: 345 of 364 tests pass. Of the 253 comparisons with R that have a pass/fail gate, 17 fail, in four assays: cd8_mait (8), cd4_temra (4), cd8_cm (3) and cd8_temra (2).
- Perez: 260 of 280 tests pass. Of the 190 gated comparisons, 19 fail: 13 in the plasmablast assay (PB), 3 in Prolif and 3 in pDC.

The test counts include checks that are not comparisons with R. The gated comparisons are the ones to read; each run writes them to its validation metrics CSV.

The counts given here for v0.1 were 332 of 351 for Wells and 249 of 270 for Perez.

### Step 5 (Perez only): ImmVar sensitivity analysis

```bash
python validation/python/sensitivity_perez2022.py
```

Re-runs the full dreampy pipeline excluding the 50 ImmVar control donors, then computes per-celltype concordance metrics (logFC correlation, t-stat correlation, Jaccard overlap of FDR < 0.05 gene sets) against the full-cohort results from Step 4. Produces `sensitivity_concordance_report.csv`.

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
3. **The Perez plasmablast assay (PB)** — 11 samples and two random effects. In this assay one processing cohort holds exactly one donor, so one indicator column of each grouping variable is the same column. The two random effects are not collinear: both variances can be estimated from the other levels, and R fits both. dreampy up to 0.1.2 removed the cohort random effect here; that was a defect and is corrected on `release/0.2.0`, where both are fitted. The assay is now much closer to R and still fails its 13 gates. About a fifth of its genes are fitted with fewer than one residual degree of freedom: the random effects reproduce the data. dreamlet drops those genes, and dreampy gives them the status `LOW_DF` and reports no statistics for them.