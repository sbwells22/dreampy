# R Reference Generation Scripts

These scripts generate the frozen CSV reference artifacts used by dreampy's
test suite. **CI never runs these scripts.** They are provenance documentation
showing exactly how reference values were produced.

## Environment

Fill in after running. All fields are required for reproducibility.

```
R version:           4.5.2 (2025-10-31)
Bioconductor:        3.22
Platform:            aarch64-apple-darwin20.0.0

Packages:
  dreamlet             1.8.0
  variancePartition    1.40.0
  limma                3.66.0
  edgeR                4.8.0
  lme4                 1.1.38
  lmerTest             3.1.3
  SingleCellExperiment 1.32.0
```

Scripts 3 and 4 print their session info to stdout — copy it here.

## Seed

Scripts 1 to 4 use `set.seed(11)` — dreampy signature convention.
`generate_d6_refs.R` has no randomness and sets no seed.
`generate_d11_refs.R` uses `set.seed(20261130)` and records the seed in its
provenance file.

## Usage

Run from this directory (`tests/R/`):

```bash
# 1. Generate synthetic count matrices and metadata (no Bioconductor needed)
Rscript generate_synthetic_data.R

# 2. Generate Design A (FE) references (needs: edgeR, limma)
Rscript generate_design_a_refs.R

# 3. Generate Design B (single RE) references (needs: dreamlet + deps)
Rscript generate_design_b_refs.R

# 4. Generate Design C (multi RE) references (needs: dreamlet + deps)
Rscript generate_design_c_refs.R
```

Scripts must be run in order. Each writes to `../data/synthetic/design_{a,b,c}/`.

An optional `OUTDIR`/`DATADIR` argument overrides the default path:

```bash
Rscript generate_synthetic_data.R /path/to/output
Rscript generate_design_a_refs.R  /path/to/output/design_a
```

## Script dependency graph

```
generate_synthetic_data.R          ← no external deps beyond base R
    │
    ├── generates design_a/{counts,metadata,gene_manifest}.csv
    ├── generates design_b/{counts,metadata,gene_manifest}.csv
    └── generates design_c/{counts,metadata,gene_manifest}.csv
            │               │               │
            ▼               ▼               ▼
  generate_design_a_refs.R  │               │    ← edgeR, limma
                generate_design_b_refs.R    │    ← dreamlet, variancePartition, ...
                            generate_design_c_refs.R  ← dreamlet, variancePartition, ...
```

## What each script exports

### Script 1: `generate_synthetic_data.R`

For each design: `counts.csv`, `metadata.csv`, `gene_manifest.csv`.

No statistical analysis — pure data generation.

### Script 2: `generate_design_a_refs.R`

| File | Contents |
|------|----------|
| `ref_filter_mask.csv` | Per-gene boolean: retained by `filterByExpr`? |
| `ref_tmm_factors.csv` | Per-sample: `lib_size`, `norm_factors` |
| `ref_log2cpm.csv` | Genes × samples log2 CPM matrix (post-filter) |
| `ref_voom_weights.csv` | Genes × samples precision weights (post-filter) |
| `ref_lmfit.csv` | Per-gene: `sigma`, `coef_*`, `stdev_unscaled_*` |
| `ref_ebayes.csv` | Per-gene: `s2_prior`, `df_prior`, `s2_post`, `df_total`, `t_*`, `p_*`, `B_*`, `adj_p_*` |

### Scripts 3 & 4: `generate_design_{b,c}_refs.R`

Same files as Design A, plus:

| File | Contents |
|------|----------|
| `ref_lmer.csv` | Per-gene: `sigma`, `rdf` (scalar residual df for eBayes), `edf` (effective params), `coef_*`, `stdev_unscaled_*`, `varComp_*` (variance components) |
| `ref_satterthwaite.csv` | Per-gene: `rdf` (scalar), `df_residual_*` (per-coefficient Satterthwaite df, pre-eBayes) |
| `ref_lmer_kr.csv` | **Design B only.** Same schema as `ref_lmer.csv` but with KR bias-corrected `stdev_unscaled_*`. Coefficients and sigma should match the Satterthwaite version. |
| `ref_ebayes_kr.csv` | **Design B only.** Same schema as `ref_ebayes.csv` but with KR-derived df, t, p, b, adj_p. |
| `ref_kr_df.csv` | **Design B only.** Per-gene: `rdf`, `df_residual_*` (per-coefficient KR denominator df, pre-eBayes). |

Note: `ref_lmfit.csv` is not produced for Designs B/C. The mixed model results go in `ref_lmer.csv`.

In the eBayes output for Designs B/C, `df_total` is exported per-coefficient (`df_total_*`) because
Satterthwaite df varies across coefficients within each gene. This differs from Design A where
`df_total` is a single per-gene value.

## Scaffold+swap approach (Designs B and C)

dreamlet's `processAssays` expects a `SingleCellExperiment` with specific internal
metadata structures (`int_colData$n_cells`, `metadata$agg_pars`, `metadata$aggr_means`).
Rather than construct these manually, we:

1. Create a fake cell-level SCE with trivial `rpois(lambda=10)` counts
2. Call `aggregateToPseudoBulk()` to build the correct scaffold
3. Swap `assay(pb, "celltype_A")` with the designed counts from `counts.csv`

This guarantees all internal structures match what dreamlet expects. The fake
cell counts only affect the `min.cells` filter — we pass `min.cells=1` to
`processAssays` to prevent spurious sample exclusion.

## limma reference values for empirical Bayes: `generate_d6_refs.R`

This script is separate from scripts 1 to 4. It needs no input files and only
limma. It runs `limma::squeezeVar` and `limma::eBayes` on small constructed
inputs that cover the cases where dreampy once differed from limma: an
infinite prior, the variance floor, exact-zero variances, fewer than three
variances, and genes with zero residual degrees of freedom or a missing
variance.

### Environment

The script has its own recorded R environment, R 4.5.2 with limma 3.66.0.
The same environment also holds variancePartition 1.40.2, for
`generate_d11_refs.R` (below):

```bash
# from the repository root
conda env create --file envs/r_reference_0_1_2.yml
conda activate dreampy-r-0_1_2
```

On an Apple silicon Mac the exact packages can be rebuilt from the lock:

```bash
conda create --name dreampy-r-0_1_2 --file envs/r_reference_0_1_2_lock_osx_arm64_explicit.txt
```

### Usage

Unlike scripts 1 to 4, run it from the repository root:

```bash
Rscript tests/R/generate_d6_refs.R
```

It prints every case as it runs and writes to `tests/data/limma_reference/`.
A different output folder can be given as the first argument.

### What it exports

| File | Contents |
|------|----------|
| `d6_cases.csv` | One row per case: `case`, `fn` (the limma function called), `description` |
| `d6_values.csv` | One row per number: `case`, `quantity`, `position`, `value`. Holds the inputs (`input_*`) as well as limma's results, with 17 significant digits |
| `d6_conditions.csv` | One row per warning or error limma gave: `case`, `kind`, `message` |
| `d6_provenance.csv` | `key`, `value`: limma version, R version, platform, script, environment file |
| `d6_session_info.txt` | `sessionInfo()`, for people to read |

`tests/python/test_ebayes_limma_reference.py` reads the inputs and the
expected results from these files, so R and Python are given the same numbers.

### The limma version is enforced

The script stops unless limma is 3.66.0, and the Python tests fail if
`d6_provenance.csv` names any other version. To move to a new limma, change
`expected_limma` in the script and `EXPECTED_LIMMA` in the test file in the
same commit, and review every value that changes.

### Checking a regeneration

No date is written, so a rerun in the same environment leaves the files
unchanged:

```bash
Rscript tests/R/generate_d6_refs.R
git status --short tests/data/limma_reference/     # no output: reproduced exactly
```

Cases `c18` and `c19` have a gene with missing degrees of freedom. limma never
produces such a gene itself. dreampy uses it to mark a failed fit and treats
it differently from limma on purpose in `c19`; the test for that case explains
why.

## dream reference values for a numeric covariate: `generate_d11_refs.R`

This script is separate from scripts 1 to 4 as well. It needs no input files.
It simulates a small repeated-measures dataset (12 donors with 3 samples each,
60 genes) in which every donor has a different age, fits `~ age + (1 | donor)`
to each gene with `variancePartition::dream`, and applies `eBayes`. The fit is
unweighted, with the Satterthwaite method and REML.

It exists because dreampy 0.1.1 dropped the donor term from exactly this kind
of formula, as "collinear with fixed effect 'age'", and fitted a fixed-effects
model.

### Environment

The same recorded environment as `generate_d6_refs.R`:
`envs/r_reference_0_1_2.yml`, which holds R 4.5.2, limma 3.66.0 and
variancePartition 1.40.2. In the run that produced the committed files, lme4
was 2.0.6; `d11_provenance.csv` records it with the versions of lmerTest,
pbkrtest and Matrix. R reported that variancePartition, lme4, Matrix and
ggplot2 were built under R 4.5.3; they load and run under 4.5.2.

These are not the versions that produced the Design B and C references
(variancePartition 1.40.0 and lme4 1.1.38, listed at the top of this file).
Those references were not regenerated.

### Usage

Run it from the repository root:

```bash
Rscript tests/R/generate_d11_refs.R
```

It prints any warning from `dream` or `eBayes`, the number of genes with a
donor variance of exactly zero, and the prior, and writes to
`tests/data/dream_reference/`. A different output folder can be given as the
first argument.

### What it exports

| File | Contents |
|------|----------|
| `d11_expression.csv` | The simulated expression matrix: genes in rows, samples in columns, with 17 significant digits |
| `d11_metadata.csv` | `sample`, `donor`, `age` |
| `d11_fit.csv` | One row per gene: `sigma`, `rdf`, `varcomp_donor`, `varcomp_resid`, `s2_post`, and for each coefficient `coef_`, `stdev_unscaled_`, `df_residual_`, `df_total_`, `t_`, `p_` and `lods_` |
| `d11_scalars.csv` | `key`, `value`: `s2_prior`, `df_prior` and the counts of genes, samples, donors and boundary genes |
| `d11_conditions.csv` | One row per warning from `dream` or `eBayes`: `step`, `kind`, `message` |
| `d11_provenance.csv` | `key`, `value`: package versions, R version, platform, script, environment file, formula, method and seed |
| `d11_session_info.txt` | `sessionInfo()`, for people to read |

`tests/python/test_random_effect_numeric_covariate.py` reads the expression
matrix and the metadata from these files, so R and Python fit the same numbers.

### The variancePartition version is enforced

The script stops unless variancePartition is 1.40.2, and the Python tests fail
if `d11_provenance.csv` names any other version. The other package versions
are recorded and not enforced. To move to a new variancePartition, change
`expected_vp` in the script and `EXPECTED_VARIANCEPARTITION` in the test file
in the same commit, and review every value that changes.

### Checking a regeneration

The seed is fixed and no date is written, so a rerun in the same environment
should leave the files unchanged:

```bash
Rscript tests/R/generate_d11_refs.R
git status --short tests/data/dream_reference/     # no output: reproduced exactly
```

## dream reference values for two random effects with one coincident level: `generate_d14_refs.R`

This script is separate from scripts 1 to 4 as well. It needs no input files.
It simulates a small repeated-measures dataset (12 donors with 3 samples each,
60 genes) in which donors are nested in four cohorts and one cohort holds a
single donor, fits `~ age + (1 | donor) + (1 | cohort)` to each gene with
`variancePartition::dream`, and applies `eBayes`. The fit is unweighted, with
the Satterthwaite method and REML.

It exists because dreampy 0.1.2 removed a whole random effect from exactly
this kind of design: the indicator column of the single-donor cohort equals
that of its donor, and 0.1.2 compared such columns one by one. Which random
effect it removed depended on the order of the terms.

### Environment

The recorded environment for 0.2.0:

```bash
# from the repository root
conda env create --file envs/r_reference_0_2_0.yml
conda activate dreampy-r-0_2_0
```

On an Apple silicon Mac the exact packages can be rebuilt from the lock:

```bash
conda create --name dreampy-r-0_2_0 --file envs/r_reference_0_2_0_lock_osx_arm64_explicit.txt
```

It holds R 4.5.2, limma 3.66.0, variancePartition 1.40.2, lme4 2.0-6 and
edgeR 4.8.2. It is the 0.1.2 environment with lme4 named explicitly and edgeR
added; every package that produces a reference number has the version and
build of the 0.1.2 lock. In the run that produced the committed files,
`d14_provenance.csv` records lme4 2.0.6, lmerTest 3.2.1, pbkrtest 0.5.5 and
Matrix 1.7.5. R reported that variancePartition, lme4, Matrix and ggplot2
were built under R 4.5.3; they load and run under 4.5.2.

### Usage

Run it from the repository root:

```bash
Rscript tests/R/generate_d14_refs.R
```

It prints any warning from `dream` or `eBayes`, the number of genes with a
donor variance, a cohort variance or both of exactly zero, the number with
fewer than one residual degree of freedom, and the prior, and writes to
`tests/data/dream_reference/`. A different output folder can be given as the
first argument.

The script checks its own design before fitting: it stops unless exactly one
cohort holds a single donor and no other pair of levels coincides.

### What it exports

| File | Contents |
|------|----------|
| `d14_expression.csv` | The simulated expression matrix: genes in rows, samples in columns, with 17 significant digits |
| `d14_metadata.csv` | `sample`, `donor`, `cohort`, `age` |
| `d14_fit.csv` | One row per gene: `sigma`, `rdf`, `varcomp_donor`, `varcomp_cohort`, `varcomp_resid`, `s2_post`, and for each coefficient `coef_`, `stdev_unscaled_`, `df_residual_`, `df_total_`, `t_`, `p_` and `lods_` |
| `d14_scalars.csv` | `key`, `value`: `s2_prior`, `df_prior`, and counts: genes, samples, donors, cohorts, genes at each boundary, genes below one residual degree of freedom, values that are not finite |
| `d14_conditions.csv` | One row per warning or note: `step`, `kind`, `message` |
| `d14_provenance.csv` | `key`, `value`: package versions, R version, platform, script, environment file, formula, method, seed, and the donor and cohort that coincide |
| `d14_session_info.txt` | `sessionInfo()`, for people to read |

`tests/python/test_random_effects_one_coincident_level.py` reads the
expression matrix and the metadata from these files, so R and Python fit the
same numbers.

### Reading the variance components

R does not always stop at exactly zero. Beside the genes with a variance of
exactly 0, a few have one that is positive and below 1e-8; as a theta (the
standard deviation over the residual standard deviation) these reach 3e-5.
They are the same answer. The test treats a theta below 1e-3 as zero; the
next smallest theta in the file is 0.06.

### The variancePartition and lme4 versions are enforced

The script stops unless variancePartition is 1.40.2 and lme4 is 2.0-6, and
the Python tests fail if `d14_provenance.csv` names any other version of
either. The other package versions are recorded and not enforced. To move to
a new version, change `expected_vp` or `expected_lme4` in the script and
`EXPECTED_VARIANCEPARTITION` or `EXPECTED_LME4` in the test file in the same
commit, and review every value that changes.

### Checking a regeneration

The seed is fixed and no date is written, so a rerun in the same environment
should leave the files unchanged:

```bash
Rscript tests/R/generate_d14_refs.R
git status --short tests/data/dream_reference/     # no output: reproduced exactly
```

## Troubleshooting

**"Package X not found"**: Install Bioconductor packages with:
```r
BiocManager::install(c("dreamlet", "variancePartition", "edgeR", "limma",
                        "SingleCellExperiment"))
```

**Convergence warnings on Design B/C edge-case genes**: Expected. Genes 226-230
(Design B) and 266-270 (Design C) have zero true RE variance. lmer may emit
boundary warnings. The scripts capture results regardless — the convergence
status is recorded in `ref_lmer.csv`.

**Different results after R/package upgrade**: This is why the CSVs are
committed artifacts. If you re-run and get different numbers, the existing
committed CSVs remain the ground truth for CI. Update only after careful
validation that the new R results are correct.

**varComp extraction warnings**: The accessor for variance components varies
across dreamlet/variancePartition versions. The scripts try `fit$varComp`
first, then `fit$theta` as fallback. If neither works, you may need to
inspect the object structure with `str(fit)` and adapt the extraction code.

## lme4 reference values for member effects, fitted values and residuals: `generate_member_effects_refs.R`

This script is separate from the others and needs no input files. It
simulates a small repeated-measures dataset (12 donors with 3 samples each,
40 genes, 4 batches crossed with donor) and fits each gene with `lme4::lmer`
by REML under four configurations: `~ condition + x + (1 | donor)` and
`~ condition + x + (1 | donor) + (1 | batch)`, each with and without
precision weights.

It exists because `variancePartition::dream` returns no member effects. lme4
is therefore called directly, with the settings variancePartition gives it
inside `dream`: `calc.derivs = FALSE`, `check.rankX = "stop.deficient"`, the
singular-fit check ignored, weights divided by their mean, and a second run
of the optimiser with `refit`. Those settings were read in variancePartition's
development source, not in version 1.40.2 of the recorded environment.

The batch labels are numbers stored as text, `"1"`, `"2"`, `"9"` and `"10"`,
which sort differently as text than as numbers. Member effects are written
by label, and the test matches them by label.

### Environment

The recorded environment for 0.2.0, as for `generate_d14_refs.R` above. The
script stops unless lme4 is 2.0-6. In the run that produced the committed
files, `member_effects_provenance.csv` records lme4 2.0.6 and Matrix 1.7.5,
and R reported that lme4 and Matrix were built under R 4.5.3.

### Usage

```bash
# from the repository root, with the R environment active
Rscript tests/R/generate_member_effects_refs.R
```

The run that produced the committed files printed 160 fits, 53 variance
parameters of exactly zero, 57 fits that lme4 calls singular at a tolerance
of 1e-4, and no warning. The seed is fixed and no date is written, so a rerun
in the same environment should leave the files unchanged.

### Output

Written to `tests/data/lme4_reference/`:

| File | Holds |
|---|---|
| `member_effects_expression.csv` | The simulated expression matrix: genes in rows, samples in columns, with 17 significant digits |
| `member_effects_weights.csv` | The precision weights as given, before they are divided by their mean: genes in rows, samples in columns |
| `member_effects_metadata.csv` | `sample`, `donor`, `batch`, `condition`, `x` |
| `member_effects_fit.csv` | One row per configuration and gene: `theta_` and `sd_` for donor and batch (`NA` for batch with one random intercept), `sigma`, `is_singular`, and `coef_` for each fixed effect under R's names |
| `member_effects_ranef.csv` | One row per configuration, gene, grouping variable and member: `effect`, from `ranef()` |
| `member_effects_fitted.csv` | One row per configuration, gene and sample: `fitted`, its fixed part `fitted_fixed`, and `residual`, the response minus the fitted value |
| `member_effects_scalars.csv` | `key`, `value`: counts, and the largest gap between lme4's response residuals and the response minus the fitted values |
| `member_effects_conditions.csv` | One row per warning: `step`, `kind`, `message` |
| `member_effects_provenance.csv` | `key`, `value`: package versions, R version, platform, the script, the environment file, the seed and the fitting settings |
| `member_effects_session_info.txt` | `sessionInfo()`, with the environment's folder replaced by a placeholder |

Read by `tests/python/test_member_effects.py`.

## dream reference values for contrasts: `generate_design_d_refs.R` (Design D)

This script is separate from the others and needs no input files. It
simulates a small repeated-measures dataset (200 genes; 12 donors with 3
samples each, one at each of the stages `control`, `early` and `late`; 4
batches crossed with donor and with stage; an age for each donor), fits it
with `variancePartition::dream` with a matrix of contrasts from
`makeContrastsDream`, applies `eBayes`, and records the inputs and every
result. The first 18 samples, of the 6 first donors, are the small dataset.

Eleven configurations:

| Configuration | Samples | Model |
|---|---|---|
| `fixed_unweighted` | 36 | `~ stage + age` |
| `fixed_weighted` | 36 | the same, with precision weights |
| `fixed_no_intercept` | 36 | `~ 0 + stage + age` |
| `one_sat_unweighted` | 36 | `~ stage + age + (1 \| donor)` |
| `one_sat_weighted` | 36 | the same, with precision weights |
| `two_sat_unweighted` | 36 | `~ stage + age + (1 \| donor) + (1 \| batch)` |
| `one_kr_unweighted` | 18 | `~ stage + age + (1 \| donor)` |
| `one_kr_weighted` | 18 | the same, with precision weights |
| `two_kr_unweighted` | 18 | `~ stage + age + (1 \| donor) + (1 \| batch)` |
| `one_kr_collinear` | 18 | `~ age + age_shadow + (1 \| donor)` |
| `one_kr_months` | 18 | `~ stage + age_months + (1 \| donor)` |

The mixed models are fitted by REML. Those of 36 samples ask dream for
Satterthwaite degrees of freedom and those of 18 for Kenward-Roger; the
method is given by name each time and never left to dream's `"adaptive"`
rule. Three contrasts are fitted with every configuration but
`one_kr_collinear`, which has two of its own: `late_vs_early`,
`disease_vs_control` and `late_vs_ten_years`.

The last two configurations make dream go back from Kenward-Roger to
Satterthwaite, each for a different reason. In `one_kr_collinear` two
covariates are almost perfectly correlated; it is fitted for the 40 first
genes only. `one_kr_months` is `one_kr_unweighted` with age in months in
place of years: the same model, for which dream's rule, applied to the
covariance matrix in the units of the data, gives another answer. The header
of the script says how the noise of the first and the unit of the second
were chosen so that dream fits them at all.

What a reader of the files should know about R is in the header of the
script too: for a fixed-effects fit with weights, the unscaled standard
deviation that limma's `contrasts.fit` gives a contrast is approximate, so
the three contrast columns of `fixed_weighted` hold R's approximation; and
each mixed-model gene is also fitted with `lme4::lmer` directly, to record
what dream does not return, theta and the whole covariance matrix of the
coefficients, unadjusted and Kenward-Roger adjusted.

### Environment

The recorded environment for 0.2.0, as for `generate_d14_refs.R` above. The
script stops unless variancePartition is 1.40.2 and lme4 is 2.0-6. The
versions of lmerTest, pbkrtest, Matrix and limma are recorded in
`design_d_provenance.csv` and not enforced.

### Usage

```bash
# from the repository root, with the R environment active
Rscript tests/R/generate_design_d_refs.R
```

A different output folder can be given as the first argument. The seed is
fixed and no date is written, so a rerun in the same environment should
leave the files unchanged.

### Output

Written to `tests/data/dream_reference/`:

| File | Holds |
|---|---|
| `design_d_expression.csv` | Genes in rows, the 36 samples in columns, with 17 significant digits |
| `design_d_weights.csv` | The same shape: the precision weights as given |
| `design_d_metadata.csv` | `sample`, `donor`, `batch`, `stage`, `age`, `age_months`, `age_shadow`, `in_small` |
| `design_d_contrasts.csv` | `model`, `contrast`, `coefficient`, `weight`: the contrast matrix of each model, as `makeContrastsDream` made it |
| `design_d_fit.csv` | One row per configuration, gene and column: `kind` (contrast or coefficient), `estimate`, `stdev_unscaled`, `df_residual`, `df_total`, `t`, `p_value`, `lods` |
| `design_d_gene.csv` | One row per configuration and gene: `sigma`, `rdf`, `s2_post`, and for a mixed model the variance components, theta, the number dream's model check computes, and the Kenward-Roger checks |
| `design_d_cov.csv` | One row per configuration, gene and kind (`vcov` or `vcov_adj`): the upper triangle of the covariance matrix of the coefficients, from the direct `lmer` fit. Mixed models only |
| `design_d_scalars.csv` | `configuration`, `key`, `value` |
| `design_d_conditions.csv` | One row per warning: `step`, `kind`, `message` |
| `design_d_provenance.csv` | `key`, `value` |
| `design_d_session_info.txt` | `sessionInfo()`, for people to read |

Read by `tests/python/test_design_d_against_dream.py` and
`tests/python/test_design_d_kenward_roger_against_dream.py`, and for single
configurations by `test_fit_with_contrasts.py`,
`test_kenward_roger_contrasts.py`, `test_kenward_roger_degrees_of_freedom.py`
and `test_design_object.py`.

## dream reference values for REML weights: `generate_reml_weights_refs.R`

This script is separate from the others and needs no input files. It
simulates counts (8 donors with 4 samples each, 4 batches crossed with donor,
200 genes) and runs `variancePartition::voomWithDreamWeights` with
`REML = TRUE` and with `REML = FALSE`, for `~ condition + (1 | donor)` and for
`~ condition + (1 | donor) + (1 | batch)`.

It exists because dreampy's `estimate_weights` makes its first fit by REML
unless `reml=False` is passed, and dreamlet makes it by maximum likelihood,
so every other reference for the weights was made with maximum likelihood.

The steps are those of dreamlet's `processOneAssay` without its gene filter:
TMM factors from edgeR, then `voomWithDreamWeights` on the `DGEList`, with
unit input weights and `span = 0.5`. dreamlet itself is not called; the
recorded environment for 0.2.0 does not hold it.

`voomWithDreamWeights` passes `REML` on to `fitVarPartModel` and so to
`lmer`. The script checks that and stops otherwise: it makes the first fits
again through `fitVarPartModel`, asks `lme4::isREML()` of each, and requires
the weights of the two estimators to differ.

### Environment

The recorded environment for 0.2.0, as for `generate_d14_refs.R` above. The
script stops unless variancePartition is 1.40.2 and lme4 is 2.0-6. In the run
that produced the committed files, `reml_weights_provenance.csv` records
edgeR 4.8.2, limma 3.66.0 and Matrix 1.7.5, and R reported that edgeR,
variancePartition, lme4 and Matrix were built under R 4.5.3.

### Usage

```bash
# from the repository root, with the R environment active
Rscript tests/R/generate_reml_weights_refs.R
```

The run that produced the committed files printed no warning from any step.
The weights under REML differ from those under maximum likelihood by 4.6% at
the median for the first model and 4.3% for the second. lme4 calls 51 and 55
of the 200 first fits singular for the first model, under REML and under
maximum likelihood, and 85 and 90 for the second. The seed is fixed and no
date is written, so a rerun in the same environment should leave the files
unchanged.

### Output

Written to `tests/data/dream_reference/`:

| File | Holds |
|---|---|
| `reml_weights_counts.csv` | The simulated counts: genes in rows, samples in columns |
| `reml_weights_metadata.csv` | `sample`, `donor`, `batch`, `condition`, `lib_size`, `norm_factors`, `effective_lib_size` |
| `reml_weights_log2cpm.csv` | The response `voomWithDreamWeights` fitted: genes in rows, samples in columns, with 17 significant digits |
| `reml_weights_weights.csv` | `config`, `estimator`, `gene`, then one column per sample: the precision weights |
| `reml_weights_first_fit.csv` | One row per configuration, estimator and gene: `amean`, `sigma`, `theta_donor`, `theta_batch` (`NA` with one random intercept), `is_reml`, `is_singular`, from the first fits made again through `fitVarPartModel` |
| `reml_weights_scalars.csv` | `key`, `value`: counts, how far the weights of the two estimators are apart, and the number of singular first fits |
| `reml_weights_conditions.csv` | One row per warning: `step`, `kind`, `message` |
| `reml_weights_provenance.csv` | `key`, `value`: package versions, R version, platform, the script, the environment file, the formulas, the span and the seed |
| `reml_weights_session_info.txt` | `sessionInfo()`, with the environment's folder replaced by a placeholder |

Read by `tests/python/test_reml_weights_reference.py`.
