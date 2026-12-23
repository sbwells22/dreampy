[![DOI](https://zenodo.org/badge/1179158905.svg)](https://doi.org/10.5281/zenodo.19158589)

# dreampy

Pseudobulk mixed-model differential expression for single-cell RNA-seq,
in Python. A port of the R [dreamlet](https://github.com/GabrielHoffman/dreamlet)
framework into the scanpy/AnnData ecosystem.

## Why dreampy?

If your analysis lives in Python (scanpy, AnnData, scverse) but your DE
step requires switching to R, dreampy eliminates that context switch.
It implements the full dreamlet/voom/limma pipeline — pseudobulk
aggregation, TMM normalization, voom precision weights, linear mixed
models with Satterthwaite degrees of freedom, and empirical Bayes
moderation — validated to near-identical output against R dreamlet v1.8.0.

## Installation

Requires Python ≥ 3.12. We recommend using conda to manage the
environment, as one dependency (`scikit-misc`) has broken version
metadata when installed via pip.

**Recommended: conda environment**
```bash
git clone https://github.com/sbwells22/dreampy.git
cd dreampy
conda env create -f envs/env.yml
conda activate dreampy
pip install .
```

**Alternatively**, if you prefer to manage your own environment:
```bash
git clone https://github.com/sbwells22/dreampy.git
cd dreampy
conda install -c conda-forge scikit-misc
pip install .
```

After pulling a newer version of the repository, run `pip install .` again
to update the installed package.

**Optional extras**

`verbose=True` shows a progress bar for the fit if `tqdm` is installed, and
parallel fits limit the threads of the linear-algebra library if
`threadpoolctl` is. Both come with the `parallel` extra:
```bash
pip install ".[parallel]"
```

**Development install**

If you are modifying dreampy itself, install in editable mode so that
changes to the source take effect without reinstalling:
```bash
pip install -e .
```

## Quick start
```python
import anndata
import dreampy as dp

# Load cell-level data
adata = anndata.read_h5ad("my_data.h5ad")

# Pseudobulk aggregation
pb = dp.aggregate_pseudobulk(adata, groupby=["celltype", "donor_id", "site"])

# Preprocessing
pb = dp.filter_samples(pb, min_cells=5, min_samples=3)
pb = dp.compute_tmm_factors(pb, assay_col="assays")
assays = dp.filter_by_expr(pb, assay_col="assays")

# Per-cell-type DE analysis
formula = "~ condition + (1|site)"
for name, assay_pb in assays.items():
    assay_pb = dp.log2cpm(assay_pb)
    assay_pb = dp.estimate_weights(assay_pb, formula=formula)
    fit = dp.fit_models(assay_pb, formula=formula)
    fit_eb = dp.ebayes(fit)
    # One tested column to a table. `coef` can be left out only when the
    # model has one coefficient besides the intercept;
    # dp.coef_names(formula, assay_pb.obs) lists the names.
    results = dp.get_results(fit_eb, coef="condition_treated", assay_name=name)
```

Two notebooks walk through the pipeline on synthetic data included in the
repository:

- [`notebooks/tutorial.ipynb`](notebooks/tutorial.ipynb): two groups compared,
  from cells to a results table.
- [`notebooks/tutorial_contrasts.ipynb`](notebooks/tutorial_contrasts.ipynb):
  a factor of three levels, with every pair of levels compared by contrasts.

The notebooks plot with matplotlib, which the `tutorial` extra installs:
```bash
pip install ".[tutorial]"
```

## What to know when fitting

These notes describe dreampy 0.2.1.

**Formulas**

- A formula is checked once, before anything is fitted. A term or column that
  is redundant is removed with a message; pass `on_redundant="raise"` to make
  every such removal an error instead. A formula that cannot be estimated as
  written stops with an error.
- An integer-coded category, or a boolean, is fitted as a numeric slope. Make
  the column categorical if its values are labels.
- A left-hand side in a formula is ignored.
- A variance component estimated from very few levels of a grouping variable
  is weak. dreampy fits it and does not warn.

**Mixed-model fits**

- A few fits in ten thousand can stop at a local optimum under any setting,
  as they can in lme4. `boundary_check="two_start"` fits each gene that ends
  with a variance at zero a second time from another start and keeps the
  better point; it cost 15 to 23% more run time on the validation datasets.
- A fit can differ slightly between a single process and parallel workers.
- A gene whose fit leaves fewer than one residual degree of freedom is not
  reported: it has the status `LOW_DF` and NaN for every statistic.
- Satterthwaite degrees of freedom do not depend on the units of the
  response or of a covariate, for a fit whose Hessian is positive definite.
  Give the response on a log scale or one of similar size all the same: as
  in lmerTest, a direction of the Hessian with an eigenvalue below 1e-8 is
  left out, and for a response in the hundreds of thousands or more that
  can be the direction of the residual variance. `hessian_negative` and
  `hessian_near_zero` in `fit.diagnostics` count the directions left out.
- A coefficient whose Satterthwaite degrees of freedom cannot be computed
  has NaN for them and for its p-value, and `fit_models` warns once with
  the number of such features. The feature keeps its status, estimates and
  standard errors.

**Contrasts**

- `fit_models(..., contrasts=...)` estimates and tests linear combinations of
  the coefficients with the model:

  ```python
  dp.coef_names("~ stage + age + (1|donor)", metadata)
  # ('(Intercept)', 'stage_early', 'stage_late', 'age')
  fit = dp.fit_models(
      pb,
      "~ stage + age + (1|donor)",
      ddf="Satterthwaite",
      contrasts={"late_vs_early": "stage_late - stage_early"},
  )
  results = dp.get_results(dp.ebayes(fit), coef="late_vs_early")
  ```

  `dp.make_contrasts` builds and checks the same contrasts without fitting,
  and with `pairwise="stage"` generates every pair of levels.
- The contrasts come first in `fit.test_names` and in the columns of
  `coefficients`, `stdev_unscaled`, `t` and the rest; the coefficients follow,
  with the numbers they have without contrasts.
- For a mixed model a contrast is tested with the method of the fit:
  Satterthwaite, or Kenward-Roger, which the default `"adaptive"` chooses
  below 20 samples. `fit.ddf_method_used` says what each feature got.
- dreampy leaves Kenward-Roger for Satterthwaite, for a feature, when the
  correlation matrix of the adjusted covariance of its coefficients has a
  condition number above 1e6. dream tests the covariance matrix itself, so
  that there the choice depends on the units of a covariate: age in months
  in place of years can change the method, the degrees of freedom and the
  p-values of every gene. In dreampy it cannot.
- With precision weights, the standard error of a contrast in a
  fixed-effects model is computed exactly, from each gene's own weights.
  limma, and dream through it, uses an approximation there, so dreampy's
  standard error, t and p-value for a weighted fixed-effects contrast are
  not dream's. The estimates are the same.
- `on_invalid="skip"` fits without a contrast that names a coefficient the
  model lacks, with a warning, which is for looping one set of contrasts
  over cell types where a level may be absent.

**Reproducing dreamlet**

- dreamlet estimates the weights by maximum likelihood and fits the model
  by REML. To reproduce it, pass `reml=False` to `estimate_weights` and
  leave `fit_models` at its default, `reml=True`.
- Every dreampy function uses REML unless `reml=False` is passed:
  `estimate_weights`, `fit_models` and the low-level fitting functions.
  Left at the defaults, the weights therefore differ from dreamlet's.

## Validation

dreampy is validated against R dreamlet v1.8.0 on two published datasets
(Wells 2025, Perez 2022). In the assays with n ≥ 100 samples, every pipeline
quantity has a Pearson r ≥ 0.999 with R's, with one exception: the degrees of
freedom of one coefficient in each of three assays, where r is between 0.989
and 0.999. Contrasts, residuals and Kenward-Roger degrees of freedom are
compared with R on one assay of Wells 2025. [`validation/README.md`](validation/README.md)
has the results of this version, the assays with fewer samples, and what is
known of each difference. The [preprint](https://doi.org/10.64898/2026.03.21.713408)
describes version 0.1.0.

<details>
<summary>R environments (developers only)</summary>

R is needed only to regenerate reference outputs. There are two arms.

**The reference values the test suite reads** come from recorded, locked
environments, `envs/r_reference_0_1_2.yml` and `envs/r_reference_0_2_0.yml`.
[`tests/R/README.md`](tests/R/README.md) says how to build each and which
script uses which.

**The validation on the two published datasets** needs dreamlet and
`zellkonverter`:

1. Create the conda environment (includes R and Python):
```bash
   # Uncomment the R section!
   conda env create -f envs/env.yml
   conda activate dreampy
```

2. Install the R packages:
```bash
   Rscript r-reference/install_packages.R
```
   This installs the versions Bioconductor currently serves; it pins nothing.
   The versions the committed validation references were made with are in
   `validation/R/session_info.txt`.

Two R scripts of the validation are run in the locked environment
`envs/r_reference_0_2_0.yml` instead, as the test references are:
`validation/R/reference_cd4_treg.R` (the cd4_treg validation) and
`validation/R/voom_trend_perez2022.R` (where the precision weights of Perez
part from R's). [`validation/README.md`](validation/README.md) says how each is run.

3. Apple Silicon users may need:
```bash
   mkdir -p ~/.R && echo -e "CC17 = clang\nCC17STD = -std=gnu17" > ~/.R/Makevars
```

</details>

## Citation

If you use dreampy in your research, please cite:

> Wells, S. B., Shahnawaz, H., & Jones, J. L. (2026). dreampy: Pseudobulk mixed-model differential expression for single-cell RNA-seq in Python (p. 2026.03.21.713408). *bioRxiv*. https://doi.org/10.64898/2026.03.21.713408


## License

MIT