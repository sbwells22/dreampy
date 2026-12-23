# Changelog

All notable changes to dreampy are recorded in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the version is below 1.0.0, a minor release (0.x.0) may change behaviour
and the public API; a patch release (0.x.y) breaks nothing a script relies on,
except where the old behaviour was wrong: it holds fixes, and may add to the
API.

## [Unreleased]

## [0.2.1] - 2026-12-23

A patch release. It adds `variance_explained` and changes no reported
result: every reported value of the two validation datasets, and of the
comparison of one assay with dreamlet in `validation/data/wells2025/cd4_treg/`,
is identical to 0.2.0's. Nothing a script written for 0.2.0 relies on is
removed or renamed.

### Added

- **`variance_explained(fit, fractions=True)`**, the variance-explained table
  of variancePartition's `fitExtractVarPartModel`, computed from a fit that
  is already made. One row for each feature, indexed by its name; a column
  for each random effect, each fixed effect and the residual, then
  `method` (`"REML"`, `"ML"` or `"lm"`). A mixed-model fit is split per
  design column and a fixed-effects fit per term, by variancePartition
  1.40.2's rules; with `fractions=True` a row sums to one. A feature without
  a usable fit is NaN.
  - **A default fit differs from variancePartition's table:** `fit_models`
    fits by REML and `fitExtractVarPartModel` by ML. To reproduce
    variancePartition, fit with `reml=False`.
  - **A categorical fixed effect in a mixed model is given its shares per
    column,** where variancePartition refuses the fit. The shares of the
    factor's columns depend on how it is coded; dreampy codes it against its
    first level in sorted order, as R does by default.
  - A model without an intercept is refused, as variancePartition refuses
    it.
  - `notebooks/tutorial.ipynb` has a section on the table, from the fit
    already made and from a second fit made as variancePartition makes it.
- **The `tutorial` extra,** `pip install ".[tutorial]"`: matplotlib, with
  which the tutorial notebooks plot.
- Tests of `variance_explained` against variancePartition 1.40.2's
  `fitExtractVarPartModel`, in six runs: a mixed model by REML and by ML and
  a fixed-effects model, each unweighted and weighted. The reference values
  are made by `tests/R/generate_variance_explained_refs.R` in
  `envs/r_reference_0_2_0.yml` and are in `tests/data/variance_explained/`.
- A simulation of the table fitted by REML and by ML,
  `validation/python/simulate_reml_variance_fractions.py`, with its report in
  `validation/README.md` ("REML and ML in the variance-explained table").
- Scripts that trace the difference of the precision weights from R's in the
  Perez 2022 dataset: `validation/python/export_perez2022_weight_inputs.py`,
  `validation/R/voom_trend_perez2022.R` and the `probe_perez2022_*.py`
  scripts. `validation/README.md` gives what they found.
- `validation/python/compare_runs.py` compares two runs of the cd4_treg
  comparison, as it compares two runs of a dataset. `validate_cd4_treg.py`
  also writes the prior of each run, a `run_info.json`, and the weights and
  residuals of the genes of the subset.

### Changed

- **scanpy is no longer installed with dreampy.** dreampy never imported it;
  the notebooks, the README and the validation scripts read `.h5ad` files
  with `anndata.read_h5ad`, which is the function `scanpy.read_h5ad` is. A
  script that imports scanpy installs it itself.

- **A mixed-model fit with fewer than one residual degree of freedom gets no
  test degrees of freedom computed.** Such a fit has the status
  `FitStatus.LOW_DF` in `fit_models`, where its degrees of freedom were
  computed and then masked. Neither Satterthwaite nor Kenward-Roger is now
  computed for it, nor the Kenward-Roger fall-back. In `fit_models` nothing
  that is reported changes; in `fit.diagnostics` the four counts of the
  Satterthwaite calculation (`hessian_negative`, `hessian_near_zero`,
  `df_not_computed`, `df_at_lower_limit`) of such a feature are `None`
  instead of numbers.
- **`fit_gene` and `fit_genes_parallel` mark such a fit.** Their result has
  `FeatureFit.low_df` True, `df_test` and `ddf_method` `None`, and the four
  counts `None`, and keeps its coefficients, standard deviations, sigma and
  theta. In 0.2.0 only `fit_models` set `low_df`, and these two functions
  returned the fit's test degrees of freedom and method.
- **`aggregate_pseudobulk` is faster.** It finds the groups and the sample
  metadata without a pass over every cell for each group and column, and does
  not check an integer or boolean matrix for values that are not whole
  numbers, which it cannot hold. Its result is unchanged: the samples, their
  names and order, the metadata with its dtypes, and the counts.
- **The validation scripts refuse to write into the stored outputs of a
  release.** `validate_wells2025.py`, `validate_perez2022.py` and
  `validate_cd4_treg.py` stop before writing when the output folder, or a
  folder above it within the dataset's data folder, is named for a release
  (`v0_2_0`) and already holds files. `WELLS2025_OVERWRITE=1`,
  `PEREZ2022_OVERWRITE=1` or `CD4_TREG_OVERWRITE=1` allows it. An empty
  output or reference variable (`WELLS2025_OUT`, `PEREZ2022_REF` and the
  like) is taken as unset.
- `validate_cd4_treg.py` writes by default to the folder of the installed
  version, `v0_2_1` for 0.2.1, and refuses a version that is not three
  numbers.
- `compare_runs.py` takes each run's time from its own `run_info.json`. It
  read every timing file of the run's configuration, so two runs of one
  configuration were reported with the same times.
- The code and notebook of the paper's figures, `utils/`, `plotting/`,
  `figures/` and `notebooks/figures.ipynb`, are under `paper/`. The notebook
  reads a named validation run of each dataset.

## [0.2.0] - 2026-12-19

The release in which the public API changes. Several changes alter results.
Read "Breaking changes" and "Behaviour changes" before upgrading.

To reproduce the fitting of 0.1.2, pass `restart=False`,
`boundary_check="none"` and `theta_upper=100` to `estimate_weights` and
`fit_models`.

### Breaking changes

- **`get_results` returns the table of one tested column, with a row for
  every feature.**
  - `coef` is one name, of a contrast or of a coefficient. A position, a
    boolean or a list raises `TypeError`, and a name the fit does not have
    raises `ValueError`; both messages list what can be asked for. 0.1.2
    took an index or a list, stacked the rows of several coefficients and
    adjusted them together.
  - `coef` may be left out only on a fit without contrasts that has exactly
    one column to test: its one column other than the intercept, or its
    only column. Otherwise leaving it out raises. 0.1.2 returned every
    coefficient but the intercept.
  - The arguments `p_value`, `lfc` and `number` are removed. Filter the
    table that is returned.
  - The column `coef` is gone, since a table is one column. The adjusted
    p-values are within that column, over the rows whose p-value is finite.
- **`get_results_multi_assay` takes one `coef`, by name, and requires it.**
  `p_value`, `lfc` and `number` are removed here too.
  - An assay whose fit does not have the column raises, naming the column
    and the assay. `on_missing="skip"` leaves such an assay out with a
    warning, and raises if no assay is left. A contrast skipped for one
    assay at fit time is such a case.
  - Fits that have had `ebayes` and fits that have not are not put in one
    table: the call raises and names the assays of each kind.
  - Any other error of an assay is raised. 0.1.2 turned every error into a
    warning, left the assay out, and could return an empty table.
  - There is one fit to an assay name. A fit's own `assay_name` is used in
    place of its key, and two fits that come to the same name raise
    `ValueError`, which gives the name and the keys. 0.1.2 put the rows of
    both under the one name.
- **`aggregate_pseudobulk` names the samples differently.** A sample is
  named by its groupby values joined with `:` in the order of `groupby`,
  `"celltype_A:donor_001"`. 0.1.2 named it by the text of a Python tuple,
  `"('celltype_A', 'donor_001')"`. With one groupby column the name is the
  value itself.
  - The names are in `obs_names` of the returned object and from there in
    `sample_names` of a fit. A script that selects samples by name, or takes
    a name apart, has to change; `name.split(":")` gives the values.
  - The order of the samples is unchanged.
  - A groupby value that contains `:` raises `ValueError`, which names the
    column and the value. Rename such values before aggregating. A colon in
    a column outside `groupby`, in a cell name or in a gene name is accepted.
  - `anndata` no longer warns that it transformed the names to text
    (`ImplicitModificationWarning`).
- **`DEResult` is removed.** Nothing in the package returned one. Several
  assays are a dictionary of fits by assay name, which is what
  `get_results_multi_assay` takes, and `summarize_fits` gives the table that
  `DEResult.summary()` gave. 0.1.2 had the class in `dreampy.de_types` and
  did not export it from `dreampy`.
- **`DEFit` loses three fields.** `test_space` and `design_warnings`, which
  nothing filled, are removed. The stored `df_satterthwaite` dictionary is
  removed too; `fit.df_satterthwaite` still reads, as a property that returns
  the same dictionary from `df_resid_test`, and it can no longer be assigned
  or passed to `DEFit(...)`.
- **`estimate_weights` takes `keep` in place of `diagnostics_surface` and
  `diagnostics_path`.** `keep=["diagnostics_path"]` is what
  `diagnostics_path=True` was, and `keep=["diagnostics_surface"]` what
  `diagnostics_surface=True` was. Passing either old argument is a
  `TypeError`. What is kept is stored where it was, in `gene_diagnostics`.
- **`FitStatus.SINGULAR` and `FitStatus.NO_VARIANCE` are removed.** Nothing
  assigned them. The other members keep their numbers.
- **`DEControl` is removed.** No function read it. The settings it listed are
  arguments of the fitting functions.
- **`fit_lmm` has no `restart_edge` argument,** and passing it is a
  `TypeError`. It acted only when the caller gave `theta_init` and the run
  ended with a variance parameter at zero: the fit was then run again from
  `fit_lmm`'s own start. A caller's start is now the only start of the first
  run; `restart` and `boundary_check` are what act on a fit after it. The
  field `restart_edge_triggered` is gone from `LMMResult` and from
  `OptimizationDiagnostics`.
- **A mixed model is fitted with the optimiser asked for, and with no
  other.** The default is Py-BOBYQA, a declared dependency of dreampy.
  - Without Py-BOBYQA a mixed model raises `ImportError`, before any feature
    is fitted, from `fit_models`, `estimate_weights` and the low-level
    fitting functions. 0.1.2 fitted every feature with L-BFGS-B and said
    nothing. A formula with no random effect does not need Py-BOBYQA.
  - If Py-BOBYQA raises on a feature, that feature is a failed feature with
    the error as its message, and `fit_lmm` called directly raises. 0.1.2
    warned and fitted the feature with L-BFGS-B.
  - L-BFGS-B runs only with `optimizer="lbfgsb"`.
- **`span="auto"` needs scikit-misc, and no other span is used in its
  place.** `"auto"` is the default of `estimate_weights` and chooses the span
  of the mean-variance trend as dreamlet does. Without scikit-misc, a
  declared dependency of dreampy, `estimate_weights` raises `ImportError`
  before any feature is fitted, and `lowess_smooth` and `loess_auto` raise it
  when called. 0.1.2 warned and smoothed with `span=0.5`, which gives other
  weights. A span given as a number does not need scikit-misc.
- **`optimizer` is `"bobyqa"` (the default) or `"lbfgsb"`.** `fit_lmm` took
  `"auto"`, its default, which meant Py-BOBYQA if installed and L-BFGS-B
  otherwise; `"auto"` now raises `ValueError`, as any other unknown value
  does.
- **`fit_lmm` checks `maxiter` and `tol`.** `maxiter` that is not a whole
  number and `tol` that is not a number raise `TypeError`; `maxiter` below 1
  and `tol` that is not finite or not above zero raise `ValueError`.
- **`fit_gene` and `fit_genes_parallel` refuse a keyword argument that
  `fit_lmm` does not take,** with `TypeError`, before anything is fitted.
  0.1.2 returned a failed feature for each gene of a mixed model and
  ignored the argument for a model with no random effect.
- **The low-level fitting functions default to `reml=True`.** `fit_lmm`,
  `fit_gene`, `fit_genes_parallel`, `profile_loglik`,
  `compute_satterthwaite_df_from_matrices` and `evaluate_deviance_surface_1d`
  of `dreampy.fitting` defaulted to maximum likelihood, while `fit_models`
  and `estimate_weights` defaulted to REML. All now use REML unless
  `reml=False` is passed.
  - A direct call that left `reml` out gets REML estimates where it got
    maximum likelihood ones: other variance components, residual standard
    deviation, standard errors and degrees of freedom for a model with a
    random effect. Pass `reml=False` for the earlier result. A fixed-effects
    fit does not depend on `reml`.
  - `compute_satterthwaite_df_from_matrices` takes the variance parameters
    of a fit, and its `reml` must match the estimator of that fit. The
    arrays cannot show which estimator produced them: variance parameters
    of a maximum likelihood fit passed without `reml=False` now give
    degrees of freedom for the REML criterion, and nothing warns.
  - `fit_models` and `estimate_weights` are unchanged; they pass `reml` to
    every function below them.
- **`fit_genes_parallel` and `fit_gene` return a `FeatureFit` for each
  feature, not a dictionary.** A result is read by attribute, and
  `result["sigma"]` raises. Renamed on the way: `beta` is `coefficients`,
  `Amean` is `ave_expr`, `df_satterthwaite` is `df_test`,
  `hit_lower_bound_per_re` is `hit_boundary` and `hit_lower_bound` is
  `at_boundary`. The keys `u`, `re_names`, `n_groups` and
  `restart_edge_triggered` have no field.
  `FeatureFit.from_dict()` converts a result in the old form, and
  `create_de_fit_from_results` accepts either. `fit_models` and
  `estimate_weights` return what they returned before.
- **`validate_formula(formula, metadata)` raises where it used to return a
  report.** It runs the checks that fitting runs and raises what fitting would
  raise. Metadata is required. On success it returns the parsed `Formula`.
  `FormulaValidation` is removed.
- **A `Formula` cannot be changed after it is built.** `Formula.terms` holds
  term objects, with the intercept control first. `fixed_terms` and
  `random_terms` are tuples and no longer list `0` or `1`. `remove_term` and
  `get_terms` are removed. `Formula(formula, columns=...)` checks the
  variables against the column names.
- **The cleaning functions of `dreampy.design` are removed:**
  `remove_constant_terms`, `drop_redundant_terms`,
  `drop_redundant_columns_qr` and `clean_design_matrix`. Every check is now
  made by `build_design`. `build_model_matrices` no longer takes
  `constant_tol`, `corr_tol` or `qr_tol`.
- **The word `intercept` is no longer a formula keyword.** Only `0`, `1` and
  `-1` control the intercept. A metadata column called `Intercept` or
  `intercept` is used as a column; 0.1.2 left it out of the model without a
  message. An unquoted `0`, `1` or `-1` is always an intercept control, so a
  column with such a name is written in backticks. Where a formula both asks
  for the intercept and removes it, removal wins.
- **An empty formula, or one without a tilde, raises.** 0.1.2 fitted an
  intercept-only model.
- **One argument, `verbose`, controls progress messages, and it is off by
  default.** `compute_tmm_factors`, `filter_by_expr`, `filter_samples`,
  `log2cpm`, `estimate_weights`, `fit_models` and `fit_genes_parallel` take
  `verbose=False`.
  - `quiet` is removed from the five preprocessing functions and
    `show_progress` from `fit_models`; passing either raises `TypeError`.
    For `quiet=False` or `show_progress=True` pass `verbose=True`; drop
    `quiet=True` and `show_progress=False`.
  - Nothing is printed. 0.1.2 printed to standard output: the preprocessing
    functions unless `quiet=True`, and the fit unless `show_progress=False`
    (`fit_genes_parallel`: unless `verbose=False`, which was not its
    default).
  - Progress messages are sent to the logger named `dreampy` at level
    `INFO`, with or without `verbose`. The package installs a `NullHandler`
    on that logger and configures nothing else, so by default nothing is
    shown. A caller who enables `INFO` for the logger receives the messages
    through their own handlers.
  - `verbose=True` enables `INFO` on that logger for the length of the call
    and writes the messages to standard error, unless a handler that
    receives them is already installed on the logger or on one above it;
    then they go to that handler only. The logger is left as it was found.
    The progress bar of the fit, which needs `tqdm`, is shown only with
    `verbose=True` and is written to standard error.
  - Warnings do not depend on `verbose`.
- **`build_model_matrices` no longer takes `verbose`** and always issues its
  `DesignWarning`s, as `build_design` does. Passing it raises `TypeError`.
  To silence the warnings use `warnings.catch_warnings()`.
- **`filter_samples` warns about an assay it drops.** An assay left with
  fewer than `min_samples` samples gives a `UserWarning` that names the
  assay and its number of samples. 0.1.2 printed a line for it, and only
  when `quiet` was not set.
- **`dreampy.fitting.KENWARD_ROGER_AVAILABLE` is removed.** The
  Kenward-Roger module is part of the package, so the flag was always
  `True`, and the label "Satterthwaite (KR unavailable)" in
  `ddf_method_used` could not be given to a fit; the label is removed with
  it. The flags of the optional dependencies stay.
- **Four messages of `ebayes` are reworded.** A fit whose `stdev_unscaled`
  or `df_resid_eb` is empty, or NaN for every feature, still raises
  `ValueError`; the message no longer ends with a reference to an
  unpublished list of defects.

### Behaviour changes

- **Without `ebayes`, the p-values of `get_results` for a mixed model use
  the test degrees of freedom of the column** (`fit.df_resid_test`: its
  Satterthwaite or Kenward-Roger degrees of freedom). 0.1.2 used the
  residual degrees of freedom of the feature, so such p-values change. With
  `ebayes`, and for a fixed-effects model, nothing changes: the table holds
  the fit's own t, p, log-odds and `z_std`.
- **Without `ebayes`, a standard error that is not a positive finite number
  gives NaN for t and p in `get_results`,** as it does after `ebayes`. An
  estimate over a standard error of zero gave an infinite t, and a negative
  standard error gave a t and a p-value that entered the adjustment.
Formula and design:

- **A random effect is no longer dropped because one level of its grouping
  variable coincides with one level of another grouping variable, or of a
  fixed factor.** An example is a processing cohort that holds exactly one
  donor. 0.1.2 removed a whole random effect in that case, and which one
  depended on the order of the terms in the formula. Both variances can be
  estimated from the other levels, and lme4 fits the model as written.
  dreampy now does too, and results change for such designs. The fit of
  `~ age + (1|donor) + (1|cohort)` on such a design is compared with
  `variancePartition::dream` in the tests.
- **A fixed term is no longer dropped whole because one of its columns
  duplicates a column of another term.** Only the redundant column is
  removed, the later one in the formula, with a message. 0.1.2 removed the
  whole later term, so the result depended on the order of the terms.
- **Two fixed columns that are nearly but not exactly collinear are both
  kept,** with a warning that names them. 0.1.2 removed the later term.
- **A covariate that varies by less than 1e-7 of its size is removed as
  constant,** with a message. An example is a column of values near 1e8 that
  differ by about 1.
- **A formula now stops with an error, where 0.1.2 fitted something else,
  when:** one variable is written both as a fixed term and as a grouping
  variable; a numeric variable has a value that is not finite; two
  coefficients would have the same name; a column has values of mixed type or
  holds dates; the metadata has a duplicated column name or column names that
  are not text.
- **A random effect whose groups are unions of the levels of a fixed factor
  is removed, with a message.** Its indicator columns lie within the space of
  the fixed-effect columns, so its variance cannot be estimated. 0.1.2
  removed a random effect only when it matched a fixed term one-to-one.
- **In a formula without an intercept, a one-level factor written before
  another factor is kept as a column of ones,** and the other factor is
  reference coded. 0.1.2 removed the one-level factor and gave the other a
  column for every level. The model is the same; the coefficients mean
  different things.
- **The cleaned formula keeps the terms in the order written,** and no longer
  shows a `1` that was written beside other terms. The note that all fixed
  effects were dropped is no longer issued.
- **Each message about a rewritten or weak design is warned once,** as a
  `DesignWarning`. 0.1.2 repeated it from `fit_models` and
  `estimate_weights`.

The data given to a fit:

- **`fit_models` and `estimate_weights` stop on a weight that is not positive
  and finite, on weights or a response of the wrong shape, and on a response
  value that is not finite.** The error says how many values in how many
  features are affected. 0.1.2 raised a weight below 1e-10 to 1e-10 without a
  message, and one bad value stopped the whole call under a fixed-effects
  formula but only one gene under a mixed-model formula. A weight of zero is
  not a way to leave a sample out; remove the sample.
- **A feature whose response has a variance below 1e-5 is a failed feature,**
  and so is one that the fixed-effect columns reproduce exactly. 0.1.2
  reported each as a success with a residual standard deviation near 1e-15.
  Neither takes part in the mean-variance trend of `estimate_weights`.
- **A feature whose first fit fails in `estimate_weights` gets no weights:**
  its row of the weights is NaN, `estimate_weights` warns once with the
  count, and `fit_models` reports the feature as failed. 0.1.2 gave it a
  weight of 1 in every sample without a message.
- **`estimate_weights` given an AnnData and `metadata` raises.** It reads the
  metadata of an AnnData from `.obs`, and 0.1.2 ignored the argument without
  a message. `fit_models` given both compares the sample names of the two.

Mixed-model fits:

- **A mixed-model fit with fewer than one residual degree of freedom is not
  reported.** In such a fit the random effects reproduce the data and no
  residual variance is left to estimate. The feature has the status
  `FitStatus.LOW_DF`, NaN for every statistic, and no part in empirical
  Bayes; `failed_genes()` lists it and the printed summary of the fit counts
  it. 0.1.2 reported such a fit as a success, with a standard error after
  empirical Bayes that could be many times too large. dreamlet drops such
  genes. This matters for small assays with more than one random effect.
- **Theta has no upper bound by default.** 0.1.2 stopped each theta at 100.
  `theta_upper` sets a bound.
- **A fit whose optimiser exits with a warning or error flag is restarted
  once from where it stopped.** It counts as converged if the restart exits
  cleanly, or exits at the same value of the criterion. Some genes that 0.1.2
  reported as failed are now fitted. A fit that stops at its evaluation limit
  is no longer counted as converged without that restart.
- **A fit that ends with a theta at zero is checked:** each zero theta is
  moved a small step inside, and the fit is restarted if the criterion
  improves. A few fits in a hundred thousand leave the boundary.
- **Satterthwaite degrees of freedom are no longer too low when a variance
  parameter is at zero.** They are computed from finite differences, which
  need a point a step below each parameter. Below a theta of zero 0.1.2 used
  zero itself; the point is now evaluated at its mirror point, which has the
  same value because the criterion depends on theta through its square. A
  random effect whose theta is zero then has no part in the degrees of
  freedom, and a fit with every theta at zero has n - p. The change is
  small for most features and largest where the criterion is nearly flat in
  the theta at zero; `validation/python/satterthwaite_sensitivity.py`
  measures it on the validation data. Features with no theta within 1e-4 of zero
  are unchanged. The p-values of a mixed model change with the degrees of
  freedom; the moderated t-statistics do not.
- **Satterthwaite degrees of freedom no longer depend on the units of the
  data, and a calculation that fails is no longer reported as n - p.** The
  degrees of freedom are a ratio whose units cancel. Until now the
  denominator, the variance of the coefficient's variance, was compared with
  1e-15 before the ratio was taken, and anything at or below that was given
  n - p: a covariate on a large scale, or a response in small units, could
  get n - p for that reason alone, which makes p-values too small. A
  denominator that was not a number, or was negative, got n - p in the same
  way. Now the ratio is taken as it is and then limited to between 1 and
  n - p; a denominator of exactly zero gives n - p; and one that is not
  finite, or is negative, gives NaN for the degrees of freedom and the
  p-value of that coefficient. The feature keeps its status, estimates and
  standard errors. `fit_models` warns once for a call with the number of
  features that have such a coefficient, and
  `compute_satterthwaite_df_from_matrices` warns when it returns one.
  lmerTest applies no limit of either kind. For a fit whose Hessian is not
  positive definite the result can still depend on the units, as it does in
  lmerTest, because the directions left out of its inverse are chosen by an
  absolute limit.
- **Satterthwaite degrees of freedom are computed with Richardson
  extrapolation,** as lmerTest computes them with numDeriv: each derivative
  is a central difference at four step sizes, combined so that the leading
  error terms cancel. 0.1.2 used one central difference with a step of
  1e-4. At R's own estimates the degrees of freedom agree with lmerTest to
  2e-7 on the reference designs, and to 1e-4 for a gene whose criterion is
  nearly flat in a variance parameter; the tests hold both. The result is
  also less sensitive to rounding, and the calculation takes longer.
  `satterthwaite_eps`, and `eps` of
  `compute_satterthwaite_df_from_matrices`, now set the step of a variance
  parameter at or near zero only, as numDeriv's `eps` does; the default,
  1e-4, is unchanged.
- **The Hessian in the Satterthwaite degrees of freedom is inverted as
  lmerTest inverts it,** over the directions whose eigenvalue is above 1e-8.
  0.1.2 inverted it directly, so that a direction of negative or nearly zero
  curvature contributed a negative or a very large term and the degrees of
  freedom of such a feature were arbitrary. A feature whose Hessian is
  positive definite is unchanged up to rounding. The warning "Hessian is
  singular, using pseudoinverse" is no longer raised. A Hessian with a value
  that is not finite now gives missing degrees of freedom and the warning
  "Failed to compute varpar_vcov"; 0.1.2 returned the residual degrees of
  freedom for it without a warning.
- **A mixed-model fit that did not converge says so.** Its message in
  `fit_messages` is "Fit did not converge", "Residual variance is not finite"
  or "Residual variance is zero", as for a fixed-effects fit; 0.1.2 gave
  "LMM did not converge or produced invalid sigma" for all three. The
  feature is a failed feature with NaN statistics, as before.
- **`fit.diagnostics` keeps the record of the optimiser's run for a
  mixed-model fit that did not converge.** 0.1.2 dropped it, so the exit
  flag of such a fit could not be read. `voom_info["gene_diagnostics"]` from
  `estimate_weights` keeps it too.
- **`fit.ddf_method` is the method asked for,** resolved once for the assay
  (`"adaptive"` by the number of samples). 0.1.2 took it from the first
  feature that reported one, so one feature's Kenward-Roger fallback could
  label the whole fit. What each feature got is in `fit.ddf_method_used`.
- **A `DEFit` whose names do not match its arrays is refused:** `coef_names`
  must have one name per design column, and `test_names` one per column of
  `coefficients`, ending with `coef_names`.
- **Asking `estimate_weights` for optimiser diagnostics a model cannot have
  raises.** A diagnostics name for a model without a random effect, which
  includes one whose random effects the design removed, and
  `"diagnostics_surface"` for a model with more than one random effect, each
  raise before anything is fitted. 0.1.2 ignored the first and skipped the
  second without a message.
- **`estimate_weights` computes no test degrees of freedom.** Its first,
  unweighted fits ran the Satterthwaite calculation for every mixed-model
  feature, and the Kenward-Roger adjustment below 20 samples, and used
  neither. They are skipped, which makes `estimate_weights` faster; the
  weights are unchanged. In `voom_info["gene_diagnostics"]` the counts
  `hessian_negative` and `hessian_near_zero` are now `None`, and a warning
  from the degrees-of-freedom calculation is raised once, by `fit_models`,
  where it was raised by both functions.
- **The Satterthwaite calculation computes the covariance matrix of the
  coefficients, and its derivative in the variance parameters, once for a
  feature,** where it repeated every solve for each coefficient, and it keeps
  each solve by its variance parameters, so that a point of the finite
  differences that moves only the residual standard deviation costs none. With
  two random effects that is 41 factorizations for a feature where there
  were 96 with two coefficients and 144 with four. The degrees of freedom
  are unchanged, to the last bit where this was compared. The private
  functions `_compute_var_beta_at_varpar`, `_compute_gradient_var_beta` and
  `_compute_varpar_vcov` of `dreampy.fitting` are removed.
- With Kenward-Roger as the method, the Satterthwaite degrees of freedom are
  computed only for a feature that falls back to them. They used to be
  computed for every feature and discarded wherever the adjustment was
  applied. Fits by REML with `ddf="Kenward-Roger"`, or with the default
  `"adaptive"` below 20 samples, are faster. No estimate, standard error, degree of freedom, p-value or
  `ddf_method_used` label changes, for a feature the adjustment is applied to
  or for one that falls back. What changes is a feature's diagnostics: for a
  feature the adjustment is applied to, `hessian_negative`,
  `hessian_near_zero`, `df_not_computed` and `df_at_lower_limit` are now
  `None`, where they were counts of a calculation its results did not use. A
  feature that falls back has them as before. A warning that the discarded
  calculation had failed is no longer raised for such a feature.
- `ebayes` computes its t-statistics, p-values and log-odds for every
  feature and column at once, where it looped over them, and makes t and p
  in one routine, `dreampy.ebayes.t_statistic_and_p_value`. No
  statistic changes, to the last bit where this was compared, with one
  exception: a standard error that is infinite gives NaN for t, p and
  `z_std`, as one that is zero, negative or NaN already did. It gave a t of
  0 and a p of 1.
- **Kenward-Roger is left for Satterthwaite where the adjusted covariance is
  ill-conditioned, and the test does not depend on units.** A feature falls
  back when the correlation matrix of the adjusted covariance of its
  coefficients has a condition number above 1e6, and is labelled
  `Satterthwaite (KR fallback: ill-conditioned adjusted covariance)` in
  `fit.ddf_method_used`. 0.1.2 fell back only where the adjusted matrix was
  not positive definite. dream tests the matrix itself, in the units of the
  data, so that rescaling a covariate changes the method: in the reference
  used to test this, with age in months in place of years, R leaves
  Kenward-Roger for every gene and its degrees of freedom change with it.
  dreampy gives the same method and the same statistics in both units.
  With or without contrasts.
- **A coefficient or contrast whose Kenward-Roger degrees of freedom cannot
  be computed has NaN for them and for its p-value,** in that column only.
  The feature keeps its adjusted standard errors, its other columns and its
  status, and is labelled `Kenward-Roger (df not computed: <reasons>)`, with
  each reason once, in the order of the columns: `zero variance`,
  `not finite` or `below zero`. `fit_models` counts such a feature in the
  one warning it gives for coefficients without test degrees of freedom,
  whose text now covers both methods.
- **`squeezeVar`, and `ebayes` through it, raise where the prior cannot be
  estimated.** With three or more features of which fewer than two are
  usable, the error is `ValueError("Could not estimate prior df ...")`. A
  feature is usable when its residual degrees of freedom are finite and above
  zero and its variance is finite and not negative. They returned the
  variances unshrunk, with a prior variance that was a median or 1. This is
  stricter than limma 3.66.0 on purpose: limma raises with no usable
  feature and returns the variances unshrunk with exactly one. The same
  error is raised, as in limma, where the degrees of freedom are unequal and
  fewer than two variances are positive. One or two features in total are
  still returned unshrunk with `df_prior` of 0 and no error; their prior
  variance is now the median over the usable features, and NaN where there
  is none, and a feature with missing degrees of freedom gets NaN for its
  posterior variance there as it does everywhere else.

### Fixed

- A covariate on a very large scale, about 1e9 or more, no longer causes the
  intercept or other columns to be dropped as rank deficient. 0.1.2 fitted
  such a model without its intercept, with only a warning. The rank of the
  fixed-effect columns is now tested on columns scaled to unit length.
- `estimate_weights` with AnnData input and fewer than three usable fits
  returns uniform weights, as array input does. 0.1.2 raised `KeyError`.
- **Kenward-Roger degrees of freedom of exactly 4 are reported as 4.** 0.1.2
  reported them as infinite. The value is exactly 4 for a coefficient that
  varies between the levels of a random effect and not within them, in a
  balanced design without weights where the levels less the coefficients
  between them leave 4: an age or a group across 6 donors, say. One term of
  the formula is then exactly zero, and the function stopped there and
  returned "no limit" where pbkrtest divides and gets 4. After `ebayes` the
  total degrees of freedom of such a coefficient were the pooled limit, and
  its p-values too small. Other coefficients, and fits with Satterthwaite
  degrees of freedom, are not affected. `dreampy.kenward_roger.lb_ddf` now
  follows pbkrtest's `Lb_ddf` step for step, and is tested against it on
  the Design D reference at R's own estimates.
  - Where the formula has no answer, the degrees of freedom are NaN: a value
    that is not finite or is below zero, or a coefficient whose variance is
    zero. 0.1.2 returned infinity for the first and the last and 1 for a
    value below zero. A value from 0 to 1 is reported as 1, as before, and
    there is no upper limit, as before.

### Added

- **`summarize_fits(fits)` gives one row for each assay of a dictionary of
  fits,** with the columns `assay`, `n_genes`, `n_samples`, `n_success`,
  `n_failed`, `eb_applied` and `n_boundary`, as `DEResult.summary()` had
  them. The name of an assay is the fit's own `assay_name` where it has
  one, and its key otherwise. An empty dictionary and two fits that come to
  the same name raise `ValueError`; something that is not a dictionary, or
  a value that is not a fit object, raises `TypeError`.
- **`get_results` says what each row holds,** in new columns after the
  statistics.
  - `status`: `success`, `boundary`, `failed` or `low_df`. The last two are
    features without a usable fit, and their statistics are NaN.
  - `statistics`: `moderated` where `ebayes` was run and its prior degrees
    of freedom are above zero; `ordinary` where it was not run, or was run
    on fewer than three features and shrank nothing; `unavailable`, for a
    row alone, where the feature has a fit and the column has no test
    degrees of freedom, so that there is an estimate and a t and no
    p-value. A feature without a fit carries the word of the rest of the
    table. A row is left out of the adjustment when its p-value is not
    finite, whatever this column says.
  - `ddf_method`, for a mixed model: what produced the feature's test
    degrees of freedom, from `fit.ddf_method_used`. A fixed-effects table
    does not have the column; in a multi-assay table with both kinds of
    fit it is missing for the rows of a fixed-effects assay.
  - `b` and `z_std` are there whenever `ebayes` was run.
- `fit_models(..., contrasts=, on_invalid="raise")`: contrasts are fitted
  with the model, for fixed-effects models and for mixed models with
  Satterthwaite degrees of freedom.
  ([#2](https://github.com/sbwells22/dreampy/issues/2),
  [#3](https://github.com/sbwells22/dreampy/issues/3)) `contrasts` is a
  dictionary by contrast name, as `dp.make_contrasts` takes, or the DataFrame
  it returns, and is checked against the design before any gene is fitted.
  The fit holds the contrasts in front of the coefficients, as dream does:
  `fit.test_names` is the contrast names and then `coef_names`, and
  `coefficients`, `stdev_unscaled`, `df_resid_test` and every statistic
  `ebayes` adds have a column for each. `fit.contrast_matrix` and
  `fit.contrast_names` record what was tested. `coef_names`,
  `design_matrix`, `cov_unscaled` and `model_coefficients` are unchanged,
  and the coefficient columns, the prior and `s2_post` are the same numbers
  as without contrasts. `dp.get_results(fit, coef="late_vs_early")` returns
  the table of a contrast; a contrast is asked for by name.
  - For each feature a contrast with weights l has the estimate l'β, the
    unscaled standard deviation sqrt(l'Cl) from that feature's
    `cov_unscaled`, and test degrees of freedom of n − p for a fixed-effects
    model or the Satterthwaite value of l for a mixed model, within the
    limits a coefficient's has.
  - **With weights, the standard error of a fixed-effects contrast differs
    from dream's, and dreampy's is the exact one.** limma's `contrasts.fit`,
    which dream uses, takes the standard deviation of a contrast from the
    correlation matrix of the unweighted design for every gene, which is
    exact only when a gene's weights are equal. dreampy computes it from
    each gene's own weights. On the Design D reference, with weights between
    0.5 and 2.5, dream's value is 1.2% from the exact one at the median and
    15% at most; t, the p-value and the log-odds of the contrast differ
    accordingly. Estimates, and everything about the coefficients, agree.
    Without weights the two agree to rounding.
    `validation/python/limma_contrast_approximation.py` shows the size of
    the difference for other spreads of weights.
  - `on_invalid="skip"` fits without a contrast of a dictionary that names a
    coefficient the model does not have, with one `ContrastWarning`, for
    fitting one set of contrasts to several assays; if every contrast is
    skipped the fit is the fit without contrasts. Any other fault raises,
    and a DataFrame is always checked strictly.
  - A feature with no fit, failed or `LOW_DF`, is NaN in every column.
  - With Kenward-Roger degrees of freedom, which includes `ddf="adaptive"`
    with fewer than 20 samples, a contrast has its standard deviation from
    the adjusted covariance of the feature and the Kenward-Roger degrees of
    freedom of its own row, as pbkrtest computes them. A feature that falls
    back to Satterthwaite has the Satterthwaite values of its contrasts and
    the unadjusted standard deviations.
  - `fit_gene`, `fit_genes_parallel`, `fit_lm` and `fit_lmm` take `contrasts`
    as a (p, k) array, used as given, and
    `compute_satterthwaite_df_from_matrices` takes `hypotheses`, rows of
    weights on the coefficients, and returns the degrees of freedom of each.
  - `dreampy.contrasts.check_contrasts` takes `on_invalid` and returns `None`
    when every contrast was skipped.
- `dp.make_contrasts` and `dp.coef_names`: contrasts can be built and
  checked.
  `dp.coef_names(formula, metadata)` gives the coefficient names of a model
  before any fit. `dp.make_contrasts(formula, metadata, contrasts=None,
  pairwise=None)` returns a DataFrame with a row for each coefficient and a
  column for each contrast; a design can be given in place of the formula and
  metadata, and both functions take `on_redundant` as the fitting functions
  do. `contrasts` is a dictionary by contrast name, each value an
  expression (`"stage_late - stage_early"`, `"(a + b) / 2 - c"`) or a
  dictionary of weights by coefficient name. An expression is parsed, never
  evaluated as code: coefficient names, numbers, `+ - * /`, parentheses and a
  minus sign, linear in the coefficients. A name that is not a valid
  identifier is written between backticks, as in
  `` "`stage_late-MS` - `(Intercept)`" ``. `pairwise` names a categorical
  fixed variable, or a list of them, and generates every level against every
  earlier level, named `late_vs_early` for late minus early, with or without
  an intercept in the formula. Refused, each with a message that says what to
  change: a name that is not a coefficient, a column the design removed, a
  contrast with every weight zero, and a contrast with the name of a
  coefficient or of another contrast. A contrast with one non-zero weight,
  and in a model without an intercept one whose weights do not sum to zero,
  is built with a `dp.ContrastWarning`. A weight counts as zero below
  `sqrt(eps) * max(1, largest absolute weight)`, which for weights no larger
  than one is the tolerance of `variancePartition::makeContrastsDream`.
- `Design.factor_levels`: the levels of each categorical fixed variable of a
  design, the reference level included, which has no column.
- `FeatureFit`, the typed result of fitting one feature, exported from
  `dreampy`.
- `DEFit` fields: `test_names`, the names of the columns of the per-column
  arrays (equal to `coef_names` until contrasts are fitted);
  `model_coefficients`, a view of the model's own coefficients; `col_to_term`
  and `design_messages`, from the design; `grouping_index` and
  `random_effect_levels`, each sample's member of each grouping variable and
  the members' labels; `ddf_method_used`, per feature. `residuals`,
  `fitted_values` and `random_effect_variances` exist and are `None` for now.
- `fit.random_effects`: for a mixed model, the effect of each member of each
  grouping variable (each donor, each batch), as `lme4::ranef` gives them.
  It is a dictionary by grouping variable, each entry an array with a row
  for each feature and a column for each member, in the order of
  `fit.random_effect_levels`. The effects are exactly zero where the
  feature's variance for that grouping variable is exactly zero. A feature
  with no usable fit has NaN, and a model without a random effect has
  `None`. `FeatureFit.random_effects` holds the effects of one feature. At
  R's own variance parameters they agree with lme4 2.0-6 to 1e-10 on a
  reference of 160 fits.
- `keep` on `fit_models`: a list of names of what to store on the fit beyond
  what is always there. `"residuals"` and `"fitted_values"` fill
  `fit.residuals` and `fit.fitted_values` with the arrays that
  `dp.residuals(fit, response)` and `dp.fitted_values(fit)` give for the same
  fit. `"diagnostics_path"` and `"diagnostics_surface"` add, to each
  feature's entry of `fit.diagnostics`, the variance parameters the optimiser
  visited with the criterion at each, and the criterion on a grid of 100
  values of the variance parameter from 0 to 5; `fit_models` could not be
  asked for either before. The default keeps nothing. One name may be given
  as a string. A name that is not known raises and lists the names; so do a
  diagnostics name for a model without a random effect and the surface for a
  model with more than one. `"random_effect_variances"` raises
  `NotImplementedError`: it is reserved. No estimate changes with `keep`.
- `fitted_values`, `residuals` and `partial_residuals`, exported from
  `dreampy`: three functions of a fit, each returning an array of features
  by samples on the scale of the response, not weighted.
  `dp.fitted_values(fit)` is the fixed part of the model plus the member
  effects of its random effects, as `lme4::fitted` gives it.
  `dp.residuals(fit, response)` is the response minus that. The fit does not
  keep the response, so it is passed again, as an array or an AnnData; an
  AnnData must have the fit's feature and sample names in the fit's order.
  `dp.partial_residuals(fit, response, term)` is the residual plus what one
  term contributes: a numeric variable, a categorical variable (all its
  columns), or a grouping variable (each sample's member effect). In all
  three, `random_effects` says whether the result contains the member
  effects: `True` by default for fitted values, `False` for the two kinds of
  residual. `intercept=True` on `partial_residuals` adds the intercept, so
  that the values are on the scale of the response. A term the fitted model
  does not have raises, with the model's terms and the messages of its
  design; so do the intercept as the term, `intercept=True` on a model
  without an intercept, a grouping variable as the term with
  `random_effects=True`, a response of another shape, and a response value
  that is not finite. A feature with no usable fit has NaN. Given R's own
  coefficients and member effects, the three reproduce lme4 2.0-6 to 1e-10 on
  the same reference.
- `fit.cov_unscaled`: for each feature, the covariance matrix of the model
  coefficients divided by the residual variance, in the order of
  `coef_names`. The square roots of its diagonal are `stdev_unscaled`. It is
  the Kenward-Roger adjusted matrix for a feature whose standard errors are
  adjusted, and the unadjusted one where the adjustment was asked for and not
  applied (see `ddf_method_used`). A feature with no usable fit has NaN in
  every entry, and so has one whose design cross-product could not be
  factorized. `FeatureFit.cov_unscaled` holds the matrix of one feature.
- The diagnostics of a mixed-model feature record how many eigenvalues of the
  Hessian behind its Satterthwaite degrees of freedom are below -1e-8
  (`hessian_negative`) and within 1e-8 of zero (`hessian_near_zero`). Those
  directions are left out of the Hessian's inverse; lmerTest warns of each.
  Both are `None` when no test degrees of freedom were asked for.
- The same diagnostics record how many coefficients have no Satterthwaite
  degrees of freedom because the calculation failed (`df_not_computed`), and
  how many had a ratio below 1 and are held at 1 (`df_at_lower_limit`). Both
  are `None` when no test degrees of freedom were asked for, or the Hessian
  could not be used.
- `create_de_fit_from_results` takes `design` and `ddf_method`.
- `build_design(formula, metadata)` builds the design of a model once: the
  matrices, the coefficient names, the term of each column, and the members
  of each grouping variable. `fit_models` and `estimate_weights` accept the
  `Design` in place of a formula and then do not check the formula again.
  Metadata passed together with a design is an error.
- `on_redundant`, on `build_design`, `build_model_matrices`,
  `validate_formula`, `fit_models` and `estimate_weights`. With `"drop"`, the
  default, a redundant term or column is removed with a message. With
  `"raise"` every such removal is an error instead, and one error lists them
  all.
- Backtick quoting in a formula, for a column whose name holds `+`, `-`,
  spaces or parentheses. An unquoted term that exactly matches a column name
  is that column.
- `restart` and `boundary_check` on `fit_models`, `estimate_weights` and the
  low-level fitting functions. `boundary_check` is `"step"` (the default),
  `"two_start"` or `"none"`. `"two_start"` fits each boundary gene a second
  time from another start and keeps the better point, at a cost in run time
  that the README gives.
- `theta_upper`, on the same functions, with a default of no bound.
- `optimizer`, `maxiter` and `tol` on `fit_models`, `estimate_weights`,
  `fit_genes_parallel` and `fit_gene`, checked before any feature is
  fitted, for a formula with no random effect too. `maxiter` does not mean
  the same for the two optimisers: Py-BOBYQA may evaluate the criterion up
  to ten times that number in one run, and L-BFGS-B may take that number of
  iterations.
- `FitStatus.LOW_DF` is now assigned (see "Behaviour changes").
- `estimate_weights` returns `no_weights`, a boolean array that marks the
  features without weights.
- `envs/r_reference_0_2_0.yml` and its lock, which record the R environment
  for the reference values of this release: that of 0.1.2 with lme4 named at
  2.0-6 and edgeR added.
- Tests that compare a fit with two random effects, one level of which
  coincides, with `variancePartition::dream` 1.40.2. The reference values are
  in `tests/data/dream_reference/`.
- A second tutorial notebook, `notebooks/tutorial_contrasts.ipynb`: a factor
  of three levels, with every pair of levels compared by contrasts, in the
  form with an intercept and in the `~ 0 +` form
  ([#2](https://github.com/sbwells22/dreampy/issues/2),
  [#3](https://github.com/sbwells22/dreampy/issues/3)).
- The tutorial dataset in `data/tutorial/` is regenerated by
  `notebooks/generate_tutorial_data.py`. `condition` has three levels,
  `control`, `mild` and `severe`, where it had `control` and `case`, and the
  donors are 36 where they were 40. `notebooks/tutorial.ipynb` compares
  `control` with `severe`. Results from the earlier file are not those of
  the new one.

## [0.1.2] - 2026-11-30

A release for statistical fidelity. Several fixes change results, and three
turn a silent problem into an error or a missing value. Read "Behaviour
changes" before upgrading. Nothing a script written for 0.1.1 relies on is
removed or renamed.

### Behaviour changes

- **Fixed-effects fits whose genes vary no more than chance predicts now
  receive full variance moderation.** Empirical Bayes estimates how strongly
  to shrink each gene's residual variance toward a shared value. When the
  variances are no more spread out than sampling alone would produce, limma
  shrinks completely: every gene gets the pooled variance, and the test uses
  the pooled degrees of freedom. dreampy 0.1.1 applied no shrinkage at all in
  this case (see "Fixed"). It now matches limma, and `df_prior` is reported
  as `inf` for such a fit. P-values change for every gene in an affected
  assay. This is rare in real expression data, where genes differ in
  variance, and more likely with few genes or with simulated data.
  Mixed-model fits are not affected.
- **The variance floor used when the prior is estimated is 1e-5 times the
  median residual variance**, as in limma. It was 1e-15 times the median.
  Only a fixed-effects assay containing a gene whose variance is more than
  100,000 times smaller than the median is affected; in such an assay the
  estimated prior changes, and with it the moderated statistics of every
  gene.
- **`squeezeVar` keeps exact-zero variances when it estimates the prior**, as
  limma does. They used to be dropped without notice. With equal residual
  degrees of freedom a zero is raised to the floor above and a warning is
  given, in limma's words. When more than half the variances are zero, a
  second warning says the result is unreliable. With unequal residual degrees
  of freedom a zero is raised to 1e-12 times the median of the positive
  variances, with no warning, again as in limma. In every case the gene's own
  moderated variance is computed from its original value.
- **`squeezeVar` returns one or two variances unshrunk**, with `df_prior` of
  0, as limma does. Two variances used to be shrunk toward each other.
- **A very small estimated `df_prior` is returned as it is.** Values below
  1e-6 used to be replaced by 0. limma has no such rule. A prior that weak
  changes the moderated variances by a negligible amount either way.
- **`joblib` is now a required dependency**, and a new optional extra,
  `parallel`, installs `tqdm` (progress bar) and `threadpoolctl` (thread
  limits): `pip install ".[parallel]"`. Fitting already needed `joblib`; it
  was only missing from the declared dependencies.
- **A gene whose fit failed now reports NaN for every fitted statistic.** A
  fit fails when it raises an error, does not converge, or has a residual
  variance that is zero or not finite. Such a gene used to keep whatever
  numbers the optimiser left behind, and went on to receive a t-statistic and
  a p-value like any other gene. Now its coefficients, standard errors,
  residual standard deviation, variance components and degrees of freedom are
  NaN on the fit object, and so are its moderated statistics after `ebayes`
  and its row in `get_results`. Its status, its message in `fit_messages` and
  its average expression are kept.
- **A gene with a residual variance of exactly zero is a failed gene and
  reports NaN.** This differs from limma on purpose. limma gives such a gene
  a moderated t-statistic and warns the analyst to filter it. dreampy gives
  it no statistic and warns: a warning alone can be ignored, and a missing
  value cannot be misread. `squeezeVar` called directly still treats zeros as
  limma does (see above).
- **Failed genes no longer influence the other genes.** They used to
  contribute to the variance prior and to the prior of the B-statistic. In an
  assay with failed genes, the moderated statistics of the remaining genes
  can therefore shift slightly, and their adjusted p-values are computed over
  the genes that were fitted.
- **`ebayes` warns once per call when any gene failed**, giving the number of
  failed genes and pointing to `fit.failed_genes()` and `fit.fit_messages`.
  Nothing used to tell the user.
- **Failure messages name the cause.** A zero-variance gene used to carry the
  message "Fit did not converge", although its fit had converged. The
  messages are now the fitter's own error text, "Fit did not converge",
  "Residual variance is not finite" or "Residual variance is zero".
- **Boundary fits are no longer listed as failures.** A boundary fit
  converged with a variance component estimated at zero, which is a valid
  result. `failed_genes()` now lists failed genes only, and
  `successful_genes()` includes boundary fits. Anyone who filtered on
  `failed_genes()` was discarding them: in the two validation datasets,
  boundary fits are 18% (Wells 2025) and 39% (Perez 2022) of all gene fits.
- **The multi-assay `summary()` counts boundary fits under `n_success`** and
  reports their number in a new last column, `n_boundary`. `n_failed` now
  counts failed fits only, so `n_success + n_failed` equals `n_genes`.
- **Variance components are NaN, not 0, for a gene with no estimate.** This
  applies to `sigma_u` and `theta` on the fit object and in the dictionary
  `estimate_weights` returns. A value of 0 read as "no donor effect"; it now
  appears only where zero was actually estimated.
- **A coefficient with a standard error of zero gets a NaN t-statistic** from
  `ebayes`, where it used to get 0 and a p-value of 1. limma would report an
  infinite t-statistic.
- **A random effect is no longer dropped as "collinear" with a numeric
  covariate.** With a formula such as `~ age + (1|donor)`, dreampy 0.1.1
  removed the donor term whenever every donor had a different age, warned
  that it was "collinear with fixed effect 'age'", and fitted a fixed-effects
  model (see "Fixed"). The term is now kept and the assay is fitted as a
  mixed model, as lme4 and dreamlet fit it. For an affected design the
  standard errors, degrees of freedom, t-statistics and p-values all change;
  the old ones treated repeated samples from one donor as independent, which
  makes donor-level covariates look more significant than they are. A design
  is affected when a numeric covariate is constant within each level of a
  grouping variable and different in every level, with more than two levels.
  Designs in which two groups share a value were already fitted correctly,
  and so were designs whose covariates are factors.
- **A design with no more samples than fixed-effect columns now raises an
  error.** With as many columns as samples the model reproduces every gene
  exactly and there is no residual variance to estimate. dreampy 0.1.1 fitted
  such a design anyway and returned each gene as converged, with a residual
  standard deviation that was rounding noise. `fit_models` and
  `estimate_weights` now stop before any gene is fitted. The message gives
  the number of samples, the number of columns and their names. The columns
  are counted after design cleaning, so a design that cleaning rescues, for
  example by dropping a duplicated column, is still fitted. If cleaning
  dropped anything, the message also lists the columns the design had before
  cleaning and what cleaning reported, and no cleaning warning is issued
  ahead of the error: with more columns than samples, cleaning drops columns
  until the counts are equal, and which ones it drops is arbitrary. A design
  with one more sample than columns is fitted as before.
- **A random effect whose grouping variable has one level per sample now
  raises an error.** Such a random intercept cannot be separated from the
  residual. dreampy 0.1.1 fitted it, with the variance parameter running to
  the limit of the search, or dropped the term under an unrelated reason. The
  error names every grouping variable at fault with its number of levels. It
  is raised before design cleaning, and after the checks of the formula and
  of missing values. lme4 stops in the same case. dreamlet does not: it
  removes a text or factor variable with one example per level without a
  message and fits the smaller model. dreampy follows lme4, because a model
  that is silently changed can be misread and an error cannot. A grouping
  variable with one fewer level than samples is fitted as before.

### Fixed

- Empirical Bayes returned unmoderated statistics when the residual
  variances showed no excess spread. The prior degrees of freedom were set to
  0 where limma sets them to infinity, and the code that applies full
  shrinkage could not be reached.
- The comment and docstring for the variance floor described a rule that
  limma does not use.
- The `DEFit` documentation said failed genes propagate NaN through `ebayes`
  and the results table. They did not; now they do.
- Design cleaning dropped a random-effect grouping variable whenever its
  levels mapped one-to-one onto the values of a fixed term, without asking
  whether that term was numeric. A numeric covariate adds a single column to
  the design and cannot stand in for the indicators of more than two groups,
  so the two are not collinear. The rule now applies only to a categorical
  term, or to a numeric term with exactly two distinct values. dreamlet has
  no check of a grouping variable against a fixed term; this one is dreampy's
  own, and it is kept for the cases where the variance component really
  cannot be told apart from the fixed effects.
- The docstrings in `design.py` cited variancePartition for
  `removeConstantTerms` and `dropRedundantTerms`. Both are in dreamlet.

### Added

- Tests that compare `squeezeVar` and `eBayes` with limma 3.66.0 on
  constructed inputs, with the reference values in
  `tests/data/limma_reference/`.
- `envs/r_reference_0_1_2.yml` and its lock, which record the R environment
  the reference values were generated in.
- Tests for a random intercept beside a numeric covariate, including a
  comparison of a fit of `~ age + (1|donor)` with `variancePartition::dream`
  1.40.2. The reference values are in `tests/data/dream_reference/`, and
  variancePartition is added to the recorded R environment.
- Tests for designs with too few samples and for grouping variables with one
  level per sample.

### Changed

- The tutorial notebook is re-run, so its stored output is that of this
  version. The output committed with 0.1.0 still showed `z_std` saturated at
  about 8.03 for very significant results, which 0.1.1 corrected.
- `src/` and `tests/` are formatted and linted with ruff 0.15.5, and every
  push is linted and tested on macOS and Linux by continuous integration.
- Tests for failed and boundary fits, built from constructed per-gene
  results.
- The validation scripts record the fit status of every gene:
  `{celltype}_py_fit_status.csv` per cell type and
  `{dataset}_fit_status_summary.csv` per dataset. In the runs of 30 Nov 2026
  no gene failed in either dataset, out of 151,799 gene fits.

## [0.1.1] - 2026-11-25

A bug-fix release. Three of the fixes change results or turn a silent
problem into an error. Read "Behaviour changes" before upgrading.

### Behaviour changes

- **No-intercept formulas give different, correct results.** Models written
  as `~ 0 + factor` were fitted incorrectly in 0.1.0 (see "Fixed"). Results
  from such formulas in 0.1.0 are not valid and should be re-run.
- **Formulas that previously ran may now raise an error.** A formula term
  that cannot be used now raises a `ValueError`. In 0.1.0 such terms were
  dropped without warning and a different model was fitted. This affects
  misspelled column names, interactions (`a:b`, `a*b`), transformations
  (`I(x**2)`, `log(x)`), and removal of a term with `-`.
- **Missing values in formula variables raise an error.** If any metadata
  column used by the formula has missing values, fitting stops and reports
  the column and the number of samples affected. Samples are not dropped
  automatically: remove them from both the expression data and the metadata,
  or fill in the values.
- **`z_std` changes for very significant results.** Results with a p-value
  below 1e-15 all received a `z_std` of about 8.03 in 0.1.0. They now receive
  distinct values up to about 37.07. Results with a p-value of 1e-15 or
  larger are unchanged. The intercept column is the most visible case, since
  its p-values are almost always below 1e-15.
- **Installation.** The package source moved to `src/dreampy/`. After pulling
  this version, reinstall with `pip install .` (or `pip install -e .` for
  development).

### Fixed

- `import dreampy` returned an empty package with no functions when Python
  was started from the directory containing the cloned repository. The
  repository folder was being imported in place of the installed package.
  ([#1](https://github.com/sbwells22/dreampy/issues/1))
- `from dreampy import *` raised `AttributeError`, because the package listed
  five functions that do not exist.
  ([#1](https://github.com/sbwells22/dreampy/issues/1))
- `~ 0 + factor` dropped the first level of the factor while also omitting
  the intercept. That group's mean was forced to zero and the residual
  variance of every gene was inflated, which invalidated every statistic
  from the fit. The first categorical term of a no-intercept formula now
  gets one column per level, matching R's `model.matrix`.
  ([#3](https://github.com/sbwells22/dreampy/issues/3))
- A two-level factor could be removed from a no-intercept model by the
  collinearity check, which compared the factor's own indicator columns with
  each other. Only columns from different terms are compared now.
- A pandas `Categorical` with an unused first level produced the wrong
  reference level: the last observed level became the reference. Unused
  levels are now removed first, so the reference is the first observed level.
- Formula terms that could not be resolved were dropped without warning.
  For example, `~ disease + agee` (a misspelling of `age`) fitted
  `~ disease`, and `~ disease:age` fitted an intercept-only model.
- A missing value in a categorical variable was treated as belonging to the
  reference level. Missing values in continuous and grouping variables
  already stopped the fit, but with an unhelpful message.
- `z_std` saturated at about 8.03, because it was computed from a p-value
  clipped at 1e-15. The p-value is now floored at 1e-300, matching
  `variancePartition::topTable()`.
- The README linked to a tutorial file that does not exist and had an empty
  preprint link. `CITATION.cff` pointed to the repository's former name.

### Added

- `~ x - 1` is accepted as a no-intercept formula. It is equivalent to
  `~ 0 + x` and `~ -1 + x`.
- Formula errors list every problem in the formula at once, suggest close
  matches for misspelled column names, and show the available columns.

### Changed

- The cleaned formula stored on a fit is normalised: the no-intercept forms
  are all reported as `~ 0 + ...`, and random effects as `(1|group)` without
  inner spaces. The fitted model is unaffected.
- README installation instructions recommend `pip install .`. An editable
  install (`pip install -e .`) is documented for development.
- The `z_std` conversion is vectorised.

### Known limitations

- **Contrasts are not supported yet.** A fit does not store the covariance
  between coefficient estimates, so a contrast computed by hand from the
  fitted coefficients and their standard errors will not have a correct
  standard error or degrees of freedom. Support for contrasts is planned for
  0.2.0. ([#2](https://github.com/sbwells22/dreampy/issues/2),
  [#3](https://github.com/sbwells22/dreampy/issues/3))
- Until then, to compare two levels of a factor, make the desired baseline
  the first category and refit with an intercept:

  ```python
  metadata["disease"] = pd.Categorical(
      metadata["disease"], categories=["ra", "ctrl", "sle"]
  )
  fit = dp.fit_models(pb, "~ disease + (1|donor)")  # disease_sle is now sle vs ra
  ```

- In a no-intercept model each coefficient is a group mean, so its p-value
  tests whether that mean is zero. This is rarely the question of interest.
  No-intercept formulas become useful once contrasts are available.
- Interaction terms, transformations inside a formula, and random slopes are
  not supported. They now raise an error.

## [0.1.0] - 2026-03-21

Initial release.

[Unreleased]: https://github.com/sbwells22/dreampy/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/sbwells22/dreampy/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/sbwells22/dreampy/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/sbwells22/dreampy/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/sbwells22/dreampy/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/sbwells22/dreampy/releases/tag/v0.1.0
