# pinset: run_a against run_c

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `<root>/pinset/run_a`. 3 assays. configuration `proposed` (restart=True, boundary_check=step), weights by ML, dreampy 0.2.0, run 2026-12-21T12:00:00.

- **B:** `<root>/pinset/run_c`. 1 assays. no run_info.json: settings and time not recorded.

- Assays in A only: ['beta', 'gamma']. In B only: none. They are not compared.


## Summary

|  | A against B |
|---|---|
| Every compared value identical | yes |
| Values that differ at all | 0 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 0 |
| Genes whose status changes | 0 |
| Gene and coefficient pairs that cross the threshold | 0 |
| Gates against R | Not compared: B has no pinset_validation_metrics.csv. A run with weights fitted by REML is not compared with R and writes none. |


## 1. Gates against R

Not compared: B has no pinset_validation_metrics.csv. A run with weights fitted by REML is not compared with R and writes none.


## 2. Differences between the runs

Summed over assays; the largest differences are the largest in any assay.

| file | column | assays | values | differ | beyond_rounding | finite_in_one_only | max_abs_diff | max_rel_diff |
|---|---|---|---|---|---|---|---|---|
| lmer | coef_(Intercept) | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| lmer | stdev_unscaled_(Intercept) | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| lmer | coef_cond1 | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| lmer | stdev_unscaled_cond1 | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| lmer | sigma | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| lmer | varComp_donor | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| lmer | varComp_resid | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| lmer | rdf | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| lmer | edf | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| satterthwaite | df_residual_(Intercept) | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| satterthwaite | df_residual_cond1 | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| ebayes | s2_post | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| ebayes | df_total_(Intercept) | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| ebayes | t_(Intercept) | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| ebayes | p_(Intercept) | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| ebayes | b_(Intercept) | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| ebayes | adj_p_(Intercept) | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| ebayes | df_total_cond1 | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| ebayes | t_cond1 | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| ebayes | p_cond1 | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| ebayes | b_cond1 | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| ebayes | adj_p_cond1 | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 6 samples) | 1 | 72 | 0 | 0 | 0 | 0 | 0 |


`differences.csv` has one row per assay and column, with the gene at the largest difference.


## 3. Fit status

| assay | genes | success_a | boundary_a | failed_a | success_b | boundary_b | failed_b | changed |
|---|---|---|---|---|---|---|---|---|
| alpha | 12 | 10 | 2 | 0 | 10 | 2 | 0 | 0 |


## 4. Adjusted p below 0.05

Coefficients other than the intercept:

| assay | coefficient | significant_a | significant_b | gained_in_b | lost_in_b |
|---|---|---|---|---|---|
| alpha | cond1 | 4 | 4 | 0 | 0 |


The intercept is in `significance_changes.csv` but not in this table.


## 5. Empirical Bayes prior

| assay | s2_prior_a | s2_prior_b | df_prior_a | df_prior_b | same |
|---|---|---|---|---|---|
| alpha | 0.5 | 0.5 | 4 | 4 | True |


## 6. Wall-clock time

Not recorded in B: the run has no `seconds` in a `run_info.json`.

|  | A (sec) | B (sec) | B over A |
|---|---|---|---|
| preprocessing | 1.5 |  |  |
| model_fitting | 9 |  |  |
| total | 10.5 |  |  |
| fitting: alpha | 4 |  |  |
| fitting: beta | 3 |  |  |
| fitting: gamma | 2 |  |  |


Each side is the run's own time, from the `seconds` of its `run_info.json`. One run on a side gives no measure of run-to-run variation. Runs are comparable only on the same machine with the same number of jobs.
