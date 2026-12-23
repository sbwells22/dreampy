# pinset: run_a against run_b

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `<root>/pinset/run_a`. 3 assays. configuration `proposed` (restart=True, boundary_check=step), weights by ML, dreampy 0.2.0, run 2026-12-21T12:00:00.

- **B:** `<root>/pinset/run_b`. 2 assays. configuration `proposed` (restart=True, boundary_check=step), weights by ML, dreampy 0.2.0, run 2026-12-21T12:00:00.

- Assays in A only: ['gamma']. In B only: none. They are not compared.

- Files absent from one run, and so not compared: beta_py_satterthwaite.csv (B).


## Summary

|  | A against B |
|---|---|
| Every compared value identical | no |
| Values that differ at all | 15 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 14 |
| Genes whose status changes | 4 |
| Gene and coefficient pairs that cross the threshold | 3 |
| Gates in both runs | 4 |
| Gates that pass in A and fail in B | 1 |
| Gates that fail in A and pass in B | 1 |


## 1. Gates against R

| run | gates | passed | failed |
|---|---|---|---|
| A | 5 | 4 | 1 |
| B | 4 | 3 | 1 |


Reported, not gated, in at least one of the runs: 1 comparisons, in beta. They are not counted above. Outside the gate they would have: 1 in A, 0 in B. `gates.csv` lists them, with `reported` true.


Gates whose result changes:

| assay | quantity | coefficient | change | correlation_a | correlation_b | frac_exceed_a | frac_exceed_b |
|---|---|---|---|---|---|---|---|
| alpha | coefficients | cond1 | pass to fail | 0.9995 | 0.997 | 0 | 0.03 |
| alpha | sigma |  | fail to pass | 0.998 | 0.9995 | 0.02 | 0 |


Gates in one run only: 1. `gates.csv` lists them.


## 2. Differences between the runs

Summed over assays; the largest differences are the largest in any assay.

| file | column | assays | values | differ | beyond_rounding | finite_in_one_only | max_abs_diff | max_rel_diff |
|---|---|---|---|---|---|---|---|---|
| lmer | coef_(Intercept) | 2 | 24 | 0 | 0 | 0 | 0 | 0 |
| lmer | stdev_unscaled_(Intercept) | 2 | 24 | 0 | 0 | 0 | 0 | 0 |
| lmer | coef_cond1 | 2 | 24 | 1 | 1 | 0 | 0.001 | 0.000468139 |
| lmer | stdev_unscaled_cond1 | 2 | 24 | 0 | 0 | 0 | 0 | 0 |
| lmer | sigma | 2 | 24 | 1 | 0 | 0 | 9.99201e-16 | 1.33227e-15 |
| lmer | varComp_donor | 2 | 24 | 1 | 0 | 1 | 0 | 0 |
| lmer | varComp_resid | 2 | 24 | 0 | 0 | 0 | 0 | 0 |
| lmer | rdf | 2 | 24 | 0 | 0 | 0 | 0 | 0 |
| lmer | edf | 2 | 24 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor | 2 | 24 | 1 | 0 | 1 | 0 | 0 |
| satterthwaite | df_residual_(Intercept) | 1 | 12 | 0 | 0 | 0 | 0 | 0 |
| satterthwaite | df_residual_cond1 | 1 | 12 | 1 | 1 | 0 | 0.25 | 0.076193 |
| ebayes | s2_post | 2 | 24 | 0 | 0 | 0 | 0 | 0 |
| ebayes | df_total_(Intercept) | 2 | 24 | 0 | 0 | 0 | 0 | 0 |
| ebayes | t_(Intercept) | 2 | 24 | 1 | 0 | 1 | 0 | 0 |
| ebayes | p_(Intercept) | 2 | 24 | 1 | 0 | 1 | 0 | 0 |
| ebayes | b_(Intercept) | 2 | 24 | 0 | 0 | 0 | 0 | 0 |
| ebayes | adj_p_(Intercept) | 2 | 24 | 2 | 1 | 1 | 0.05 | 0.714286 |
| ebayes | df_total_cond1 | 2 | 24 | 0 | 0 | 0 | 0 | 0 |
| ebayes | t_cond1 | 2 | 24 | 1 | 0 | 1 | 0 | 0 |
| ebayes | p_cond1 | 2 | 24 | 1 | 0 | 1 | 0 | 0 |
| ebayes | b_cond1 | 2 | 24 | 0 | 0 | 0 | 0 | 0 |
| ebayes | adj_p_cond1 | 2 | 24 | 3 | 2 | 1 | 0.02 | 0.333333 |
| voom_weights | (matrix, 6 samples) | 2 | 144 | 1 | 1 | 0 | 0.0238821 | 0.00990099 |


`differences.csv` has one row per assay and column, with the gene at the largest difference.


## 3. Fit status

| assay | genes | success_a | boundary_a | failed_a | success_b | boundary_b | failed_b | changed |
|---|---|---|---|---|---|---|---|---|
| alpha | 12 | 10 | 2 | 0 | 8 | 2 | 1 | 4 |
| beta | 12 | 10 | 2 | 0 | 10 | 2 | 0 | 0 |


Changes, summed over assays:

| status_a | status_b | genes |
|---|---|---|
| boundary | success | 1 |
| success | boundary | 1 |
| success | failed | 1 |
| success | low_df | 1 |


## 4. Adjusted p below 0.05

Coefficients other than the intercept:

| assay | coefficient | significant_a | significant_b | gained_in_b | lost_in_b |
|---|---|---|---|---|---|
| alpha | cond1 | 4 | 4 | 1 | 1 |
| beta | cond1 | 4 | 4 | 0 | 0 |


The intercept is in `significance_changes.csv` but not in this table.


## 5. Empirical Bayes prior

| assay | s2_prior_a | s2_prior_b | df_prior_a | df_prior_b | same |
|---|---|---|---|---|---|
| alpha | 0.5 | 0.5 | 4 | 4 | True |
| beta | 0.5 | 0.55 | 4 | 4.5 | False |


## 6. Wall-clock time

|  | A (sec) | B (sec) | B over A |
|---|---|---|---|
| preprocessing | 1.5 | 1.5 | 1 |
| model_fitting | 9 | 7.25 | 0.805556 |
| total | 10.5 | 8.75 | 0.833333 |
| fitting: alpha | 4 | 3.5 | 0.875 |
| fitting: beta | 3 |  |  |
| fitting: gamma | 2 |  |  |


Each side is the run's own time, from the `seconds` of its `run_info.json`. One run on a side gives no measure of run-to-run variation. Runs are comparable only on the same machine with the same number of jobs.
