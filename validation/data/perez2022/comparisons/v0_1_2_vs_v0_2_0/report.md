# perez2022: v0_1_2 against v0_2_0

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/v0_1_2`. 10 assays. no run_info.json: settings and time not recorded.

- **B:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/v0_2_0`. 10 assays. configuration `proposed` (restart=True, boundary_check=step), weights by ML, dreampy 0.1.2, run 2026-12-15T16:13:57.


## Summary

|  | A against B |
|---|---|
| Every compared value identical | no |
| Values that differ at all | 2368834 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 2290163 |
| Genes whose status changes | 587 |
| Gene and coefficient pairs that cross the threshold | 214 |
| Gates in both runs | 189 |
| Gates that pass in A and fail in B | 0 |
| Gates that fail in A and pass in B | 0 |


## 1. Gates against R

| run | gates | passed | failed |
|---|---|---|---|
| A | 189 | 171 | 18 |
| B | 190 | 171 | 19 |


Gates whose result changes:

_None._


Gates in one run only: 1. `gates.csv` lists them.


## 2. Differences between the runs

Summed over assays; the largest differences are the largest in any assay.

| file | column | assays | values | differ | beyond_rounding | finite_in_one_only | max_abs_diff | max_rel_diff |
|---|---|---|---|---|---|---|---|---|
| lmer | coef_(Intercept) | 10 | 53626 | 6464 | 6185 | 230 | 0.715574 | 0.0818379 |
| lmer | stdev_unscaled_(Intercept) | 10 | 53626 | 6464 | 6234 | 230 | 833.921 | 0.921831 |
| lmer | coef_sle | 10 | 53626 | 6464 | 6234 | 230 | 0.549554 | 1.95206 |
| lmer | stdev_unscaled_sle | 10 | 53626 | 6464 | 6233 | 230 | 932.352 | 0.921831 |
| lmer | sigma | 10 | 53626 | 6464 | 6234 | 230 | 0.446915 | 0.917119 |
| lmer | varComp_donor_id | 10 | 53626 | 3367 | 3137 | 230 | 0.25556 | 1 |
| lmer | varComp_Processing_Cohort | 10 | 53626 | 5946 | 5150 | 795 | 0.000982476 | 1 |
| lmer | varComp_resid | 10 | 53626 | 6464 | 6234 | 230 | 0.608421 | 0.993131 |
| lmer | rdf | 10 | 53626 | 6073 | 5149 | 230 | 7.92748 | 0.880831 |
| lmer | edf | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor_id | 10 | 53626 | 3367 | 3137 | 230 | 1179.35 | 1 |
| lmer | theta_Processing_Cohort | 10 | 53626 | 5946 | 5151 | 795 | 0.0588509 | 1 |
| satterthwaite | df_residual_(Intercept) | 10 | 53626 | 53589 | 53117 | 230 | 17.2926 | 0.888887 |
| satterthwaite | df_residual_sle | 10 | 53626 | 53591 | 53047 | 230 | 93.5065 | 0.737994 |
| ebayes | s2_post | 10 | 53626 | 17496 | 10869 | 230 | 0.305893 | 0.655203 |
| ebayes | df_total_(Intercept) | 10 | 53626 | 53623 | 53241 | 230 | 17.2926 | 0.381281 |
| ebayes | t_(Intercept) | 10 | 53626 | 17496 | 8380 | 230 | 18.3586 | 0.916121 |
| ebayes | p_(Intercept) | 10 | 53626 | 53508 | 53271 | 230 | 0.321605 | 1 |
| ebayes | b_(Intercept) | 10 | 53626 | 17496 | 12054 | 230 | 18.3997 | 1.60422 |
| ebayes | adj_p_(Intercept) | 10 | 53626 | 53508 | 53272 | 230 | 0.31773 | 1 |
| ebayes | df_total_sle | 10 | 53626 | 53626 | 53214 | 230 | 93.5063 | 0.309661 |
| ebayes | t_sle | 10 | 53626 | 17496 | 8379 | 230 | 1.48932 | 1.907 |
| ebayes | p_sle | 10 | 53626 | 53626 | 34400 | 230 | 0.742208 | 0.9519 |
| ebayes | b_sle | 10 | 53626 | 17496 | 8291 | 230 | 2.46035 | 0.543302 |
| ebayes | adj_p_sle | 10 | 53626 | 53626 | 34462 | 230 | 0.480088 | 0.507994 |
| voom_weights | (matrix, 329 samples) | 1 | 2230949 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 327 samples) | 1 | 1777899 | 1777899 | 1777163 | 0 | 20.2613 | 0.952966 |
| voom_weights | (matrix, 11 samples) | 1 | 11275 | 11275 | 11275 | 0 | 174.471 | 0.913575 |
| voom_weights | (matrix, 134 samples) | 1 | 442468 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 336 samples) | 3 | 8525328 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 295 samples) | 1 | 1254635 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 326 samples) | 1 | 1745078 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 101 samples) | 1 | 212302 | 0 | 0 | 0 | 0 | 0 |


`differences.csv` has one row per assay and column, with the gene at the largest difference.


## 3. Fit status

| assay | genes | success_a | boundary_a | failed_a | success_b | boundary_b | failed_b | changed |
|---|---|---|---|---|---|---|---|---|
| B | 6781 | 3454 | 3327 | 0 | 3454 | 3327 | 0 | 0 |
| NK | 5437 | 2657 | 2780 | 0 | 2656 | 2781 | 0 | 1 |
| PB | 1025 | 552 | 473 | 0 | 56 | 739 | 1 | 586 |
| Prolif | 3302 | 1114 | 2188 | 0 | 1114 | 2188 | 0 | 0 |
| T4 | 8632 | 6384 | 2248 | 0 | 6384 | 2248 | 0 | 0 |
| T8 | 8013 | 5989 | 2024 | 0 | 5989 | 2024 | 0 | 0 |
| cDC | 4253 | 1989 | 2264 | 0 | 1989 | 2264 | 0 | 0 |
| cM | 8728 | 6585 | 2143 | 0 | 6585 | 2143 | 0 | 0 |
| ncM | 5353 | 2860 | 2493 | 0 | 2860 | 2493 | 0 | 0 |
| pDC | 2102 | 920 | 1182 | 0 | 920 | 1182 | 0 | 0 |


Changes, summed over assays:

| status_a | status_b | genes |
|---|---|---|
| boundary | failed | 1 |
| boundary | low_df | 33 |
| boundary | success | 28 |
| success | boundary | 329 |
| success | low_df | 196 |


## 4. Adjusted p below 0.05

Coefficients other than the intercept:

| assay | coefficient | significant_a | significant_b | gained_in_b | lost_in_b |
|---|---|---|---|---|---|
| B | sle | 1284 | 1284 | 0 | 0 |
| NK | sle | 1093 | 1093 | 0 | 0 |
| PB | sle | 4 | 3 | 0 | 1 |
| Prolif | sle | 92 | 92 | 0 | 0 |
| T4 | sle | 3643 | 3643 | 0 | 0 |
| T8 | sle | 2841 | 2841 | 0 | 0 |
| cDC | sle | 772 | 772 | 0 | 0 |
| cM | sle | 3905 | 3905 | 0 | 0 |
| ncM | sle | 1719 | 1719 | 0 | 0 |
| pDC | sle | 132 | 132 | 0 | 0 |


The intercept is in `significance_changes.csv` but not in this table.


## 5. Empirical Bayes prior

| assay | s2_prior_a | s2_prior_b | df_prior_a | df_prior_b | same |
|---|---|---|---|---|---|
| B | 0.152274 | 0.152274 | 3.78301 | 3.78301 | False |
| NK | 0.16041 | 0.160398 | 3.82996 | 3.82976 | False |
| PB | 0.150098 | 0.129504 | 9.96159 | 10.7318 | False |
| Prolif | 0.180655 | 0.180655 | 5.35821 | 5.35821 | True |
| T4 | 0.0954713 | 0.0954713 | 3.1751 | 3.1751 | True |
| T8 | 0.112688 | 0.112688 | 3.03156 | 3.03156 | True |
| cDC | 0.163304 | 0.163304 | 3.66626 | 3.66626 | False |
| cM | 0.0900338 | 0.0900338 | 3.26436 | 3.26436 | True |
| ncM | 0.142125 | 0.142125 | 3.12748 | 3.12748 | True |
| pDC | 0.195024 | 0.195024 | 4.59241 | 4.59241 | True |


## 6. Wall-clock time

| run | label | runs recorded | fastest (sec) | slowest (sec) |
|---|---|---|---|---|
| A | not recorded | 0 |  |  |
| B | proposed | 31 | 409.4 | 665.4 |


No ratio: a side has no recorded run under its label.


Times come from `timing/py_<dataset>_timing_<label>_<time>.txt`. Runs are comparable only on the same machine with the same number of jobs.
