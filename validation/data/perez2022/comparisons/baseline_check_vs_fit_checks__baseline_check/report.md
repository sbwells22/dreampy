# perez2022: baseline_check against fit_checks/baseline_check

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/baseline_check`. 10 assays. configuration `baseline` (restart=False, boundary_check=none), weights by ML, dreampy 0.1.2, run 2026-12-05T10:39:08.

- **B:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/fit_checks/baseline_check`. 10 assays. configuration `baseline` (restart=False, boundary_check=none), weights by ML, dreampy 0.1.2, run 2026-12-06T17:47:36.


## Summary

|  | A against B |
|---|---|
| Every compared value identical | no |
| Values that differ at all | 94227 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 94173 |
| Genes whose status changes | 585 |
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
| lmer | coef_(Intercept) | 10 | 53626 | 1025 | 774 | 229 | 0.715076 | 0.0819431 |
| lmer | stdev_unscaled_(Intercept) | 10 | 53626 | 1026 | 797 | 229 | 1.64311 | 0.690497 |
| lmer | coef_sle | 10 | 53626 | 1026 | 797 | 229 | 0.550251 | 1.95218 |
| lmer | stdev_unscaled_sle | 10 | 53626 | 1026 | 797 | 229 | 1.99148 | 0.702241 |
| lmer | sigma | 10 | 53626 | 1026 | 797 | 229 | 0.446595 | 0.675945 |
| lmer | varComp_donor_id | 10 | 53626 | 616 | 387 | 229 | 0.25556 | 1 |
| lmer | varComp_Processing_Cohort | 10 | 53626 | 798 | 0 | 798 | 0 | 0 |
| lmer | varComp_resid | 10 | 53626 | 1026 | 797 | 229 | 0.608128 | 0.894988 |
| lmer | rdf | 10 | 53626 | 834 | 603 | 229 | 7.89609 | 0.877343 |
| lmer | edf | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor_id | 10 | 53626 | 615 | 380 | 229 | 3.44169 | 1 |
| lmer | theta_Processing_Cohort | 10 | 53626 | 798 | 0 | 798 | 0 | 0 |
| satterthwaite | df_residual_(Intercept) | 10 | 53626 | 926 | 696 | 229 | 7.99988 | 0.888887 |
| satterthwaite | df_residual_sle | 10 | 53626 | 849 | 619 | 229 | 6.7491 | 0.778283 |
| ebayes | s2_post | 10 | 53626 | 6462 | 6231 | 229 | 0.30561 | 0.654596 |
| ebayes | df_total_(Intercept) | 10 | 53626 | 6462 | 6233 | 229 | 7.20812 | 0.380146 |
| ebayes | t_(Intercept) | 10 | 53626 | 6462 | 6230 | 229 | 17.8891 | 0.562853 |
| ebayes | p_(Intercept) | 10 | 53626 | 6438 | 6209 | 229 | 0.0412871 | 1 |
| ebayes | b_(Intercept) | 10 | 53626 | 6462 | 6233 | 229 | 18.347 | 1.59657 |
| ebayes | adj_p_(Intercept) | 10 | 53626 | 6438 | 6209 | 229 | 0.0426104 | 1 |
| ebayes | df_total_sle | 10 | 53626 | 6462 | 6233 | 229 | 5.95734 | 0.314181 |
| ebayes | t_sle | 10 | 53626 | 6462 | 6230 | 229 | 1.48909 | 1.90664 |
| ebayes | p_sle | 10 | 53626 | 6462 | 6220 | 229 | 0.742216 | 0.951927 |
| ebayes | b_sle | 10 | 53626 | 6462 | 6233 | 229 | 2.46081 | 0.543403 |
| ebayes | adj_p_sle | 10 | 53626 | 6462 | 6232 | 229 | 0.477197 | 0.513592 |
| voom_weights | (matrix, 329 samples) | 1 | 2230949 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 327 samples) | 1 | 1777899 | 327 | 0 | 327 | 0 | 0 |
| voom_weights | (matrix, 11 samples) | 1 | 11275 | 11275 | 11275 | 0 | 136.814 | 0.892348 |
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
| NK | 5437 | 2657 | 2780 | 0 | 2656 | 2780 | 1 | 1 |
| PB | 1025 | 552 | 473 | 0 | 54 | 743 | 228 | 584 |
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
| boundary | failed | 34 |
| boundary | success | 26 |
| success | boundary | 330 |
| success | failed | 195 |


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
| B | 0.152274 | 0.152274 | 3.78301 | 3.78301 | True |
| NK | 0.16041 | 0.160414 | 3.82996 | 3.82922 | False |
| PB | 0.150098 | 0.129844 | 9.96159 | 10.7534 | False |
| Prolif | 0.180655 | 0.180655 | 5.35821 | 5.35821 | True |
| T4 | 0.0954713 | 0.0954713 | 3.1751 | 3.1751 | True |
| T8 | 0.112688 | 0.112688 | 3.03156 | 3.03156 | True |
| cDC | 0.163304 | 0.163304 | 3.66626 | 3.66626 | True |
| cM | 0.0900338 | 0.0900338 | 3.26436 | 3.26436 | True |
| ncM | 0.142125 | 0.142125 | 3.12748 | 3.12748 | True |
| pDC | 0.195024 | 0.195024 | 4.59241 | 4.59241 | True |


## 6. Wall-clock time

| run | label | runs recorded | fastest (sec) | slowest (sec) |
|---|---|---|---|---|
| A | baseline | 5 | 415.7 | 437.4 |
| B | baseline | 5 | 415.7 | 437.4 |


Fastest B over fastest A: 1.000 (+0.0%).


Times come from `timing/py_<dataset>_timing_<label>_<time>.txt`. Runs are comparable only on the same machine with the same number of jobs.
