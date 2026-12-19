# perez2022: fit_checks/baseline_check against fit_checks/proposed

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/fit_checks/baseline_check`. 10 assays. configuration `baseline` (restart=False, boundary_check=none), weights by ML, dreampy 0.1.2, run 2026-12-06T17:47:36.

- **B:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/fit_checks/proposed`. 10 assays. configuration `proposed` (restart=True, boundary_check=step), weights by ML, dreampy 0.1.2, run 2026-12-06T18:01:27.


## Summary

|  | A against B |
|---|---|
| Every compared value identical | no |
| Values that differ at all | 2051617 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 1994973 |
| Genes whose status changes | 6 |
| Gene and coefficient pairs that cross the threshold | 3 |
| Gates in both runs | 190 |
| Gates that pass in A and fail in B | 0 |
| Gates that fail in A and pass in B | 0 |


## 1. Gates against R

| run | gates | passed | failed |
|---|---|---|---|
| A | 190 | 171 | 19 |
| B | 190 | 171 | 19 |


Gates whose result changes:

_None._


## 2. Differences between the runs

Summed over assays; the largest differences are the largest in any assay.

| file | column | assays | values | differ | beyond_rounding | finite_in_one_only | max_abs_diff | max_rel_diff |
|---|---|---|---|---|---|---|---|---|
| lmer | coef_(Intercept) | 10 | 53626 | 6237 | 6180 | 4 | 0.0100038 | 0.000974939 |
| lmer | stdev_unscaled_(Intercept) | 10 | 53626 | 6237 | 6233 | 4 | 833.921 | 0.921831 |
| lmer | coef_sle | 10 | 53626 | 6237 | 6233 | 4 | 0.00929476 | 1.97024 |
| lmer | stdev_unscaled_sle | 10 | 53626 | 6237 | 6232 | 4 | 932.352 | 0.921831 |
| lmer | sigma | 10 | 53626 | 6237 | 6233 | 4 | 0.0188689 | 0.917121 |
| lmer | varComp_donor_id | 10 | 53626 | 3115 | 3111 | 4 | 0.0222909 | 1 |
| lmer | varComp_Processing_Cohort | 10 | 53626 | 5454 | 5449 | 4 | 0.00528302 | 1 |
| lmer | varComp_resid | 10 | 53626 | 6237 | 6233 | 4 | 0.0199484 | 0.993131 |
| lmer | rdf | 10 | 53626 | 5844 | 5144 | 4 | 1.18275 | 0.13162 |
| lmer | edf | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor_id | 10 | 53626 | 3115 | 3111 | 4 | 1179.35 | 1 |
| lmer | theta_Processing_Cohort | 10 | 53626 | 5454 | 5450 | 4 | 0.0564188 | 1 |
| satterthwaite | df_residual_(Intercept) | 10 | 53626 | 6139 | 6083 | 4 | 7.05924 | 0.784366 |
| satterthwaite | df_residual_sle | 10 | 53626 | 6061 | 6011 | 4 | 3.68645 | 0.684849 |
| ebayes | s2_post | 10 | 53626 | 17269 | 10868 | 4 | 0.0141263 | 0.069753 |
| ebayes | df_total_(Intercept) | 10 | 53626 | 17269 | 17026 | 4 | 7.08221 | 0.358117 |
| ebayes | t_(Intercept) | 10 | 53626 | 17269 | 8376 | 4 | 1.35938 | 0.921775 |
| ebayes | p_(Intercept) | 10 | 53626 | 17209 | 17205 | 4 | 0.345007 | 0.999791 |
| ebayes | b_(Intercept) | 10 | 53626 | 17269 | 12054 | 4 | 1.58338 | 0.124493 |
| ebayes | adj_p_(Intercept) | 10 | 53626 | 17209 | 17205 | 4 | 0.341491 | 0.999691 |
| ebayes | df_total_sle | 10 | 53626 | 17269 | 13692 | 4 | 3.66348 | 0.188177 |
| ebayes | t_sle | 10 | 53626 | 17269 | 8379 | 4 | 0.0414146 | 1.96793 |
| ebayes | p_sle | 10 | 53626 | 17269 | 10807 | 4 | 0.020048 | 0.0727889 |
| ebayes | b_sle | 10 | 53626 | 17269 | 8291 | 4 | 0.0560285 | 0.0279341 |
| ebayes | adj_p_sle | 10 | 53626 | 17269 | 10833 | 4 | 0.0246837 | 0.0435214 |
| voom_weights | (matrix, 329 samples) | 1 | 2230949 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 327 samples) | 1 | 1777899 | 1777899 | 1776836 | 327 | 0.0675497 | 0.000293653 |
| voom_weights | (matrix, 11 samples) | 1 | 11275 | 11275 | 11275 | 0 | 37.6571 | 0.197182 |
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
| NK | 5437 | 2656 | 2780 | 1 | 2656 | 2781 | 0 | 1 |
| PB | 1025 | 54 | 743 | 228 | 56 | 740 | 229 | 5 |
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
| boundary | failed | 2 |
| boundary | success | 2 |
| failed | boundary | 2 |


## 4. Adjusted p below 0.05

Coefficients other than the intercept:

| assay | coefficient | significant_a | significant_b | gained_in_b | lost_in_b |
|---|---|---|---|---|---|
| B | sle | 1284 | 1284 | 0 | 0 |
| NK | sle | 1093 | 1093 | 0 | 0 |
| PB | sle | 3 | 3 | 0 | 0 |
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
| NK | 0.160414 | 0.160398 | 3.82922 | 3.82976 | False |
| PB | 0.129844 | 0.129633 | 10.7534 | 10.7763 | False |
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
| A | baseline | 5 | 415.7 | 437.4 |
| B | proposed | 6 | 423.7 | 444.1 |


Fastest B over fastest A: 1.019 (+1.9%).


Times come from `timing/py_<dataset>_timing_<label>_<time>.txt`. Runs are comparable only on the same machine with the same number of jobs.
