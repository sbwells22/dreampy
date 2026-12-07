# perez2022: proposed against reflection

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/proposed`. 10 assays. configuration `proposed` (restart=True, boundary_check=step), weights by ML, dreampy 0.1.2, run 2026-12-05T10:58:28.

- **B:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/reflection`. 10 assays. configuration `proposed` (restart=True, boundary_check=step), weights by ML, dreampy 0.1.2, run 2026-12-07T20:20:49.


## Summary

|  | A against B |
|---|---|
| Every compared value identical | no |
| Values that differ at all | 286978 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 190096 |
| Genes whose status changes | 585 |
| Gene and coefficient pairs that cross the threshold | 213 |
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
| lmer | coef_(Intercept) | 10 | 53626 | 1027 | 773 | 229 | 0.715574 | 0.0818379 |
| lmer | stdev_unscaled_(Intercept) | 10 | 53626 | 1027 | 798 | 229 | 833.921 | 0.921831 |
| lmer | coef_sle | 10 | 53626 | 1027 | 798 | 229 | 0.549554 | 1.95206 |
| lmer | stdev_unscaled_sle | 10 | 53626 | 1027 | 798 | 229 | 932.352 | 0.921831 |
| lmer | sigma | 10 | 53626 | 1027 | 798 | 229 | 0.446915 | 0.917119 |
| lmer | varComp_donor_id | 10 | 53626 | 617 | 388 | 229 | 0.25556 | 1 |
| lmer | varComp_Processing_Cohort | 10 | 53626 | 798 | 2 | 796 | 1.33236e-08 | 1.76826e-07 |
| lmer | varComp_resid | 10 | 53626 | 1027 | 798 | 229 | 0.608421 | 0.993131 |
| lmer | rdf | 10 | 53626 | 835 | 606 | 229 | 7.92748 | 0.880831 |
| lmer | edf | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor_id | 10 | 53626 | 617 | 388 | 229 | 1179.35 | 1 |
| lmer | theta_Processing_Cohort | 10 | 53626 | 798 | 2 | 796 | 1.3875e-07 | 1.00242e-07 |
| satterthwaite | df_residual_(Intercept) | 10 | 53626 | 21490 | 8584 | 229 | 17.2926 | 0.888887 |
| satterthwaite | df_residual_sle | 10 | 53626 | 21499 | 21257 | 229 | 9.43106 | 0.737995 |
| ebayes | s2_post | 10 | 53626 | 12059 | 5433 | 229 | 0.305894 | 0.655204 |
| ebayes | df_total_(Intercept) | 10 | 53626 | 27111 | 17197 | 229 | 17.2926 | 0.378934 |
| ebayes | t_(Intercept) | 10 | 53626 | 12059 | 2944 | 229 | 18.3845 | 0.916177 |
| ebayes | p_(Intercept) | 10 | 53626 | 26996 | 21991 | 229 | 0.321604 | 1 |
| ebayes | b_(Intercept) | 10 | 53626 | 12059 | 6620 | 229 | 18.3576 | 1.61631 |
| ebayes | adj_p_(Intercept) | 10 | 53626 | 26998 | 21939 | 229 | 0.317728 | 1 |
| ebayes | df_total_sle | 10 | 53626 | 27118 | 25116 | 229 | 9.43106 | 0.307315 |
| ebayes | t_sle | 10 | 53626 | 12059 | 2944 | 229 | 1.48847 | 1.90649 |
| ebayes | p_sle | 10 | 53626 | 27118 | 14520 | 229 | 0.742131 | 0.951919 |
| ebayes | b_sle | 10 | 53626 | 12059 | 2856 | 229 | 2.46035 | 0.543301 |
| ebayes | adj_p_sle | 10 | 53626 | 27251 | 14641 | 229 | 0.480132 | 0.50804 |
| voom_weights | (matrix, 329 samples) | 1 | 2230949 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 327 samples) | 1 | 1777899 | 0 | 0 | 0 | 0 | 0 |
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
| NK | 5437 | 2656 | 2781 | 0 | 2656 | 2781 | 0 | 0 |
| PB | 1025 | 552 | 473 | 0 | 56 | 740 | 0 | 585 |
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
| boundary | low_df | 33 |
| boundary | success | 28 |
| success | boundary | 328 |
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
| NK | 0.160398 | 0.160398 | 3.82976 | 3.82976 | True |
| PB | 0.150098 | 0.129633 | 9.96159 | 10.7763 | False |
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
| A | proposed | 8 | 423.7 | 444.1 |
| B | proposed | 8 | 423.7 | 444.1 |


Fastest B over fastest A: 1.000 (+0.0%).


Times come from `timing/py_<dataset>_timing_<label>_<time>.txt`. Runs are comparable only on the same machine with the same number of jobs.
