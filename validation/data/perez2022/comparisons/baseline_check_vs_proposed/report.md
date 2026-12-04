# perez2022: baseline_check against proposed

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/baseline_check`. 10 assays. configuration `baseline` (restart=False, boundary_check=none), weights by ML, dreampy 0.1.2, run 2026-12-04T18:40:18.

- **B:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/proposed`. 10 assays. configuration `proposed` (restart=True, boundary_check=step), weights by ML, dreampy 0.1.2, run 2026-12-04T18:59:06.


## Summary

|  | A against B |
|---|---|
| Every compared value identical | no |
| Values that differ at all | 1902188 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 1900650 |
| Genes whose status changes | 1 |
| Gene and coefficient pairs that cross the threshold | 0 |
| Gates in both runs | 169 |
| Gates that pass in A and fail in B | 0 |
| Gates that fail in A and pass in B | 0 |


## 1. Gates against R

| run | gates | passed | failed |
|---|---|---|---|
| A | 169 | 151 | 18 |
| B | 169 | 151 | 18 |


Gates whose result changes:

_None._


## 2. Differences between the runs

Summed over assays; the largest differences are the largest in any assay.

| file | column | assays | values | differ | beyond_rounding | finite_in_one_only | max_abs_diff | max_rel_diff |
|---|---|---|---|---|---|---|---|---|
| lmer | coef_(Intercept) | 10 | 53626 | 5437 | 5413 | 0 | 0.0123165 | 0.00164939 |
| lmer | stdev_unscaled_(Intercept) | 10 | 53626 | 5437 | 5437 | 0 | 0.0269504 | 0.111618 |
| lmer | coef_sle | 10 | 53626 | 5437 | 5437 | 0 | 0.0230311 | 0.219401 |
| lmer | stdev_unscaled_sle | 10 | 53626 | 5437 | 5436 | 0 | 0.00513869 | 0.0366267 |
| lmer | sigma | 10 | 53626 | 5437 | 5437 | 0 | 0.0574641 | 0.151852 |
| lmer | varComp_donor_id | 10 | 53626 | 2749 | 2749 | 0 | 0.00109831 | 1 |
| lmer | varComp_Processing_Cohort | 10 | 53626 | 5149 | 5148 | 0 | 0.000982476 | 1 |
| lmer | varComp_resid | 10 | 53626 | 5437 | 5437 | 0 | 0.0401892 | 0.280645 |
| lmer | rdf | 10 | 53626 | 5238 | 4544 | 0 | 4.82861 | 0.0149948 |
| lmer | edf | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor_id | 10 | 53626 | 2749 | 2749 | 0 | 0.0875761 | 1 |
| lmer | theta_Processing_Cohort | 10 | 53626 | 5149 | 5149 | 0 | 0.0588509 | 1 |
| satterthwaite | df_residual_(Intercept) | 10 | 53626 | 5437 | 5401 | 0 | 0.074727 | 0.0215576 |
| satterthwaite | df_residual_sle | 10 | 53626 | 5437 | 5395 | 0 | 93.5065 | 0.311124 |
| ebayes | s2_post | 10 | 53626 | 5437 | 5437 | 0 | 0.03972 | 0.276972 |
| ebayes | df_total_(Intercept) | 10 | 53626 | 5437 | 5437 | 0 | 0.0749298 | 0.0102695 |
| ebayes | t_(Intercept) | 10 | 53626 | 5437 | 5437 | 0 | 3.95748 | 0.0412728 |
| ebayes | p_(Intercept) | 10 | 53626 | 5413 | 5413 | 0 | 3.86769e-07 | 0.0697042 |
| ebayes | b_(Intercept) | 10 | 53626 | 5437 | 5435 | 0 | 18.3103 | 0.0338753 |
| ebayes | adj_p_(Intercept) | 10 | 53626 | 5413 | 5413 | 0 | 3.86769e-07 | 0.0619486 |
| ebayes | df_total_sle | 10 | 53626 | 5437 | 5437 | 0 | 93.5063 | 0.307208 |
| ebayes | t_sle | 10 | 53626 | 5437 | 5436 | 0 | 0.237097 | 0.115607 |
| ebayes | p_sle | 10 | 53626 | 5437 | 5437 | 0 | 0.0291805 | 0.412763 |
| ebayes | b_sle | 10 | 53626 | 5437 | 5436 | 0 | 0.415201 | 0.0754741 |
| ebayes | adj_p_sle | 10 | 53626 | 5437 | 5437 | 0 | 0.0570225 | 0.298953 |
| voom_weights | (matrix, 329 samples) | 1 | 2230949 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 327 samples) | 1 | 1777899 | 1777899 | 1777163 | 0 | 20.2613 | 0.952966 |
| voom_weights | (matrix, 11 samples) | 1 | 11275 | 0 | 0 | 0 | 0 | 0 |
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
| PB | 1025 | 552 | 473 | 0 | 552 | 473 | 0 | 0 |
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
| success | boundary | 1 |


## 4. Adjusted p below 0.05

Coefficients other than the intercept:

| assay | coefficient | significant_a | significant_b | gained_in_b | lost_in_b |
|---|---|---|---|---|---|
| B | sle | 1284 | 1284 | 0 | 0 |
| NK | sle | 1093 | 1093 | 0 | 0 |
| PB | sle | 4 | 4 | 0 | 0 |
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
| NK | 0.16041 | 0.160398 | 3.82996 | 3.82976 | False |
| PB | 0.150098 | 0.150098 | 9.96159 | 9.96159 | True |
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
| A | baseline | 2 | 420.3 | 423.3 |
| B | proposed | 2 | 426.1 | 426.4 |


Fastest B over fastest A: 1.014 (+1.4%).


Times come from `timing/py_<dataset>_timing_<label>_<time>.txt`. Runs are comparable only on the same machine with the same number of jobs.
