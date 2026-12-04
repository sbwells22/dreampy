# perez2022: baseline_check/reml_weights against proposed/reml_weights

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/baseline_check/reml_weights`. 10 assays. configuration `baseline` (restart=False, boundary_check=none), weights by REML, dreampy 0.1.2, run 2026-12-04T19:22:04.

- **B:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/proposed/reml_weights`. 10 assays. configuration `proposed` (restart=True, boundary_check=step), weights by REML, dreampy 0.1.2, run 2026-12-04T19:29:57.


## Summary

|  | A against B |
|---|---|
| Every compared value identical | no |
| Values that differ at all | 5489226 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 4094061 |
| Genes whose status changes | 0 |
| Gene and coefficient pairs that cross the threshold | 0 |
| Gates against R | Not compared: neither run has a perez2022_validation_metrics.csv. A run with weights fitted by REML is not compared with R and writes none. |


## 1. Gates against R

Not compared: neither run has a perez2022_validation_metrics.csv. A run with weights fitted by REML is not compared with R and writes none.


## 2. Differences between the runs

Summed over assays; the largest differences are the largest in any assay.

| file | column | assays | values | differ | beyond_rounding | finite_in_one_only | max_abs_diff | max_rel_diff |
|---|---|---|---|---|---|---|---|---|
| lmer | coef_(Intercept) | 10 | 53626 | 15413 | 6408 | 0 | 0.000538161 | 0.000105959 |
| lmer | stdev_unscaled_(Intercept) | 10 | 53626 | 15413 | 14906 | 0 | 7.96827e-05 | 0.000219671 |
| lmer | coef_sle | 10 | 53626 | 15413 | 13876 | 0 | 0.000115747 | 0.00158955 |
| lmer | stdev_unscaled_sle | 10 | 53626 | 15413 | 13425 | 0 | 2.5554e-06 | 1.72229e-05 |
| lmer | sigma | 10 | 53626 | 15413 | 12658 | 0 | 0.000264514 | 0.000526882 |
| lmer | varComp_donor_id | 10 | 53626 | 10046 | 9844 | 0 | 1.23293e-05 | 1 |
| lmer | varComp_Processing_Cohort | 10 | 53626 | 14947 | 14748 | 0 | 7.11272e-05 | 0.0011047 |
| lmer | varComp_resid | 10 | 53626 | 15413 | 13992 | 0 | 0.000265522 | 0.00105349 |
| lmer | rdf | 10 | 53626 | 15168 | 10332 | 0 | 0.00302223 | 1.31881e-05 |
| lmer | edf | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor_id | 10 | 53626 | 10046 | 9798 | 0 | 6.74658e-05 | 1 |
| lmer | theta_Processing_Cohort | 10 | 53626 | 14947 | 14598 | 0 | 0.000167267 | 0.000553157 |
| satterthwaite | df_residual_(Intercept) | 10 | 53626 | 15413 | 15324 | 0 | 0.00402229 | 7.78732e-05 |
| satterthwaite | df_residual_sle | 10 | 53626 | 15413 | 14995 | 0 | 0.0187376 | 7.66326e-05 |
| ebayes | s2_post | 10 | 53626 | 15413 | 14566 | 0 | 0.000262454 | 0.0010461 |
| ebayes | df_total_(Intercept) | 10 | 53626 | 15413 | 15376 | 0 | 0.00402167 | 5.07333e-05 |
| ebayes | t_(Intercept) | 10 | 53626 | 15413 | 15002 | 0 | 0.0114535 | 0.000409509 |
| ebayes | p_(Intercept) | 10 | 53626 | 15375 | 15374 | 0 | 1.07446e-07 | 0.00398732 |
| ebayes | b_(Intercept) | 10 | 53626 | 15413 | 15071 | 0 | 0.0944989 | 0.000491926 |
| ebayes | adj_p_(Intercept) | 10 | 53626 | 15375 | 15373 | 0 | 1.07462e-07 | 0.00398732 |
| ebayes | df_total_sle | 10 | 53626 | 15413 | 15154 | 0 | 0.0187382 | 7.49897e-05 |
| ebayes | t_sle | 10 | 53626 | 15413 | 14274 | 0 | 0.000970402 | 0.00158996 |
| ebayes | p_sle | 10 | 53626 | 15413 | 15079 | 0 | 0.000428285 | 0.00153993 |
| ebayes | b_sle | 10 | 53626 | 15413 | 13489 | 0 | 0.0010626 | 0.00122888 |
| ebayes | adj_p_sle | 10 | 53626 | 15413 | 15049 | 0 | 0.000466047 | 0.000960116 |
| voom_weights | (matrix, 329 samples) | 1 | 2230949 | 2230949 | 2228899 | 0 | 0.0266789 | 0.0098117 |
| voom_weights | (matrix, 327 samples) | 1 | 1777899 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 11 samples) | 1 | 11275 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 134 samples) | 1 | 442468 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 336 samples) | 3 | 8525328 | 2900352 | 1536451 | 0 | 0.000342392 | 8.96948e-05 |
| voom_weights | (matrix, 295 samples) | 1 | 1254635 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 326 samples) | 1 | 1745078 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 101 samples) | 1 | 212302 | 0 | 0 | 0 | 0 | 0 |


`differences.csv` has one row per assay and column, with the gene at the largest difference.


## 3. Fit status

| assay | genes | success_a | boundary_a | failed_a | success_b | boundary_b | failed_b | changed |
|---|---|---|---|---|---|---|---|---|
| B | 6781 | 3447 | 3334 | 0 | 3447 | 3334 | 0 | 0 |
| NK | 5437 | 2659 | 2778 | 0 | 2659 | 2778 | 0 | 0 |
| PB | 1025 | 565 | 460 | 0 | 565 | 460 | 0 | 0 |
| Prolif | 3302 | 1108 | 2194 | 0 | 1108 | 2194 | 0 | 0 |
| T4 | 8632 | 6371 | 2261 | 0 | 6371 | 2261 | 0 | 0 |
| T8 | 8013 | 5985 | 2028 | 0 | 5985 | 2028 | 0 | 0 |
| cDC | 4253 | 1983 | 2270 | 0 | 1983 | 2270 | 0 | 0 |
| cM | 8728 | 6583 | 2145 | 0 | 6583 | 2145 | 0 | 0 |
| ncM | 5353 | 2857 | 2496 | 0 | 2857 | 2496 | 0 | 0 |
| pDC | 2102 | 924 | 1178 | 0 | 924 | 1178 | 0 | 0 |


## 4. Adjusted p below 0.05

Coefficients other than the intercept:

| assay | coefficient | significant_a | significant_b | gained_in_b | lost_in_b |
|---|---|---|---|---|---|
| B | sle | 1288 | 1288 | 0 | 0 |
| NK | sle | 1092 | 1092 | 0 | 0 |
| PB | sle | 4 | 4 | 0 | 0 |
| Prolif | sle | 90 | 90 | 0 | 0 |
| T4 | sle | 3644 | 3644 | 0 | 0 |
| T8 | sle | 2841 | 2841 | 0 | 0 |
| cDC | sle | 771 | 771 | 0 | 0 |
| cM | sle | 3904 | 3904 | 0 | 0 |
| ncM | sle | 1719 | 1719 | 0 | 0 |
| pDC | sle | 134 | 134 | 0 | 0 |


The intercept is in `significance_changes.csv` but not in this table.


## 5. Empirical Bayes prior

| assay | s2_prior_a | s2_prior_b | df_prior_a | df_prior_b | same |
|---|---|---|---|---|---|
| B | 0.152311 | 0.152311 | 3.79176 | 3.79178 | False |
| NK | 0.160412 | 0.160412 | 3.83639 | 3.83639 | True |
| PB | 0.149076 | 0.149076 | 9.6775 | 9.6775 | True |
| Prolif | 0.180384 | 0.180384 | 5.37026 | 5.37026 | True |
| T4 | 0.0954663 | 0.0954663 | 3.17767 | 3.17767 | False |
| T8 | 0.112673 | 0.112673 | 3.03515 | 3.03515 | True |
| cDC | 0.163257 | 0.163257 | 3.67388 | 3.67388 | True |
| cM | 0.0900285 | 0.0900285 | 3.26627 | 3.26627 | True |
| ncM | 0.142115 | 0.142115 | 3.13131 | 3.13131 | True |
| pDC | 0.194659 | 0.194659 | 4.60679 | 4.60679 | True |


## 6. Wall-clock time

| run | label | runs recorded | fastest (sec) | slowest (sec) |
|---|---|---|---|---|
| A | baseline_reml_weights | 1 | 427.2 | 427.2 |
| B | proposed_reml_weights | 1 | 427.3 | 427.3 |


Fastest B over fastest A: 1.000 (+0.0%).

One run on a side gives no measure of run-to-run variation.


Times come from `timing/py_<dataset>_timing_<label>_<time>.txt`. Runs are comparable only on the same machine with the same number of jobs.
