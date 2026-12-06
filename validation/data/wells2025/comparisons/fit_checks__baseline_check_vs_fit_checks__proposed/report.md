# wells2025: fit_checks/baseline_check against fit_checks/proposed

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/wells2025/fit_checks/baseline_check`. 13 assays. configuration `baseline` (restart=False, boundary_check=none), weights by ML, dreampy 0.1.2, run 2026-12-06T18:16:20.

- **B:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/wells2025/fit_checks/proposed`. 13 assays. configuration `proposed` (restart=True, boundary_check=step), weights by ML, dreampy 0.1.2, run 2026-12-06T18:24:10.


## Summary

|  | A against B |
|---|---|
| Every compared value identical | no |
| Values that differ at all | 1574748 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 1494028 |
| Genes whose status changes | 2 |
| Gene and coefficient pairs that cross the threshold | 1 |
| Gates in both runs | 253 |
| Gates that pass in A and fail in B | 0 |
| Gates that fail in A and pass in B | 0 |


## 1. Gates against R

| run | gates | passed | failed |
|---|---|---|---|
| A | 253 | 236 | 17 |
| B | 253 | 236 | 17 |


Gates whose result changes:

_None._


## 2. Differences between the runs

Summed over assays; the largest differences are the largest in any assay.

| file | column | assays | values | differ | beyond_rounding | finite_in_one_only | max_abs_diff | max_rel_diff |
|---|---|---|---|---|---|---|---|---|
| lmer | coef_(Intercept) | 13 | 98173 | 9378 | 9369 | 1 | 0.000109197 | 2.4563e-05 |
| lmer | stdev_unscaled_(Intercept) | 13 | 98173 | 9378 | 9377 | 1 | 0.000370005 | 0.000379287 |
| lmer | coef_age_groups1 | 13 | 98173 | 9378 | 9377 | 1 | 9.78222e-05 | 0.727146 |
| lmer | stdev_unscaled_age_groups1 | 13 | 98173 | 9378 | 9377 | 1 | 0.000483799 | 0.000234536 |
| lmer | sigma | 13 | 98173 | 9378 | 9376 | 1 | 0.000102449 | 0.000154936 |
| lmer | varComp_donor_id | 13 | 98173 | 9305 | 9302 | 1 | 0.00024364 | 0.488321 |
| lmer | varComp_tissue_abbrev | 13 | 98173 | 7873 | 7872 | 1 | 0.000139275 | 1 |
| lmer | varComp_resid | 13 | 98173 | 9378 | 9377 | 1 | 0.000181919 | 0.000309848 |
| lmer | rdf | 13 | 98173 | 9357 | 9349 | 1 | 0.0465291 | 0.000470749 |
| lmer | edf | 13 | 98173 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor_id | 13 | 98173 | 9305 | 9304 | 1 | 0.00259864 | 0.284756 |
| lmer | theta_tissue_abbrev | 13 | 98173 | 7873 | 7872 | 1 | 0.0163267 | 1 |
| satterthwaite | df_residual_(Intercept) | 13 | 98173 | 9378 | 9377 | 1 | 0.875705 | 0.0626288 |
| satterthwaite | df_residual_age_groups1 | 13 | 98173 | 9378 | 9375 | 1 | 0.138879 | 0.00784469 |
| ebayes | s2_post | 13 | 98173 | 27524 | 18724 | 1 | 0.000173876 | 0.000306343 |
| ebayes | df_total_(Intercept) | 13 | 98173 | 27524 | 27523 | 1 | 0.875706 | 0.0483951 |
| ebayes | t_(Intercept) | 13 | 98173 | 27524 | 14930 | 1 | 0.0123144 | 0.000389256 |
| ebayes | p_(Intercept) | 13 | 98173 | 27524 | 27523 | 1 | 1.85938e-06 | 0.806345 |
| ebayes | b_(Intercept) | 13 | 98173 | 27524 | 19218 | 1 | 0.0742025 | 0.000552294 |
| ebayes | adj_p_(Intercept) | 13 | 98173 | 27524 | 27523 | 1 | 1.85938e-06 | 0.792304 |
| ebayes | df_total_age_groups1 | 13 | 98173 | 27524 | 27522 | 1 | 0.13888 | 0.00636594 |
| ebayes | t_age_groups1 | 13 | 98173 | 27524 | 14933 | 1 | 0.000630589 | 0.727147 |
| ebayes | p_age_groups1 | 13 | 98173 | 27524 | 16570 | 1 | 0.000353219 | 0.00114475 |
| ebayes | b_age_groups1 | 13 | 98173 | 27523 | 11034 | 1 | 0.00125384 | 0.00839418 |
| ebayes | adj_p_age_groups1 | 13 | 98173 | 27524 | 16552 | 1 | 0.000478692 | 0.0010382 |
| voom_weights | (matrix, 88 samples) | 1 | 610016 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 151 samples) | 1 | 1510000 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 123 samples) | 1 | 1153248 | 1153248 | 1153125 | 123 | 0.0371876 | 0.000464783 |
| voom_weights | (matrix, 135 samples) | 2 | 2178090 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 41 samples) | 1 | 238333 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 142 samples) | 1 | 1283822 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 47 samples) | 1 | 241298 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 56 samples) | 1 | 283472 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 118 samples) | 1 | 961464 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 124 samples) | 1 | 890940 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 106 samples) | 1 | 771150 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 153 samples) | 1 | 1235169 | 0 | 0 | 0 | 0 | 0 |


`differences.csv` has one row per assay and column, with the gene at the largest difference.


## 3. Fit status

| assay | genes | success_a | boundary_a | failed_a | success_b | boundary_b | failed_b | changed |
|---|---|---|---|---|---|---|---|---|
| cd3_gd | 6932 | 5448 | 1484 | 0 | 5448 | 1484 | 0 | 0 |
| cd4_cm | 10000 | 9457 | 543 | 0 | 9457 | 543 | 0 | 0 |
| cd4_naive | 9376 | 7817 | 1558 | 1 | 7817 | 1559 | 0 | 1 |
| cd4_tem | 7995 | 6913 | 1082 | 0 | 6913 | 1082 | 0 | 0 |
| cd4_temra | 5813 | 2961 | 2852 | 0 | 2961 | 2852 | 0 | 0 |
| cd4_treg | 8139 | 7484 | 655 | 0 | 7484 | 655 | 0 | 0 |
| cd4_trm | 9041 | 8411 | 630 | 0 | 8411 | 630 | 0 | 0 |
| cd8_cm | 5134 | 2862 | 2272 | 0 | 2862 | 2272 | 0 | 0 |
| cd8_mait | 5062 | 2857 | 2205 | 0 | 2857 | 2205 | 0 | 0 |
| cd8_naive | 8148 | 6508 | 1640 | 0 | 6509 | 1639 | 0 | 1 |
| cd8_tem | 7185 | 5916 | 1269 | 0 | 5916 | 1269 | 0 | 0 |
| cd8_temra | 7275 | 5950 | 1325 | 0 | 5950 | 1325 | 0 | 0 |
| cd8_trm | 8073 | 7499 | 574 | 0 | 7499 | 574 | 0 | 0 |


Changes, summed over assays:

| status_a | status_b | genes |
|---|---|---|
| boundary | success | 1 |
| failed | boundary | 1 |


## 4. Adjusted p below 0.05

Coefficients other than the intercept:

| assay | coefficient | significant_a | significant_b | gained_in_b | lost_in_b |
|---|---|---|---|---|---|
| cd3_gd | age_groups1 | 4 | 4 | 0 | 0 |
| cd4_cm | age_groups1 | 3 | 3 | 0 | 0 |
| cd4_naive | age_groups1 | 0 | 0 | 0 | 0 |
| cd4_tem | age_groups1 | 0 | 0 | 0 | 0 |
| cd4_temra | age_groups1 | 4 | 4 | 0 | 0 |
| cd4_treg | age_groups1 | 1 | 1 | 0 | 0 |
| cd4_trm | age_groups1 | 2 | 2 | 0 | 0 |
| cd8_cm | age_groups1 | 0 | 0 | 0 | 0 |
| cd8_mait | age_groups1 | 0 | 0 | 0 | 0 |
| cd8_naive | age_groups1 | 0 | 0 | 0 | 0 |
| cd8_tem | age_groups1 | 3 | 3 | 0 | 0 |
| cd8_temra | age_groups1 | 1 | 1 | 0 | 0 |
| cd8_trm | age_groups1 | 2 | 2 | 0 | 0 |


The intercept is in `significance_changes.csv` but not in this table.


## 5. Empirical Bayes prior

| assay | s2_prior_a | s2_prior_b | df_prior_a | df_prior_b | same |
|---|---|---|---|---|---|
| cd3_gd | 0.130025 | 0.130025 | 5.68581 | 5.68581 | True |
| cd4_cm | 0.10069 | 0.10069 | 3.70838 | 3.70838 | False |
| cd4_naive | 0.0886906 | 0.0886927 | 3.36605 | 3.36589 | False |
| cd4_tem | 0.131377 | 0.131377 | 4.93789 | 4.93789 | True |
| cd4_temra | 0.111453 | 0.111453 | 5.71871 | 5.71871 | True |
| cd4_treg | 0.124677 | 0.124677 | 4.90204 | 4.90204 | True |
| cd4_trm | 0.11117 | 0.11117 | 4.01321 | 4.01321 | True |
| cd8_cm | 0.181519 | 0.181519 | 6.45786 | 6.45786 | True |
| cd8_mait | 0.182861 | 0.182861 | 6.27525 | 6.27525 | True |
| cd8_naive | 0.105955 | 0.105955 | 4.11246 | 4.11245 | False |
| cd8_tem | 0.148744 | 0.148744 | 5.5227 | 5.5227 | True |
| cd8_temra | 0.116573 | 0.116573 | 5.09506 | 5.09506 | True |
| cd8_trm | 0.105664 | 0.105664 | 5.13542 | 5.13542 | True |


## 6. Wall-clock time

| run | label | runs recorded | fastest (sec) | slowest (sec) |
|---|---|---|---|---|
| A | baseline | 3 | 287.2 | 295 |
| B | proposed | 4 | 289.9 | 296.7 |


Fastest B over fastest A: 1.009 (+0.9%).


Times come from `timing/py_<dataset>_timing_<label>_<time>.txt`. Runs are comparable only on the same machine with the same number of jobs.
