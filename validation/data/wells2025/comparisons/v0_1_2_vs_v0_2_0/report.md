# wells2025: v0_1_2 against v0_2_0

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/wells2025/v0_1_2`. 13 assays. no run_info.json: settings and time not recorded.

- **B:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/wells2025/v0_2_0`. 13 assays. configuration `proposed` (restart=True, boundary_check=step), weights by ML, dreampy 0.1.2, run 2026-12-15T16:04:07.


## Summary

|  | A against B |
|---|---|
| Every compared value identical | no |
| Values that differ at all | 2176155 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 2033126 |
| Genes whose status changes | 2 |
| Gene and coefficient pairs that cross the threshold | 0 |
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
| lmer | coef_(Intercept) | 13 | 98173 | 9378 | 9370 | 0 | 0.0223789 | 0.00904019 |
| lmer | stdev_unscaled_(Intercept) | 13 | 98173 | 9378 | 9378 | 0 | 0.209198 | 0.275685 |
| lmer | coef_age_groups1 | 13 | 98173 | 9378 | 9378 | 0 | 0.0506727 | 0.727146 |
| lmer | stdev_unscaled_age_groups1 | 13 | 98173 | 9378 | 9378 | 0 | 0.27151 | 0.273865 |
| lmer | sigma | 13 | 98173 | 9378 | 9377 | 0 | 0.230778 | 0.251452 |
| lmer | varComp_donor_id | 13 | 98173 | 9305 | 9303 | 0 | 0.186064 | 0.488321 |
| lmer | varComp_tissue_abbrev | 13 | 98173 | 7873 | 7873 | 0 | 0.000319973 | 1 |
| lmer | varComp_resid | 13 | 98173 | 9378 | 9378 | 0 | 0.370347 | 0.439677 |
| lmer | rdf | 13 | 98173 | 9357 | 9350 | 0 | 0.0465291 | 0.000470749 |
| lmer | edf | 13 | 98173 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor_id | 13 | 98173 | 9305 | 9305 | 0 | 0.650066 | 0.284756 |
| lmer | theta_tissue_abbrev | 13 | 98173 | 7873 | 7873 | 0 | 0.0194903 | 1 |
| satterthwaite | df_residual_(Intercept) | 13 | 98173 | 98159 | 97673 | 0 | 0.875717 | 0.0626297 |
| satterthwaite | df_residual_age_groups1 | 13 | 98173 | 98168 | 97508 | 0 | 0.605619 | 0.0270379 |
| ebayes | s2_post | 13 | 98173 | 27524 | 18725 | 0 | 0.358176 | 0.438107 |
| ebayes | df_total_(Intercept) | 13 | 98173 | 98159 | 97523 | 0 | 0.875717 | 0.0483958 |
| ebayes | t_(Intercept) | 13 | 98173 | 27524 | 14932 | 0 | 0.211505 | 0.0424609 |
| ebayes | p_(Intercept) | 13 | 98173 | 98159 | 98139 | 0 | 2.33287e-05 | 0.806349 |
| ebayes | b_(Intercept) | 13 | 98173 | 27524 | 19221 | 0 | 0.539877 | 0.156813 |
| ebayes | adj_p_(Intercept) | 13 | 98173 | 98159 | 98137 | 0 | 2.33545e-05 | 0.792308 |
| ebayes | df_total_age_groups1 | 13 | 98173 | 98168 | 97353 | 0 | 0.60658 | 0.0235429 |
| ebayes | t_age_groups1 | 13 | 98173 | 27524 | 14934 | 0 | 0.0476966 | 0.727146 |
| ebayes | p_age_groups1 | 13 | 98173 | 98167 | 57181 | 0 | 0.0248891 | 0.0647755 |
| ebayes | b_age_groups1 | 13 | 98173 | 27523 | 11035 | 0 | 0.19131 | 0.0383148 |
| ebayes | adj_p_age_groups1 | 13 | 98173 | 98168 | 57554 | 0 | 0.0122268 | 0.0148761 |
| voom_weights | (matrix, 88 samples) | 1 | 610016 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 151 samples) | 1 | 1510000 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 123 samples) | 1 | 1153248 | 1153248 | 1153248 | 0 | 18.3352 | 0.948281 |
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
| cd4_naive | 9376 | 7818 | 1558 | 0 | 7817 | 1559 | 0 | 1 |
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
| success | boundary | 1 |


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
| cd4_naive | 0.0886988 | 0.0886927 | 3.36493 | 3.36589 | False |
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
| A | not recorded | 0 |  |  |
| B | proposed | 27 | 282.1 | 359.3 |


No ratio: a side has no recorded run under its label.


Times come from `timing/py_<dataset>_timing_<label>_<time>.txt`. Runs are comparable only on the same machine with the same number of jobs.
