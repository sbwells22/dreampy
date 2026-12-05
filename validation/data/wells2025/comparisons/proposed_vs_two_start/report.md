# wells2025: proposed against two_start

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/wells2025/proposed`. 13 assays. configuration `proposed` (restart=True, boundary_check=step), weights by ML, dreampy 0.1.2, run 2026-12-04T17:03:13.

- **B:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/wells2025/two_start`. 13 assays. configuration `two_start` (restart=True, boundary_check=two_start), weights by ML, dreampy 0.1.2, run 2026-12-04T17:48:42.


## Summary

|  | A against B |
|---|---|
| Every compared value identical | no |
| Values that differ at all | 2089808 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 2015649 |
| Genes whose status changes | 13 |
| Gene and coefficient pairs that cross the threshold | 0 |
| Gates in both runs | 253 |
| Gates that pass in A and fail in B | 0 |
| Gates that fail in A and pass in B | 2 |


## 1. Gates against R

| run | gates | passed | failed |
|---|---|---|---|
| A | 253 | 236 | 17 |
| B | 254 | 239 | 15 |


Gates whose result changes:

| assay | quantity | coefficient | change | correlation_a | correlation_b | frac_exceed_a | frac_exceed_b |
|---|---|---|---|---|---|---|---|
| cd8_mait | p_values | age_groups_1 | fail to pass | 0.99982 | 0.999922 | 0.0193638 | 0.00849634 |
| cd8_mait | t_statistics | (Intercept) | fail to pass | 0.998977 | 0.999431 | 0.014424 | 0.00829876 |


Gates in one run only: 1. `gates.csv` lists them.


## 2. Differences between the runs

Summed over assays; the largest differences are the largest in any assay.

| file | column | assays | values | differ | beyond_rounding | finite_in_one_only | max_abs_diff | max_rel_diff |
|---|---|---|---|---|---|---|---|---|
| lmer | coef_(Intercept) | 13 | 98173 | 18066 | 18052 | 0 | 0.110112 | 0.0160353 |
| lmer | stdev_unscaled_(Intercept) | 13 | 98173 | 18066 | 18066 | 0 | 0.401969 | 0.475527 |
| lmer | coef_age_groups1 | 13 | 98173 | 18066 | 18066 | 0 | 0.0914675 | 1.20812 |
| lmer | stdev_unscaled_age_groups1 | 13 | 98173 | 18066 | 18065 | 0 | 0.26259 | 0.316713 |
| lmer | sigma | 13 | 98173 | 18066 | 18066 | 0 | 0.136135 | 0.283171 |
| lmer | varComp_donor_id | 13 | 98173 | 16504 | 16504 | 0 | 0.0932996 | 1 |
| lmer | varComp_tissue_abbrev | 13 | 98173 | 12559 | 12559 | 0 | 0.290425 | 1 |
| lmer | varComp_resid | 13 | 98173 | 18066 | 18066 | 0 | 0.112362 | 0.486156 |
| lmer | rdf | 13 | 98173 | 17312 | 17307 | 0 | 11.8141 | 0.25183 |
| lmer | edf | 13 | 98173 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor_id | 13 | 98173 | 16504 | 16504 | 0 | 0.620588 | 1 |
| lmer | theta_tissue_abbrev | 13 | 98173 | 12559 | 12559 | 0 | 1.56379 | 1 |
| satterthwaite | df_residual_(Intercept) | 13 | 98173 | 18052 | 17888 | 0 | 9.92559 | 0.566302 |
| satterthwaite | df_residual_age_groups1 | 13 | 98173 | 18062 | 17858 | 0 | 3.70511 | 0.334951 |
| ebayes | s2_post | 13 | 98173 | 41556 | 33402 | 0 | 0.0945228 | 0.421228 |
| ebayes | df_total_(Intercept) | 13 | 98173 | 41556 | 33409 | 0 | 9.93461 | 0.417381 |
| ebayes | t_(Intercept) | 13 | 98173 | 41556 | 33391 | 0 | 21.6863 | 0.35973 |
| ebayes | p_(Intercept) | 13 | 98173 | 41556 | 41490 | 0 | 5.28021e-08 | 1 |
| ebayes | b_(Intercept) | 13 | 98173 | 41556 | 33405 | 0 | 38.1453 | 0.362346 |
| ebayes | adj_p_(Intercept) | 13 | 98173 | 41556 | 41490 | 0 | 5.28021e-08 | 1 |
| ebayes | df_total_age_groups1 | 13 | 98173 | 41556 | 33408 | 0 | 3.70467 | 0.208274 |
| ebayes | t_age_groups1 | 13 | 98173 | 41556 | 33393 | 0 | 0.426911 | 1.20811 |
| ebayes | p_age_groups1 | 13 | 98173 | 41555 | 33294 | 0 | 0.208024 | 0.456885 |
| ebayes | b_age_groups1 | 13 | 98173 | 41556 | 33348 | 0 | 0.263486 | 0.14 |
| ebayes | adj_p_age_groups1 | 13 | 98173 | 41556 | 33316 | 0 | 0.0881591 | 0.099784 |
| voom_weights | (matrix, 88 samples) | 1 | 610016 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 151 samples) | 1 | 1510000 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 123 samples) | 1 | 1153248 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 135 samples) | 2 | 2178090 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 41 samples) | 1 | 238333 | 238333 | 238331 | 0 | 1.99357 | 0.320493 |
| voom_weights | (matrix, 142 samples) | 1 | 1283822 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 47 samples) | 1 | 241298 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 56 samples) | 1 | 283472 | 283472 | 283472 | 0 | 3.22355 | 0.395902 |
| voom_weights | (matrix, 118 samples) | 1 | 961464 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 124 samples) | 1 | 890940 | 890940 | 890940 | 0 | 1.75246 | 0.5401 |
| voom_weights | (matrix, 106 samples) | 1 | 771150 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 153 samples) | 1 | 1235169 | 0 | 0 | 0 | 0 | 0 |


`differences.csv` has one row per assay and column, with the gene at the largest difference.


## 3. Fit status

| assay | genes | success_a | boundary_a | failed_a | success_b | boundary_b | failed_b | changed |
|---|---|---|---|---|---|---|---|---|
| cd3_gd | 6932 | 5448 | 1484 | 0 | 5448 | 1484 | 0 | 0 |
| cd4_cm | 10000 | 9457 | 543 | 0 | 9457 | 543 | 0 | 0 |
| cd4_naive | 9376 | 7817 | 1559 | 0 | 7817 | 1559 | 0 | 0 |
| cd4_tem | 7995 | 6913 | 1082 | 0 | 6913 | 1082 | 0 | 0 |
| cd4_temra | 5813 | 2961 | 2852 | 0 | 2962 | 2851 | 0 | 1 |
| cd4_treg | 8139 | 7484 | 655 | 0 | 7484 | 655 | 0 | 0 |
| cd4_trm | 9041 | 8411 | 630 | 0 | 8411 | 630 | 0 | 0 |
| cd8_cm | 5134 | 2862 | 2272 | 0 | 2862 | 2272 | 0 | 0 |
| cd8_mait | 5062 | 2857 | 2205 | 0 | 2864 | 2198 | 0 | 7 |
| cd8_naive | 8148 | 6509 | 1639 | 0 | 6509 | 1639 | 0 | 0 |
| cd8_tem | 7185 | 5916 | 1269 | 0 | 5916 | 1269 | 0 | 0 |
| cd8_temra | 7275 | 5950 | 1325 | 0 | 5951 | 1324 | 0 | 1 |
| cd8_trm | 8073 | 7499 | 574 | 0 | 7503 | 570 | 0 | 4 |


Changes, summed over assays:

| status_a | status_b | genes |
|---|---|---|
| boundary | success | 13 |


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
| cd4_cm | 0.10069 | 0.10069 | 3.70838 | 3.70838 | True |
| cd4_naive | 0.0886927 | 0.0886927 | 3.36589 | 3.36589 | True |
| cd4_tem | 0.131377 | 0.131377 | 4.93789 | 4.93789 | True |
| cd4_temra | 0.111453 | 0.111452 | 5.71871 | 5.71915 | False |
| cd4_treg | 0.124677 | 0.124677 | 4.90204 | 4.90204 | True |
| cd4_trm | 0.11117 | 0.11117 | 4.01321 | 4.01321 | True |
| cd8_cm | 0.181519 | 0.181519 | 6.45786 | 6.45786 | True |
| cd8_mait | 0.182861 | 0.182767 | 6.27525 | 6.26623 | False |
| cd8_naive | 0.105955 | 0.105955 | 4.11245 | 4.11245 | False |
| cd8_tem | 0.148744 | 0.148724 | 5.5227 | 5.52278 | False |
| cd8_temra | 0.116573 | 0.116572 | 5.09506 | 5.09499 | False |
| cd8_trm | 0.105664 | 0.105662 | 5.13542 | 5.13559 | False |


## 6. Wall-clock time

| run | label | runs recorded | fastest (sec) | slowest (sec) |
|---|---|---|---|---|
| A | proposed | 2 | 289.9 | 290.5 |
| B | two_start | 1 | 332.6 | 332.6 |


Fastest B over fastest A: 1.147 (+14.7%).

One run on a side gives no measure of run-to-run variation.


Times come from `timing/py_<dataset>_timing_<label>_<time>.txt`. Runs are comparable only on the same machine with the same number of jobs.
