# wells2025: proposed/reml_weights against two_start/reml_weights

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/wells2025/proposed/reml_weights`. 13 assays. configuration `proposed` (restart=True, boundary_check=step), weights by REML, dreampy 0.1.2, run 2026-12-04T18:05:28.

- **B:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/wells2025/two_start/reml_weights`. 13 assays. configuration `two_start` (restart=True, boundary_check=two_start), weights by REML, dreampy 0.1.2, run 2026-12-04T18:11:28.


## Summary

|  | A against B |
|---|---|
| Every compared value identical | no |
| Values that differ at all | 1972342 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 1971947 |
| Genes whose status changes | 11 |
| Gene and coefficient pairs that cross the threshold | 0 |
| Gates against R | Not compared: neither run has a wells2025_validation_metrics.csv. A run with weights fitted by REML is not compared with R and writes none. |


## 1. Gates against R

Not compared: neither run has a wells2025_validation_metrics.csv. A run with weights fitted by REML is not compared with R and writes none.


## 2. Differences between the runs

Summed over assays; the largest differences are the largest in any assay.

| file | column | assays | values | differ | beyond_rounding | finite_in_one_only | max_abs_diff | max_rel_diff |
|---|---|---|---|---|---|---|---|---|
| lmer | coef_(Intercept) | 13 | 98173 | 17384 | 17379 | 0 | 0.147596 | 0.0162696 |
| lmer | stdev_unscaled_(Intercept) | 13 | 98173 | 17384 | 17384 | 0 | 0.381144 | 0.450736 |
| lmer | coef_age_groups1 | 13 | 98173 | 17384 | 17383 | 0 | 0.08623 | 1.18877 |
| lmer | stdev_unscaled_age_groups1 | 13 | 98173 | 17384 | 17384 | 0 | 0.235044 | 0.283108 |
| lmer | sigma | 13 | 98173 | 17384 | 17384 | 0 | 0.108193 | 0.239311 |
| lmer | varComp_donor_id | 13 | 98173 | 16053 | 16053 | 0 | 0.0765593 | 1 |
| lmer | varComp_tissue_abbrev | 13 | 98173 | 12363 | 12362 | 0 | 0.288509 | 1 |
| lmer | varComp_resid | 13 | 98173 | 17384 | 17384 | 0 | 0.0861233 | 0.421352 |
| lmer | rdf | 13 | 98173 | 16793 | 16792 | 0 | 11.8637 | 0.252772 |
| lmer | edf | 13 | 98173 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor_id | 13 | 98173 | 16053 | 16053 | 0 | 0.552189 | 1 |
| lmer | theta_tissue_abbrev | 13 | 98173 | 12363 | 12363 | 0 | 1.56183 | 1 |
| satterthwaite | df_residual_(Intercept) | 13 | 98173 | 17383 | 17285 | 0 | 10.433 | 0.706193 |
| satterthwaite | df_residual_age_groups1 | 13 | 98173 | 17383 | 17271 | 0 | 3.77455 | 0.313236 |
| ebayes | s2_post | 13 | 98173 | 31267 | 31267 | 0 | 0.0717925 | 0.356826 |
| ebayes | df_total_(Intercept) | 13 | 98173 | 31267 | 31267 | 0 | 10.4372 | 0.494101 |
| ebayes | t_(Intercept) | 13 | 98173 | 31267 | 31267 | 0 | 21.9627 | 0.363557 |
| ebayes | p_(Intercept) | 13 | 98173 | 31267 | 31267 | 0 | 2.41752e-08 | 1 |
| ebayes | b_(Intercept) | 13 | 98173 | 31267 | 31267 | 0 | 38.507 | 0.364862 |
| ebayes | adj_p_(Intercept) | 13 | 98173 | 31267 | 31267 | 0 | 2.41752e-08 | 1 |
| ebayes | df_total_age_groups1 | 13 | 98173 | 31267 | 31267 | 0 | 3.77455 | 0.211555 |
| ebayes | t_age_groups1 | 13 | 98173 | 31267 | 31266 | 0 | 0.490157 | 1.19515 |
| ebayes | p_age_groups1 | 13 | 98173 | 31267 | 31226 | 0 | 0.312824 | 0.442823 |
| ebayes | b_age_groups1 | 13 | 98173 | 31267 | 31171 | 0 | 0.287802 | 0.386264 |
| ebayes | adj_p_age_groups1 | 13 | 98173 | 31267 | 31230 | 0 | 0.0757919 | 0.0802354 |
| voom_weights | (matrix, 88 samples) | 1 | 610016 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 151 samples) | 1 | 1510000 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 123 samples) | 1 | 1153248 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 135 samples) | 2 | 2178090 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 41 samples) | 1 | 238333 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 142 samples) | 1 | 1283822 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 47 samples) | 1 | 241298 | 241298 | 241298 | 0 | 0.595174 | 0.125051 |
| voom_weights | (matrix, 56 samples) | 1 | 283472 | 283472 | 283470 | 0 | 1.16863 | 0.297228 |
| voom_weights | (matrix, 118 samples) | 1 | 961464 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 124 samples) | 1 | 890940 | 890940 | 890940 | 0 | 1.81896 | 0.557809 |
| voom_weights | (matrix, 106 samples) | 1 | 771150 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 153 samples) | 1 | 1235169 | 0 | 0 | 0 | 0 | 0 |


`differences.csv` has one row per assay and column, with the gene at the largest difference.


## 3. Fit status

| assay | genes | success_a | boundary_a | failed_a | success_b | boundary_b | failed_b | changed |
|---|---|---|---|---|---|---|---|---|
| cd3_gd | 6932 | 5444 | 1488 | 0 | 5444 | 1488 | 0 | 0 |
| cd4_cm | 10000 | 9457 | 543 | 0 | 9457 | 543 | 0 | 0 |
| cd4_naive | 9376 | 7814 | 1562 | 0 | 7814 | 1562 | 0 | 0 |
| cd4_tem | 7995 | 6910 | 1085 | 0 | 6910 | 1085 | 0 | 0 |
| cd4_temra | 5813 | 2968 | 2845 | 0 | 2969 | 2844 | 0 | 1 |
| cd4_treg | 8139 | 7482 | 657 | 0 | 7482 | 657 | 0 | 0 |
| cd4_trm | 9041 | 8411 | 630 | 0 | 8411 | 630 | 0 | 0 |
| cd8_cm | 5134 | 2851 | 2283 | 0 | 2852 | 2282 | 0 | 1 |
| cd8_mait | 5062 | 2845 | 2217 | 0 | 2852 | 2210 | 0 | 7 |
| cd8_naive | 8148 | 6511 | 1637 | 0 | 6511 | 1637 | 0 | 0 |
| cd8_tem | 7185 | 5913 | 1272 | 0 | 5913 | 1272 | 0 | 0 |
| cd8_temra | 7275 | 5949 | 1326 | 0 | 5949 | 1326 | 0 | 0 |
| cd8_trm | 8073 | 7500 | 573 | 0 | 7502 | 571 | 0 | 2 |


Changes, summed over assays:

| status_a | status_b | genes |
|---|---|---|
| boundary | success | 11 |


## 4. Adjusted p below 0.05

Coefficients other than the intercept:

| assay | coefficient | significant_a | significant_b | gained_in_b | lost_in_b |
|---|---|---|---|---|---|
| cd3_gd | age_groups1 | 5 | 5 | 0 | 0 |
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
| cd3_gd | 0.129729 | 0.129729 | 5.71253 | 5.71253 | True |
| cd4_cm | 0.100705 | 0.100705 | 3.71125 | 3.71125 | True |
| cd4_naive | 0.0886931 | 0.0886931 | 3.36891 | 3.36891 | True |
| cd4_tem | 0.131313 | 0.131313 | 4.94848 | 4.94848 | True |
| cd4_temra | 0.111085 | 0.111082 | 5.79177 | 5.79177 | False |
| cd4_treg | 0.124644 | 0.124644 | 4.91195 | 4.91195 | True |
| cd4_trm | 0.111146 | 0.111146 | 4.01696 | 4.01696 | True |
| cd8_cm | 0.181019 | 0.181014 | 6.50425 | 6.50428 | False |
| cd8_mait | 0.181794 | 0.18171 | 6.35002 | 6.34583 | False |
| cd8_naive | 0.105863 | 0.105863 | 4.12063 | 4.12063 | True |
| cd8_tem | 0.148597 | 0.14857 | 5.54128 | 5.54098 | False |
| cd8_temra | 0.116496 | 0.116496 | 5.1179 | 5.1179 | True |
| cd8_trm | 0.105678 | 0.105677 | 5.1432 | 5.14324 | False |


## 6. Wall-clock time

| run | label | runs recorded | fastest (sec) | slowest (sec) |
|---|---|---|---|---|
| A | proposed_reml_weights | 1 | 290.8 | 290.8 |
| B | two_start_reml_weights | 1 | 333.8 | 333.8 |


Fastest B over fastest A: 1.148 (+14.8%).

One run on a side gives no measure of run-to-run variation.


Times come from `timing/py_<dataset>_timing_<label>_<time>.txt`. Runs are comparable only on the same machine with the same number of jobs.
