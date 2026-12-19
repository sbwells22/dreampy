# wells2025: baseline_check/reml_weights against proposed/reml_weights

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/wells2025/baseline_check/reml_weights`. 13 assays. configuration `baseline` (restart=False, boundary_check=none), weights by REML, dreampy 0.1.2, run 2026-12-04T18:00:12.

- **B:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/wells2025/proposed/reml_weights`. 13 assays. configuration `proposed` (restart=True, boundary_check=step), weights by REML, dreampy 0.1.2, run 2026-12-04T18:05:28.


## Summary

|  | A against B |
|---|---|
| Every compared value identical | no |
| Values that differ at all | 399543 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 398149 |
| Genes whose status changes | 0 |
| Gene and coefficient pairs that cross the threshold | 0 |
| Gates against R | Not compared: neither run has a wells2025_validation_metrics.csv. A run with weights fitted by REML is not compared with R and writes none. |


## 1. Gates against R

Not compared: neither run has a wells2025_validation_metrics.csv. A run with weights fitted by REML is not compared with R and writes none.


## 2. Differences between the runs

Summed over assays; the largest differences are the largest in any assay.

| file | column | assays | values | differ | beyond_rounding | finite_in_one_only | max_abs_diff | max_rel_diff |
|---|---|---|---|---|---|---|---|---|
| lmer | coef_(Intercept) | 13 | 98173 | 5062 | 4333 | 0 | 0.00011484 | 2.16249e-05 |
| lmer | stdev_unscaled_(Intercept) | 13 | 98173 | 5062 | 5036 | 0 | 3.5721e-06 | 1.10026e-05 |
| lmer | coef_age_groups1 | 13 | 98173 | 5062 | 5047 | 0 | 7.00907e-05 | 0.0790392 |
| lmer | stdev_unscaled_age_groups1 | 13 | 98173 | 5062 | 5001 | 0 | 1.87098e-05 | 5.81588e-05 |
| lmer | sigma | 13 | 98173 | 5062 | 5048 | 0 | 8.52629e-06 | 1.2173e-05 |
| lmer | varComp_donor_id | 13 | 98173 | 4453 | 4439 | 0 | 2.26759e-05 | 0.00043713 |
| lmer | varComp_tissue_abbrev | 13 | 98173 | 3127 | 3119 | 0 | 3.14842e-05 | 0.000994415 |
| lmer | varComp_resid | 13 | 98173 | 5062 | 5057 | 0 | 1.1944e-05 | 2.43458e-05 |
| lmer | rdf | 13 | 98173 | 4735 | 4589 | 0 | 0.000392152 | 9.1381e-06 |
| lmer | edf | 13 | 98173 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor_id | 13 | 98173 | 4453 | 4441 | 0 | 7.50375e-05 | 0.000230759 |
| lmer | theta_tissue_abbrev | 13 | 98173 | 3127 | 3114 | 0 | 0.00012325 | 0.000485164 |
| satterthwaite | df_residual_(Intercept) | 13 | 98173 | 5061 | 4963 | 0 | 0.00291164 | 0.00024627 |
| satterthwaite | df_residual_age_groups1 | 13 | 98173 | 5061 | 4942 | 0 | 0.00863747 | 0.000641501 |
| ebayes | s2_post | 13 | 98173 | 5062 | 5049 | 0 | 1.04716e-05 | 2.31429e-05 |
| ebayes | df_total_(Intercept) | 13 | 98173 | 5062 | 5059 | 0 | 0.00291893 | 0.00016062 |
| ebayes | t_(Intercept) | 13 | 98173 | 5062 | 5023 | 0 | 0.000282735 | 8.95953e-06 |
| ebayes | p_(Intercept) | 13 | 98173 | 5062 | 5062 | 0 | 2.84711e-11 | 0.0042138 |
| ebayes | b_(Intercept) | 13 | 98173 | 5062 | 5048 | 0 | 0.000836517 | 1.22638e-05 |
| ebayes | adj_p_(Intercept) | 13 | 98173 | 5062 | 5062 | 0 | 2.84711e-11 | 0.00394135 |
| ebayes | df_total_age_groups1 | 13 | 98173 | 5062 | 5060 | 0 | 0.00864477 | 0.000436285 |
| ebayes | t_age_groups1 | 13 | 98173 | 5062 | 5046 | 0 | 0.000293501 | 0.0790388 |
| ebayes | p_age_groups1 | 13 | 98173 | 5062 | 5052 | 0 | 0.000188564 | 0.000361541 |
| ebayes | b_age_groups1 | 13 | 98173 | 5062 | 5027 | 0 | 0.000225961 | 4.04114e-05 |
| ebayes | adj_p_age_groups1 | 13 | 98173 | 5062 | 5060 | 0 | 6.18969e-06 | 6.75244e-06 |
| voom_weights | (matrix, 88 samples) | 1 | 610016 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 151 samples) | 1 | 1510000 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 123 samples) | 1 | 1153248 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 135 samples) | 2 | 2178090 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 41 samples) | 1 | 238333 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 142 samples) | 1 | 1283822 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 47 samples) | 1 | 241298 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 56 samples) | 1 | 283472 | 283472 | 283472 | 0 | 0.0137742 | 0.00200504 |
| voom_weights | (matrix, 118 samples) | 1 | 961464 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 124 samples) | 1 | 890940 | 0 | 0 | 0 | 0 | 0 |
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
| cd4_temra | 5813 | 2968 | 2845 | 0 | 2968 | 2845 | 0 | 0 |
| cd4_treg | 8139 | 7482 | 657 | 0 | 7482 | 657 | 0 | 0 |
| cd4_trm | 9041 | 8411 | 630 | 0 | 8411 | 630 | 0 | 0 |
| cd8_cm | 5134 | 2851 | 2283 | 0 | 2851 | 2283 | 0 | 0 |
| cd8_mait | 5062 | 2845 | 2217 | 0 | 2845 | 2217 | 0 | 0 |
| cd8_naive | 8148 | 6511 | 1637 | 0 | 6511 | 1637 | 0 | 0 |
| cd8_tem | 7185 | 5913 | 1272 | 0 | 5913 | 1272 | 0 | 0 |
| cd8_temra | 7275 | 5949 | 1326 | 0 | 5949 | 1326 | 0 | 0 |
| cd8_trm | 8073 | 7500 | 573 | 0 | 7500 | 573 | 0 | 0 |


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
| cd4_temra | 0.111085 | 0.111085 | 5.79177 | 5.79177 | True |
| cd4_treg | 0.124644 | 0.124644 | 4.91195 | 4.91195 | True |
| cd4_trm | 0.111146 | 0.111146 | 4.01696 | 4.01696 | True |
| cd8_cm | 0.181019 | 0.181019 | 6.50425 | 6.50425 | True |
| cd8_mait | 0.181794 | 0.181794 | 6.35003 | 6.35002 | False |
| cd8_naive | 0.105863 | 0.105863 | 4.12063 | 4.12063 | True |
| cd8_tem | 0.148597 | 0.148597 | 5.54128 | 5.54128 | True |
| cd8_temra | 0.116496 | 0.116496 | 5.1179 | 5.1179 | True |
| cd8_trm | 0.105678 | 0.105678 | 5.1432 | 5.1432 | True |


## 6. Wall-clock time

| run | label | runs recorded | fastest (sec) | slowest (sec) |
|---|---|---|---|---|
| A | baseline_reml_weights | 1 | 290.6 | 290.6 |
| B | proposed_reml_weights | 1 | 290.8 | 290.8 |


Fastest B over fastest A: 1.001 (+0.1%).

One run on a side gives no measure of run-to-run variation.


Times come from `timing/py_<dataset>_timing_<label>_<time>.txt`. Runs are comparable only on the same machine with the same number of jobs.
