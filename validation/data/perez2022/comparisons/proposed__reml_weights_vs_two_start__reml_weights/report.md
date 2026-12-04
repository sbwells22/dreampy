# perez2022: proposed/reml_weights against two_start/reml_weights

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/proposed/reml_weights`. 10 assays. configuration `proposed` (restart=True, boundary_check=step), weights by REML, dreampy 0.1.2, run 2026-12-04T19:29:57.

- **B:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/two_start/reml_weights`. 10 assays. configuration `two_start` (restart=True, boundary_check=two_start), weights by REML, dreampy 0.1.2, run 2026-12-04T19:39:23.


## Summary

|  | A against B |
|---|---|
| Every compared value identical | no |
| Values that differ at all | 5520094 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 335903 |
| Genes whose status changes | 0 |
| Gene and coefficient pairs that cross the threshold | 0 |
| Gates against R | Not compared: neither run has a perez2022_validation_metrics.csv. A run with weights fitted by REML is not compared with R and writes none. |


## 1. Gates against R

Not compared: neither run has a perez2022_validation_metrics.csv. A run with weights fitted by REML is not compared with R and writes none.


## 2. Differences between the runs

Summed over assays; the largest differences are the largest in any assay.

| file | column | assays | values | differ | beyond_rounding | finite_in_one_only | max_abs_diff | max_rel_diff |
|---|---|---|---|---|---|---|---|---|
| lmer | coef_(Intercept) | 10 | 53626 | 15414 | 175 | 0 | 0.0511587 | 0.00713741 |
| lmer | stdev_unscaled_(Intercept) | 10 | 53626 | 15414 | 14302 | 0 | 0.105425 | 0.311951 |
| lmer | coef_sle | 10 | 53626 | 15414 | 12277 | 0 | 0.192248 | 0.89999 |
| lmer | stdev_unscaled_sle | 10 | 53626 | 15412 | 11337 | 0 | 0.0331887 | 0.117009 |
| lmer | sigma | 10 | 53626 | 15414 | 8513 | 0 | 0.0142007 | 0.0214558 |
| lmer | varComp_donor_id | 10 | 53626 | 10046 | 9594 | 0 | 1.233e-07 | 1 |
| lmer | varComp_Processing_Cohort | 10 | 53626 | 14949 | 14552 | 0 | 0.0979712 | 1 |
| lmer | varComp_resid | 10 | 53626 | 15414 | 10042 | 0 | 0.018596 | 0.0424513 |
| lmer | rdf | 10 | 53626 | 15169 | 9234 | 0 | 2.78861 | 0.0211258 |
| lmer | edf | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor_id | 10 | 53626 | 10046 | 9472 | 0 | 1.5225e-06 | 1 |
| lmer | theta_Processing_Cohort | 10 | 53626 | 14949 | 14285 | 0 | 0.483286 | 1 |
| satterthwaite | df_residual_(Intercept) | 10 | 53626 | 15414 | 15239 | 0 | 129.024 | 0.977454 |
| satterthwaite | df_residual_sle | 10 | 53626 | 15414 | 14847 | 0 | 63.5516 | 0.481452 |
| ebayes | s2_post | 10 | 53626 | 18715 | 15631 | 0 | 0.0180632 | 0.0422055 |
| ebayes | df_total_(Intercept) | 10 | 53626 | 18715 | 18640 | 0 | 129.023 | 0.93924 |
| ebayes | t_(Intercept) | 10 | 53626 | 18715 | 17721 | 0 | 13.6557 | 0.291901 |
| ebayes | p_(Intercept) | 10 | 53626 | 18677 | 18675 | 0 | 3.3436e-07 | 1 |
| ebayes | b_(Intercept) | 10 | 53626 | 18715 | 18191 | 0 | 45.303 | 0.242557 |
| ebayes | adj_p_(Intercept) | 10 | 53626 | 18677 | 18675 | 0 | 3.3436e-07 | 1 |
| ebayes | df_total_sle | 10 | 53626 | 18715 | 18369 | 0 | 63.5513 | 0.462629 |
| ebayes | t_sle | 10 | 53626 | 18715 | 16292 | 0 | 1.18608 | 0.909768 |
| ebayes | p_sle | 10 | 53626 | 18715 | 17694 | 0 | 0.712163 | 0.785467 |
| ebayes | b_sle | 10 | 53626 | 18715 | 13897 | 0 | 0.70937 | 0.107564 |
| ebayes | adj_p_sle | 10 | 53626 | 18715 | 17688 | 0 | 0.41076 | 0.422509 |
| voom_weights | (matrix, 329 samples) | 1 | 2230949 | 2230928 | 275 | 0 | 5.27766e-07 | 1.99971e-07 |
| voom_weights | (matrix, 327 samples) | 1 | 1777899 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 11 samples) | 1 | 11275 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 134 samples) | 1 | 442468 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 336 samples) | 3 | 8525328 | 2894908 | 286 | 0 | 1.4758e-07 | 3.87491e-08 |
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
| B | 0.152311 | 0.152311 | 3.79178 | 3.79178 | False |
| NK | 0.160412 | 0.160412 | 3.83639 | 3.83639 | True |
| PB | 0.149076 | 0.149076 | 9.6775 | 9.6775 | True |
| Prolif | 0.180384 | 0.180382 | 5.37026 | 5.37051 | False |
| T4 | 0.0954663 | 0.0954663 | 3.17767 | 3.17767 | False |
| T8 | 0.112673 | 0.112673 | 3.03515 | 3.03515 | True |
| cDC | 0.163257 | 0.163257 | 3.67388 | 3.67388 | True |
| cM | 0.0900285 | 0.0900285 | 3.26627 | 3.26627 | True |
| ncM | 0.142115 | 0.142115 | 3.13131 | 3.13131 | True |
| pDC | 0.194659 | 0.194659 | 4.60679 | 4.60679 | True |


## 6. Wall-clock time

| run | label | runs recorded | fastest (sec) | slowest (sec) |
|---|---|---|---|---|
| A | proposed_reml_weights | 1 | 427.3 | 427.3 |
| B | two_start_reml_weights | 1 | 520.9 | 520.9 |


Fastest B over fastest A: 1.219 (+21.9%).

One run on a side gives no measure of run-to-run variation.


Times come from `timing/py_<dataset>_timing_<label>_<time>.txt`. Runs are comparable only on the same machine with the same number of jobs.
