# perez2022: v0_2_0 against f5_check

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/v0_2_0`. 10 assays. configuration `proposed` (restart=True, boundary_check=step), weights by ML, dreampy 0.1.2, run 2026-12-16T18:45:43.

- **B:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/perez2022/f5_check`. 10 assays. configuration `proposed` (restart=True, boundary_check=step), weights by ML, dreampy 0.2.0, run 2026-12-21T21:35:35.


## Summary

|  | A against B |
|---|---|
| Every compared value identical | yes |
| Values that differ at all | 0 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 0 |
| Genes whose status changes | 0 |
| Gene and coefficient pairs that cross the threshold | 0 |
| Gates in both runs | 177 |
| Gates that pass in A and fail in B | 0 |
| Gates that fail in A and pass in B | 0 |


## 1. Gates against R

| run | gates | passed | failed |
|---|---|---|---|
| A | 177 | 171 | 6 |
| B | 177 | 171 | 6 |


Reported, not gated, in at least one of the runs: 20 comparisons, in PB. They are not counted above. Outside the gate they would have: 20 in A, 20 in B. `gates.csv` lists them, with `reported` true.


Gates whose result changes:

_None._


## 2. Differences between the runs

Summed over assays; the largest differences are the largest in any assay.

| file | column | assays | values | differ | beyond_rounding | finite_in_one_only | max_abs_diff | max_rel_diff |
|---|---|---|---|---|---|---|---|---|
| lmer | coef_(Intercept) | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | stdev_unscaled_(Intercept) | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | coef_sle | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | stdev_unscaled_sle | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | sigma | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | varComp_donor_id | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | varComp_Processing_Cohort | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | varComp_resid | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | rdf | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | edf | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_donor_id | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| lmer | theta_Processing_Cohort | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| satterthwaite | df_residual_(Intercept) | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| satterthwaite | df_residual_sle | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| ebayes | s2_post | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| ebayes | df_total_(Intercept) | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| ebayes | t_(Intercept) | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| ebayes | p_(Intercept) | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| ebayes | b_(Intercept) | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| ebayes | adj_p_(Intercept) | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| ebayes | df_total_sle | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| ebayes | t_sle | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| ebayes | p_sle | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| ebayes | b_sle | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| ebayes | adj_p_sle | 10 | 53626 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 329 samples) | 1 | 2230949 | 0 | 0 | 0 | 0 | 0 |
| voom_weights | (matrix, 327 samples) | 1 | 1777899 | 0 | 0 | 0 | 0 | 0 |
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
| NK | 5437 | 2656 | 2781 | 0 | 2656 | 2781 | 0 | 0 |
| PB | 1025 | 56 | 739 | 1 | 56 | 739 | 1 | 0 |
| Prolif | 3302 | 1114 | 2188 | 0 | 1114 | 2188 | 0 | 0 |
| T4 | 8632 | 6384 | 2248 | 0 | 6384 | 2248 | 0 | 0 |
| T8 | 8013 | 5989 | 2024 | 0 | 5989 | 2024 | 0 | 0 |
| cDC | 4253 | 1989 | 2264 | 0 | 1989 | 2264 | 0 | 0 |
| cM | 8728 | 6585 | 2143 | 0 | 6585 | 2143 | 0 | 0 |
| ncM | 5353 | 2860 | 2493 | 0 | 2860 | 2493 | 0 | 0 |
| pDC | 2102 | 920 | 1182 | 0 | 920 | 1182 | 0 | 0 |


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
| B | 0.152274 | 0.152274 | 3.78301 | 3.78301 | True |
| NK | 0.160398 | 0.160398 | 3.82976 | 3.82976 | True |
| PB | 0.129504 | 0.129504 | 10.7318 | 10.7318 | True |
| Prolif | 0.180655 | 0.180655 | 5.35821 | 5.35821 | True |
| T4 | 0.0954713 | 0.0954713 | 3.1751 | 3.1751 | True |
| T8 | 0.112688 | 0.112688 | 3.03156 | 3.03156 | True |
| cDC | 0.163304 | 0.163304 | 3.66626 | 3.66626 | True |
| cM | 0.0900338 | 0.0900338 | 3.26436 | 3.26436 | True |
| ncM | 0.142125 | 0.142125 | 3.12748 | 3.12748 | True |
| pDC | 0.195024 | 0.195024 | 4.59241 | 4.59241 | True |


## 6. Wall-clock time

|  | A (sec) | B (sec) | B over A |
|---|---|---|---|
| preprocessing | 161.3 | 166.2 | 1.03038 |
| model_fitting | 261.9 | 258.4 | 0.986636 |
| total | 423.2 | 424.6 | 1.00331 |
| fitting: B | 31.4 | 31.5 | 1.00318 |
| fitting: NK | 24.1 | 24.7 | 1.0249 |
| fitting: PB | 3.4 | 3.4 | 1 |
| fitting: Prolif | 6.7 | 6.8 | 1.01493 |
| fitting: T4 | 46.6 | 44 | 0.944206 |
| fitting: T8 | 42.3 | 43.6 | 1.03073 |
| fitting: cDC | 15.8 | 16.2 | 1.02532 |
| fitting: cM | 46.7 | 44.3 | 0.948608 |
| fitting: ncM | 25.2 | 24.7 | 0.980159 |
| fitting: pDC | 4.6 | 4.1 | 0.891304 |


Each side is the run's own time, from the `seconds` of its `run_info.json`. One run on a side gives no measure of run-to-run variation. Runs are comparable only on the same machine with the same number of jobs.
