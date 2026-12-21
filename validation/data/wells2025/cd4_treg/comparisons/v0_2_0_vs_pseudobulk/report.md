# cd4_treg: v0_2_0 against pseudobulk

Written by `validation/python/compare_runs.py`. A is the first run, B the second.

- **A:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/wells2025/cd4_treg/v0_2_0`. 8 units. no run_info.json: settings and time not recorded.

- **B:** `/Users/sw2233/code/single-cell/projects/dreampy/validation/data/wells2025/cd4_treg/pseudobulk`. 8 units. configuration `default` (restart=True, boundary_check=step), weights by ML, dreampy 0.2.0, run 2026-12-21T22:58:44.

- Files absent from one run, and so not compared: cd4_treg_py_priors.csv (A); cd4_treg_py_residuals_layer_a_sex_age.csv (A); cd4_treg_py_residuals_layer_b_sex_age.csv (A); cd4_treg_py_weights_layer_b_sex_age.csv (A); cd4_treg_py_weights_layer_b_tissue_age.csv (A).


## Summary

|  | A against B |
|---|---|
| Every compared value identical | yes |
| Values that differ at all | 0 |
| Values that differ by more than 1e-09 of their size, or are finite in one run only | 0 |
| Genes whose status changes | 0 |
| Gene and column pairs that cross the threshold | 0 |
| Gates in both runs | 111 |
| Gates that pass in A and fail in B | 0 |
| Gates that fail in A and pass in B | 0 |


## 1. Gates against R

| run | gates | passed | failed |
|---|---|---|---|
| A | 111 | 111 | 0 |
| B | 111 | 111 | 0 |


Gates whose result changes:

_None._


## 2. Differences between the runs

Summed over units; the largest differences are the largest in any unit.

| file | column | units | values | differ | beyond_rounding | finite_in_one_only | max_abs_diff | max_rel_diff |
|---|---|---|---|---|---|---|---|---|
| fit | estimate[(Intercept)] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[sexmale] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[age_groups1] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[(Intercept)] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[sexmale] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[age_groups1] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[(Intercept)] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[sexmale] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[age_groups1] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[(Intercept)] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[sexmale] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[age_groups1] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | t[(Intercept)] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | t[sexmale] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | t[age_groups1] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[(Intercept)] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[sexmale] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[age_groups1] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[(Intercept)] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[sexmale] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[age_groups1] | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| gene | sigma | 8 | 11639 | 0 | 0 | 0 | 0 | 0 |
| gene | rdf | 8 | 11639 | 0 | 0 | 0 | 0 | 0 |
| gene | s2_post | 8 | 11639 | 0 | 0 | 0 | 0 | 0 |
| gene | theta_donor_id | 8 | 11639 | 0 | 0 | 0 | 0 | 0 |
| gene | theta_tissue_abbrev | 4 | 2000 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[bal_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[bld_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[bma_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[iln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[jel_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[jlp_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[lng_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[mln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[spl_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[average_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agebal_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agebal_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agebld_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agebld_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agebma_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agebma_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_ageiln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_ageiln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agejel_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agejel_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agejlp_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agejlp_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agelng_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agelng_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agemln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agemln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agespl_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agespl_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agetln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | estimate[tissue_agetln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[bal_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[bld_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[bma_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[iln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[jel_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[jlp_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[lng_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[mln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[spl_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[average_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agebal_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agebal_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agebld_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agebld_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agebma_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agebma_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_ageiln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_ageiln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agejel_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agejel_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agejlp_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agejlp_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agelng_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agelng_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agemln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agemln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agespl_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agespl_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agetln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | stdev_unscaled[tissue_agetln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[bal_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[bld_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[bma_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[iln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[jel_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[jlp_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[lng_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[mln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[spl_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[average_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agebal_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agebal_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agebld_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agebld_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agebma_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agebma_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_ageiln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_ageiln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agejel_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agejel_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agejlp_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agejlp_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agelng_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agelng_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agemln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agemln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agespl_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agespl_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agetln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_residual[tissue_agetln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[bal_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[bld_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[bma_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[iln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[jel_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[jlp_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[lng_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[mln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[spl_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[average_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agebal_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agebal_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agebld_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agebld_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agebma_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agebma_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_ageiln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_ageiln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agejel_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agejel_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agejlp_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agejlp_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agelng_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agelng_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agemln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agemln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agespl_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agespl_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agetln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | df_total[tissue_agetln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[bal_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[bld_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[bma_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[iln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[jel_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[jlp_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[lng_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[mln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[spl_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[average_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agebal_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agebal_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agebld_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agebld_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agebma_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agebma_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_ageiln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_ageiln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agejel_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agejel_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agejlp_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agejlp_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agelng_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agelng_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agemln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agemln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agespl_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agespl_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agetln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | t[tissue_agetln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[bal_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[bld_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[bma_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[iln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[jel_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[jlp_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[lng_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[mln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[spl_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[average_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agebal_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agebal_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agebld_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agebld_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agebma_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agebma_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_ageiln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_ageiln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agejel_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agejel_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agejlp_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agejlp_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agelng_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agelng_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agemln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agemln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agespl_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agespl_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agetln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | p_value[tissue_agetln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[bal_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[bld_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[bma_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[iln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[jel_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[jlp_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[lng_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[mln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[spl_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tln_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[average_old_minus_young] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agebal_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agebal_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agebld_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agebld_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agebma_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agebma_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_ageiln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_ageiln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agejel_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agejel_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agejlp_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agejlp_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agelng_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agelng_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agemln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agemln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agespl_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agespl_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agetln_0] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |
| fit | lods[tissue_agetln_1] | 4 | 9639 | 0 | 0 | 0 | 0 | 0 |


`differences.csv` has one row per unit and column, with the gene at the largest difference.


## 3. Fit status

| unit | genes | success_a | boundary_a | failed_a | low_df_a | success_b | boundary_b | failed_b | low_df_b | changed |
|---|---|---|---|---|---|---|---|---|---|---|
| layer_a/sex_age_kenward_roger | 500 | 466 | 34 | 0 | 0 | 466 | 34 | 0 | 0 | 0 |
| layer_a/sex_age_satterthwaite | 500 | 466 | 34 | 0 | 0 | 466 | 34 | 0 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | 500 | 499 | 1 | 0 | 0 | 499 | 1 | 0 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | 500 | 499 | 1 | 0 | 0 | 499 | 1 | 0 | 0 | 0 |
| layer_b/sex_age_kenward_roger | 500 | 466 | 34 | 0 | 0 | 466 | 34 | 0 | 0 | 0 |
| layer_b/sex_age_satterthwaite | 500 | 466 | 34 | 0 | 0 | 466 | 34 | 0 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | 500 | 499 | 1 | 0 | 0 | 499 | 1 | 0 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | 8139 | 8054 | 85 | 0 | 0 | 8054 | 85 | 0 | 0 | 0 |


## 4. p below 0.05

A gene crosses on its raw p, except in `layer_b/tissue_age_satterthwaite`, which fits every gene that passes the filter, where it crosses on its Benjamini-Hochberg adjusted p within its column. `tested_on` says which.


Columns other than the intercept:

| unit | column | tested_on | significant_a | significant_b | gained_in_b | lost_in_b |
|---|---|---|---|---|---|---|
| layer_a/sex_age_kenward_roger | sexmale | p | 18 | 18 | 0 | 0 |
| layer_a/sex_age_kenward_roger | age_groups1 | p | 28 | 28 | 0 | 0 |
| layer_a/sex_age_satterthwaite | sexmale | p | 19 | 19 | 0 | 0 |
| layer_a/sex_age_satterthwaite | age_groups1 | p | 28 | 28 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | bal_old_minus_young | p | 31 | 31 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | bld_old_minus_young | p | 33 | 33 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | bma_old_minus_young | p | 15 | 15 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | iln_old_minus_young | p | 24 | 24 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | jel_old_minus_young | p | 43 | 43 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | jlp_old_minus_young | p | 46 | 46 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | lng_old_minus_young | p | 24 | 24 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | mln_old_minus_young | p | 21 | 21 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | spl_old_minus_young | p | 24 | 24 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tln_old_minus_young | p | 28 | 28 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | average_old_minus_young | p | 42 | 42 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agebal_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agebal_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agebld_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agebld_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agebma_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agebma_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_ageiln_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_ageiln_1 | p | 497 | 497 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agejel_0 | p | 499 | 499 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agejel_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agejlp_0 | p | 499 | 499 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agejlp_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agelng_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agelng_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agemln_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agemln_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agespl_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agespl_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agetln_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_kenward_roger | tissue_agetln_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | bal_old_minus_young | p | 31 | 31 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | bld_old_minus_young | p | 33 | 33 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | bma_old_minus_young | p | 15 | 15 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | iln_old_minus_young | p | 24 | 24 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | jel_old_minus_young | p | 36 | 36 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | jlp_old_minus_young | p | 39 | 39 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | lng_old_minus_young | p | 24 | 24 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | mln_old_minus_young | p | 21 | 21 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | spl_old_minus_young | p | 24 | 24 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tln_old_minus_young | p | 28 | 28 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | average_old_minus_young | p | 41 | 41 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agebal_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agebal_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agebld_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agebld_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agebma_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agebma_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_ageiln_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_ageiln_1 | p | 497 | 497 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agejel_0 | p | 498 | 498 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agejel_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agejlp_0 | p | 499 | 499 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agejlp_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agelng_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agelng_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agemln_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agemln_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agespl_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agespl_1 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agetln_0 | p | 500 | 500 | 0 | 0 |
| layer_a/tissue_age_satterthwaite | tissue_agetln_1 | p | 500 | 500 | 0 | 0 |
| layer_b/sex_age_kenward_roger | sexmale | p | 18 | 18 | 0 | 0 |
| layer_b/sex_age_kenward_roger | age_groups1 | p | 28 | 28 | 0 | 0 |
| layer_b/sex_age_satterthwaite | sexmale | p | 19 | 19 | 0 | 0 |
| layer_b/sex_age_satterthwaite | age_groups1 | p | 28 | 28 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | bal_old_minus_young | p | 31 | 31 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | bld_old_minus_young | p | 33 | 33 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | bma_old_minus_young | p | 15 | 15 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | iln_old_minus_young | p | 24 | 24 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | jel_old_minus_young | p | 43 | 43 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | jlp_old_minus_young | p | 46 | 46 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | lng_old_minus_young | p | 24 | 24 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | mln_old_minus_young | p | 21 | 21 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | spl_old_minus_young | p | 24 | 24 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tln_old_minus_young | p | 28 | 28 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | average_old_minus_young | p | 42 | 42 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agebal_0 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agebal_1 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agebld_0 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agebld_1 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agebma_0 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agebma_1 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_ageiln_0 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_ageiln_1 | p | 497 | 497 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agejel_0 | p | 499 | 499 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agejel_1 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agejlp_0 | p | 499 | 499 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agejlp_1 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agelng_0 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agelng_1 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agemln_0 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agemln_1 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agespl_0 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agespl_1 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agetln_0 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_kenward_roger | tissue_agetln_1 | p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | bal_old_minus_young | adj_p | 0 | 0 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | bld_old_minus_young | adj_p | 0 | 0 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | bma_old_minus_young | adj_p | 0 | 0 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | iln_old_minus_young | adj_p | 0 | 0 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | jel_old_minus_young | adj_p | 6 | 6 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | jlp_old_minus_young | adj_p | 13 | 13 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | lng_old_minus_young | adj_p | 0 | 0 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | mln_old_minus_young | adj_p | 0 | 0 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | spl_old_minus_young | adj_p | 0 | 0 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tln_old_minus_young | adj_p | 1 | 1 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | average_old_minus_young | adj_p | 0 | 0 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agebal_0 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agebal_1 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agebld_0 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agebld_1 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agebma_0 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agebma_1 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_ageiln_0 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_ageiln_1 | adj_p | 497 | 497 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agejel_0 | adj_p | 498 | 498 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agejel_1 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agejlp_0 | adj_p | 499 | 499 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agejlp_1 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agelng_0 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agelng_1 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agemln_0 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agemln_1 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agespl_0 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agespl_1 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agetln_0 | adj_p | 500 | 500 | 0 | 0 |
| layer_b/tissue_age_satterthwaite | tissue_agetln_1 | adj_p | 500 | 500 | 0 | 0 |


The intercept is in `significance_changes.csv` but not in this table.


## 5. Empirical Bayes prior

Not recorded in A: that run has no `cd4_treg_py_priors.csv`, as a run made before 0.2.1 has not.


| unit | s2_prior_a | s2_prior_b | df_prior_a | df_prior_b | same |
|---|---|---|---|---|---|
| layer_a/sex_age_kenward_roger |  | 0.121882 |  | 4.75621 | False |
| layer_a/sex_age_satterthwaite |  | 0.121882 |  | 4.75621 | False |
| layer_a/tissue_age_kenward_roger |  | 0.119935 |  | 4.81065 | False |
| layer_a/tissue_age_satterthwaite |  | 0.119935 |  | 4.81065 | False |
| layer_b/sex_age_kenward_roger |  | 0.121882 |  | 4.75616 | False |
| layer_b/sex_age_satterthwaite |  | 0.121882 |  | 4.75616 | False |
| layer_b/tissue_age_kenward_roger |  | 0.119935 |  | 4.81065 | False |
| layer_b/tissue_age_satterthwaite |  | 0.122578 |  | 4.9685 | False |


## 6. Wall-clock time

Not recorded in A: the run has no `seconds` in a `run_info.json`.

|  | A (sec) | B (sec) | B over A |
|---|---|---|---|
| layer_a |  | 4 |  |
| layer_b |  | 24.4 |  |
| total |  | 28.4 |  |


Each side is the run's own time, from the `seconds` of its `run_info.json`, the layers it ran and their total. One run on a side gives no measure of run-to-run variation. Runs are comparable only on the same machine with the same number of jobs.
