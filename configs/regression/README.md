# Regression configuration comparison

These four YAML files preserve the supplied nested-CV experiments. Each model is compared as a complete pipeline. The active settings reproduce the original search protocol; the final refit parameters and measured scores are recorded separately. XGB = XGBoost, HGB = HistGradientBoosting, GB = GradientBoosting, ORF = Oblique Random Forest.

## Shared experimental setup

All four regressors use `spend_next_90d` as the target and `repeat_purchase_90d` to identify actual returners. Training and evaluation include only returners with observed spend. Neither target, customer ID, purchase ID nor purchase date is a model input (dates are retained as temporal context). Classification gating and external-test performance are outside the scope of these runs.

All four use six expanding-window outer folds, a 90-day gap, 90-day validation windows and an internal temporal holdout from 2024-10-01 (inclusive) to 2025-01-01 (exclusive). The modelling cutoff is 2024-10-01; the prediction horizon is 90 days and `data.final_training_cutoff` is 2025-05-24. The shared `cv.n_jobs` value is -1; the regression runner iterates outer folds sequentially and uses the regression tuning job count for inner CV. The logged outer and inner `train_size` values (2500 and 700) apply only to sliding windows, so they are inactive.

Cleaning and customer enrichment are enabled. The customer join includes `commercial_region`, `customer_since_year` and `company_name`. The root `preprocessing` section is merged with `regression.preprocessing`, which replaces the feature lists and encoder overrides. The root classification metric, model, tuning and selection settings remain recorded for context; regression uses its own settings. The inherited historical repeat configuration is not used as a regression predictor or transformation.

The selection metric is R²; regression reports MAE, RMSE and R². All use the original target scale (`none`), non-negative predictions, and SHAP explanations enabled (100 rows, 30 background rows, 15 displayed features, 2 permutations, seed 42).

## Preprocessing and feature selection

| Setting | XGB | HGB | GB | ORF |
|---|---|---|---|---|
| Scaler | Robust | Robust | Robust | Robust |
| Numeric imputation | KNN | KNN | KNN | KNN |
| KNN neighbors (explicit) | Default | Default | Default | Default |
| Categorical imputation | most_frequent | most_frequent | most_frequent | most_frequent |
| Target encoding alpha | 10.0 | 10.0 | 5.0 | 5.0 |
| Anomaly detection | Isolation Forest | Isolation Forest | LOF | Isolation Forest |
| LOF neighbors (active) | — | — | 20 | — |
| Numeric inputs | 41 | 41 | 41 | 41 |
| Categorical inputs | 8 | 8 | 8 | 9 |
| Feature selection enabled | Yes | Yes | Yes | Yes |
| Initial min_votes | 2 | 2 | 2 | 2 |
| Final min_votes (recorded) | 0 | 1 | 1 | 2 |
| Final transformed features kept (recorded) | 63 | 40 | 39 | 12 |
| Final selector fallback (recorded) | No | No | No | No |

KNN uses the pipeline default of five neighbors; no explicit `n_neighbors` is supplied for KNN. Numeric scaling precedes imputation. Temporal target encoding bypasses categorical imputation and uses only mature training spend targets. All anomaly methods append a score without removing rows. All four use seed 42, no configured missingness-indicator sources, and the same selector (RF, GB and standardized Lasso votes; `forest_estimators: 100`, `lasso_alpha: 0.01`). A final `min_votes` of 0 keeps all transformed inputs; positive thresholds reselect features during fitting.

## Categorical encoding

| Feature | XGB | HGB | GB | ORF |
|---|---|---|---|---|
| payment_type | OneHot | OneHot | OneHot | OneHot |
| salesperson | Target | Target | Target | Target |
| warehouse | OneHot | OneHot | OneHot | OneHot |
| document_series | OneHot | OneHot | OneHot | OneHot |
| invoice_grupo | OneHot | OneHot | OneHot | OneHot |
| commercial_region | Target | Target | Target | Target |
| purchase_month | Cyclical | Cyclical | Cyclical | Cyclical |
| purchase_weekday | Cyclical | Cyclical | Cyclical | Cyclical |
| company_name | Excluded | Excluded | Excluded | Target |

## Encoder overrides

| Override | XGB | HGB | GB | ORF |
|---|---|---|---|---|
| Target | salesperson, commercial_region | salesperson, commercial_region | salesperson, commercial_region | salesperson, commercial_region, company_name |
| Cyclical | purchase_month, purchase_weekday | purchase_month, purchase_weekday | purchase_month, purchase_weekday | purchase_month, purchase_weekday |

No explicit OneHot, Ordinal, Count or Binary overrides are configured. All other included categorical features use the default OneHot encoder. Cyclical periods are 12 for `purchase_month` and 7 for `purchase_weekday`.

## Numerical feature differences

The 41 configured numeric inputs are identical in all four files; there are no numerical inclusion differences. ORF alone includes the categorical input `company_name`, as shown above. The regression-specific engineered features `spend_rate_tenure` and `value_per_detail` are included in every model. `spend_rate_90d`, `spend_rate_365d` and `current_vs_mean_spend` are generated by the pipeline but excluded from all four configured feature lists. Historical repeat count/rate are also excluded. The final feature counts in the preprocessing table refer to post-encoding selection, not the configured raw/engineered feature lists.

## Recorded evaluation results

The following results are transcribed from the supplied logs and are not pipeline settings. Outer CV reports the mean and sample standard deviation of the six folds, with equal weighting. Pooled OOF scores are rounded to four decimal places and differ from the mean of fold scores. MAE and RMSE are in EUR.

| Outer CV metric | XGB | HGB | GB | ORF |
|---|---|---|---|---|
| Untuned R2 | 0.4847 ± 0.1069 | 0.4854 ± 0.1201 | 0.3643 ± 0.2601 | 0.3979 ± 0.1156 |
| Untuned MAE | 1241.5271 ± 247.0099 | 1240.8048 ± 274.3371 | 1308.5557 ± 243.7124 | 1348.2740 ± 264.1903 |
| Untuned RMSE | 2301.2112 ± 701.5023 | 2298.6107 ± 713.2016 | 2470.2932 ± 578.8097 | 2471.0922 ± 675.2726 |
| Nested R2 | 0.4980 ± 0.0927 | 0.4928 ± 0.0885 | 0.4849 ± 0.0870 | 0.4200 ± 0.1215 |
| Nested MAE | 1215.7449 ± 222.2403 | 1223.7020 ± 207.5850 | 1285.5239 ± 245.0242 | 1278.0930 ± 250.2777 |
| Nested RMSE | 2261.8421 ± 634.0702 | 2277.0508 ± 633.5391 | 2300.2123 ± 677.6565 | 2448.1446 ± 771.5334 |

| Recorded score | XGB | HGB | GB | ORF |
|---|---|---|---|---|
| Final inner-CV best R² (selection) | 0.5269288906417048 | 0.5065430338331817 | 0.5417777474452711 | 0.4488934696514673 |
| Pooled nested OOF R² | 0.4733 | 0.4665 | 0.4587 | 0.3775 |
| Pooled nested OOF MAE | 1230.9667 | 1237.9153 | 1291.6185 | 1286.2752 |
| Pooled nested OOF RMSE | 2390.4170 | 2405.8011 | 2423.4254 | 2598.7953 |
| Temporal holdout R² | 0.6516 | 0.6558 | 0.5806 | 0.6258 |
| Temporal holdout MAE | 919.2705 | 930.3345 | 996.6181 | 952.3630 |
| Temporal holdout RMSE | 1328.7557 | 1320.8138 | 1457.8731 | 1377.2041 |

The development sample contains 5,988 purchase rows and 3,201 returners with observed spend. It excludes 127 actual returners with missing spend from the regressor fit. The holdout has 228 purchase rows, of which 132 are actual returners; 41 lack spend and 91 are evaluated. The final inner-CV score is a selection score, not an independent performance estimate. No external-test predictions or classifier-gated results were evaluated.

## Compatibility and reproducibility check

The configurations were validated against the regression pipeline and data on branch revision `61dc136`, using the dependency versions pinned in the repository for the numerical/model libraries. All four constructed successfully; the outer/inner fold indices, active search parameter names and reported final selected features were checked. Refitting with the recorded final parameters reproduced the HGB, GB and ORF holdout scores to the four decimal places printed in the logs.

XGB reproduced the same 63 kept features, but its refit yielded holdout MAE 911.1839, RMSE 1308.0522 and R² 0.6624 in the validation environment (Linux, XGBoost 3.4.1). Repeating with the original untrimmed YAML snapshot gave the same discrepancy. The logs do not establish its cause or the exact original dependency/runtime versions. The reported source metrics and all original configuration values were preserved. The complete 50-trial nested searches were not rerun.

## Source runs and replay

| Configuration | Source run |
|---|---|
| [xgboost.yaml](xgboost.yaml) | `20261218_225519_103012_d5772541` |
| [hist_gradient_boosting.yaml](hist_gradient_boosting.yaml) | `20261218_231129_982003_024cae34` |
| [gradient_boosting.yaml](gradient_boosting.yaml) | `20261219_002542_773396_1816ad08` |
| [oblique_random_forest.yaml](oblique_random_forest.yaml) | `20261219_000442_394353_2b90d73b` |

From the repository root, replay a model with, for example:

```bash
python regression.py configs/regression/xgboost.yaml
```

Tuning remains enabled so the untuned, nested-CV and final-refit stages follow the supplied run. The original classification-root settings are preserved. Only unused regression model definitions and their search spaces are omitted. The XGB and HGB logs contain malformed ORF search parameter names in unused spaces; those unused entries are omitted, and the ORF configuration uses the exact names from its own log. No active search parameter or range was corrected or inferred.

The configured model output is `models/regression.joblib` for all four runs, and the report/scoreboard paths are shared under `results/regression/`. As in the original runs, a subsequent run overwrites the saved regressor; preserve the artifact separately if needed.
