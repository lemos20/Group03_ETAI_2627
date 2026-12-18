# Classification configuration comparison

These five YAML files preserve the supplied configurations. The tables describe configured settings, not measured performance. Each model is compared as a complete pipeline.

## Shared experimental setup

All five use the same target (repeat_purchase_90d), six expanding-window folds, a 90-day gap, 90-day validation windows, F1 selection metric, no internal holdout, cleaning enabled, historical repeat features enabled, and tuning disabled. Feature selection uses two votes and random seed 42. The default categorical encoder is OneHot and categorical imputation is most_frequent.

## Preprocessing and feature selection

| Setting | XGB | HGB | GB | RF | LR |
|---|---|---|---|---|---|
| Scaler | Robust | Standard | None | None | Robust |
| Numeric imputation | KNN | KNN | Median | Median | KNN |
| KNN neighbors (explicit) | Default | Default | — | — | 2 |
| Target encoding alpha | 3 | 10 | `1o` (string) | 1 | 5 |
| Historical repeat alpha | 1 | 2 | 2 | 2 | 0.3 |
| Anomaly detection | Isolation Forest | LOF | Isolation Forest | Isolation Forest | LOF |
| LOF neighbors | — | 20 | — | — | 7 |
| Numeric inputs | 40 | 40 | 40 | 40 | 40 |
| Categorical inputs | 8 | 5 | 8 | 8 | 8 |
| CV jobs | -1 | -1 | 2 | 2 | 2 |
| Decision threshold | 0.40 | 0.40 | 0.40 | 0.40 | 0.395 |

## Categorical encoding

| Feature | XGB | HGB | GB | RF | LR |
|---|---|---|---|---|---|
| payment_type | OneHot | Excluded | Target | Target | Target |
| salesperson | OneHot | OneHot | Target | Target | Count |
| warehouse | OneHot | OneHot | OneHot | OneHot | OneHot |
| invoice_grupo | OneHot | OneHot | OneHot | OneHot | OneHot |
| commercial_region | Target | Excluded | Target | Target | Target |
| company_name | Target | Excluded | Target | Target | Target |
| purchase_month | Cyclical | Target | Cyclical | Cyclical | Cyclical |
| purchase_weekday | Cyclical | Cyclical | Cyclical | Cyclical | Cyclical |

## Numerical feature differences

| Feature | XGB | HGB | GB | RF | LR |
|---|---|---|---|---|---|
| Total Imp_ | Included | Excluded | Included | Included | Excluded |
| years_since_customer_start | Excluded | Included | Excluded | Excluded | Included |
| Other 39 numeric features | Included | Included | Included | Included | Included |

## Model hyperparameters

| Parameter | XGB | HGB | GB | RF | LR |
|---|---|---|---|---|---|
| n_estimators | 303 | — | 180 | 600 | — |
| max_iter | — | 150 | — | — | 2000 |
| learning_rate | 0.0331132 | 0.04 | 0.045 | — | — |
| max_depth | 3 | 2 | 2 | 6 | — |
| min_samples_leaf | — | 50 | 36 | 24 | — |
| min_samples_split | — | — | — | 2 | — |
| max_leaf_nodes | — | 31 | — | — | — |
| max_features | — | 0.9 | 0.55 | sqrt | — |
| subsample | 0.85 | — | 0.75 | — | — |
| colsample_bytree | 0.85 | — | — | — | — |
| min_child_weight | 3 | — | — | — | — |
| reg_lambda | 1.59693 | — | — | — | — |
| reg_alpha | 2.94334 | — | — | — | — |
| gamma | 0.1 | — | — | — | — |
| l2_regularization | — | 0.01 | — | — | — |
| early_stopping | — | false | — | — | — |
| C | — | — | — | — | 0.15 |
| solver | — | — | — | — | newton-cholesky |
| tol | — | — | — | — | 0.0002 |

All model seeds are 42. XGB additionally specifies binary:logistic, logloss and hist.

## Configured tuning search spaces

Tuning is disabled in these files. Ranges below are available for future tuning; log denotes logarithmic sampling.

| Parameter | XGB | HGB | GB | RF | LR |
|---|---|---|---|---|---|
| n_estimators | 150–450 | — | 25–400 (log) | — | — |
| max_iter | — | 120–300 | — | — | — |
| learning_rate | 0.02–0.08 (log) | 0.035–0.09 (log) | 0.01–1 (log) | — | — |
| max_depth | 2–4 | 1–2 | 1–8 | 2–30 | — |
| min_samples_leaf | — | 60–150 | — | 1–200 (log) | — |
| max_features | — | 0.55–0.85 | — | sqrt, 0.5, 1.0 | — |
| min_child_weight | 2–15 | — | — | — | — |
| subsample | 0.75–1 | — | — | — | — |
| colsample_bytree | 0.65–1 | — | — | — | — |
| reg_lambda | 0.5–10 (log) | — | — | — | — |
| reg_alpha | 0–5 | — | — | — | — |
| gamma | 0–0.5 | — | — | — | — |
| l2_regularization | — | 0.05–2 (log) | — | — | — |
| C | — | — | — | — | 0.0001–100 (log) |
| decision_threshold | 0.30–0.48 | 0.35–0.48 | — | — | — |

**Reproducibility note:** GB contains the original nonnumeric target-encoding alpha `1o` (letter o). It must be resolved before running; no intended numeric value has been assumed. The LR file also retains its original regression section, which is not part of this comparison. These configurations have not been rerun on this branch. A dash means not explicitly configured or not applicable.
