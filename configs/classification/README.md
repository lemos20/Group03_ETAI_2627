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
| Target encoding alpha | 3 | 10 | 10 | 1 | 5 |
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

## Encoder overrides

| Override | XGB | HGB | GB | RF | LR |
|---|---|---|---|---|---|
| Target | company_name, commercial_region | purchase_month | company_name, commercial_region, payment_type, salesperson | company_name, commercial_region, payment_type, salesperson | payment_type, commercial_region, company_name |
| Cyclical | purchase_month, purchase_weekday | purchase_weekday | purchase_month, purchase_weekday | purchase_month, purchase_weekday | purchase_month, purchase_weekday |
| Count | — | — | — | — | salesperson |

No explicit OneHot or Ordinal overrides are configured. All other included categorical features use the default OneHot encoder.

## Numerical feature differences

| Feature | XGB | HGB | GB | RF | LR |
|---|---|---|---|---|---|
| Total Imp_ | Included | Excluded | Included | Included | Excluded |
| years_since_customer_start | Excluded | Included | Excluded | Excluded | Included |
| Other 39 numeric features | Included | Included | Included | Included | Included |






