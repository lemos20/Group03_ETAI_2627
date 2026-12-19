# ETAI Project - 26/27

## Group Members
---
- Miguel Lemos - 20260647
- Daniel Araújo - 20260669
- Marta Rosas - 20260651
- Gonçalo Moutinho - 20260508

## Project Content
---
- Project Setup
- [Running the Pipeline](#running-the-pipeline)
- Project Structure and Functionality
- Models Comparison
- Open Ended Section

## Project Setup
---

### Windows Section

##### 1st Step - Virtual Environment Setup
`python -m venv venv`
`venv\Scripts\activate.bat`

##### 2nd Step - Install the packages

`pip install -r requirements.txt`

### Linux/MacOS Section

*Disclaimer  - The MacOS section was tested on an ARM MAC, there could be changes for INTEL based MACs* 

##### 1st Step - Virtual Environment Setup
`python3 -m venv .venv`
`source .venv/bin/activate`

##### 2nd Step - Install the packages
`pip install -r requirements.txt`

## Running the Pipeline

Run the commands below from the repository root with the virtual environment activated. Both training scripts use `config.yaml` by default. Train both models before running combined predictions. Prediction loads the saved models without retraining.

### Train the classifier

```bash
python main.py
```

This evaluates the classifier using temporal cross-validation, refits it and saves it to `models/model.joblib`. With the default configuration, it also writes `results/submission.csv`.

### Train the regressor

```bash
python regression.py
```

This trains the conditional spending model on returning customers with observed spend and saves it to `models/regression.joblib`. The default regression configuration enables nested tuning, so this step may take some time.

### Batch predictions

```bash
python predict.py data/raw/test.csv results/predictions.csv --submission results/submission.csv --regression-output results/regression_predictions.csv
```

| Output in `results/` | Rows | Columns |
|---|---|---|
| `predictions.csv` | All purchases | `ID`, `probability`, `repeat_purchase_90d`, `spend_next_90d` |
| `submission.csv` | All purchases, in input order | `ID`, `repeat_purchase_90d` |
| `regression_predictions.csv` | Predicted returners only | `ID`, `repeat_purchase_90d`, `spend_next_90d` |

For a Kaggle submission with only the classifier trained, use the following command.

```bash
python predict.py data/raw/test.csv results/classification.csv --classification-only --submission results/submission.csv
```

### Single purchase prediction

For a new or existing customer, provide a CSV with the header and one purchase in the same format as `data/raw/test.csv`. Include a unique `ID` and leave unavailable historical values blank. To try the interface with the first test purchase, run both commands below. For your own purchase, skip the first command and supply your own `new_purchase.csv`.

```bash
python -c "import pandas as pd; pd.read_csv('data/raw/test.csv', nrows=1).to_csv('new_purchase.csv', index=False)"
python predict.py new_purchase.csv results/customer_prediction.csv
```

Open `results/customer_prediction.csv` to see the repeat probability, the binary decision and predicted spend in euros over the next 90 days. A negative decision sets predicted spend to zero.

### Reproduce individual model configurations

Pass a YAML file from [classification](configs/classification/) or [regression](configs/regression/) as the first argument to its training script.

```bash
python main.py configs/classification/logistic_regression.yaml
python regression.py configs/regression/gradient_boosting.yaml
```

**Check the output paths before running experiments.** The Gradient Boosting example overwrites `models/regression.joblib`. The Logistic Regression example saves its classifier separately. To use these two models together, specify both configurations as shown below.

```bash
python predict.py data/raw/test.csv results/experiment.csv --config configs/classification/logistic_regression.yaml --regression-config configs/regression/gradient_boosting.yaml
```

## Project Structure and Functionality
---
```text
.
├── main.py                                  # entry point: train, evaluate and save the model
├── predict.py                               # entry point: predict a new CSV with the saved model
├── regression.py                            # entry point: regression workflow / pipeline
├── config.yaml                              # active tunable settings and hyperparameters
├── requirements.txt                         # Python dependencies
├── README.md                                # project documentation
├── .gitignore                               # git ignore rules (e.g., venv/, local artifacts)
├── venv/                                    # local virtual environment (not tracked in git)
├── configs/
│   ├── classification/
│   │   ├── gradient_boosting.yaml           # Gradient Boosting config
│   │   ├── hist_gradient_boosting.yaml      # HistGradientBoosting config
│   │   ├── logistic_regression.yaml         # Logistic Regression config
│   │   ├── random_forest.yaml               # Random Forest config
│   │   ├── xgboost.yaml                     # XGBoost config
│   │   └── README.md                        # classification configs documentation
│   └── regression/
│       ├── gradient_boosting.yaml           # Gradient Boosting regression config
│       ├── hist_gradient_boosting.yaml      # HistGradientBoosting regression config
│       ├── oblique_random_forest.yaml       # Oblique Random Forest regression config
│       ├── xgboost.yaml                     # XGBoost regression config
│       └── README.md                        # regression configs documentation
├── docs/
│   ├── ETAI Project - 2627.pdf              # project brief / PDF documentation
│   └── R_analysis.r                         # R analysis script
├── notebooks/
│   ├── eda/
│   │   ├── 1_data_quality.ipynb             # data quality audit
│   │   ├── 1.1_data_cleaning.ipynb          # data cleaning steps
│   │   ├── 2_targets_and_time.ipynb         # targets and time analysis
│   │   ├── 2.1_regression_target.ipynb      # regression target analysis
│   │   ├── 3_current_purchase.ipynb         # current purchase analysis
│   │   ├── 4_categorical_features.ipynb     # categorical features analysis
│   │   ├── 4.1_customer_join.ipynb          # customer data join analysis
│   │   ├── 5_customer_history.ipynb         # customer history analysis
│   │   ├── 6_conclusions.ipynb              # EDA conclusions
│   │   └── README.md                        # EDA documentation
│   └── explainability_shap.ipynb            # SHAP explainability notebook
├── src/
│   ├── __init__.py                          # package initialization
│   ├── customer_enrichment.py               # customer feature enrichment
│   ├── data_diagnosis.py                    # data quality audit and diagnostics
│   ├── data.py                              # loading datasets
│   ├── evaluate.py                          # cross-validation, out-of-fold report and metrics
│   ├── explain.py                           # model explanations (permutation importance, SHAP, LIME)
│   ├── model.py                             # model builders and pipeline assembly
│   ├── preprocessing.py                     # cleaning, transformations, and preprocessing pipeline
│   ├── regression_evaluate.py               # regression evaluation
│   ├── regression_model.py                  # regression model builders
│   ├── regression_preprocessing.py          # regression preprocessing
│   ├── regression_results.py                # regression results logging
│   ├── regression_tuning.py                 # regression hyperparameter tuning
│   ├── results.py                           # saves each run's report and updates runs.csv
│   └── tuning.py                            # hyperparameter tuning
├── models/
│   └── model.joblib                         # final fitted pipeline (not tracked in git)
├── results/
│   ├── runs.csv                             # summary table of all runs (not tracked in git)
│   └── submission.csv                       # generated submission file (not tracked in git)
└── data/
    ├── cleaned/
    │   └── train_cleaned.csv                # cleaned training set
    └── raw/
        ├── clientes.csv                     # raw customer data
        ├── sample_submission.csv            # submission template
        ├── test.csv                         # test set
        └── train.csv                        # raw training set
```

## Models Comparison
---
Here is a simple comparison of the best scores from our models

### Classification Models
---

We first ran 100 Optuna trials for each classifier using its predefined hyperparameter search space. We then manually refined the five model configurations based on the search results. The table below reports the performance of these final configurations. The [classification YAML files](configs/classification/) have tuning disabled so the final settings can be evaluated without repeating the search.

| Model | CV F1 (Mean ± Std) | CV ROC-AUC (Mean ± Std) | Train–CV F1 Gap | Kaggle F1 |
| :--- | ---: | ---: | ---: | ---: |
| XGBoost | 0.788 ± 0.054 | 0.812 ± 0.039 | −0.001 | 0.81951 |
| HistGradientBoosting | 0.788 ± 0.054 | 0.810 ± 0.049 | −0.029 | 0.81055 |
| Gradient Boosting | 0.788 ± 0.057 | 0.807 ± 0.039 | −0.020 | 0.80676 |
| Random Forest | 0.795 ± 0.051 | 0.811 ± 0.038 | −0.021 | 0.80778 |
| Logistic Regression | 0.795 ± 0.042 | 0.800 ± 0.036 | -0.052 | 0.79036 |

### Regression Models
---
| Outer CV metric | XGB | HGB | GB | ORF |
| :--- | :--- | :--- | :--- | :--- |
| Untuned R2 | 0.4847 ± 0.1069 | 0.4854 ± 0.1201 | 0.3643 ± 0.2601 | 0.3979 ± 0.1156 |
| Untuned MAE | 1241.53 ± 247.01 | 1240.80 ± 274.34 | 1308.56 ± 243.71 | 1348.27 ± 264.19 |
| Untuned RMSE | 2301.21 ± 701.50 | 2298.61 ± 713.20 | 2470.29 ± 578.81 | 2471.09 ± 675.27 |
| Tuned R2 | 0.4980 ± 0.0927 | 0.4928 ± 0.0885 | 0.4849 ± 0.0870 | 0.4200 ± 0.1215 |
| Tuned MAE | 1215.74 ± 222.24 | 1223.70 ± 207.59 | 1285.52 ± 245.02 | 1278.09 ± 250.28 |
| Tuned RMSE | 2261.84 ± 634.07 | 2277.05 ± 633.54 | 2300.21 ± 677.66 | 2448.14 ± 771.53 |

| Overfitting check — Tuned (6 outer folds) | XGB | HGB | GB | ORF |
| :--- | :--- | :--- | :--- | :--- |
| Mean training R² | 0.5198 | 0.5012 | 0.5143 | 0.4831 |
| Mean validation R² | 0.4980 | 0.4928 | 0.4849 | 0.4200 |
| Mean R² gap (training – validation) | 0.0218 | 0.0084 | 0.0294 | 0.0631 |

| Recorded score | XGB | HGB | GB | ORF |
| :--- | :--- | :--- | :--- | :--- |
| Temporal holdout R² | 0.6516 | 0.6558 | 0.5806 | 0.6258 |
| Temporal holdout MAE | 919.27 | 930.33 | 996.62 | 952.36 |
| Temporal holdout RMSE | 1328.76 | 1320.81 | 1457.87 | 1377.20 |

## Open Ended Section
---
### Additonal Objetives
#### **1- Expected Value per Customer (EV)**

Beyond evaluating repeat-purchase classification and conditional spend regression separately, we formulated an additional business-oriented objective that combines both predictions into a single prioritization metric per customer:

$$\text{EV}_i = P(\text{repeat\_purchase\_90d}_i = 1) \times \widehat{\text{spend\_next\_90d}}_i \mid (\text{repeat\_purchase\_90d}_i = 1)$$

The goal is to rank customers by **expected commercial value over the next 90 days** under fixed team capacity, rather than optimizing each task in isolation.

**Difficulties:**
1. **Error compounding across two models:** Any bias or miscalibration in the classification probability directly scales the regression estimate, meaning errors from both stages propagate into the final ranking.
2. **Asymmetric business profiles:** Two customers can achieve the same EV through very different paths (high probability / low spend vs. low probability / high spend), requiring distinct operational actions rather than a one-size-fits-all cutoff.
3. **Distribution skewness and uncertainty:** Because future spend is right-skewed, a small number of extreme predictions can dominate the top of the ranking, making it risky to treat EV as a deterministic value.
4. **Data-to-decision gap:** Without real margin, campaign cost, or contact-capacity constraints in the dataset, EV can only be formulated as an *expected revenue prioritization score* rather than a true profit or ROI objective.

#### **2- Auxiliary Statistical Diagnostics in R (Regression)**

For the regression pipeline, we enriched our analysis with an auxiliary statistical diagnostic in R (`docs/R_analysis.r`). The goal was not to replace the final machine learning model, but to check whether the engineered features make statistical sense, identify redundancy, and evaluate whether a linear model is sufficient to explain future spend.

This analysis aims to answer four questions:

1. **Partial association (*ceteris paribus*):** Is future spend in log scale (`log_spend`) associated with the engineered features when controlling for one another?
2. **Redundancy:** Is there redundancy among the features in our linear model?
3. **Robustness under heteroskedasticity:** If the error variance is not constant, do our significance conclusions still hold with heteroskedasticity-robust standard errors (`HC1`)?
4. **Functional form:** Is a linear relationship in `log_spend` sufficient, or is there non-linearity left uncaptured?

---

#### 1. Partial Association (*Ceteris Paribus*) — Auxiliary OLS Model

We estimated a log-level linear regression model (`log_spend = log(spend_next_90d)`):

```text
log_spend ~ spend_rate_tenure + spend_365d + value_per_detail + prior_mean_purchase_value + prior_std_purchase_value
```

The model is globally significant ($R^2 = 0.3382$, Adjusted $R^2 = 0.3370$, $F = 289.9$, $p < 2.2 \times 10^{-16}$):

| Variable | Estimate | Std. Error | $t$-value | $p$-value | Interpretation (*ceteris paribus*) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `(Intercept)` | `5.856` | `0.0379` | `154.61` | `< 2e-16` | Baseline reference |
| `spend_rate_tenure` | `0.02318` | `0.001675` | `13.84` | `< 2e-16` | Significant (+1 unit $\approx$ **+2.3%** spend) |
| `spend_365d` | `4.140e-05` | `4.549e-06` | `9.10` | `< 2e-16` | Significant (+1,000 € $\approx$ **+4.1%** spend) |
| `value_per_detail` | `2.227e-04` | `8.710e-05` | `2.56` | `0.0106` | Significant at 5% (+1,000 € $\approx$ **+22.3%** spend) |
| `prior_mean_purchase_value` | `-5.142e-05` | `7.050e-05` | `-0.73` | `0.4658` | Not individually significant |
| `prior_std_purchase_value` | `1.074e-04` | `7.705e-05` | `1.39` | `0.1633` | Not individually significant |

**Answer to Q1:** Yes, globally. Holding the other features constant, `spend_rate_tenure`, `spend_365d`, and `value_per_detail` are positively and significantly associated with `log_spend`. In contrast, `prior_mean_purchase_value` and `prior_std_purchase_value` lose individual statistical significance once the spend-velocity and spend-volume features are controlled for.

---

#### 2. Redundancy (Pairwise Correlations)

| Feature | `spend_rate_tenure` | `spend_365d` | `value_per_detail` | `prior_mean_purchase_value` | `prior_std_purchase_value` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `spend_rate_tenure` | 1.000 | **0.788** | 0.170 | 0.462 | 0.481 |
| `spend_365d` | **0.788** | 1.000 | 0.151 | 0.458 | 0.535 |
| `value_per_detail` | 0.170 | 0.151 | 1.000 | 0.423 | 0.320 |
| `prior_mean_purchase_value` | 0.462 | 0.458 | 0.423 | 1.000 | **0.886** |
| `prior_std_purchase_value` | 0.481 | 0.535 | 0.320 | **0.886** | 1.000 |

**Answer to Q2:** Yes, there is clear redundancy:
* First, **`spend_rate_365d` and `spend_365d`** carry identical information (exact linear redundancy), which is why `spend_rate_365d` had to be removed.
* Second, **`prior_mean_purchase_value` and `prior_std_purchase_value`** are very strongly correlated ($r = 0.886$), and **`spend_rate_tenure` and `spend_365d`** also share strong correlation ($r = 0.788$). High correlation does not bias OLS estimates, but it inflates standard errors and helps explain why the `prior_mean_purchase_value` and `prior_std_purchase_value` variables appear individually insignificant in Q1.

---

#### 3. Robustness Under Heteroskedasticity (`HC1` Standard Errors)

To check whether non-constant error variance affects our conclusions, we re-evaluated the OLS coefficients using heteroskedasticity-robust (`HC1`) standard errors:

| Variable | Estimate | Robust SE (`HC1`) | $t$-value | $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| `(Intercept)` | `5.8559` | `0.0389` | `150.39` | `< 2.2e-16` |
| `spend_rate_tenure` | `0.023185` | `0.002035` | `11.40` | `< 2.2e-16` |
| `spend_365d` | `4.1401e-05` | `5.3101e-06` | `7.80` | `8.855e-15` |
| `value_per_detail` | `2.2272e-04` | `7.9964e-05` | `2.79` | `0.005385` |
| `prior_mean_purchase_value` | `-5.1423e-05` | `7.1546e-05` | `-0.72` | `0.4724` |
| `prior_std_purchase_value` | `1.0745e-04` | `8.0440e-05` | `1.34` | `0.1817` |

**Answer to Q3:** Yes, the conclusions hold. Under `HC1` robust standard errors, `spend_rate_tenure`, `spend_365d`, and `value_per_detail` remain statistically significant, while `prior_mean_purchase_value` and `prior_std_purchase_value` remain non-significant.

---

#### 4. Functional Form (Ramsey RESET Test)

To test whether a linear specification in `log_spend` is adequate, we added quadratic and cubic terms of the fitted values ($\hat{y}^2$ and $\hat{y}^3$) and compared both models using an $F$-test (`anova(mod_ols, mod_reset)`):

* **Model 1 (Baseline linear `log_spend`):** Residual DF = `2,837`, RSS = `4,067.1`
* **Model 2 (With $\hat{y}^2$ and $\hat{y}^3$):** Residual DF = `2,835`, RSS = `3,793.6`
* **Test statistic:** $F = 102.22$, $p < 2.2 \times 10^{-16}$ (Sum of Sq = `273.56`, df = `2`)

**Answer to Q4:** No, a simple linear relationship in `log_spend` is **not** sufficient. The RESET test strongly rejects linear functional adequacy, indicating meaningful non-linear patterns left uncaptured by OLS.

---

#### Difficulties:
1. **Selection and missingness:** Conditional spend can only be modeled on returning customers with positive future spend, and additional missing values in the engineered predictors (`324` dropped cases, leaving `n = 2,843`) can limit comparability with the full pipeline.
2. **Exact and strong multicollinearity:** Exact collinearity between `spend_rate_365d` and `spend_365d` required explicit feature removal, while high pairwise correlations (`r = 0.886` between `prior_mean_purchase_value` and `prior_std_purchase_value`, and `r = 0.788` between `spend_rate_tenure` and `spend_365d`) inflated standard errors and obscured individual $t$-tests.
3. **Functional form misspecification and skewed targets:** The strong right-skewness of `spend_next_90d` required a log transformation, and even in log scale the Ramsey RESET test strongly rejected linearity ($F = 102.22$, $p < 2.2 \times 10^{-16}$), showing that OLS cannot fully capture the underlying relationship.
4. **Associational vs. causal interpretation:** Because unobserved commercial factors remain outside the dataset, standard OLS coefficients cannot be interpreted causally—requiring careful framing as diagnostic signals rather than definitive effects.

---

### Conclusion

This auxiliary diagnostic is interpreted as **associational rather than causal** (unobserved factors remain outside the model). Overall, it provides two clear takeaways for our pipeline:

1. It confirms which engineered features retain strong independent signal (`spend_rate_tenure`, `spend_365d`, and `value_per_detail`) and exposes redundancy among correlated features (`spend_rate_365d` vs. `spend_365d`, and `prior_mean_purchase_value` vs. `prior_std_purchase_value`).
2. The strong rejection in the RESET test justifies moving beyond a simple linear regression to a non-linear model for final out-of-sample prediction.



### Discussion of Results
---

#### Classification

For classification, the best model that our pipeline produced was with XGBoost, as we can identify by its high Kaggle rating of 0.81951, score that we used for evaluating.

Boosting algorithms overall had a better performance in this dataset, probably due to the adjustments in training.

Also XGBoost had no overfitting getting only a -0.001 gap between training and validation.

Precision (0.721 ± 0.059): Reflects a significant high volume of False Positives relative to the number of True Positives.

Recall (0.870 ± 0.063): Refers to very high True Positives and low False negatives, though with some variation across folds.

Accuracy (0.719 ± 0.042): Penalized by the weight of False Positives and limited True Negatives.

So we can analyze that the majority of the errors of the models where little but appeared in the form of False Positives, which means predicting that the individual is buying again and they don't.

From a business standpoint, identifying that the majority of errors is on False Negatives is good to, for example, make a grocery store acquire not buy way too much stock to prevent an hypothetical stock depletion.

The Historical Gradient Boosting algorithm was also really close in terms of Kaggle performance but couldn’t quite achieve the best score.

This result follows our initial expectations, as we learned in class about the advantages of boosting and the power of XGBoost itself.

#### Regression

For regression, XGBoost was the best-performing pipeline in temporal cross-validation, achieving a mean validation R² of 0.4980, an MAE of €1,215.74, and an RMSE of €2,261.84. These were the strongest average validation results among the four pipelines evaluated. The regression task predicts spending over the following 90 days, conditional on the customer returning.

Boosting-based pipelines generally performed better in our experiments. XGBoost, HistGradientBoosting and GradientBoosting all achieved higher mean validation R² scores than the Oblique Random Forest.

XGBoost obtained a mean training R² of 0.5198, compared with 0.4980 in validation, giving an average gap of 0.0218. This indicates a relatively small difference on average, although it does not rule out overfitting in individual folds.

HistGradientBoosting was a close competitor, with a mean validation R² of 0.4928. It achieved a slightly higher temporal holdout R² of 0.6558, compared with 0.6516 for XGBoost. Our preference for XGBoost was therefore based on its stronger cross-validation performance, rather than a clear advantage across every evaluation metric.