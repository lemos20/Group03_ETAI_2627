# ETAI Project - 26/27

### Group Members:

- Miguel Lemos - 20260647
- Daniel Araújo - 20260669
- Marta Rosas - 20260651
- Gonçalo Moutinho - 20260508

## Project Content
- Project Setup
- Project Structure and Functionality
- Models Comparison
- Open Ended Section

## Project Setup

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

## Project Structure and Functionality
```text
.
├── main.py                              # entry point: train, evaluate and save the model
├── predict.py                           # entry point: predict a new CSV with the saved model
├── regression.py                        # entry point: regression workflow / pipeline
├── config.yaml                          # active tunable settings and hyperparameters
├── requirements.txt                     # Python dependencies
├── README.md                            # project documentation
├── .gitignore                           # git ignore rules (e.g., venv/, local artifacts)
├── venv/                                # local virtual environment (not tracked in git)
├── docs/
│   └── ETAI Project - 2627              # project brief / PDF documentation
├── notebooks/
│   ├── 01_cleaning.ipynb                # exploratory data cleaning notebook
│   └── test.ipynb                       # scratch notebook for quick experiments
├── src/
│   ├── __init__.py                      # package initialization
│   ├── customer_enrichment.py           # customer feature enrichment
│   ├── data_diagnosis.py                # data quality audit and diagnostics
│   ├── data.py                          # loading datasets
│   ├── evaluate.py                      # cross-validation, out-of-fold report and metrics
│   ├── explain.py                       # model explanations (permutation importance, SHAP, LIME)
│   ├── model.py                         # model builders and pipeline assembly
│   ├── preprocessing.py                 # cleaning, transformations, and preprocessing pipeline
│   ├── regression_evaluation.py         # regression evaluation
│   ├── regression_model.py              # regression model builders
│   ├── regression_preprocessing.py      # regression preprocessing
│   ├── regression_results.py            # regression results logging
│   ├── regression_tuning.py             # regression hyperparameter tuning
│   ├── results.py                       # saves each run's report and updates runs.csv
│   └── tuning.py                        # hyperparameter tuning
├── models/
│   └── model.joblib                     # final fitted pipeline (not tracked in git)
├── results/
│   ├── runs.csv                         # summary table of all runs (not tracked in git)
│   └── submission.csv                   # generated submission file (not tracked in git)
└── data/
    └── raw/
        ├── clientes.csv                 # raw customer data
        ├── sample_submission.csv        # submission template
        ├── test.csv                     # test set
        └── train.csv                    # raw training set
```

## Models Comparison

Here is a simple comparison of the best scores from our models

### Classification Models

| Model | CV F1 (Mean ± Std) | CV ROC-AUC (Mean ± Std) | Train–CV F1 Gap | Kaggle F1 |
| :--- | ---: | ---: | ---: | ---: |
| XGBoost | 0.788 ± 0.054 | 0.812 ± 0.039 | −0.001 | 0.81951 |
| HistGradientBoosting | 0.788 ± 0.054 | 0.810 ± 0.049 | −0.029 | 0.81055 |
| Gradient Boosting | 0.788 ± 0.057 | 0.807 ± 0.039 | −0.020 | 0.80676 |
| Random Forest | 0.795 ± 0.051 | 0.811 ± 0.038 | −0.021 | 0.80778 |
| Logistic Regression | 0.795 ± 0.042 | 0.800 ± 0.036 | -0.052 | 0.79036 |

### Regression Models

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

### Additonal Objetives

### Discussion of Results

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