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
├── config_antigo_atualizado.yaml        # legacy/previous config file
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
    ├── cleaned/
    │   └── train_cleaned.csv            # cleaned training set
    └── raw/
        ├── clientes.csv                 # raw customer data
        ├── sample_submission.csv        # submission template
        ├── test.csv                     # test set
        ├── train_clean.csv              # interim cleaned training set in raw/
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



## Open Ended Section

### Additonal Objetives

### Discussion of Results

#### Classification

For classification, the best model that our pipeline produced was with XGBoost, as we can identify by its high Kaggle rating of 0.81951, score that we used for evaluating.

Boosting algorithms overall had a better performance in this dataset, probably due to the adjustments in training.

Also XGBoost had no overfitting getting only a -0.001 gap between training and validation.

The Historical Gradient Boosting algorithm was also really close in terms of Kaggle performance but couldn’t quite achieve the best score.

This result follows our initial expectations, as we learned in class about the advantages of boosting and the power of XGBoost itself.

#### Regression

For regression, the best model that our pipeline produced was with XGBoost, as well as for classification. 
