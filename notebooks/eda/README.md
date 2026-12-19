# Exploratory data analysis

Run each notebook independently from the repository root or this folder using the project environment and root `config.yaml`. The notebooks read training data only. Section 4.1 also reads the customer file. Section 2.1 uses the regression development split and the shared pipeline functions.

## Reading order

- [1_data_quality.ipynb](1_data_quality.ipynb)
- [1.1_data_cleaning.ipynb](1.1_data_cleaning.ipynb) — Training exclusions, history repairs and audit using `src/data.py`.
- [2_targets_and_time.ipynb](2_targets_and_time.ipynb)
- [2.1_regression_target.ipynb](2.1_regression_target.ipynb)
- [3_current_purchase.ipynb](3_current_purchase.ipynb)
- [4_categorical_features.ipynb](4_categorical_features.ipynb)
- [4.1_customer_join.ipynb](4.1_customer_join.ipynb)
- [5_customer_history.ipynb](5_customer_history.ipynb)
- [6_conclusions.ipynb](6_conclusions.ipynb)
