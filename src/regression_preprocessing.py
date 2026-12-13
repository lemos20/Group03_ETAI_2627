"""Regression preprocessing adapters over the shared ETAI preprocessing."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from src.preprocessing import build_preprocessor, AnomalyScore
from copy import deepcopy
from sklearn.impute import SimpleImputer
from sklearn.utils.validation import check_is_fitted

def merge_regression_preprocessing(config):
    """Build regression preprocessing settings from the shared configuration.

    Apply regression-specific overrides to a copy of the global settings.
    Merge imputation options individually and replace feature lists entirely.
    Leave the original classification configuration unchanged.
    """
    result = deepcopy(config["preprocessing"])
    for key, value in config["regression"].get("preprocessing", {}).items():
        if key == "imputation":
            result.setdefault(key, {}).update(deepcopy(value))
        else:
            result[key] = deepcopy(value)
    return result

class RegressionAnomalyScore(TransformerMixin, BaseEstimator):
    """Fit an anomaly detector and append its score as a new feature.
    Preserve the original values and keep every row.
    """
    def __init__(self, method="isolation_forest", n_neighbors=20, random_state=42):
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        values = self.imputer_.fit_transform(X)
        self.detector_ = AnomalyScore(
            method=self.method, n_neighbors=self.n_neighbors,
            random_state=self.random_state,
        ).fit(values)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        if self.method == "lof":
            score = -self.detector_.detector_.negative_outlier_factor_
        else:
            score = self.detector_.transform(self.imputer_.transform(X))[:, -1]
        return np.column_stack([X, score])

    def transform(self, X):
        check_is_fitted(self, "detector_")
        score = self.detector_.transform(self.imputer_.transform(X))[:, -1]
        return np.column_stack([X, score])

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "detector_")
        names = input_features if input_features is not None else [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(names, dtype=object), "anomaly_score")

def build_regression_preprocessor(config):
    """Build the regression preprocessor using shared settings and regression
    overrides. Exclude forbidden predictors and configure missing-value handling.
    """
    reg = config["regression"]
    selected = reg["model"]["type"]
    prep = merge_regression_preprocessing(config)
    numeric = list(prep["numeric_features"])
    categorical = list(prep["categorical_features"])
    forbidden = {"ID", "customer_id", "purchase_date", "repeat_purchase_90d", "spend_next_90d",
                 config["data"]["target"], reg["target"], config["data"]["date_column"],
                 config["diagnostics"]["id_column"]}
    if forbidden.intersection(prep.get("mnar_indicator_sources", [])):
        raise ValueError("Missingness indicators cannot be derived from targets, identifiers or dates")
    if len(set(numeric + categorical)) != len(numeric + categorical) or forbidden.intersection(numeric + categorical):
        raise ValueError("Predictor lists overlap or contain identifiers, dates or targets")
    if prep.get("encoder", "onehot") == "target":
        raise ValueError("The shared binary TargetEncoder cannot be reused for a continuous target")
    strategy = prep.get("imputation", {}).get("numeric_strategy", "median")
    native = strategy in {"none", "native", "passthrough"}
    if native and selected != "hist_gradient_boosting":
        raise ValueError("Native NaNs are enabled only for HistGradientBoostingRegressor in this version")
    if native:
        prep.setdefault("imputation", {})["numeric_strategy"] = "median"
    transformer = build_preprocessor(prep)
    if native:
        transformer.set_params(numeric__impute="passthrough")
    for name in ("numeric", "categorical"):
        imputer = transformer.get_params(deep=True).get(f"{name}__impute")
        if hasattr(imputer, "get_params") and "keep_empty_features" in imputer.get_params():
            imputer.set_params(keep_empty_features=True)
    return transformer


def observed_regression_folds(full_folds, eligible):
    """Filter existing temporal folds to eligible regression observations.

    Keep only actual returners with observed spend targets.
    Preserve the original temporal fold assignment.
    Return positional training and validation indices, raising ValueError
    if either part contains fewer than two eligible observations.
    """
    result = []
    for number, (train, validation) in enumerate(full_folds, start=1):
        train = np.asarray(train, dtype=int)
        validation = np.asarray(validation, dtype=int)
        tr = train[eligible.iloc[train].to_numpy()]
        va = validation[eligible.iloc[validation].to_numpy()]
        if len(tr) < 2 or len(va) < 2:
            raise ValueError(f"Fold {number}: insufficient observed returner targets")
        result.append((tr, va))
    return result