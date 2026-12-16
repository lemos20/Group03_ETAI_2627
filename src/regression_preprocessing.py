"""Regression preprocessing adapters over the shared ETAI preprocessing."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from src.preprocessing import build_preprocessor, AnomalyScore, TemporalTargetEncoder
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

class RegressionTemporalTargetEncoder(TransformerMixin, BaseEstimator):
    """Encode categories with past, mature training-target means."""

    def __init__(self, alpha=10.0, horizon_days=90,
                 date_column="purchase_date", initial_prior=0.0):
        self.alpha = alpha
        self.horizon_days = horizon_days
        self.date_column = date_column
        self.initial_prior = initial_prior

    def _dates(self, X):
        dates = pd.to_datetime(X[self.date_column], errors="coerce")
        if dates.isna().any():
            raise ValueError("Temporal target encoding requires valid purchase dates.")
        return dates.to_numpy(dtype="datetime64[ns]")

    @staticmethod
    def _history(frame):
        return (
            frame["available_date"].to_numpy(dtype="datetime64[ns]"),
            np.r_[0.0, frame["target"].to_numpy(dtype=float).cumsum()],
        )

    def fit(self, X, y):
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and non-negative.")
        if not np.isfinite(self.horizon_days) or self.horizon_days < 0:
            raise ValueError("horizon_days must be finite and non-negative.")
        if not np.isfinite(self.initial_prior):
            raise ValueError("initial_prior must be finite.")
        target = np.asarray(y, dtype=float)
        if target.shape != (len(X),) or not len(X) or not np.isfinite(target).all():
            raise ValueError("Regression encoding requires observed finite targets.")

        dates = self._dates(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.columns_ = [col for col in X.columns if col != self.date_column]
        history = X[self.columns_].copy()
        history["available_date"] = dates + pd.Timedelta(days=self.horizon_days)
        history["target"] = target
        history = history.sort_values("available_date", kind="stable")
        self.global_history_ = self._history(history)
        self.category_history_ = {
            col: {
                category: self._history(group)
                for category, group in history.groupby(col, observed=True, sort=False)
            }
            for col in self.columns_
        }
        return self

    def transform(self, X):
        check_is_fitted(self, "category_history_")
        dates = self._dates(X)
        global_dates, global_sums = self.global_history_
        counts = np.searchsorted(global_dates, dates, side="left")
        priors = np.full(len(X), self.initial_prior, dtype=float)
        np.divide(global_sums[counts], counts, out=priors, where=counts > 0)
        out = pd.DataFrame(index=X.index)

        for col in self.columns_:
            values = priors.copy()
            for i, (category, date) in enumerate(zip(X[col], dates)):
                if pd.isna(category):
                    continue
                history = self.category_history_[col].get(category)
                if history is None:
                    continue
                category_dates, sums = history
                n = np.searchsorted(category_dates, date, side="left")
                if n:
                    values[i] = (sums[n] + self.alpha * priors[i]) / (n + self.alpha)
            out[col] = values
        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "category_history_")
        return np.asarray(self.columns_, dtype=object)


def build_regression_preprocessor(config, prediction_horizon_days=90,
                                  date_column="purchase_date"):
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
    strategy = prep.get("imputation", {}).get("numeric_strategy", "median")
    native = strategy in {"none", "native", "passthrough"}
    if native and selected != "hist_gradient_boosting":
        raise ValueError("Native NaNs are enabled only for HistGradientBoostingRegressor in this version")
    if native:
        prep.setdefault("imputation", {})["numeric_strategy"] = "median"
    transformer = build_preprocessor(
        prep, prediction_horizon_days=prediction_horizon_days,
        date_column=date_column,
    )
    # Replace binary target encoders with regression encoders.
    replacements = {}
    for name, encoder, columns in transformer.transformers:
        if isinstance(encoder, TemporalTargetEncoder):
            replacements[name] = RegressionTemporalTargetEncoder(
                alpha=encoder.alpha, horizon_days=encoder.horizon_days,
                date_column=encoder.date_column,
            )
    transformer.set_params(**replacements)
    if native:
        transformer.set_params(numeric__impute="passthrough")
    for name, imputer in transformer.get_params(deep=True).items():
        if name.endswith("__impute") and hasattr(imputer, "get_params"):
            if "keep_empty_features" in imputer.get_params():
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