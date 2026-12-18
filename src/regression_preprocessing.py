"""Regression preprocessing adapters over the shared ETAI preprocessing."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from src.preprocessing import build_preprocessor, AnomalyScore, TemporalTargetEncoder
from copy import deepcopy
from sklearn.impute import SimpleImputer
from sklearn.utils.validation import check_is_fitted




REGRESSION_SPEND_FEATURES = [
    "spend_rate_90d",
    "spend_rate_365d",
    "spend_rate_tenure",
    "current_vs_mean_spend",
    "value_per_detail",
]


def add_regression_spend_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add spend-rate and relative-purchase features for regression."""
    out = df.copy()

    if "spend_90d" in out.columns:
        out["spend_rate_90d"] = (
            pd.to_numeric(out["spend_90d"], errors="coerce") / 90.0
        )

    if "spend_365d" in out.columns:
        out["spend_rate_365d"] = (
            pd.to_numeric(out["spend_365d"], errors="coerce") / 365.0
        )

    if {"prior_total_spend", "customer_tenure_days"}.issubset(out.columns):
        total_spend = pd.to_numeric(
            out["prior_total_spend"], errors="coerce"
        )
        tenure = np.maximum(
            pd.to_numeric(out["customer_tenure_days"], errors="coerce"),
            1.0,
        )
        out["spend_rate_tenure"] = total_spend / tenure

    if {"Total Liquido", "prior_mean_purchase_value"}.issubset(out.columns):
        liquid = pd.to_numeric(out["Total Liquido"], errors="coerce")
        mean_previous = pd.to_numeric(
            out["prior_mean_purchase_value"], errors="coerce"
        )
        out["current_vs_mean_spend"] = np.where(
            mean_previous > 0,
            liquid / mean_previous,
            np.nan,
        )

    if {"Total Liquido", "N_ Detalhes"}.issubset(out.columns):
        liquid = pd.to_numeric(out["Total Liquido"], errors="coerce")
        details = np.maximum(
            pd.to_numeric(out["N_ Detalhes"], errors="coerce"),
            1.0,
        )
        out["value_per_detail"] = liquid / details

    present = [
        column for column in REGRESSION_SPEND_FEATURES
        if column in out.columns
    ]
    if present:
        out[present] = out[present].replace([np.inf, -np.inf], np.nan)

    return out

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
        """Configure the detector used to append an anomaly score to regression inputs.

        The method, LOF neighbourhood size and random seed are passed to the
        shared anomaly detector; original feature values remain unchanged.
        """
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
        """Learn median imputation and an unsupervised detector on the training rows.

        Imputation is local to the anomaly score calculation, not applied to
        the original feature matrix passed downstream.
        """
        self.n_features_in_ = X.shape[1]
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        values = self.imputer_.fit_transform(X)
        self.detector_ = AnomalyScore(
            method=self.method, n_neighbors=self.n_neighbors,
            random_state=self.random_state,
        ).fit(values)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        """Fit and append one anomaly score per training row, preserving original inputs.

        For LOF use its training negative_outlier_factor_ rather than novelty
        scores on its own fitted observations.
        """
        self.fit(X, y)
        if self.method == "lof":
            score = -self.detector_.detector_.negative_outlier_factor_
        else:
            score = self.detector_.transform(self.imputer_.transform(X))[:, -1]
        return np.column_stack([X, score])

    def transform(self, X):
        """Score unseen rows using the fitted imputer and anomaly detector.

        Append the score to the original matrix without replacing its missing
        values or refitting either component.
        """
        check_is_fitted(self, "detector_")
        score = self.detector_.transform(self.imputer_.transform(X))[:, -1]
        return np.column_stack([X, score])

    def get_feature_names_out(self, input_features=None):
        """Return the input feature names with anomaly_score appended as the last column."""
        check_is_fitted(self, "detector_")
        names = input_features if input_features is not None else [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(names, dtype=object), "anomaly_score")

class RegressionTemporalTargetEncoder(TransformerMixin, BaseEstimator):
    """Encode categories with past, mature training-target means."""

    def __init__(self, alpha=10.0, horizon_days=90,
                 date_column="purchase_date", initial_prior=0.0):
        """Set smoothing, the maturity delay and the initial global prior.

        alpha weights the date-specific global target mean. horizon_days defines
        when a purchase target becomes available. initial_prior is the fallback
        when no fitted target is mature, in the same units as the supplied target.
        """
        self.alpha = alpha
        self.horizon_days = horizon_days
        self.date_column = date_column
        self.initial_prior = initial_prior

    def _dates(self, X):
        """Parse purchase dates to nanosecond precision and reject missing or invalid dates."""
        dates = pd.to_datetime(X[self.date_column], errors="coerce")
        if dates.isna().any():
            raise ValueError("Temporal target encoding requires valid purchase dates.")
        return dates.to_numpy(dtype="datetime64[ns]")

    @staticmethod
    def _history(frame):
        """Return sorted availability dates and prefix target sums, starting with zero.

        The initial zero supports a prefix-sum lookup for any mature row count,
        including the case where no labels are yet available.
        """
        return (
            frame["available_date"].to_numpy(dtype="datetime64[ns]"),
            np.r_[0.0, frame["target"].to_numpy(dtype=float).cumsum()],
        )

    def fit(self, X, y):
        """Store date-indexed sums of the supplied finite regression targets.

        Use only the supplied training rows; define availability as purchase date
        plus horizon_days. Build a global lookup and one for each observed category
        so future transformations can use only labels mature at each query date.
        """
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
        """Encode each category using its mature-target mean smoothed toward the global mean.

        Only fitted labels with availability dates strictly before the query date
        contribute to the means. Missing and unseen categories use the date-specific
        global prior; before any label is mature, use initial_prior. Output one
        numeric feature per categorical column, without the lookup date itself.
        """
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
        """Return the fitted category feature names in transform order, excluding the date."""
        check_is_fitted(self, "category_history_")
        return np.asarray(self.columns_, dtype=object)


def build_regression_preprocessor(
    config,
    prediction_horizon_days=90,
    date_column="purchase_date",):
    """Use shared preprocessing with regression target encoding."""
    reg = config["regression"]
    prep = merge_regression_preprocessing(config)

    numeric = list(prep["numeric_features"])
    categorical = list(prep["categorical_features"])

    forbidden = {
        "ID",
        "customer_id",
        "purchase_date",
        "repeat_purchase_90d",
        "spend_next_90d",
        config["data"]["target"],
        reg["target"],
        config["data"]["date_column"],
        config["diagnostics"]["id_column"],}

    if forbidden.intersection(prep.get("mnar_indicator_sources", [])):
        raise ValueError(
            "Missingness indicators cannot be derived from "
            "targets, identifiers or dates")

    if (
        len(set(numeric + categorical)) != len(numeric + categorical)
        or forbidden.intersection(numeric + categorical)):
        raise ValueError(
            "Predictor lists overlap or contain identifiers, dates or targets")

    transformer = build_preprocessor(
        prep,
        prediction_horizon_days=prediction_horizon_days,
        date_column=date_column,)

    replacements = {}
    for name, encoder, columns in transformer.transformers:
        if isinstance(encoder, TemporalTargetEncoder):
            replacements[name] = RegressionTemporalTargetEncoder(
                alpha=encoder.alpha,
                horizon_days=encoder.horizon_days,
                date_column=encoder.date_column,)

    transformer.set_params(**replacements)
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