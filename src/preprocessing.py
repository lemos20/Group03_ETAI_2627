"""
Rule-based cleaning, feature engineering, target separation and temporal splitting.

Row-local transformations are shared by training and external preparation. Learned
scaling, imputation and encoding are fitted inside the model pipeline, alongside
optional historical repeat features, anomaly scoring and feature selection. Temporal
splits enforce a gap covering the prediction horizon.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler,
)
from category_encoders import CountEncoder, BinaryEncoder
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from src.data import prepare_transaction_features
from src.customer_enrichment import enrich_with_customers
from sklearn.base import TransformerMixin, BaseEstimator
from sklearn.utils.validation import check_is_fitted
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


def flag_invalid_values(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Applies {column: {"min": ..., "max": ...}} domain rules (either bound optional) and sets
    violations to NaN, in place. Returns the number of violations per column.
    """
    report_rows = []
    for column, bounds in rules.items():
        if column not in df.columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        lower_ok = numeric >= bounds["min"] if "min" in bounds else pd.Series(True, index=numeric.index)
        upper_ok = numeric <= bounds["max"] if "max" in bounds else pd.Series(True, index=numeric.index)
        violations = numeric.notna() & ~(lower_ok & upper_ok)
        report_rows.append({"column": column, "rule": bounds, "violations": int(violations.sum())})
        df.loc[violations, column] = np.nan
    return pd.DataFrame(report_rows)


def _canonicalize_categories(df: pd.DataFrame, columns_and_maps: dict, placeholder_tokens: set) -> pd.DataFrame:
    """Normalize configured categorical spellings without modifying the input frame.

    Trim whitespace, match case-insensitively against each category mapping,
    and replace configured placeholder tokens with missing values. Leave
    unmapped spellings otherwise unchanged.
    """
    out = df.copy()
    for col, mapping in columns_and_maps.items():
        if col not in out.columns:
            continue
        cleaned = out[col].astype(str).str.strip()
        lowered = cleaned.str.lower()
        out[col] = lowered.map(mapping).fillna(cleaned)
        out.loc[out[col].astype(str).str.strip().isin(placeholder_tokens), col] = np.nan
    return out


def clean_dataset(df: pd.DataFrame, diagnostics_config: dict, data_config: dict) -> pd.DataFrame:
    """
    Applies the cleaning rules in `diagnostics_config`: placeholder tokens and domain-rule
    violations become NaN, category spellings are canonicalized and redundant columns are
    dropped. Row-preserving and target-agnostic, so it runs unchanged on data to predict.
    """
    out = df.copy()
    placeholder_tokens = set(diagnostics_config.get("placeholder_tokens", []))

    for col in diagnostics_config.get("numeric_text_columns", []):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col].replace(list(placeholder_tokens), np.nan), errors="coerce")

    flag_invalid_values(out, diagnostics_config.get("validity_rules", {}))
    out = _canonicalize_categories(out, diagnostics_config.get("canonical_categories", {}), placeholder_tokens)

    date_column = data_config.get("date_column")

    if date_column and date_column in out.columns:
        out[date_column] = pd.to_datetime(
            out[date_column],
            errors="coerce"
        )

    columns_to_drop = [c for c in diagnostics_config.get("redundant_columns", []) if c in out.columns]
    return out.drop(columns=columns_to_drop)


def drop_duplicate_rows(df: pd.DataFrame, id_column: str = None) -> pd.DataFrame:
    """
    Training data only, before `split_dev_test`: drops exact duplicate rows and repeated ids
    (keeping the first). Never call it on data to predict: every row needs a prediction.
    """
    out = df.drop_duplicates()
    if id_column and id_column in out.columns:
        out = out.drop_duplicates(subset=id_column, keep="first")
    return out


def add_missingness_indicators(df: pd.DataFrame, mnar_indicator_sources: list) -> pd.DataFrame:
    """Adds a `<col>_was_missing` flag for each listed column, before it is imputed."""
    out = df.copy()
    for col in mnar_indicator_sources:
        if col in out.columns:
            out[f"{col}_was_missing"] = out[col].isna().astype(int)
    return out


def split_features_target(df: pd.DataFrame, data_config: dict, mnar_indicator_sources: list = None):
    """
    Add configured missingness flags and return (X, y, extras).

    Exclude the target, configured drop columns and sensitive attributes from X, except
    customer_id and the date column, which are retained for historical feature generation.
    The preprocessor selects the actual model inputs. extras contains available sensitive
    attributes and purchase dates for auditing and splitting. y is None on label-free data.
    """
    target = data_config["target"]
    sensitive_attr = data_config.get("sensitive_attr")
    drop_columns = data_config.get("drop_columns", [])

    df = add_missingness_indicators(df, mnar_indicator_sources or [])
    y = df[target] if target in df.columns else None

    if isinstance(sensitive_attr, list): # To avoid errors in case sensitive attributes is empty
        sensitive_cols = [c for c in sensitive_attr if c]
    elif sensitive_attr:
        sensitive_cols = [sensitive_attr]
    else:
        sensitive_cols = []

    date_column = data_config.get("date_column")

    extras_cols = [
        c for c in [
            *sensitive_cols,
            date_column
        ]
        if c in df.columns
    ]

    extras = df[extras_cols].copy() if extras_cols else None

    always_drop = set(drop_columns) | {target} | set(sensitive_cols)
    always_drop -= {"customer_id", date_column}
    feature_cols = [c for c in df.columns if c not in always_drop]
    return df[feature_cols], y, extras


_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}

_ENCODERS = {
    "onehot": lambda seed: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda seed: CountEncoder(handle_unknown=0, handle_missing=0),
    "target": lambda seed: TemporalTargetEncoder(),
    "binary": lambda seed: BinaryEncoder(handle_unknown="value", handle_missing="value"),
    "cyclical": lambda seed: CyclicalEncoder(),
}

_NUMERIC_IMPUTERS = {
    "median": lambda cfg, seed: SimpleImputer(strategy="median"),
    "mean": lambda cfg, seed: SimpleImputer(strategy="mean"),
    "knn": lambda cfg, seed: KNNImputer(n_neighbors=cfg.get("n_neighbors", 5)),
    "iterative": lambda cfg, seed: IterativeImputer(max_iter=cfg.get("max_iter", 10), random_state=seed),
    "random_forest": lambda cfg, seed: IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=cfg.get("n_estimators", 50), min_samples_leaf=5,
                                        random_state=seed, n_jobs=-1),
        max_iter=cfg.get("max_iter", 10), random_state=seed),
}

class HistoricalRepeatFeatures(TransformerMixin, BaseEstimator):
    """Use only fitted training labels strictly mature before each query date."""

    def __init__(self, alpha=2, horizon_days=90, include_missing_in_prior=False):
        """Configure the maturity window and smoothing of repeat-purchase rates.

        alpha controls the weight of the global prior. horizon_days delays label
        availability; include_missing_in_prior allows labels with missing customer
        IDs to contribute to the global prior, but not to a customer-specific rate.
        """
        self.alpha = alpha
        self.horizon_days = horizon_days
        self.include_missing_in_prior = include_missing_in_prior

    def fit(self, X, y):
        """Index training repeat labels by their availability dates.

        A label becomes available on purchase_date plus horizon_days. Store sorted
        dates and cumulative target sums globally and per customer so transform
        can restrict each lookup to labels already mature before its query date.
        """
        if self.alpha < 0 or self.horizon_days < 90:
            raise ValueError("Invalid historical repeat configuration.")
        history = X[["customer_id", "purchase_date"]].copy()
        history["purchase_date"] = pd.to_datetime(history["purchase_date"], errors="coerce")
        history["target"] = np.asarray(y)
        required = ["purchase_date", "target"]
        if not self.include_missing_in_prior:
            required.append("customer_id")
        history = history.dropna(subset=required)
        history["available_date"] = history["purchase_date"] + pd.Timedelta(days=self.horizon_days)
        history = history.sort_values("available_date")
        self.global_dates_ = history["available_date"].to_numpy(dtype="datetime64[ns]")
        self.global_sums_ = np.cumsum(history["target"].to_numpy(dtype=float))
        self.customer_history_ = {
            customer: (group["available_date"].to_numpy(dtype="datetime64[ns]"),
                       np.cumsum(group["target"].to_numpy(dtype=float)))
            for customer, group in history.groupby("customer_id")
        }
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        """Append a customer's mature-label count and smoothed historical repeat rate.

        Use only fitted labels with availability dates strictly before the query
        date; smooth customer rates toward the date-specific global prior.
        Unseen customers receive that prior, and rows with invalid dates retain
        a zero count and rate of 0.5. No query labels or refitting are used.
        """
        out = X.copy()
        dates = pd.to_datetime(out["purchase_date"], errors="coerce").to_numpy(dtype="datetime64[ns]")
        counts = np.zeros(len(out), dtype=int)
        rates = np.full(len(out), 0.5)
        for i, (customer, date) in enumerate(zip(out["customer_id"], dates)):
            if np.isnat(date):
                continue
            k = np.searchsorted(self.global_dates_, date, side="left")
            prior = self.global_sums_[k - 1] / k if k else 0.5
            n, s = 0, 0.0
            if pd.notna(customer) and customer in self.customer_history_:
                customer_dates, customer_sums = self.customer_history_[customer]
                n = np.searchsorted(customer_dates, date, side="left")
                if n:
                    s = customer_sums[n - 1]
            counts[i] = n
            rates[i] = (s + self.alpha * prior) / (n + self.alpha) if n + self.alpha else prior
        out["historical_repeat_count"] = counts
        out["historical_repeat_rate_smoothed"] = rates
        return out

    def get_feature_names_out(self, input_features=None):
        """Preserve input feature names and append the historical count and rate names."""
        if input_features is None:
            input_features = self.feature_names_in_
        return np.append(np.asarray(input_features, dtype=object),
                         ["historical_repeat_count", "historical_repeat_rate_smoothed"])


class TemporalTargetEncoder(TransformerMixin, BaseEstimator):
    """Encode binary target rates using only fitted labels mature before each row.

    The input includes the purchase date solely for temporal lookup. Missing
    and unseen categories use the date-specific global prior (0.5 when no
    labels are mature). The output contains only encoded categorical columns.
    """

    def __init__(self, alpha=10.0, horizon_days=90, date_column="purchase_date"):
        """Set the smoothing weight, label-maturity horizon and lookup date column.

        The date is used for as-of label lookups, not emitted as an encoded feature.
        """
        self.alpha = alpha
        self.horizon_days = horizon_days
        self.date_column = date_column

    def _history_input(self, X, column):
        """Adapt one categorical feature and its purchase dates to the repeat-rate helper.

        Use the category in place of the customer ID so the same temporal smoothing
        logic can be applied without encoding the purchase date itself.
        """
        return pd.DataFrame({
            "customer_id": X[column],
            "purchase_date": X[self.date_column],
        }, index=X.index)

    def fit(self, X, y):
        """Fit a separate temporal repeat-rate encoder for every categorical column.

        Require binary 0/1 targets. Each encoder uses its supplied training labels,
        with missing categories included in the global prior but not a category
        group. The purchase date column is excluded from the encoded output.
        """
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("Temporal target encoding alpha must be finite and non-negative.")
        target = np.asarray(y)
        if target.shape != (len(X),) or not np.isin(target, [0, 1]).all():
            raise ValueError("TemporalTargetEncoder requires a binary 0/1 target.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.columns_ = [col for col in X.columns if col != self.date_column]
        self.encoders_ = {}
        for col in self.columns_:
            self.encoders_[col] = HistoricalRepeatFeatures(
                alpha=self.alpha, horizon_days=self.horizon_days,
                include_missing_in_prior=True,
            ).fit(self._history_input(X, col), target)
        return self

    def transform(self, X):
        """Replace each category with its smoothed, date-specific mature-label rate.

        Return one numeric column per categorical input, in fitted order, with
        unseen or missing categories falling back to the date-specific global prior.
        Only the encoders learned at fit time are used.
        """
        check_is_fitted(self, "encoders_")
        out = pd.DataFrame(index=X.index)
        for col, encoder in self.encoders_.items():
            encoded = encoder.transform(self._history_input(X, col))
            out[col] = encoded["historical_repeat_rate_smoothed"].to_numpy()
        return out

    def get_feature_names_out(self, input_features=None):
        """Return the fitted categorical column names, excluding the lookup date column."""
        check_is_fitted(self, "encoders_")
        return np.asarray(self.columns_, dtype=object)


class AnomalyScore(TransformerMixin, BaseEstimator):
    """
    Appends one column, `anomaly_score`, to the preprocessed features: how unusual each row is
    compared with the training rows (higher = more unusual). `method` is "isolation_forest"
    (the score is the theory's s(x), about 0.5 for ordinary rows and close to 1 for anomalies)
    or "lof" (the Local Outlier Factor, about 1 for ordinary rows; `n_neighbors` should be
    larger than the largest group of identical rows). The detector is fitted on the training
    rows only and then scores any rows, so it runs unchanged in CV and on data to predict.
    """

    def __init__(self, method: str = "isolation_forest", n_neighbors: int = 20, random_state=None):
        """Configure isolation forest or novelty-mode LOF.

        n_neighbors determines the LOF neighbourhood size; random_state controls
        the isolation forest's stochastic fitting.
        """
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
        """Fit an unsupervised anomaly detector on the preprocessed training matrix.

        The target is ignored. Novelty-mode LOF permits later scoring of unseen
        rows without refitting on validation or prediction data.
        """
        if self.method == "isolation_forest":
            self.detector_ = IsolationForest(random_state=self.random_state)
        elif self.method == "lof":
            self.detector_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        else:
            raise ValueError(f"Unknown anomaly method: {self.method}. Options: isolation_forest, lof")
        self.detector_.fit(X)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fit_transform(self, X, y=None):
        """Fits on X and scores it. LOF scores its own training rows without counting each row as its own neighbour."""
        self.fit(X)
        if self.method == "lof":
            return np.column_stack([X, -self.detector_.negative_outlier_factor_])
        return self.transform(X)

    def transform(self, X):
        """Append the negated fitted detector score to the original input matrix.

        Larger scores indicate more unusual observations. This transformation
        neither removes rows nor changes the existing predictors.
        """
        return np.column_stack([X, -self.detector_.score_samples(X)])

    def get_feature_names_out(self, input_features=None):
        """Return the original feature names followed by anomaly_score."""
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(input_features, dtype=object), "anomaly_score")


class CyclicalEncoder(TransformerMixin, BaseEstimator):
    """Encode periodic numeric categories as sine and cosine coordinates."""

    def __init__(self, periods=None):
        """Set the period for each numeric calendar feature, e.g. 12 months or 7 weekdays."""
        self.periods = periods

    def fit(self, X, y=None):
        """Record input column order and validate that every period is finite and positive.

        No target information or observed category frequencies are learned.
        """
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]

        for col in self.feature_names_in_:
            period = (self.periods or {}).get(col)
            if period is None or not np.isfinite(period) or period <= 0:
                raise ValueError(f"Invalid cyclical period for {col}")

        return self

    def transform(self, X):
        """Map each numeric value to sin(2*pi*value/period) and cos(2*pi*value/period).

        The two coordinates preserve cyclic proximity, including values on
        opposite sides of a calendar boundary such as December and January.
        """
        check_is_fitted(self, "feature_names_in_")
        out = pd.DataFrame(index=X.index)

        for col in self.feature_names_in_:
            angle = 2 * np.pi * X[col].astype(float) / self.periods[col]
            out[f"{col}_sin"] = np.sin(angle)
            out[f"{col}_cos"] = np.cos(angle)

        return out

    def get_feature_names_out(self, input_features=None):
        """Return sine and cosine feature names in the same order as transform emits them."""
        check_is_fitted(self, "feature_names_in_")
        return np.asarray([
            name
            for col in self.feature_names_in_
            for name in (f"{col}_sin", f"{col}_cos")
        ], dtype=object)


def build_preprocessor(preprocessing_config: dict, prediction_horizon_days=90,
                       date_column="purchase_date") -> ColumnTransformer:
    """
    Build an unfitted ColumnTransformer using the configured feature lists.

    Numeric inputs are scaled before imputation; categorical inputs are imputed before
    encoding, using a default encoder and optional grouped overrides. Temporal target
    encoding instead preserves missing categories and uses the purchase date for lookup.
    Missingness flags pass through unchanged. Unlisted columns are dropped.
    """
    imputation = preprocessing_config.get("imputation", {})
    scaler_factory = _SCALERS[preprocessing_config["scaler"]]
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory

    encoder_name = preprocessing_config["encoder"]
    seed = preprocessing_config.get("random_state")
    if encoder_name not in _ENCODERS:
        raise ValueError(f"Unknown encoder: {encoder_name}. Options: {list(_ENCODERS)}")

    numeric_strategy = imputation.get("numeric_strategy", "median")

    if numeric_strategy not in _NUMERIC_IMPUTERS:
        raise ValueError(
            f"Unknown numeric_strategy: {numeric_strategy}. "
            f"Options: {list(_NUMERIC_IMPUTERS)}"
        )

    numeric_pipeline = Pipeline([
        ("scale", scaler),
        ("impute", _NUMERIC_IMPUTERS[numeric_strategy](imputation, seed)),
    ])

    categorical_strategy = imputation.get(
        "categorical_strategy", "most_frequent"
    )

    categorical_features = preprocessing_config["categorical_features"]
    overrides = {}
    for name, columns in (preprocessing_config.get("encoder_overrides") or {}).items():
        if name not in _ENCODERS:
            raise ValueError(f"Unknown encoder: {name}. Options: {list(_ENCODERS)}")
        if not isinstance(columns, list):
            raise ValueError(f"encoder_overrides.{name} must be a list.")
        for col in columns:
            if col not in categorical_features:
                raise ValueError(f"Encoder override for unconfigured categorical feature: {col}")
            if col in overrides:
                raise ValueError(f"Multiple encoder overrides for feature: {col}")
            overrides[col] = name

    groups = {}
    for col in categorical_features:
        groups.setdefault(overrides.get(col, encoder_name), []).append(col)

    transformers = [
        ("numeric", numeric_pipeline, preprocessing_config["numeric_features"]),
    ]

    for name, columns in groups.items():
        encoder = _ENCODERS[name](seed)
        transformer_name = "categorical" if name == encoder_name else f"categorical_{name}"
        if name == "target":
            if date_column in columns:
                raise ValueError("The temporal lookup date cannot itself be a target-encoded feature.")
            encoder.set_params(
                alpha=(preprocessing_config.get("target_encoding") or {}).get("alpha", 10.0),
                horizon_days=prediction_horizon_days,
                date_column=date_column,
            )
            transformers.append((transformer_name, encoder, columns + [date_column]))
            continue

        imputer = SimpleImputer(strategy=categorical_strategy)

        if name in ("count", "binary", "cyclical"):
            # Encode numeric categorical columns too, preserving column names.
            imputer = SimpleImputer(
                strategy=categorical_strategy, keep_empty_features=True
            ).set_output(transform="pandas")
            if name in ("count", "binary"):
                encoder.set_params(cols=columns)
            else:
                encoder.set_params(
                    periods=preprocessing_config.get("cyclical_periods", {})
                )

        categorical_pipeline = Pipeline([
            ("impute", imputer),
            ("encode", encoder),
        ])
        transformers.append((transformer_name, categorical_pipeline, columns))

    # Missingness indicators
    indicator_cols = [
        f"{c}_was_missing"
        for c in preprocessing_config.get("mnar_indicator_sources", [])
    ]

    transformers.append(
        ("indicators", "passthrough", indicator_cols)
    )

    return ColumnTransformer(transformers)

def split_dev_test(X, y, extras, config):
    """Return development and optional temporal holdout sets, respecting label maturity and the configured gap."""
    test_config = config.get("test_set") or {}
    if not test_config.get("enabled", True):
        date_column = config["data"]["date_column"]
        cutoff = pd.Timestamp(config["data"]["final_training_cutoff"]).normalize()
        horizon = pd.Timedelta(days=config["data"]["prediction_horizon_days"])
        dates = pd.to_datetime(extras.loc[X.index, date_column], errors="coerce").dt.normalize()
        eligible = dates[dates.notna() & (dates + horizon < cutoff)].sort_values(kind="stable").index
        if len(eligible) == 0:
            raise ValueError("No mature training labels before final_training_cutoff.")
        return (X.loc[eligible], X.iloc[:0], y.loc[eligible], y.iloc[:0],
                extras.loc[eligible], extras.iloc[:0])

    if test_config.get("method", "temporal") != "temporal":
        raise ValueError("Only temporal holdout is supported.")

    date_column = config["data"]["date_column"]
    gap_days = config["cv"]["gap_days"]
    if gap_days < config["data"]["prediction_horizon_days"]:
        raise ValueError("Holdout gap must cover the prediction horizon.")

    test_start = pd.Timestamp(test_config["validation_start"]).normalize()
    test_end = pd.Timestamp(test_config["validation_end"]).normalize()
    if not test_start < test_end:
        raise ValueError("test_set.validation_end must follow validation_start.")

    dates = pd.to_datetime(extras.loc[X.index, date_column], errors="coerce").dt.normalize()
    dates = dates.dropna().sort_values(kind="stable")
    last_dev_day = test_start - pd.Timedelta(days=gap_days)
    dev_idx = dates.index[dates <= last_dev_day]
    test_idx = dates.index[(dates >= test_start) & (dates < test_end)]

    cutoff = pd.Timestamp(config["data"]["final_training_cutoff"]).normalize()
    horizon = pd.Timedelta(days=config["data"]["prediction_horizon_days"])
    if (dates.loc[test_idx] + horizon >= cutoff).any():
        raise ValueError("Holdout contains immature target labels.")

    if len(dev_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Empty temporal holdout.")

    return (
        X.loc[dev_idx], X.loc[test_idx],
        y.loc[dev_idx], y.loc[test_idx],
        extras.loc[dev_idx], extras.loc[test_idx],
    )


def build_cv(X, y, extras, config, labels_known_by=None):
    """Build chronological folds with mature labels and positional indices.

    Sliding windows keep the latest train_size eligible purchase rows.
    Expanding windows keep all eligible purchase rows.
    Validation windows are consecutive, non-overlapping calendar-day intervals.
    """
    cv_config = config["cv"]
    method = cv_config["method"]
    if method not in ("sliding_window", "expanding_window"):
        raise ValueError(f"Unknown temporal CV method: {method}")

    n_splits = cv_config["n_splits"]
    date_column = config["data"]["date_column"]
    gap_days = cv_config["gap_days"]
    horizon_days = config["data"]["prediction_horizon_days"]
    validation_days = cv_config["validation_days"]
    if gap_days < horizon_days:
        raise ValueError("Insufficient temporal gap.")
    if min(n_splits, validation_days) <= 0:
        raise ValueError("Invalid CV parameters.")
    if method == "sliding_window" and cv_config["train_size"] <= 0:
        raise ValueError("Sliding-window train_size must be positive.")

    dates = pd.to_datetime(extras.loc[X.index, date_column], errors="coerce").dt.normalize()
    if dates.empty or dates.isna().any():
        raise ValueError("Empty CV dataset or invalid dates.")

    gap = pd.Timedelta(days=gap_days)
    horizon = pd.Timedelta(days=horizon_days)
    day = pd.Timedelta(days=1)
    window = pd.Timedelta(days=validation_days)
    cutoff = pd.Timestamp(labels_known_by).normalize() if labels_known_by is not None else None
    if cutoff is not None and (dates + horizon > cutoff).any():
        raise ValueError("CV dataset contains labels not mature by the modelling cutoff.")

    end = dates.max() + day
    start = end - n_splits * window
    splits = []

    for fold in range(n_splits):
        val_start = start + fold * window
        val_end = val_start + window
        if cutoff is not None and val_end - day + horizon > cutoff:
            raise ValueError(f"Fold {fold + 1}: validation labels are not mature by cutoff.")

        # Same inclusive maturity boundary as temporal holdout and reference.
        train_end = val_start - gap
        train_idx = np.flatnonzero((dates <= train_end).to_numpy())
        order = np.argsort(dates.iloc[train_idx].to_numpy(), kind="stable")
        train_idx = train_idx[order]

        if method == "sliding_window":
            train_size = cv_config["train_size"]
            if len(train_idx) < train_size:
                raise ValueError(f"Fold {fold + 1}: insufficient training rows.")
            train_idx = train_idx[-train_size:]

        val_idx = np.flatnonzero(((dates >= val_start) & (dates < val_end)).to_numpy())
        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError(f"Fold {fold + 1}: empty train or validation set.")
        if y.iloc[train_idx].nunique() < 2 or y.iloc[val_idx].nunique() < 2:
            raise ValueError(f"Fold {fold + 1}: missing target class.")

        splits.append((train_idx, val_idx))

    return splits


def add_engineered_features(
    df: pd.DataFrame,
    date_col: str = "purchase_date",
) -> pd.DataFrame:
    """Derive behavioural, financial and calendar predictors from each purchase row.

    Use provided historical aggregates to compute relative recency, spending
    and frequency trends, variability and recent shares. Also derive calendar
    features, purchase frequency per 30 days, discount and margin ratios.
    Non-positive ratio denominators become missing rather than dividing by zero;
    the trend ratios use a stabilizing offset. No new transaction history is
    reconstructed and neither future target is required.
    """
    out = df.copy()

    # Recency relative to the customer's usual purchase interval
    denom_gap = out["prior_mean_gap_days"].where(
        out["prior_mean_gap_days"] > 0
    )

    out["recency_ratio"] = (
        out["days_since_previous_purchase"] / denom_gap
    )

    # Spending trend between consecutive 90-day periods
    previous_spend = (
        out["spend_180d"] - out["spend_90d"]
    ).clip(lower=0)

    out["spend_trend"] = (
        (out["spend_90d"] - previous_spend)
        / (previous_spend.abs() + 1.0)
    )

    # Purchase frequency trend
    previous_count = (
        out["purchase_count_180d"] - out["purchase_count_90d"]
    ).clip(lower=0)

    out["frequency_trend"] = (
        (out["purchase_count_90d"] - previous_count)
        / (previous_count.abs() + 1.0)
    )

    # Temporal features
    dt = pd.to_datetime(out[date_col], errors="coerce")
    out["purchase_month"] = dt.dt.month
    out["purchase_weekday"] = dt.dt.dayofweek

    # Relative purchase interval variability
    out["gap_cv"] = (
        out["prior_std_gap_days"]
        / denom_gap
    )

    # Relative historical purchase value variability
    out["purchase_value_cv"] = (
        out["prior_std_purchase_value"]
        / out["prior_mean_purchase_value"].where(
            out["prior_mean_purchase_value"] > 0
        )
    )

    # Historical monthly purchase frequency
    out["frequency_per_30d"] = (
        30 * out["prior_purchase_count"]
        / out["customer_tenure_days"].where(
            out["customer_tenure_days"] > 0
        )
    )

    # Relative discount
    out["discount_rate"] = (
        out["Total Desc_ Global"] + out["Total Desc_ Linha"]
    ) / out["Total Bruto"].where(
        out["Total Bruto"] > 0
    )

    # Relative commercial margin
    out["margin_rate"] = (
        out["Total Liquido"] - out["Custo"]
    ) / out["Total Liquido"].where(
        out["Total Liquido"] > 0
    )

    # Recent purchase frequency concentration
    out["recent_frequency_share"] = (
        out["purchase_count_90d"]
        / out["purchase_count_365d"].where(
            out["purchase_count_365d"] > 0
        )
    )

    # Recent spending concentration
    out["recent_spend_share"] = (
        out["spend_90d"]
        / out["spend_365d"].where(
            out["spend_365d"] > 0
        )
    )

    return out


def prepare_external_data(df: pd.DataFrame, config: dict, *, feature_builder=None):
    """Prepare external rows without historical reconstruction or row removal."""
    id_column = config["diagnostics"]["id_column"]
    if id_column not in df.columns:
        raise ValueError(f"External data is missing ID column: {id_column}")
    ids = df[id_column].reset_index(drop=True).copy()
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("External IDs must be non-missing and unique.")

    prepared = prepare_transaction_features(df)
    clean = clean_dataset(prepared, config["diagnostics"], config["data"])
    clean = enrich_with_customers(
        clean,
        join_config=config["customer_join"],
        date_col=config["data"]["date_column"],
    )
    clean = add_engineered_features(clean, date_col=config["data"]["date_column"])
    if feature_builder is not None:
        clean = feature_builder(clean)
    if id_column not in clean.columns or not clean[id_column].reset_index(drop=True).equals(ids):
        raise ValueError("External preparation changed the IDs or their order.")
    return split_features_target(
        clean, config["data"],
        config["preprocessing"].get("mnar_indicator_sources", []),
    )


def build_submission(df: pd.DataFrame, predictions, config: dict) -> pd.DataFrame:
    """Build a two-column submission with one binary prediction per original row."""
    values = np.asarray(predictions)
    if values.shape != (len(df),) or not np.isin(values, [0, 1]).all():
        raise ValueError("Expected one binary prediction per external row.")
    id_column = config["diagnostics"]["id_column"]
    return pd.DataFrame({
        id_column: df[id_column].to_numpy(),
        config["data"]["target"]: values.astype(int),
    })
