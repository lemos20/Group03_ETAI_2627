"""
Preprocessing: rule-based cleaning, training-only de-duplication, the feature/target split,
the leak-safe preprocessor and the development/test split.

`clean_dataset` and `split_features_target` learn nothing from the data, so they are safe on
any rows, including label-free data to predict. Everything learned from data (imputation,
encoding, scaling) lives in `build_preprocessor`, inside the model Pipeline.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split, BaseCrossValidator
from sklearn.preprocessing import (
    OneHotEncoder, OrdinalEncoder, TargetEncoder, StandardScaler, MinMaxScaler, RobustScaler,
)
from category_encoders import CountEncoder
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor

from sklearn.base import TransformerMixin, BaseEstimator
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


def split_features_target(df: pd.DataFrame, data_config: dict, mnar_indicator_sources: list):
    """
    Returns (X, y, extras). `extras` holds the columns kept out of the features for auditing
    (the sensitive attribute and COMPAS's own score). On label-free data `y` is None.
    """
    target = data_config["target"]
    sensitive_attr = data_config.get("sensitive_attr")
    drop_columns = data_config.get("drop_columns", [])

    df = add_missingness_indicators(df, mnar_indicator_sources)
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
            "score_text",
            date_column
        ]
        if c in df.columns
    ]

    extras = df[extras_cols].copy() if extras_cols else None

    always_drop = set(drop_columns) | {target} | set(sensitive_cols)
    feature_cols = [c for c in df.columns if c not in always_drop]
    return df[feature_cols], y, extras


_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}

_ENCODERS = {
    "onehot": lambda seed: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda seed: CountEncoder(handle_unknown=0, handle_missing=0),
    "target": lambda seed: TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=seed)),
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
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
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
        return np.column_stack([X, -self.detector_.score_samples(X)])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(input_features, dtype=object), "anomaly_score")


def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """
    Builds the unfitted ColumnTransformer described by `preprocessing_config`: scaling and
    imputation for numeric columns (scaled first, so distance-based imputers compare columns
    on one scale; scalers ignore NaN when fitting), imputation and encoding for categorical
    ones, and the missingness flags passed through. Every encoder tolerates unseen categories.
    """
    imputation = preprocessing_config.get("imputation", {})
    scaler_factory = _SCALERS[preprocessing_config["scaler"]]
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory
    encoder = _ENCODERS[preprocessing_config["encoder"]](preprocessing_config.get("random_state"))
    numeric_strategy = imputation.get("numeric_strategy", "median")
    if numeric_strategy not in _NUMERIC_IMPUTERS:
        raise ValueError(f"Unknown numeric_strategy: {numeric_strategy}. Options: {list(_NUMERIC_IMPUTERS)}")

    numeric_pipeline = Pipeline([
        ("scale", scaler),
        ("impute", _NUMERIC_IMPUTERS[numeric_strategy](imputation, preprocessing_config.get("random_state"))),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=imputation.get("categorical_strategy", "most_frequent"))),
        ("encode", encoder),
    ])
    indicator_cols = [f"{c}_was_missing" for c in preprocessing_config.get("mnar_indicator_sources", [])]

    return ColumnTransformer([
        ("numeric", numeric_pipeline, preprocessing_config["numeric_features"]),
        ("categorical", categorical_pipeline, preprocessing_config["categorical_features"]),
        ("indicators", "passthrough", indicator_cols),
    ])

def split_dev_test(X, y, extras, config):
    """Reserve the configured holdout and keep only eligible development rows."""

    test_config = config["test_set"]

    method = test_config["method"]
    if method == "stratified":
        test_size = test_config["size"]
        random_state = test_config["random_state"]
        if not 0 < test_size < 1:
            raise ValueError("Invalid test size.")

        if extras is not None:
            return train_test_split(
                X, y, extras,
                test_size=test_size,
                random_state=random_state,
                stratify=y
            )

        return (
            *train_test_split(
                X, y,
                test_size=test_size,
                random_state=random_state,
                stratify=y
            ),
            None, None
        )

    elif method == "temporal":

        date_column = config["data"]["date_column"]
        gap_days = config["cv"]["gap_days"]

        if gap_days < config["data"]["prediction_horizon_days"]:
            raise ValueError("Holdout gap must cover the prediction horizon.")
        test_start = pd.Timestamp(test_config["validation_start"]).normalize()
        test_end = pd.Timestamp(test_config["validation_end"]).normalize()
        if not test_start < test_end:
            raise ValueError("test_set.validation_end must follow validation_start.")
        dates = extras.loc[X.index, date_column].dropna().sort_values(kind="stable")
        last_dev_day = test_start - pd.Timedelta(days=gap_days)
        dev_idx = dates.index[(dates < test_start) & (dates.dt.normalize() <= last_dev_day)]
        test_idx = dates.index[(dates >= test_start) & (dates < test_end)]

        if len(dev_idx) == 0 or len(test_idx) == 0:
            raise ValueError("Empty temporal holdout.")

        return (
            X.loc[dev_idx],
            X.loc[test_idx],
            y.loc[dev_idx],
            y.loc[test_idx],
            extras.loc[dev_idx],
            extras.loc[test_idx]
        )

    raise ValueError(f"Unknown split method: {method}")


def build_cv(X, y, extras, config):

    cv_config = config["cv"]

    method = cv_config["method"]
    n_splits = cv_config["n_splits"]

    if method == "stratified":

        shuffle = cv_config["shuffle"]

        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=shuffle,
            random_state=(
                cv_config["random_state"]
                if shuffle else None
            )
        )

        return list(cv.split(X, y))

    elif method in ("sliding_window", "expanding_window"):

        date_column = config["data"]["date_column"]

        gap_days = cv_config["gap_days"]
        validation_days = cv_config["validation_days"]

        if gap_days < config["data"]["prediction_horizon_days"]:
            raise ValueError("Insufficient temporal gap.")

        if min(n_splits, validation_days) <= 0:
            raise ValueError("Invalid CV parameters.")

        if method == "sliding_window" and cv_config["train_size"] <= 0:
            raise ValueError("Sliding-window train_size must be positive.")

        dates = extras.loc[X.index, date_column]

        if dates.isna().any():
            raise ValueError("Invalid dates in CV dataset.")

        gap = pd.Timedelta(days=gap_days)
        window = pd.Timedelta(days=validation_days)

        end = dates.max().normalize() + pd.Timedelta(days=1)

        start = end - n_splits * window

        splits = []

        for fold in range(n_splits):

            val_start = start + fold * window
            val_end = val_start + window

            train_end = val_start - gap

            train_idx = np.flatnonzero(
                (dates < train_end).to_numpy()
            )

            order = np.argsort(
                dates.iloc[train_idx].to_numpy(),
                kind="stable"
            )

            train_idx = train_idx[order]

            if method == "sliding_window":
                train_size = cv_config["train_size"]
                if len(train_idx) < train_size:
                    raise ValueError(f"Fold {fold + 1}: insufficient training rows.")
                train_idx = train_idx[-train_size:]

            val_idx = np.flatnonzero(
                (
                    (dates >= val_start)
                    & (dates < val_end)
                ).to_numpy()
            )

            if len(val_idx) == 0:
                raise ValueError(
                    f"Fold {fold + 1}: empty validation set."
                )

            if (
                y.iloc[train_idx].nunique() < 2
                or y.iloc[val_idx].nunique() < 2
            ):
                raise ValueError(
                    f"Fold {fold + 1}: missing target class."
                )

            splits.append((train_idx, val_idx))

        return splits

    raise ValueError(f"Unknown CV method: {method}")