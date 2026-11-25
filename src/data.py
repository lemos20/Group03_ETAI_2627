"""Data loading and leakage-safe classification feature separation.

Cleaning lives in src.preprocessing; descriptive checks in src.data_diagnosis.
Do not use Kaggle test data for model selection.
"""
from pathlib import Path

import pandas as pd
import yaml

from src.evaluate import walk_forward_splits
from src.preprocessing import clean_training_transactions


TARGET_COLUMNS = ("repeat_purchase_90d", "spend_next_90d")
IDENTIFIER_COLUMNS = ("ID", "customer_id")
DATE_COLUMN = "purchase_date"


def load_config(path: str | Path = "config.yaml") -> dict:
    """Load YAML settings relative to the supplied configuration path."""
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or "data" not in config:
        raise ValueError("Configuration must contain a 'data' mapping.")
    return config


def resolve_data_path(config_path: str | Path, data_path: str | Path) -> Path:
    """Resolve dataset paths relative to the repository config, not the CWD."""
    return (Path(config_path).expanduser().resolve().parent / data_path).resolve()


def load_training_data(config: dict, config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """Load training observations without modifying or dropping rows."""
    path = resolve_data_path(config_path, config["data"]["train_path"])
    if not path.is_file():
        raise FileNotFoundError(f"Training dataset not found: {path}")
    return pd.read_csv(path)


def classification_xy(
    frame: pd.DataFrame,
    target: str = "repeat_purchase_90d",
) -> tuple[pd.DataFrame, pd.Series]:
    """Return predictors and binary labels, excluding IDs, dates and both targets.

    Raw dates and customer IDs remain in the original frame for validation
    diagnostics. Temporal features must be explicitly engineered from past data.
    """
    if target not in frame.columns:
        raise KeyError(f"Missing classification target: {target}")
    if frame[target].isna().any():
        raise ValueError("Training classification labels contain missing values.")
    labels = set(frame[target].unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Expected binary 0/1 labels; found {labels!r}")
    excluded = set(TARGET_COLUMNS) | set(IDENTIFIER_COLUMNS) | {DATE_COLUMN}
    X = frame.drop(columns=[c for c in excluded if c in frame.columns]).copy()
    y = frame[target].astype(int).copy()
    return X, y


def prepare_temporal_cv(config_path="config.yaml", return_dates=False):
    """Prepare development-only features and shared temporal folds for experiments."""
    config = load_config(config_path)
    classification = config["classification"]
    horizon_days = classification["holdout"].get("horizon_days", 90)
    holdout_start = pd.Timestamp(classification["holdout"]["validation_start"]).normalize()
    raw = load_training_data(config, config_path)
    dates = pd.to_datetime(raw["purchase_date"], errors="coerce").dt.normalize()
    eligible = dates.notna() & (dates + pd.Timedelta(days=horizon_days) <= holdout_start)
    cleaned, audit = clean_training_transactions(raw.loc[eligible].copy())
    X, y = classification_xy(cleaned, classification["target"])
    folds = walk_forward_splits(
        cleaned, classification["temporal_cv"]["windows"],
        horizon_days=horizon_days, labels_known_by=holdout_start,
    )
    if return_dates:
        # Dates are for constructing folds only, never model predictors.
        dates = pd.to_datetime(cleaned["purchase_date"], errors="coerce").dt.normalize()
        return config, X, y, folds, audit, dates.reset_index(drop=True)
    return config, X, y, folds, audit