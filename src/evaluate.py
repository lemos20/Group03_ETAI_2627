"""Temporal validation for forward-looking purchase labels, metrics and baseline scoring."""
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)

from src.model import build_pipeline


# Scores use the existing classification runner's names; pr_auc is sklearn AP.
SCORERS = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
}


# Console reporting order only; evaluation and model selection are unchanged.
REPORT_METRICS = (
    "accuracy", "balanced_accuracy", "precision", "recall", "f1",
    "pr_auc", "roc_auc",
)


def temporal_holdout(frame, validation_start, validation_end, horizon_days=90, train_window_days=None):
    """Return positional training/validation indices and a split report.

    Training labels must have completed their horizon before validation starts.
    The validation interval is [validation_start, validation_end).
    """
    if not isinstance(horizon_days, int) or horizon_days < 1:
        raise ValueError("horizon_days must be a positive integer")
    dates = pd.to_datetime(frame["purchase_date"], errors="coerce").dt.normalize()
    start = pd.Timestamp(validation_start).normalize()
    end = pd.Timestamp(validation_end).normalize()
    if end <= start:
        raise ValueError("validation_end must be after validation_start")
    train_end = start - pd.Timedelta(days=horizon_days)

    train = dates.notna() & (dates <= train_end)

    if train_window_days is not None:
        if not isinstance(train_window_days, int) or train_window_days < 1:
            raise ValueError("train_window_days must be a positive integer")

        train_start = train_end - pd.Timedelta(days=train_window_days - 1)
        train = train & (dates >= train_start)

    validation = dates.notna() & (dates >= start) & (dates < end)

    gap = dates.notna() & (dates > train_end) & (dates < start)
    train_idx = train.to_numpy().nonzero()[0]
    val_idx = validation.to_numpy().nonzero()[0]
    report = {"n_train": len(train_idx), "n_gap": int(gap.sum()), "n_validation": len(val_idx), "n_invalid_dates": int(dates.isna().sum())}
    if not len(train_idx) or not len(val_idx):
        raise ValueError(f"Empty train or validation split: {report}")
    return train_idx, val_idx, report


def walk_forward_splits(
    frame,
    windows,
    horizon_days=90,
    labels_known_by=None,
    train_window_days=None,
):
    """Return expanding-window temporal folds using a gap in CALENDAR DAYS.

    windows: ordered non-overlapping mappings with validation_start/end.
    labels_known_by: modelling cutoff; all validation outcomes must have
    completed their horizon by this date. This is only a calendar guard,
    not proof of how the dataset labels were generated.
    """
    if not windows:
        raise ValueError("At least one validation window is required")
    if labels_known_by is None:
        raise ValueError("A label-maturity cutoff (labels_known_by) is required")
    cutoff = pd.Timestamp(labels_known_by).normalize()
    last_end = None
    folds = []
    for number, window in enumerate(windows, start=1):
        start = pd.Timestamp(window["validation_start"]).normalize()
        end = pd.Timestamp(window["validation_end"]).normalize()
        if last_end is not None and start < last_end:
            raise ValueError("Validation windows must be ordered and non-overlapping")
        if not isinstance(horizon_days, int) or horizon_days < 1:
            raise ValueError("horizon_days must be a positive integer")
        # An exclusive validation end means the last possible day is end - 1.
        if end - pd.Timedelta(days=1) + pd.Timedelta(days=horizon_days) > cutoff:
            raise ValueError(
                f"Fold {number} validation labels are not mature by {cutoff.date()}"
            )
        train_idx, val_idx, report = temporal_holdout(
            frame, start, end, horizon_days=horizon_days, train_window_days=train_window_days
        )
        report = {
            "fold": number,
            "validation_start": str(start.date()),
            "validation_end_exclusive": str(end.date()),
            **report,
        }
        folds.append((train_idx, val_idx, report))
        last_end = end
    return folds


def evaluate_baseline(X_train, y_train, X_val, y_val, preprocessing_config, model_config):
    """Fit preprocessing on training rows only, then evaluate untouched validation."""
    pipe = build_pipeline(preprocessing_config, model_config)
    pipe.fit(X_train, y_train)
    predictions = pipe.predict(X_val)
    probabilities = pipe.predict_proba(X_val)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_val, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_val, predictions),
        "precision": precision_score(y_val, predictions, zero_division=0),
        "recall": recall_score(y_val, predictions, zero_division=0),
        "f1": f1_score(y_val, predictions, zero_division=0),
        "pr_auc": average_precision_score(y_val, probabilities),
        "roc_auc": roc_auc_score(y_val, probabilities) if len(set(y_val)) == 2 else float("nan"),
    }
    return pipe, metrics