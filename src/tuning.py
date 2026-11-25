"""Optuna tuning with leak-safe nested temporal cross-validation for ETAI.

Adapted from Sofia's ETAI-Pipeline/src/tuning.py. Unlike her COMPAS
StratifiedKFold, purchases require chronological inner/outer windows and a
90-day label-maturity gap. All learned preprocessing stays in the Pipeline.
"""
from __future__ import annotations

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import get_scorer
from sklearn.model_selection import cross_val_score

from src.evaluate import REPORT_METRICS, SCORERS, walk_forward_splits


def build_inner_temporal_folds(
    dates: pd.Series,
    outer_train_idx,
    outer_validation_start: str,
    horizon_days: int = 90,
    n_inner_folds: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build quarterly inner splits only from an outer training subset.

    Choose the most recent quarterly validation window whose 90-day labels
    would be available at outer_validation_start, then take n_inner_folds
    consecutive quarters ending there. Do not select quarters beyond the
    actual outer-training purchase history. Indices are LOCAL to outer train.
    Inner training labels mature before inner validation; inner validation
    labels mature before outer validation begins. No outer validation rows
    enter the inner search.
    """
    if not isinstance(n_inner_folds, int) or n_inner_folds < 2:
        raise ValueError("n_inner_folds must be an integer >= 2")
    if not isinstance(horizon_days, int) or horizon_days < 1:
        raise ValueError("horizon_days must be a positive integer")
    idx = np.asarray(outer_train_idx, dtype=int)
    if idx.ndim != 1 or idx.size == 0 or len(np.unique(idx)) != len(idx):
        raise ValueError("outer_train_idx must contain distinct training rows")
    all_dates = pd.to_datetime(pd.Series(dates), errors="coerce").dt.normalize()
    if (idx < 0).any() or (idx >= len(all_dates)).any():
        raise ValueError("outer_train_idx contains out-of-range indices")
    train_dates = all_dates.iloc[idx].reset_index(drop=True)
    if train_dates.isna().any():
        raise ValueError("Inner CV cannot use purchases with invalid dates")
    latest_train_date = train_dates.max()
    outer_start = pd.Timestamp(outer_validation_start).normalize()
    if latest_train_date + pd.Timedelta(days=horizon_days) > outer_start:
        raise ValueError("Outer train contains labels not mature by outer validation")
    if outer_start != outer_start.to_period("Q").start_time:
        raise ValueError("Outer validation must start on a calendar-quarter boundary")

    # Simulate tuning at the beginning of outer validation, not at the date
    # of the latest purchase eligible for outer training. Their labels can
    # mature AFTER that purchase but BEFORE outer validation starts.
    # Also restrict windows to quarters actually represented in outer train.
    end = min(outer_start, (latest_train_date.to_period("Q") + 1).start_time)
    for _ in range(200):
        last_validation_day = end - pd.Timedelta(days=1)
        if last_validation_day + pd.Timedelta(days=horizon_days) <= outer_start:
            break
        end = end - pd.DateOffset(months=3)
    else:
        raise ValueError("Could not construct mature temporal tuning windows")

    windows = []
    for _ in range(n_inner_folds):
        start = end - pd.DateOffset(months=3)
        windows.append({"validation_start": str(start.date()),
                        "validation_end": str(end.date())})
        end = start
    windows.reverse()

    frame = pd.DataFrame({"purchase_date": train_dates})
    try:
        folds = walk_forward_splits(
            frame, windows, horizon_days=horizon_days,
            labels_known_by=outer_start,
        )
    except ValueError as exc:
        raise ValueError(f"Cannot build {n_inner_folds} inner temporal folds: {exc}") from exc
    return [(train, validation) for train, validation, _ in folds]


def tune_pipeline(
    pipeline, X, y, cv, scoring: str, search_space: dict,
    n_trials: int, random_state: int, n_jobs: int = 1,
):
    """TPE search over unfitted clones of the full sklearn Pipeline.

    As in Sofia's pipeline, search-space keys are sklearn parameter paths
    (model__max_depth, etc.). cv must contain temporal train/validation
    index pairs prepared by build_inner_temporal_folds.
    """
    if scoring not in SCORERS:
        raise ValueError(f"Unsupported tuning metric {scoring!r}: {list(SCORERS)}")
    if not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("n_trials must be positive")
    if not search_space:
        raise ValueError("The tuning search space cannot be empty")
    folds = list(cv)
    if len(folds) < 2:
        raise ValueError("Tuning needs at least two temporal validation folds")
    for train_idx, val_idx in folds:
        if len(set(np.asarray(train_idx)) & set(np.asarray(val_idx))):
            raise ValueError("Overlap between tuning train and validation rows")
        if y.iloc[train_idx].nunique() < 2 or y.iloc[val_idx].nunique() < 2:
            raise ValueError("Every tuning fold requires both target classes")

    def objective(trial):
        params = {}
        for name, spec in search_space.items():
            kind = spec["type"]
            if kind == "int":
                params[name] = trial.suggest_int(
                    name, spec["low"], spec["high"], log=spec.get("log", False))
            elif kind == "float":
                params[name] = trial.suggest_float(
                    name, spec["low"], spec["high"], log=spec.get("log", False))
            elif kind == "categorical":
                params[name] = trial.suggest_categorical(name, spec["choices"])
            else:
                raise ValueError(f"Unknown search-space type for {name}: {kind}")
        candidate = clone(pipeline).set_params(**params)
        scores = cross_val_score(
            candidate, X, y, cv=folds, scoring=SCORERS[scoring],
            n_jobs=n_jobs, error_score="raise",
        )
        trial.set_user_attr("fold_std", float(scores.std(ddof=1)))
        trial.set_user_attr("fold_scores", [float(score) for score in scores])
        return float(scores.mean())

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    return clone(pipeline).set_params(**study.best_params), study


def nested_temporal_cross_validate(
    pipeline, X, y, dates, outer_folds, search_space: dict,
    n_trials: int, random_state: int, n_inner_folds: int = 3,
    horizon_days: int = 90, selection_metric: str = "roc_auc", n_jobs: int = 1,
):
    """Evaluate the tuning procedure on untouched outer temporal folds.

    Returns fold metrics and a sparse OOF probability Series. Unlike ordinary
    K-fold CV, expanding time windows do not validate all development rows;
    probabilities for rows never in outer validation are deliberately NaN.
    """
    if selection_metric not in SCORERS:
        raise ValueError(f"Unsupported selection_metric: {selection_metric}")
    if not len(X) == len(y) == len(dates):
        raise ValueError("X, y and dates must be aligned by position")
    reports = []
    oof = np.full(len(X), np.nan, dtype=float)
    for number, (train_idx, val_idx, report) in enumerate(outer_folds, start=1):
        train_idx = np.asarray(train_idx, dtype=int)
        val_idx = np.asarray(val_idx, dtype=int)
        if np.intersect1d(train_idx, val_idx).size:
            raise ValueError("Overlap between outer training and validation")
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        if y_train.nunique() < 2 or y_val.nunique() < 2:
            raise ValueError(f"Outer fold {number} requires both classes")
        if np.isfinite(oof[val_idx]).any():
            raise ValueError("An outer validation row appears in multiple folds")
        inner_folds = build_inner_temporal_folds(
            dates, train_idx, report["validation_start"],
            horizon_days=horizon_days, n_inner_folds=n_inner_folds,
        )
        best, study = tune_pipeline(
            pipeline, X.iloc[train_idx], y_train, inner_folds,
            scoring=selection_metric, search_space=search_space,
            n_trials=n_trials, random_state=random_state, n_jobs=n_jobs,
        )
        best.fit(X.iloc[train_idx], y_train)
        val_X = X.iloc[val_idx]
        values = {
            metric: float(get_scorer(name)(best, val_X, y_val))
            for metric, name in SCORERS.items()
        }
        oof[val_idx] = best.predict_proba(val_X)[:, 1]
        train_score = float(get_scorer(SCORERS[selection_metric])(
            best, X.iloc[train_idx], y_train))
        reports.append({
            "fold": report.get("fold", number),
            "validation_start": report["validation_start"],
            "n_train": len(train_idx),
            "n_validation": len(val_idx),
            "train": train_score,
            "validation": values[selection_metric],
            "gap": train_score - values[selection_metric],
            "inner_best": study.best_value,
            **values,
            **study.best_params,
        })
    return pd.DataFrame(reports), pd.Series(oof, index=X.index, name="oof_proba")


def tuning_report(study, nested_scores: pd.DataFrame, metric: str = "roc_auc") -> str:
    """Report tuning choices versus held-out outer-fold scores."""
    inner = float(nested_scores["inner_best"].mean())
    outer = float(nested_scores["validation"].mean())
    std = float(nested_scores["validation"].std(ddof=1))
    metric_lines = [
        f"  {name}: {nested_scores[name].mean():.4f} +/- "
        f"{nested_scores[name].std(ddof=1):.4f}"
        for name in REPORT_METRICS
    ]
    return "\n".join([
        f"Optuna trials on development data: {len(study.trials)}; metric: {metric}",
        f"Selected parameters: {study.best_params}",
        f"Best inner-CV score (optimistic): {study.best_value:.4f}",
        f"Nested outer-CV score (mean +/- std): {outer:.4f} +/- {std:.4f}",
        f"Mean inner-best vs outer difference: {inner - outer:+.4f}",
        "Nested outer-CV validation metrics (mean +/- sample std):",
        *metric_lines,
        "Outer CV measures the tuned procedure; the reserved holdout was not used.",
    ])