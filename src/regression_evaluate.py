"""Metrics for observed conditional spend regression targets."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(actual, predictions):
    """Return errors in euros and R2 on observed targets only."""
    return {
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predictions))),
        "r2": (
            float(r2_score(actual, predictions)) if len(actual) >= 2 else float("nan")
        ),
    }


def evaluate_regression_holdout(pipeline, X_holdout, y_class_holdout, y_spend_holdout):
    """Score a fitted conditional regressor without fitting on the holdout.

    Evaluate actual returners with observed spend targets, matching temporal
    CV. Neither target is passed to predict. Report excluded targets and keep
    these final-assessment metrics separate from cross-validation scores.
    """
    labels = np.asarray(y_class_holdout)
    actual = np.asarray(y_spend_holdout, dtype=float)
    if labels.shape != (len(X_holdout),) or actual.shape != labels.shape:
        raise ValueError("Holdout rows and targets must have matching lengths")

    returned = labels == 1
    eligible = returned & ~np.isnan(actual)
    positions = np.flatnonzero(eligible)
    observed = actual[positions]
    if (~np.isfinite(observed) | (observed < 0)).any():
        raise ValueError(
            "Observed holdout returner targets must be finite and non-negative"
        )

    result = {
        "n_rows": len(X_holdout),
        "n_returners": int(returned.sum()),
        "n_missing_target": int((returned & np.isnan(actual)).sum()),
        "n_evaluated": len(positions),
        "mae": None,
        "rmse": None,
        "r2": None,
    }
    lines = [
        "Internal temporal holdout (regression):",
        "Actual returners with observed spend targets only; no classifier gating.",
        f"  Total rows: {result['n_rows']}",
        f"  Actual returners: {result['n_returners']}",
        f"  Returners excluded due to missing spend: {result['n_missing_target']}",
        f"  Evaluated returners: {result['n_evaluated']}",
    ]
    if not len(positions):
        lines.append("Evaluation skipped: no observed returner targets.")
        return result, "\n".join(lines)

    predictions = pipeline.predict(X_holdout.iloc[positions])
    if not np.isfinite(predictions).all():
        raise ValueError("The regressor produced non-finite holdout predictions")
    result.update(regression_metrics(observed, predictions))
    lines.extend(
        [
            f"  MAE: {result['mae']:.4f}",
            f"  RMSE: {result['rmse']:.4f}",
            (
                f"  R2: {result['r2']:.4f}"
                if len(positions) >= 2
                else "  R2: unavailable (requires at least two observed targets)."
            ),
        ]
    )
    return result, "\n".join(lines)


def selection_details(fitted):
    """Report feature counts and any predefined selector fallback."""
    estimator = (
        getattr(fitted, "regressor_", None)
        or getattr(fitted, "regressor", None)
        or fitted
    )
    named_steps = getattr(estimator, "named_steps", None) or {}
    selector = named_steps.get("select")

    if selector is None:
        return {
            "n_features": named_steps["model"].n_features_in_,
            "fallback_used": False,
        }

    return {
        "n_features": int(selector.get_support().sum()),
        "min_votes": selector.min_votes,
        "fallback_used": bool(selector.fallback_used_),
    }


def evaluate_regression_fold(
    pipeline,
    X,
    y_spend,
    returned,
    dates,
    full_fold,
    observed_fold,
    fold,
    model_name,
    metric,
):
    """Fit Dummy references and the fixed pipeline on one temporal fold."""
    full_tr, full_va = full_fold
    tr, va = observed_fold
    rows = []
    X_train = X.iloc[tr]
    target_train = y_spend.iloc[tr]
    X_val = X.iloc[va]
    target_val = y_spend.iloc[va]

    counts = {
        "n_train_returners": len(tr),
        "n_val_returners": len(va),
        "n_train_missing_target": int(
            (returned.iloc[full_tr] & y_spend.iloc[full_tr].isna()).sum()
        ),
        "n_val_missing_target": int(
            (returned.iloc[full_va] & y_spend.iloc[full_va].isna()).sum()
        ),
        "validation_start": str(dates.iloc[full_va].min().date()),
        "validation_end_observed": str(dates.iloc[full_va].max().date()),
    }

    # References use the same observed training/validation rows.
    for name, strategy in (("dummy_mean", "mean"), ("dummy_median", "median")):
        dummy = DummyRegressor(strategy=strategy).fit(X_train, target_train)

        rows.append(
            {
                "model": name,
                "phase": "reference",
                "fold": fold,
                **counts,
                **regression_metrics(target_val, dummy.predict(X_val)),
            }
        )

    # Evaluate the fixed recipe on the outer fold.
    baseline = clone(pipeline).fit(X_train, target_train)

    baseline_predictions = baseline.predict(X_val)

    baseline_metrics = regression_metrics(target_val, baseline_predictions)

    train_metric = regression_metrics(target_train, baseline.predict(X_train))[metric]

    baseline_gap = (
        train_metric - baseline_metrics[metric]
        if metric == "r2"
        else baseline_metrics[metric] - train_metric
    )

    rows.append(
        {
            "model": model_name,
            "phase": "untuned",
            "fold": fold,
            **counts,
            **baseline_metrics,
            "train_selection_metric": train_metric,
            "gap": baseline_gap,
            **selection_details(baseline),
        }
    )

    return rows, baseline, counts


def cross_validate_regression(
    pipeline,
    X,
    y_spend,
    y_class,
    dates,
    full_folds,
    observed_folds,
    model_name,
    metric,
    *,
    progress=None,
):
    """Evaluate fixed parameters and Dummy references on the shared folds."""
    rows = []
    oof = np.full(len(X), np.nan)
    returned = y_class.eq(1)
    for fold, (full_fold, observed_fold) in enumerate(
        zip(full_folds, observed_folds), start=1
    ):
        fold_rows, baseline, _ = evaluate_regression_fold(
            pipeline,
            X,
            y_spend,
            returned,
            dates,
            full_fold,
            observed_fold,
            fold,
            model_name,
            metric,
        )
        rows.extend(fold_rows)
        _, va = observed_fold
        predictions = baseline.predict(X.iloc[va])
        oof[va] = predictions
        current = regression_metrics(y_spend.iloc[va], predictions)
        if progress is not None:
            progress(fold, "untuned", current)
    return pd.DataFrame(rows), oof
