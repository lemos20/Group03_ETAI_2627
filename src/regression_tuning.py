"""Regression adapters for the project's shared Optuna search."""

from copy import deepcopy

import numpy as np
import pandas as pd

from sklearn.compose import TransformedTargetRegressor

from src.tuning import tune_pipeline
from src.preprocessing import build_cv
from src.regression_preprocessing import observed_regression_folds
from src.regression_evaluate import evaluate_regression_fold, regression_metrics, selection_details

SCORERS = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def natural_regression_score(score, metric):
    """Convert sklearn's maximized score to a natural error or R2 value."""
    if metric not in SCORERS:
        raise ValueError(f"Unknown regression metric: {metric}")

    if score is None:
        return float("nan")

    value = float(score)

    return -value if metric in {"mae", "rmse"} else value


def inner_regression_config(config):
    """Apply regression inner-fold settings while keeping temporal rules."""
    result = deepcopy(config)
    options = config["regression"]["tuning"]

    result["cv"]["n_splits"] = options.get("n_splits", 3)
    result["cv"]["validation_days"] = options.get(
        "validation_days", config["cv"]["validation_days"]
    )

    if result["cv"]["method"] == "sliding_window":
        result["cv"]["train_size"] = options.get("train_size", 700)

    return result


def tune_regression(pipeline, X, y, folds, metric, space, n_trials, seed, n_jobs=1):
    """Validate regression options and delegate search to tune_pipeline.

    The returned Optuna study maximizes sklearn scores. MAE/RMSE scores
    are negative; use natural_regression_score when displaying them.

    The returned estimator is an unfitted recipe for a subsequent refit.
    """
    if metric not in SCORERS:
        raise ValueError(f"Unknown regression metric: {metric}")

    if n_trials < 1 or len(folds) < 2 or not space:
        raise ValueError(
            "Tuning requires trials, at least two folds " "and a nonempty search space"
        )

    is_ttr = isinstance(pipeline, TransformedTargetRegressor)
    prefix = "regressor__" if is_ttr else ""

    mapped_space = {}
    reverse_map = {}

    for name, spec in space.items():
        if name == "decision_threshold":
            raise ValueError("Regression has no classification decision threshold")

        if spec.get("type") not in {"int", "float", "categorical"}:
            raise ValueError(f"Invalid search specification: {name}")

        mapped_name = (
            f"{prefix}{name}" if is_ttr and not name.startswith(prefix) else name
        )
        mapped_space[mapped_name] = spec
        reverse_map[mapped_name] = name

    available = pipeline.get_params(deep=True)
    for mapped_name, original_name in reverse_map.items():
        if mapped_name not in available:
            raise ValueError(
                "Search parameter is absent from the regression "
                f"pipeline: {original_name}"
            )

    best, study = tune_pipeline(
        pipeline,
        X,
        y,
        folds,
        SCORERS[metric],
        mapped_space,
        n_trials,
        seed,
        n_jobs=n_jobs,
    )

    if is_ttr and isinstance(best, dict):
        best = {reverse_map.get(k, k): v for k, v in best.items()}

    return best, study


def nested_cross_validate_regression(
    pipeline,
    X_dev,
    y_spend,
    y_class_dev,
    extras_dev,
    outer_full,
    outer_observed,
    eligible,
    config,
    space,
    *,
    progress=None,
):
    """Tune inside each outer training window and score its untouched validation rows."""
    reg = config["regression"]
    model_name = reg["model"]["type"]
    metric = reg.get("selection_metric", "mae")
    options = reg.get("tuning") or {}
    trials = options.get("n_trials", 10)
    seed = options.get("random_state", 42)
    tuning_jobs = options.get("n_jobs", 1)
    dates = pd.to_datetime(extras_dev[config["data"]["date_column"]]).dt.normalize()
    returned = y_class_dev.eq(1)
    rows = []
    studies = []
    oof = np.full(len(X_dev), np.nan)
    paired_folds = zip(outer_full, outer_observed)
    for fold, ((full_tr, full_va), (tr, va)) in enumerate(paired_folds, start=1):
        fold_rows, _, counts = evaluate_regression_fold(
            pipeline,
            X_dev,
            y_spend,
            returned,
            dates,
            (full_tr, full_va),
            (tr, va),
            fold,
            model_name,
            metric,
        )
        rows.extend(fold_rows)
        X_train = X_dev.iloc[tr]
        target_train = y_spend.iloc[tr]
        X_val = X_dev.iloc[va]
        target_val = y_spend.iloc[va]
        # Construct inner windows on all outer-training purchases.
        X_pool = X_dev.iloc[full_tr]
        y_class_pool = y_class_dev.iloc[full_tr]
        extras_pool = extras_dev.iloc[full_tr]
        target_pool = y_spend.iloc[full_tr]
        eligible_pool = eligible.iloc[full_tr]

        inner_full = build_cv(
            X_pool,
            y_class_pool,
            extras_pool,
            inner_regression_config(config),
            labels_known_by=dates.iloc[full_va].min(),
        )

        inner = observed_regression_folds(inner_full, eligible_pool)

        best, study = tune_regression(
            pipeline,
            X_pool,
            target_pool,
            inner,
            metric,
            space,
            trials,
            seed,
            n_jobs=tuning_jobs,
        )

        # Refit the selected recipe on observed outer-train targets.
        chosen = best.fit(X_train, target_train)

        inner_best = natural_regression_score(study.best_value, metric)

        studies.append({"fold": fold, "inner_best": inner_best, "study": study})

        predicted = chosen.predict(X_val)

        values = regression_metrics(target_val, predicted)

        train_metric = regression_metrics(target_train, chosen.predict(X_train))[metric]

        gap = (
            train_metric - values[metric]
            if metric == "r2"
            else values[metric] - train_metric
        )

        rows.append(
            {
                "model": model_name,
                "phase": "nested",
                "fold": fold,
                **counts,
                **values,
                "train_selection_metric": train_metric,
                "gap": gap,
                "inner_best": inner_best,
                **selection_details(chosen),
                **study.best_params,
            }
        )

        predictions = chosen.predict(X_val)
        oof[va] = predictions
        current = regression_metrics(target_val, predictions)
        if progress is not None:
            progress(fold, "nested", current)
    return pd.DataFrame(rows), oof, studies


def tune_final_regression(
    pipeline, X_dev, y_spend, y_class_dev, extras_dev, eligible, config, space, cutoff
):
    """Select final parameters using development data only."""
    options = config["regression"].get("tuning") or {}
    metric = config["regression"].get("selection_metric", "mae")
    trials = options.get("n_trials", 10)
    seed = options.get("random_state", 42)
    tuning_jobs = options.get("n_jobs", 1)
    final_full = build_cv(
        X_dev,
        y_class_dev,
        extras_dev,
        inner_regression_config(config),
        labels_known_by=cutoff,
    )

    final_inner = observed_regression_folds(final_full, eligible)

    final_pipeline, study = tune_regression(
        pipeline,
        X_dev,
        y_spend,
        final_inner,
        metric,
        space,
        trials,
        seed,
        n_jobs=tuning_jobs,
    )

    return final_pipeline, study
