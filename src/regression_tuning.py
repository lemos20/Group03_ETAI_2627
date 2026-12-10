"""Regression adapters for the project's shared Optuna search."""

from copy import deepcopy

from src.tuning import tune_pipeline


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
        "validation_days",
        config["cv"]["validation_days"],
    )

    if result["cv"]["method"] == "sliding_window":
        result["cv"]["train_size"] = options.get("train_size", 700)

    return result


def tune_regression(
    pipeline,
    X,
    y,
    folds,
    metric,
    space,
    n_trials,
    seed,
    n_jobs=1,
):
    """Validate regression options and delegate search to tune_pipeline.

    The returned Optuna study maximizes sklearn scores. MAE/RMSE scores
    are negative; use natural_regression_score when displaying them.

    The returned estimator is an unfitted recipe for a subsequent refit.
    """
    if metric not in SCORERS:
        raise ValueError(f"Unknown regression metric: {metric}")

    if n_trials < 1 or len(folds) < 2 or not space:
        raise ValueError(
            "Tuning requires trials, at least two folds "
            "and a nonempty search space"
        )

    available = pipeline.get_params(deep=True)

    for name, spec in space.items():
        if name == "decision_threshold":
            raise ValueError(
                "Regression has no classification decision threshold"
            )

        if name not in available:
            raise ValueError(
                "Search parameter is absent from the regression "
                f"pipeline: {name}"
            )

        if spec.get("type") not in {"int", "float", "categorical"}:
            raise ValueError(f"Invalid search specification: {name}")

    return tune_pipeline(
        pipeline,
        X,
        y,
        folds,
        SCORERS[metric],
        space,
        n_trials,
        seed,
        n_jobs=n_jobs,
    )