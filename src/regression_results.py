"""Save one scoreboard and one text report per regression run."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

import joblib
import yaml

from src.results import CONFIGURATION_HEADING, save_scores as append_regression_scoreboard
from src.regression_tuning import natural_regression_score
from src.regression_evaluate import selection_details


def _regression_output_path(path):
    """Create the destination parent and return its Path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    return path


def save_regression_table(path, table, *, index=False):
    """Save a requested batch-prediction table."""
    table.to_csv(_regression_output_path(path), index=index)


def save_regression_pipeline(path, pipeline, *, config, run):
    """Save the fitted regressor together with its prediction settings."""
    artifact = {
        "pipeline": pipeline,
        "config": config,
        "run": run,
        "model_type": config["regression"]["model"]["type"],
    }
    joblib.dump(artifact, _regression_output_path(path))


def save_regression_run(results_dir, run, config, report_text):
    """Save run details and the effective configuration in one text file."""
    path = _regression_output_path(Path(results_dir) / f"run_{run}.txt")

    reg = config["regression"]

    header = (
        f"Run: {run}\n"
        "Task: conditional spend regression\n"
        f"Model: {reg['model']['type']}\n"
        f"Selection metric: {reg.get('selection_metric', 'mae')}\n"
        "MAE/RMSE: lower is better; R2: higher is better.\n" + "=" * 70 + "\n\n"
    )

    settings = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)

    path.write_text(
        header
        + report_text
        + CONFIGURATION_HEADING
        + settings,
        encoding="utf-8",
    )

    return path


def format_trial_scores(study, metric):
    """Format shared Optuna trial scores with natural metric signs."""
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))

    trials = trials.rename(columns={"number": "trial", "value": metric})

    if metric in trials.columns:
        trials[metric] = trials[metric].map(
            lambda value: natural_regression_score(value, metric)
        )

    return trials.to_string(index=False, float_format=lambda value: f"{value:.6f}")


def print_regression_fold(fold, phase, current):
    """Print progress for one completed outer fold."""
    print(
        f"Fold {fold} | {phase} | "
        f"MAE={current['mae']:.2f} | "
        f"RMSE={current['rmse']:.2f} | "
        f"R2={current['r2']:.3f}",
        flush=True,
    )


def summarize_regression_scores(scores):
    """Build the mean and standard deviation table by model and phase."""
    summary = scores.groupby(["model", "phase"], sort=False)[["mae", "rmse", "r2"]].agg(
        ["mean", "std"]
    )

    return summary


def regression_feature_table(target_estimator):
    """List final feature names, selector votes and kept features."""
    named_steps = getattr(target_estimator, "named_steps", {})
    names_before = named_steps["prep"].get_feature_names_out()

    if "anomaly" in named_steps:
        names_before = named_steps["anomaly"].get_feature_names_out(names_before)

    selector = named_steps.get("select")

    support = (
        selector.get_support()
        if selector is not None
        else np.ones(len(names_before), dtype=bool)
    )

    votes = (
        selector.votes_ if selector is not None else np.full(len(names_before), np.nan)
    )

    feature_table = pd.DataFrame(
        {"feature": names_before, "votes": votes, "kept": support}
    )

    return feature_table


def build_regression_report(
    config,
    *,
    cutoff,
    missing_returners,
    scores,
    summary,
    pooled,
    studies,
    final_study,
    final_params,
    holdout_report,
    feature_table,
    fallback_used,
    model_path,
):
    """Assemble the existing evaluation, tuning, holdout and feature report."""
    scores = scores.copy()
    scores["phase"] = scores["phase"].replace({"nested": "tuned"})
    summary = summary.rename(index={"nested": "tuned"}, level="phase")
    reg = config["regression"]
    model_name = reg["model"]["type"]
    metric = reg.get("selection_metric", "mae")
    tuned = bool((reg.get("tuning") or {}).get("enabled", False))
    holdout = config.get("test_set") or {}
    report_lines = [
        (
            f"Regression model: {model_name}; "
            f"metric: {metric}; tuning: {tuned}"
        ),
        "Evaluation: actual returners with observed spend targets only.",
        "Classification gating is not evaluated in this runner.",
        (
            "Internal holdout enabled: "
            f"{holdout.get('enabled', True)}; cutoff: {cutoff}"
        ),
        f"Missing returner targets: {missing_returners}",
    ]

    tuning_details = []
    for item in studies:
        fold = item["fold"]
        study = item["study"]
        inner_best = item["inner_best"]
        tuning_details.extend(
            [
                "",
                (f"Outer fold {fold}: best inner " f"{metric} = {inner_best:.6f}"),
                ("Chosen parameters: " + json.dumps(study.best_params, sort_keys=True)),
                "Inner trial scores:",
                format_trial_scores(study, metric),
            ]
        )

    gap_note = (
        "Gap is train_r2 - val_r2; positive values mean lower R2 on validation than training."
        if metric == "r2"
        else f"Gap is val_{metric} - train_{metric}; positive values mean higher error on validation than training."
    )

    train_validation_lines = []
    # This column stores the configured selection metric, so it is R2 only
    # when selection_metric is r2. Pair training and validation from each fold.
    if metric == "r2" and "train_selection_metric" in scores.columns:
        paired_scores = scores.dropna(subset=["train_selection_metric", "r2"])
        if not paired_scores.empty:
            train_validation = paired_scores.groupby(
                ["model", "phase"], sort=False
            ).agg(
                train_r2_mean=("train_selection_metric", "mean"),
                validation_r2_mean=("r2", "mean"),
            )
            train_validation["gap_mean"] = (
                train_validation["train_r2_mean"]
                - train_validation["validation_r2_mean"]
            )
            train_validation_lines = [
                "",
                "Training and validation R2 (outer-fold means):",
                train_validation.to_string(float_format=lambda value: f"{value:.4f}"),
                "gap_mean = train_r2_mean - validation_r2_mean.",
                "Training values describe the models fitted in the outer folds; "
                "they are not the training R2 of the final model.",
            ]

    report_lines.extend(
        [
            "",
            "Mean and sample standard deviation:",
            summary.to_string(float_format=lambda value: f"{value:.4f}"),
            *train_validation_lines,
            "",
            "Per-fold metrics:",
            scores.to_string(index=False),
            "",
            ("Pooled OOF metrics " f"(different from fold means): {pooled}"),
            gap_note,
        ]
    )

    report_lines.extend(tuning_details)

    if final_study is not None:
        study = final_study
        final_inner_best = natural_regression_score(study.best_value, metric)

        report_lines.extend(
            [
                "",
                "Final inner trial scores:",
                format_trial_scores(study, metric),
                "",
                (
                    f"Final inner-CV best {metric} "
                    "(selection score, not outer assessment): "
                    f"{final_inner_best}"
                ),
                f"Final chosen parameters: {final_params}",
            ]
        )

    if bool(holdout.get("enabled", True)):
        report_lines.extend(["", holdout_report])
    else:
        report_lines.extend(["", "Internal holdout: disabled; no holdout evaluation."])
    support = feature_table["kept"].to_numpy()
    report_lines.extend(
        [
            "",
            "Final feature selection:",
            feature_table.to_string(index=False),
            "",
            f"Final features kept: {int(support.sum())}",
            ("Final selector fallback: " f"{fallback_used}"),
            f"Saved regressor: {model_path}",
            "External test was not evaluated.",
        ]
    )

    return "\n".join(report_lines)


def build_regression_scoreboard_row(
    config,
    *,
    run,
    scores,
    fingerprint,
    prep_config,
    final_pipeline,
    final_params,
    holdout_result,
    report_path,
):
    """Build one scoreboard entry without changing its fields or order."""
    reg = config["regression"]
    model_name = reg["model"]["type"]
    metric = reg.get("selection_metric", "mae")
    options = reg.get("tuning") or {}
    tuned = bool(options.get("enabled", False))
    trials = options.get("n_trials", 10)
    selection = reg.get("feature_selection") or {}
    holdout_enabled = bool((config.get("test_set") or {}).get("enabled", True))
    final_phase = "nested" if tuned else "untuned"

    final_rows = scores.loc[
        (scores.model == model_name) & (scores.phase == final_phase)
    ]

    row = {
        "run": run,
        "task": "regression",
        "model": model_name,
        "tuned": tuned,
        "metric": metric,
        "mean": final_rows[metric].mean(),
        "std": final_rows[metric].std(ddof=1),
        "comparison_fingerprint": fingerprint,
        "holdout_enabled": holdout_enabled,
        **{
            f"holdout_{key}": (holdout_result or {}).get(key)
            for key in (
                "n_rows",
                "n_returners",
                "n_missing_target",
                "n_evaluated",
                "mae",
                "rmse",
                "r2",
            )
        },
        "preprocessing": json.dumps(reg.get("preprocessing", {}), sort_keys=True),
        "encoder": prep_config.get("encoder"),
        "scaler": prep_config.get("scaler"),
        "imputation": prep_config.get("imputation", {}).get("numeric_strategy"),
        **selection_details(final_pipeline),
        "feature_selection": bool(selection.get("enabled", False)),
        "anomaly": (reg.get("anomaly_config") or {}).get("method", "none"),
        "n_trials": trials if tuned else 0,
        **{
            f"{name}_{stat}": getattr(final_rows[name], stat)()
            for name in ("mae", "rmse", "r2")
            for stat in ("mean", "std")
        },
        **{
            f"fold_{int(result['fold'])}": result[metric]
            for _, result in final_rows.iterrows()
        },
        "final_params": json.dumps(final_params, sort_keys=True),
        "report_path": str(report_path),
    }

    return row


def print_regression_scoreboard(runs, metric, fingerprint, *, run=None):
    """Print a compact ranking, returning the full table and best-run summary."""
    comparable = runs.loc[
        (runs["metric"] == metric) & (runs["comparison_fingerprint"] == fingerprint)
    ]
    ranked = comparable.sort_values("mean", ascending=metric != "r2").copy()
    board = ranked.reindex(columns=[
        "run", "model", "tuned", "feature_selection", "anomaly", "metric", "mean", "std",
        "min_votes", "n_features", "encoder", "scaler", "imputation", "final_params",
    ]).to_string(index=False, float_format=lambda value: f"{value:.3f}")

    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    ranked["current"] = ranked["run"].astype(str).eq(str(run)).map({True: "*", False: ""})
    compact = ranked.head(10)
    if not compact["current"].eq("*").any():
        compact = pd.concat([compact, ranked[ranked["current"].eq("*")]])
    compact = compact.reindex(columns=[
        "rank", "current", "model", "mean", "std", "tuned", "feature_selection", "n_features", "encoder",
    ]).rename(columns={
        "current": "", "mean": metric, "feature_selection": "FS", "n_features": "n_feat",
    })
    print(f"\nScoreboard | Top {min(10, len(ranked))} of {len(ranked)} comparable runs | * current run")
    print(compact.to_string(index=False, float_format=lambda value: f"{value:.3f}"), flush=True)

    best_report = "Best comparable run: no valid scores available."
    valid = ranked.dropna(subset=["mean"])
    if not valid.empty:
        best = valid.iloc[0]
        current = " | current" if str(best["run"]) == str(run) else ""
        lines = [
            f"Best run: {best['run']} | {best['model']} | "
            f"{metric.upper()} {best['mean']:.3f} ± {best['std']:.3f}{current}"
        ]
        for label, key in (
            ("Tuned", "tuned"), ("FS", "feature_selection"), ("Votes", "min_votes"),
            ("Features", "n_features"), ("Encoder", "encoder"), ("Scaler", "scaler"),
            ("Imputation", "imputation"), ("Anomaly", "anomaly"),
        ):
            value = best.get(key)
            if pd.notna(value):
                lines.append(f"  {label}: {value}")
        overrides = best.get("final_params")
        if pd.notna(overrides) and str(overrides).strip() not in ("", "{}"):
            lines.append(f"  Optuna overrides: {overrides}")
        lines.append(f"  Report: {best.get('report_path', 'not recorded')}")
        best_report = "\n".join(lines)
    return board, best_report
