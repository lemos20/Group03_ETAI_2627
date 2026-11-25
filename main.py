"""
Entry point:  python main.py [--config config.yaml] <command> [options]

    diagnose      dates, repeated customers and missing values of the development data
    cv            walk-forward CV of every configured baseline (default command)
    missingness   missing-value study; add --compare for the imputation sensitivity check
    tune          nested temporal CV + final Optuna tuning of one model (--model)
    holdout       fit the baselines on development rows and score the reserved holdout

Everything tunable lives in config.yaml. Only `holdout` touches the reserved holdout;
every other command works on development rows (labels mature before the holdout starts).
"""
import argparse
import os
from datetime import datetime

import joblib
import numpy as np
import optuna
import pandas as pd

from src.data import classification_xy, load_config, load_training_data, prepare_temporal_cv
from src.data_diagnosis import print_missingness_report, temporal_diagnostics
from src.evaluate import REPORT_METRICS, evaluate_baseline, temporal_holdout
from src.model import build_pipeline
from src.preprocessing import build_imputation_variants, clean_training_transactions
from src.results import save_run, save_scores
from src.tuning import (
    build_inner_temporal_folds, nested_temporal_cross_validate, tune_pipeline, tuning_report,
)


# --------------------------------------------------------------------------- helpers

def _run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _outputs(config: dict) -> tuple:
    out = config.get("output", {})
    return (out.get("results_dir", "results"), out.get("scoreboard", "results/runs.csv"),
            out.get("model_path", "models/model.joblib"))


def _select_models(baselines: dict, names) -> dict:
    """All configured baselines, or only the ones named on the command line."""
    if not names:
        return dict(baselines)
    unknown = [name for name in names if name not in baselines]
    if unknown:
        raise ValueError(f"Unknown model(s) {unknown}; configured: {list(baselines)}")
    return {name: baselines[name] for name in names}


def _require_both_classes(y_train, y_val, fold) -> None:
    if y_train.nunique() != 2 or y_val.nunique() != 2:
        raise ValueError(f"Fold {fold} needs both target classes in train and validation")


def _emit(lines: list, text: str = "") -> None:
    """Print a line and keep it for the saved report."""
    print(text)
    lines.append(text)


# --------------------------------------------------------------------------- commands

def cmd_diagnose(config_path: str) -> None:
    """Descriptive checks only: nothing is fitted and no split is chosen."""
    config, X, y, folds, audit = prepare_temporal_cv(config_path)
    raw = load_training_data(config, config_path)
    print("Raw training data:", temporal_diagnostics(raw))
    print(f"Development rows: {len(X)} | positive rate: {y.mean():.3f}")
    for _, _, report in folds:
        print("Fold", report)
    print_missingness_report(X, config["preprocessing"], audit)


def cmd_cv(config_path: str, models=None) -> dict:
    """Compare configured classifiers on identical walk-forward folds."""
    config, X, y, folds, audit = prepare_temporal_cv(config_path)
    clf = config["classification"]
    horizon = clf["holdout"].get("horizon_days", 90)
    run = _run_id()
    results_dir, scoreboard, _ = _outputs(config)
    lines: list = []

    _emit(lines, f"Development rows for CV: {len(X)}")
    _emit(lines, f"spend_365d repair: {audit['status'].value_counts().to_dict()}")
    _emit(lines, f"Walk-forward CV: {len(folds)} folds, {horizon}-day calendar gap")
    results = {}
    for name, model_cfg in _select_models(clf["baselines"], models).items():
        rows = []
        for train_idx, val_idx, report in folds:
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            _require_both_classes(y_train, y_val, report["fold"])
            _, scores = evaluate_baseline(X.iloc[train_idx], y_train, X.iloc[val_idx], y_val,
                                          config["preprocessing"], model_cfg)
            rows.append({"fold": report["fold"], **scores})
            _emit(lines, f"  {name} | fold {report['fold']} "
                         f"[{report['validation_start']}, {report['validation_end_exclusive']})"
                         f" | train={report['n_train']} gap={report['n_gap']}"
                         f" validation={report['n_validation']}"
                         f" | ROC-AUC={scores['roc_auc']:.4f} F1={scores['f1']:.4f}")
        per_fold = pd.DataFrame(rows)
        summary = per_fold.drop(columns="fold").agg(["mean", "std"]).T
        _emit(lines, f"{name} | CV mean (sample std):")
        _emit(lines, summary.to_string(float_format=lambda v: f"{v:.4f}"))
        results[name] = {"folds": per_fold, "summary": summary}
        save_scores(scoreboard, {
            "run": run, "command": "cv", "model": name,
            **{f"{m}_mean": summary.loc[m, "mean"] for m in summary.index},
            **{f"{m}_std": summary.loc[m, "std"] for m in summary.index},
            **{f"fold_{r['fold']}": r["roc_auc"] for r in rows},
        })
    _emit(lines, "Note: fold maturity is calendar-checked, not proof of source label coverage.")
    _emit(lines, "Reserved holdout was NOT evaluated by this run.")
    path = save_run(results_dir, run, config, "\n".join(lines), command="cv")
    print(f"Report saved: {path}")
    return results


def cmd_missingness(config_path: str, compare: bool = False):
    """Describe development-only missing values; optionally compare imputation variants."""
    config, X, y, folds, audit = prepare_temporal_cv(config_path)
    print_missingness_report(X, config["preprocessing"], audit)
    if not compare:
        return None

    baselines = config["classification"]["baselines"]
    if "logistic_regression" not in baselines:
        raise KeyError("The imputation study needs a logistic_regression baseline")
    rows = []
    for variant, prep_config in build_imputation_variants(config["preprocessing"]).items():
        for train_idx, val_idx, report in folds:
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            _require_both_classes(y_train, y_val, report["fold"])
            _, scores = evaluate_baseline(X.iloc[train_idx], y_train, X.iloc[val_idx], y_val,
                                          prep_config, baselines["logistic_regression"])
            rows.append({"variant": variant, "fold": report["fold"], **scores})
        print(f"Completed {variant}: {len(folds)} folds")
    per_fold = pd.DataFrame(rows)
    columns = ["roc_auc", "pr_auc", "balanced_accuracy", "f1"]
    print("Imputer sensitivity across the same temporal folds (mean, sample std):")
    print(per_fold.groupby("variant", sort=False)[columns].agg(["mean", "std"])
                  .to_string(float_format=lambda v: f"{v:.4f}"))
    print("Exploratory only: do not choose a final imputer until the final models are evaluated.")
    print("Reserved holdout was NOT evaluated.")
    return per_fold


def cmd_tune(config_path: str, model_name: str, trials=None) -> dict:
    """Nested temporal CV of the tuning procedure, then tune and refit on all development rows."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    config, X, y, outer_folds, _, dates = prepare_temporal_cv(config_path, return_dates=True)
    clf = config["classification"]
    options = config.get("tuning", {})
    model_cfg = clf["baselines"].get(model_name)
    if model_cfg is None:
        raise ValueError(f"Unknown configured model: {model_name!r}")
    space = (options.get("search_spaces") or {}).get(model_name)
    if not space:
        raise ValueError(f"No tuning search space configured for {model_name!r}")

    n_trials = options.get("n_trials", 10) if trials is None else trials
    n_inner = options.get("n_inner_folds", 3)
    seed = options.get("random_state", config.get("random_state", 42))
    metric = options.get("selection_metric", "roc_auc")
    horizon = clf["holdout"].get("horizon_days", 90)
    run = _run_id()
    results_dir, scoreboard, model_path = _outputs(config)
    lines: list = []

    pipeline = build_pipeline(config["preprocessing"], model_cfg)
    _emit(lines, f"Nested temporal CV | model={model_name} | outer={len(outer_folds)} "
                 f"inner={n_inner} | trials={n_trials} | metric={metric}")
    nested_scores, oof = nested_temporal_cross_validate(
        pipeline, X, y, dates, outer_folds, space, n_trials=n_trials, random_state=seed,
        n_inner_folds=n_inner, horizon_days=horizon, selection_metric=metric,
    )
    fmt = lambda v: f"{v:.4f}"
    _emit(lines, "Nested outer-CV validation metrics by fold:")
    _emit(lines, nested_scores[["fold", "validation_start", *REPORT_METRICS]]
          .to_string(index=False, float_format=fmt))
    _emit(lines, "Nested outer-CV tuning diagnostics by fold:")
    _emit(lines, nested_scores[["fold", "train", "validation", "inner_best", "gap"]]
          .to_string(index=False, float_format=fmt))

    # The hyperparameters that are kept: the same procedure, once, on all development rows.
    final_inner = build_inner_temporal_folds(
        dates, np.arange(len(X)), clf["holdout"]["validation_start"],
        horizon_days=horizon, n_inner_folds=n_inner,
    )
    best, study = tune_pipeline(pipeline, X, y, final_inner, metric, space,
                                n_trials=n_trials, random_state=seed)
    best.fit(X, y)
    _emit(lines, tuning_report(study, nested_scores, metric=metric))

    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    joblib.dump(best, model_path)
    _emit(lines, f"Final model: {model_name} refit on all {len(X)} development rows -> {model_path}")
    save_scores(scoreboard, {
        "run": run, "command": "tune", "model": model_name, "metric": metric,
        "mean": nested_scores["validation"].mean(), "std": nested_scores["validation"].std(ddof=1),
        "inner_best": nested_scores["inner_best"].mean(), "params": str(study.best_params),
        **{f"fold_{int(f)}": s for f, s in zip(nested_scores["fold"], nested_scores["validation"])},
    })
    path = save_run(results_dir, run, config, "\n".join(lines), command=f"tune:{model_name}")
    print(f"Report saved: {path}")
    return {"nested_scores": nested_scores, "oof_probabilities": oof, "study": study,
            "best_parameters": study.best_params, "fitted_pipeline": best}


def cmd_holdout(config_path: str, models=None) -> dict:
    """Fit on development rows (labels mature before the holdout) and score the reserved holdout."""
    config = load_config(config_path)
    clf = config["classification"]
    cleaned, audit = clean_training_transactions(load_training_data(config, config_path))
    holdout = clf["holdout"]
    train_idx, val_idx, report = temporal_holdout(
        cleaned, holdout["validation_start"], holdout["validation_end"],
        holdout.get("horizon_days", 90),
    )
    X, y = classification_xy(cleaned, clf["target"])
    X_train, y_train, X_val, y_val = X.iloc[train_idx], y.iloc[train_idx], X.iloc[val_idx], y.iloc[val_idx]
    run = _run_id()
    results_dir, scoreboard, _ = _outputs(config)
    lines: list = []

    _emit(lines, f"spend_365d reconstruction: {audit['status'].value_counts().to_dict()}")
    _emit(lines, f"Temporal split: {report}")
    _emit(lines, f"Positive rate (train / validation): {y_train.mean():.3f} / {y_val.mean():.3f}")
    results = {}
    for name, model_cfg in _select_models(clf["baselines"], models).items():
        _, scores = evaluate_baseline(X_train, y_train, X_val, y_val, config["preprocessing"], model_cfg)
        results[name] = scores
        _emit(lines, f"{name}: { {m: round(v, 4) for m, v in scores.items()} }")
        save_scores(scoreboard, {"run": run, "command": "holdout", "model": name, **scores})
    _emit(lines, "Note: confirm 90-day target maturity before interpreting holdout scores.")
    path = save_run(results_dir, run, config, "\n".join(lines), command="holdout")
    print(f"Report saved: {path}")
    return results


# --------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ETAI classification pipeline.", epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml", help="path to the YAML configuration")
    commands = parser.add_subparsers(dest="command")

    commands.add_parser("diagnose", help="temporal and missing-value diagnostics")
    cv = commands.add_parser("cv", help="walk-forward CV of the configured baselines")
    cv.add_argument("--models", nargs="+", help="only these configured models")
    miss = commands.add_parser("missingness", help="missing-value study")
    miss.add_argument("--compare", action="store_true", help="also compare imputation variants")
    tune = commands.add_parser("tune", help="nested temporal CV and tuning of one model")
    tune.add_argument("--model", default="decision_tree", help="configured model to tune")
    tune.add_argument("--trials", type=int, help="override tuning.n_trials")
    hold = commands.add_parser("holdout", help="score the reserved holdout")
    hold.add_argument("--models", nargs="+", help="only these configured models")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    command = args.command or "cv"
    if command == "diagnose":
        cmd_diagnose(args.config)
    elif command == "cv":
        cmd_cv(args.config, getattr(args, "models", None))
    elif command == "missingness":
        cmd_missingness(args.config, args.compare)
    elif command == "tune":
        cmd_tune(args.config, args.model, args.trials)
    elif command == "holdout":
        cmd_holdout(args.config, args.models)


if __name__ == "__main__":
    main()