"""Configurable regression baselines and nested temporal evaluation."""

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone

from src.data import load_data, build_history, clean_data, drop_empty_rows, prepare_transaction_features
from src.customer_enrichment import enrich_with_customers
from src.preprocessing import build_cv, clean_dataset, drop_duplicate_rows, split_dev_test, split_features_target, add_engineered_features
from src.regression_model import build_regression_pipeline
from src.regression_preprocessing import (
    observed_regression_folds,
    merge_regression_preprocessing,
    add_regression_spend_features,
)
from src.regression_evaluate import regression_metrics, evaluate_regression_holdout, cross_validate_regression, selection_details
from src.regression_results import save_regression_run, save_regression_pipeline, append_regression_scoreboard, print_regression_fold, summarize_regression_scores, regression_feature_table, build_regression_report, build_regression_scoreboard_row, print_regression_scoreboard
from src.regression_tuning import SCORERS, nested_cross_validate_regression, tune_final_regression
from src.results import append_run_section, format_cleaning_report


def run_regression(config_path="config.yaml", *, model=None):
    """Evaluate conditional spend on returners with observed targets.

    Classification labels define the returner population and shared folds.
    Neither target is passed as a predictor. Learned pipeline steps are
    fitted within each training fold.
    """
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    reg = config["regression"]

    explain_enabled = bool((reg.get("explain") or {}).get("enabled", False))
    if explain_enabled:
        from src.explain import check_shap_dependencies
        check_shap_dependencies()

    # Allow regression to reserve its own holdout independently of main.py.
    # The shared split helper reads test_set at the top level, so adapt only
    # this run's in-memory config. Keep the global setting as a legacy fallback.
    if "test_set" in reg:
        config["test_set"] = deepcopy(reg["test_set"])

    if model is not None:
        reg["model"]["type"] = model

    metric = reg.get("selection_metric", "mae")

    if metric not in SCORERS:
        raise ValueError("regression.selection_metric must be mae, rmse or r2")

    if reg["target"] != "spend_next_90d":
        raise ValueError("This conditional regression runner expects spend_next_90d")

    model_name = reg["model"]["type"]

    # Load and prepare the configured training data.
    frame = load_data(config["data"]["path"])
    raw_count = len(frame)
    frame, _ = drop_empty_rows(frame)
    empty_removed = raw_count - len(frame)
    frame = frame.reset_index(drop=True)
    if config.get("cleaning", {}).get("enabled", True):
        history = build_history(frame)
        frame = clean_data(frame, history)
    else:
        frame = prepare_transaction_features(frame)

    cleaning_report = format_cleaning_report(frame)
    frame = clean_dataset(frame, config["diagnostics"], config["data"])

    frame = drop_duplicate_rows(
        frame, config["diagnostics"].get("id_column")
    ).reset_index(drop=True)

    if not frame.index.is_unique:
        raise ValueError("A unique dataframe index is required for target alignment")

    prep_config = merge_regression_preprocessing(config)

    if config.get("customer_join", {}).get("enabled", False):
        frame = enrich_with_customers(
            frame,
            join_config=config["customer_join"],
            date_col=config["data"]["date_column"],
        )

    
    frame = add_engineered_features(
        frame,
        date_col=config["data"]["date_column"],
    )

    frame = add_regression_spend_features(frame)

    X, y_class, extras = split_features_target(
        frame,
        config["data"],
        prep_config.get("mnar_indicator_sources", []),
    )

    if config["data"]["target"] != "repeat_purchase_90d":
        raise ValueError(
            "Keep data.target=repeat_purchase_90d; "
            "put the spend target under regression.target"
        )

    X = X.drop(columns=["repeat_purchase_90d", "spend_next_90d"], errors="ignore")

    X_dev, X_holdout, y_class_dev, y_class_holdout, extras_dev, _ = split_dev_test(
        X, y_class, extras, config
    )

    y_spend = pd.to_numeric(frame.loc[X_dev.index, reg["target"]], errors="raise")

    returned = y_class_dev.eq(1)
    eligible = returned & y_spend.notna()
    observed = y_spend.loc[eligible]

    if observed.empty or (~np.isfinite(observed) | observed.lt(0)).any():
        raise ValueError("Observed returner targets must be finite and non-negative")

    holdout = config.get("test_set") or {}
    holdout_enabled = bool(holdout.get("enabled", True))
    holdout_result = None

    cutoff = (
        holdout["validation_start"]
        if holdout_enabled
        else config["data"]["final_training_cutoff"]
    )

    # Build temporal windows before filtering observed returner targets.
    outer_full = build_cv(
        X_dev, y_class_dev, extras_dev, config, labels_known_by=cutoff
    )

    outer_observed = observed_regression_folds(outer_full, eligible)

    dates = pd.to_datetime(extras_dev[config["data"]["date_column"]]).dt.normalize()

    options = reg.get("tuning") or {}
    tuned = bool(options.get("enabled", False))

    spaces = options.get("search_spaces") or {}
    space = deepcopy(spaces.get(model_name) or {})
    selection = reg.get("feature_selection") or {}

    if tuned and selection.get("enabled", False):
        space.update(deepcopy(selection.get("search_space") or {}))

    if tuned and not spaces.get(model_name):
        raise ValueError(f"No regression tuning space configured for {model_name}")

    run = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid4().hex[:8]

    output = reg["output"]

    classification_model_path = config.get("output", {}).get(
        "model_path", "models/model.joblib"
    )

    if (
        Path(output["model_path"]).resolve()
        == Path(classification_model_path).resolve()
    ):
        raise ValueError(
            "Classification and regression must use " "different saved model paths"
        )

    results_dir = Path(output["results_dir"])
    report_path = results_dir / f"run_{run}.txt"

    # Identify experiments using the same data, targets and outer folds.
    digest = hashlib.sha256()

    for obj in (X_dev, y_class_dev, y_spend, dates):
        digest.update(pd.util.hash_pandas_object(obj, index=True).to_numpy().tobytes())

    fold_indices = [
        (train.tolist(), validation.tolist()) for train, validation in outer_full
    ]

    digest.update(json.dumps(fold_indices).encode())
    fingerprint = digest.hexdigest()

    missing_returners = int((returned & ~eligible).sum())

    print("\n" + "=" * 64)
    print(f"{model_name.upper()} | Run {run} | Metric: {metric.upper()} | Regression")
    print("=" * 64)
    print("[1/4] Data & configuration", flush=True)
    data_summary = (
        f"Raw: {raw_count:,} rows | Empty removed: {empty_removed:,} | "
        f"Cleaning: {'on' if config.get('cleaning', {}).get('enabled', True) else 'off'} | "
        f"Prepared: {len(frame):,}"
    )
    holdout_summary = f"{len(X_holdout):,} rows (final evaluation)" if holdout_enabled else "off"
    cv_config = config["cv"]
    encoder_default = prep_config.get("encoder") or "unknown"
    encoder_overrides = {
        name: columns for name, columns in (prep_config.get("encoder_overrides") or {}).items()
        if columns
    }
    encoder_display = " + ".join(dict.fromkeys([encoder_default, *encoder_overrides]))
    selection_summary = (f"on (min_votes={selection.get('min_votes', 2)})"
                         if selection.get("enabled") else "off")
    anomaly_method = (reg.get("anomaly_config") or {}).get("method", "none")
    train_sizes = [len(t) for t, _ in outer_observed]
    val_sizes = [len(v) for _, v in outer_observed]
    min_gap = min((dates.iloc[v].min() - dates.iloc[t].max()).days for t, v in outer_full)

    data_lines = [
        data_summary,
        f"Development: {len(X_dev):,} rows | Holdout: {holdout_summary}",
        f"Eligible returners: {len(observed):,} | Returners excluded due to missing spend: {missing_returners}",
        f"Cutoff: {cutoff} | CV: {cv_config['method']} ({len(outer_full)} folds)",
        f"Eligible train/fold: {min(train_sizes):,}-{max(train_sizes):,} | "
        f"Val/fold: {min(val_sizes):,}-{max(val_sizes):,} | Min observed gap (full folds): {min_gap}d",
        f"Encoder: {encoder_display} | Scaler: {prep_config.get('scaler')} | "
        f"Imputation: {prep_config.get('imputation', {}).get('numeric_strategy')}",
    ]
    if encoder_overrides:
        data_lines.append(f"Encoder overrides: {encoder_overrides}")
    data_lines.append(f"Selection: {selection_summary} | Anomaly: {anomaly_method} | "
                      f"Tuning: {'on' if tuned else 'off'}")
    for line in data_lines:
        print(f"  {line}")

    split_lines = ["Temporal CV fold dates (full purchase windows):"]
    for fold, ((t, v), (tr, va)) in enumerate(zip(outer_full, outer_observed), start=1):
        split_lines.append(
            f"  Fold {fold}: train={len(t)} [{dates.iloc[t].min().date()}, {dates.iloc[t].max().date()}] "
            f"validation={len(v)} [{dates.iloc[v].min().date()}, {dates.iloc[v].max().date()}] "
            f"gap={(dates.iloc[v].min() - dates.iloc[t].max()).days} days | "
            f"eligible train={len(tr)}, val={len(va)}"
        )
    print("\n[2/4] Cross-validation (dummy + model)", flush=True)
    if tuned:
        print(f"  Nested CV: {options.get('n_trials', 10)} trials per study | "
              f"Jobs: {options.get('n_jobs', 1)}", flush=True)
    print(f"  Report: {report_path}", flush=True)

    temporal_encoding = {
        "prediction_horizon_days": config["data"]["prediction_horizon_days"],
        "date_column": config["data"]["date_column"],
    }

    with TemporaryDirectory(prefix="etai_regression_cache_") as cache:
        pipeline = build_regression_pipeline(
            config, memory=cache, **temporal_encoding
        )
        studies = []

        if tuned:
            scores, oof, studies = nested_cross_validate_regression(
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
                progress=print_regression_fold,
            )
        else:
            scores, oof = cross_validate_regression(
                pipeline,
                X_dev,
                y_spend,
                y_class_dev,
                dates,
                outer_full,
                outer_observed,
                model_name,
                metric,
                progress=print_regression_fold,
            )

        summary = summarize_regression_scores(scores)

        valid_oof = np.isfinite(oof)

        pooled = regression_metrics(
            y_spend.iloc[np.flatnonzero(valid_oof)], oof[valid_oof]
        )

        print("\n[3/4] Tuning & final evaluation", flush=True)
        if not tuned:
            print("  Tuning disabled")
        print(f"\n  Final CV metrics ({'nested CV' if tuned else 'untuned CV'})")
        print(summary.to_string(float_format=lambda value: f"{value:.3f}"), flush=True)
        final_phase = "nested" if tuned else "untuned"
        final_rows = scores.loc[(scores["model"] == model_name) & (scores["phase"] == final_phase)]
        print("\n  Per-fold validation metrics:")
        print(final_rows[["fold", "mae", "rmse", "r2", "gap"]].to_string(
            index=False, float_format=lambda value: f"{value:.3f}"))
        gap_label = "train - val" if metric == "r2" else "val - train"
        print(f"  Generalization gap ({gap_label}): {final_rows['gap'].mean():+.3f} "
              "(positive means worse validation performance)")

        final_pipeline = clone(pipeline)
        final_params = {}

        final_study = None
        if tuned:
            print("  Final hyperparameter search on development set", flush=True)
            final_pipeline, final_study = tune_final_regression(
                pipeline,
                X_dev,
                y_spend,
                y_class_dev,
                extras_dev,
                eligible,
                config,
                space,
                cutoff,
            )
            final_params = final_study.best_params

        # Fit the deployment pipeline on all eligible development rows.
        final_idx = np.flatnonzero(eligible.to_numpy())

        print("\n[4/4] Final refit & outputs", flush=True)
        final_pipeline.fit(X_dev.iloc[final_idx], y_spend.iloc[final_idx])

        # Assess the locked holdout only after all development-only tuning
        # and fitting have finished. Do not select or refit using these rows.
        holdout_report = None
        if holdout_enabled:
            y_spend_holdout = pd.to_numeric(
                frame.loc[X_holdout.index, reg["target"]], errors="raise"
            )
            holdout_result, holdout_report = evaluate_regression_holdout(
                final_pipeline, X_holdout, y_class_holdout, y_spend_holdout
            )
            print("\n" + holdout_report, flush=True)

        # Disable the fitted pipeline's cache and save the model once.
        target_estimator = (
            getattr(final_pipeline, "regressor_", None)
            or getattr(final_pipeline, "regressor", None)
            or final_pipeline
        )
        if "memory" in target_estimator.get_params(deep=False):
            target_estimator.set_params(memory=None)

        model_path = Path(output["model_path"])

        save_regression_pipeline(
            model_path, final_pipeline, config=config, run=run
        )

        feature_table = regression_feature_table(target_estimator)
        print(f"  Refit: {len(final_idx):,} rows | Features: {int(feature_table['kept'].sum())} "
              f"| Holdout: {holdout_summary}")
        report_text = build_regression_report(
            config,
            cutoff=cutoff,
            missing_returners=missing_returners,
            scores=scores,
            summary=summary,
            pooled=pooled,
            studies=studies,
            final_study=final_study,
            final_params=final_params,
            holdout_report=holdout_report,
            feature_table=feature_table,
            fallback_used=selection_details(final_pipeline)["fallback_used"],
            model_path=model_path,
        )
        report_text = ("\n".join(data_lines) + "\n\n" + "\n".join(split_lines)
                       + "\n\n" + report_text + cleaning_report)
        report_path = save_regression_run(results_dir, run, config, report_text)

    row = build_regression_scoreboard_row(
        config,
        run=run,
        scores=scores,
        fingerprint=fingerprint,
        prep_config=prep_config,
        final_pipeline=final_pipeline,
        final_params=final_params,
        holdout_result=holdout_result,
        report_path=report_path,
    )

    scoreboard = Path(
        output.get("scoreboard", str(Path(output["results_dir"]) / "runs.csv"))
    )

    runs = append_regression_scoreboard(scoreboard, row)

    if explain_enabled:
        from src.explain import explain_run

        eligible_X = X_dev.iloc[final_idx]
        row_ids = frame.loc[
            eligible_X.index, config["diagnostics"]["id_column"]
        ]
        explanation_text = explain_run(
            final_pipeline, eligible_X, config, run, row_ids,
            task="regression",
        )

        append_run_section(report_path, explanation_text)

        print(explanation_text)


    board, best_report = print_regression_scoreboard(runs, metric, fingerprint, run=run)
    append_run_section(report_path, "Scoreboard:\n" + board)

    print("\nSaved files")
    print(f"  Report:     {report_path}")
    print(f"  Scoreboard: {scoreboard}")
    print(f"  Model:      {model_path}")
    print("\n" + best_report)

    return scores, summary



def main():
    """Run regression training and temporal evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default="config.yaml")

    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--model", help="Override regression.model.type for this run")
    choice.add_argument(
        "--all-models", action="store_true", help="Assess every configured regressor"
    )

    args = parser.parse_args()

    if args.all_models:
        with open(args.config, encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        for name in config["regression"]["models"]:
            run_regression(args.config, model=name)
    else:
        run_regression(args.config, model=args.model)


if __name__ == "__main__":
    main()

