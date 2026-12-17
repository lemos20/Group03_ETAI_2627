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

from src.data import load_data, build_history, clean_data, drop_empty_rows, prepare_transaction_features, history_before_cutoff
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
    frame, _ = drop_empty_rows(frame)
    frame = frame.reset_index(drop=True)
    history = None
    if config.get("cleaning", {}).get("enabled", True):
        history = build_history(frame)
        frame = clean_data(frame, history)
    else:
        frame = prepare_transaction_features(frame)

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
    prediction_history = history_before_cutoff(history, cutoff)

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

    print(
        f"Regression model: {model_name} | "
        f"metric: {metric} | nested tuning: {tuned}",
        flush=True,
    )
    print(
        f"Returners excluded due to missing spend: " f"{missing_returners}", flush=True
    )
    print(f"Report: {report_path}", flush=True)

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

        print("\nMean and sample standard deviation:", flush=True)
        print(summary.to_string(), flush=True)

        final_pipeline = clone(pipeline)
        final_params = {}

        final_study = None
        if tuned:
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
            model_path, final_pipeline, config=config, history=prediction_history, run=run
        )

        feature_table = regression_feature_table(target_estimator)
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

        with open(report_path, "a", encoding="utf-8") as handle:
            handle.write("\n\n" + explanation_text)

        print(explanation_text)


    print_regression_scoreboard(runs, metric, fingerprint)

    print(
        f"\nReport: {report_path}\n"
        f"Scoreboard: {scoreboard}\n"
        f"Saved model: {model_path}",
        flush=True,
    )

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

