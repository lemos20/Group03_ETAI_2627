"""
Classification training entry point: `python main.py [config.yaml]`.

Load and clean training data, enrich customers and create features. Reserve an optional
temporal holdout and cross-validate on the development set. If enabled, run nested CV
and tune on all development rows. Report out-of-fold metrics, refit the final pipeline,
evaluate the optional holdout, and generate the optional external submission. Save the
run report, scoreboard and fitted model artifact.
"""
from contextlib import redirect_stdout
from io import StringIO

import optuna
from sklearn.metrics import roc_auc_score
import yaml
from datetime import datetime
import tempfile
import shutil
import sys
import os
import joblib

from src.customer_enrichment import enrich_with_customers
from src.data import load_data, drop_empty_rows, build_history, clean_data, prepare_transaction_features
from src.preprocessing import clean_dataset, drop_duplicate_rows, split_features_target, split_dev_test, build_cv, add_engineered_features, prepare_external_data, build_submission
from src.model import build_pipeline
from src.evaluate import cross_validate_pipeline, cv_report, oof_classification_report, fairness_report, build_scorers, corrected_paired_test, evaluate_holdout
from src.tuning import inner_cv_config, tune_pipeline, nested_cross_validate, tuning_report
from src.results import (save_run, save_and_report_scores, format_cleaning_report,
                         format_classifier_selection, append_run_section)


def load_config(path: str = "config.yaml") -> dict:
    """Load the YAML and resolve the selected classifier's parameters.

    Use model.type to select an entry in models and resolve its parameters and
    optional decision_threshold. Older configurations with model.params still work.
    """
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    # Resolve only the selected model so the factory, reports and scoreboard
    # continue to receive the same {"type": ..., "params": ...} structure.
    # Older standalone configs with model.params still work.
    if "models" in config:
        selected = config["model"]["type"]
        available = config["models"]
        if selected not in available:
            raise ValueError(f"No parameters configured for model {selected!r}. "
                             f"Available models: {list(available)}")
        config["model"] = {
            "type": selected,
            "params": dict(available[selected].get("params") or {}),
        }
        if "decision_threshold" in available[selected]:
            config["model"]["decision_threshold"] = available[selected]["decision_threshold"]

    return config


def main():
    """Train and evaluate the classifier selected in the optional CLI config.

    Prepare the data, reserve an optional temporal holdout, and evaluate the
    pipeline using temporal CV (nested when tuning is enabled). Refit on the
    development set only, then save reports, the scoreboard and the fitted
    artifact. Holdout and external test rows are not used in that refit.
    """
    config_file = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    config = load_config(config_file)

    explain_enabled = bool((config.get("explain") or {}).get("enabled", False))
    if explain_enabled:
        from src.explain import check_shap_dependencies
        check_shap_dependencies()

    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]

    print("\n" + "=" * 64)
    print(f"{model_type.upper()} | Run {run} | Metric: {config['cv']['selection_metric'].upper()}")
    print("=" * 64)
    print("[1/4] Data & configuration", flush=True)
    df_raw = load_data(config["data"]["path"])
    raw_count = len(df_raw)
    df_raw, _ = drop_empty_rows(df_raw)                       # training only: rows with every feature missing
    df_raw = df_raw.reset_index(drop=True)
    empty_removed = raw_count - len(df_raw)
    if config["cleaning"]["enabled"]:
        history = build_history(df_raw)
        df_repaired = clean_data(df_raw, history)
    else:
        df_repaired = prepare_transaction_features(df_raw)

    df_clean = clean_dataset(
        df_repaired,
        config["diagnostics"],
        config["data"]
    )

    df_clean = drop_duplicate_rows(
        df_clean,
        config["diagnostics"].get("id_column")
    )

    df_clean = enrich_with_customers(
        df_clean,
        join_config=config["customer_join"],
        date_col=config["data"]["date_column"],
    )

    mnar_sources = config["preprocessing"].get(
        "mnar_indicator_sources", []
    )

    df_clean = add_engineered_features(df_clean, date_col=config["data"]["date_column"])

    X, y, extras = split_features_target(
        df_clean,
        config["data"],
        mnar_sources
    )

    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = (
        split_dev_test(X, y, extras, config)
    )

    cv_config = config["cv"]

    holdout_enabled = (config.get("test_set") or {}).get("enabled", True)
    holdout_start = (config["test_set"]["validation_start"] if holdout_enabled
                     else config["data"]["final_training_cutoff"])
    cv = build_cv(X_dev, y_dev, extras_dev, config, labels_known_by=holdout_start)
    dates = extras_dev[config["data"]["date_column"]].dt.normalize()
    split_lines = [f"Internal holdout: {'enabled' if holdout_enabled else 'disabled'}; "
                   f"modelling cutoff: {holdout_start}; development rows: {len(X_dev)}",
                   "Temporal CV fold dates (observed purchases):"]
    for i, (train_idx, val_idx) in enumerate(cv, start=1):
        train_dates, val_dates = dates.iloc[train_idx], dates.iloc[val_idx]
        actual_gap = (val_dates.min() - train_dates.max()).days
        split_lines.append(
            f"  Fold {i}: train={len(train_idx)} [{train_dates.min().date()}, {train_dates.max().date()}] "
            f"validation={len(val_idx)} [{val_dates.min().date()}, {val_dates.max().date()}] "
            f"gap={actual_gap} days"
        )
    split_report = "\n".join(split_lines)
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)
    selection_config = config.get("feature_selection") or {}
    selection_enabled = selection_config.get("enabled", False)
    anomaly_config = config.get("anomaly_config") or {}
    anomaly_method = anomaly_config.get("method", "none")
    tuning_config = config.get("tuning", {})
    tuning_enabled = tuning_config.get("enabled", False)
    holdout_summary = (f"{len(X_test):,} rows (final evaluation)"
                       if holdout_enabled else "off")
    min_gap = min((dates.iloc[v].min() - dates.iloc[t].max()).days for t, v in cv)
    train_sizes = [len(t) for t, _ in cv]
    val_sizes = [len(v) for _, v in cv]
    data_summary = (f"Raw: {raw_count:,} rows | Empty removed: {empty_removed:,} | "
                    f"Cleaning: {'on' if config['cleaning']['enabled'] else 'off'} | Prepared: {len(df_clean):,}")
    print(f"  {data_summary}")
    print(f"  Development: {len(X_dev):,} rows | Holdout: {holdout_summary}")
    print(f"  Cutoff: {holdout_start} | CV: {cv_config['method']} ({len(cv)} folds)")
    train_summary = (f"{train_sizes[0]:,}" if min(train_sizes) == max(train_sizes)
                     else f"{min(train_sizes):,}-{max(train_sizes):,}")
    val_summary = (f"{val_sizes[0]:,}" if min(val_sizes) == max(val_sizes)
                   else f"{min(val_sizes):,}-{max(val_sizes):,}")
    print(f"  Train/fold: {train_summary} | Val/fold: {val_summary} | Min observed gap: {min_gap}d")
    encoder_default = config["preprocessing"]["encoder"]
    encoder_overrides = {
        name: columns
        for name, columns in (config["preprocessing"].get("encoder_overrides") or {}).items()
        if columns
    }
    encoder_display = (
        " + ".join(dict.fromkeys([encoder_default, *encoder_overrides]))
        if encoder_overrides else encoder_default
    )

    print(f"  Encoder: {encoder_display} | "
          f"Scaler: {config['preprocessing']['scaler']} | "
          f"Imputation: {config['preprocessing']['imputation']['numeric_strategy']}")
    if encoder_overrides:
        print(f"  Encoder overrides: {encoder_overrides}")
    selection_summary = (f"on (min_votes={selection_config.get('min_votes', 2)})"
                         if selection_enabled else "off")
    print(f"  Selection: {selection_summary} | Anomaly: {anomaly_method} | "
          f"Tuning: {'on' if tuning_enabled else 'off'}")

    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_") if tuning_enabled else None
    temporal_encoding = {
        "prediction_horizon_days": config["data"]["prediction_horizon_days"],
        "date_column": config["data"]["date_column"],
    }
    pipeline = build_pipeline(config["preprocessing"], config["model"], selection_config,
                              memory=cache_dir, anomaly_config=config.get("anomaly_config"),
                              **temporal_encoding)
    floor_pipeline = build_pipeline(config["preprocessing"], {"type": "dummy"}, **temporal_encoding)

    print("\n[2/4] Cross-validation (dummy + model)", flush=True)

    floor_scores, _ = cross_validate_pipeline(floor_pipeline, X_dev, y_dev, cv,
                                              {selection_metric: scorers[selection_metric]}, selection_metric, n_jobs)
    fold_scores, oof_proba, oof_pred = cross_validate_pipeline(
        pipeline, X_dev, y_dev, cv, scorers, selection_metric, n_jobs, return_predictions=True)
    floor, untuned = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print(f"  Dummy {selection_metric}: {floor:.3f} | Untuned: {untuned:.3f} "
          f"± {fold_scores['validation'].std(ddof=1):.3f}")
    
    # These report helpers may print their returned text; keep the full text in the report only.
    with redirect_stdout(StringIO()):
        cv_text = cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
    report = (data_summary + "\n\n" + split_report + "\n\n" + f"Input columns ({len(X_dev.columns)}): "
              + ", ".join(X_dev.columns) + "\n"
              + f"Feature selection: {selection_config}\nAnomaly detection: {anomaly_config}\n"
              + f"Hyperparameters: {config['model'].get('params')}\n"
              + f"Initial decision threshold: {getattr(pipeline, 'decision_threshold', 'native')}\n\n"
              + cv_text
              + f"\n\nNo-model floor (dummy, same folds): {selection_metric} = {floor:.3f}")
    final_scores = fold_scores

    # TUNING

    print("\n[3/4] Tuning & final evaluation", flush=True)

    if tuning_enabled:
        search_spaces = tuning_config.get("search_spaces") or {}
        if model_type not in search_spaces:
            raise ValueError(f"tuning is enabled but config has no tuning.search_spaces for "
                             f"'{model_type}'. Add one, or set tuning.enabled: false.")
        search_space = dict(search_spaces[model_type])
        if selection_enabled:
            search_space.update(selection_config.get("search_space") or {})
        n_trials = tuning_config["n_trials"]
        tuning_seed = tuning_config["random_state"]
        tuning_n_jobs = tuning_config.get("n_jobs", 1)
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        # Honest estimate on the same outer folds; its out-of-fold probabilities feed the reports.
        print(f"  Nested CV: {n_trials} trials per study | Jobs: {tuning_n_jobs}", flush=True)
        final_scores, oof_proba, oof_pred = nested_cross_validate(pipeline,X_dev,y_dev,extras_dev,cv,config,scorers,selection_metric,search_space,n_trials,tuning_seed,n_jobs=tuning_n_jobs, return_predictions=True)
        with redirect_stdout(StringIO()):
            nested_text = cv_report(final_scores, metrics, selection_metric,
                                    "Nested cross-validation (the tuning procedure, estimated honestly)")
        report += "\n\n" + nested_text
        inner_config = inner_cv_config(config)

        inner_cv = build_cv(X_dev, y_dev, extras_dev, inner_config, labels_known_by=holdout_start)

        # The hyperparameters that are kept: the same procedure, once, on all development rows.
        print("  Final hyperparameter search on development set", flush=True)
        pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_cv, scorers[selection_metric],
                                        search_space, n_trials, tuning_seed, n_jobs=tuning_n_jobs)
        with redirect_stdout(StringIO()):
            tuning_text = tuning_report(study, final_scores, selection_metric)
        report += "\n\n" + f"Chosen hyperparameters: {study.best_params}\n" + tuning_text
    else:
        print("  Tuning disabled")

    metric_order = [selection_metric] + [name for name in metrics if name != selection_metric]
    summary = final_scores[metric_order].agg(["mean", "std"]).T
    print(f"\n  Final CV metrics ({'nested CV' if tuning_enabled else 'untuned CV'})")
    print(summary.to_string(float_format=lambda value: f"{value:.3f}"))
    print("\n  Per-fold validation metrics:")
    print(final_scores[["fold", *metric_order, "gap"]].to_string(
        index=False, float_format=lambda value: f"{value:.3f}"))
    comparison = f"  vs dummy: {final_scores['validation'].mean() - floor:+.3f}"
    if tuning_enabled:
        comparison += f" | vs untuned: {final_scores['validation'].mean() - untuned:+.3f}"
    print(comparison + f" | Train-val gap: {final_scores['gap'].mean():+.3f}")
    report += "\n\nOut-of-fold predictions, development set:\n" + oof_classification_report(y_dev, oof_proba, predictions=oof_pred)
    report += "\n" + fairness_report(y_dev, oof_proba, extras_dev, sensitive_attr=config["data"]["sensitive_attr"], predictions=oof_pred)

    # Final refit on all development rows

    print("\n[4/4] Final refit & outputs", flush=True)
    pipeline.fit(X_dev, y_dev)

    if holdout_enabled:
        # Avoid duplicate output if evaluate_holdout also prints its report.
        with redirect_stdout(StringIO()):
            holdout_report = evaluate_holdout(pipeline, X_test, y_test, scorers)
        print(f"\n  Internal holdout ({len(X_test):,} rows)")
        print(holdout_report)
        report += "\n" + holdout_report + "\n"

    final_threshold = getattr(pipeline, "decision_threshold", None)
    threshold_report = f"Final decision threshold: {final_threshold if final_threshold is not None else 'native'}"
    report += "\n" + threshold_report + "\n"
    feature_names = pipeline[:-1].get_feature_names_out()
    selector = pipeline.named_steps.get("select")
    final_votes = selector.min_votes if selector is not None else None
    feature_report = f"Features kept ({len(feature_names)}): " + ", ".join(feature_names)
    print(f"  Refit: {len(X_dev):,} rows | Features: {len(feature_names)} | "
          f"Threshold: {final_threshold if final_threshold is not None else 'native'}")
    report += "\n\n" + feature_report
    report += "\n\n" + format_classifier_selection(pipeline)
    refit = f"Final model: {model_type} refit on all {len(X_dev)} development rows."
    report += "\n" + refit + "\n"

    submission_path = None
    ext_test_cfg = config.get("testing") or {}
    if ext_test_cfg.get("enabled", False):
        ext_path = ext_test_cfg["path"]
        df_ext_raw = load_data(ext_path)
        X_ext, y_ext, extras_ext = prepare_external_data(df_ext_raw, config)
        ext_pred = pipeline.predict(X_ext)

        if y_ext is not None:
            ext_proba = pipeline.predict_proba(X_ext)[:, 1]
            ext_auc = roc_auc_score(y_ext, ext_proba)
            print(f"  External test: {len(X_ext):,} rows | ROC AUC: {ext_auc:.3f}")
            ext_report = (
                f"\nExternal test ({ext_path}) | ROC AUC: {ext_auc:.3f}\n"
                + oof_classification_report(y_ext, ext_proba, predictions=ext_pred)
                + "\n"
                + fairness_report(y_ext, ext_proba, extras_ext, sensitive_attr=config["data"]["sensitive_attr"], predictions=ext_pred)
            )
            report += ext_report
        else:
            out_path = ext_test_cfg.get("predictions_output", f"results/test_predictions_{run}.csv")
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            build_submission(df_ext_raw, ext_pred, config).to_csv(out_path, index=False)
            msg = f"\nExternal test ({ext_path}): predictions saved to {out_path}\n"
            submission_path = out_path
            print(f"  External test: {len(ext_pred):,} predictions")
            report += msg

    cv_signature = repr((holdout_enabled, holdout_start, cv_config["method"],
                         [(dates.iloc[t].min().isoformat(), dates.iloc[t].max().isoformat(), len(t),
                           dates.iloc[v].min().isoformat(), dates.iloc[v].max().isoformat(), len(v))
                          for t, v in cv]))
    row = {"decision_threshold": final_threshold, "feature_selection": selection_enabled, "min_votes": final_votes,
           "n_features": len(feature_names), "cv_signature": cv_signature, "run": run, "data": config["data"]["path"], "model": model_type, "tuned": tuning_enabled,
           "encoder": encoder_display, "encoder_default": encoder_default,
           "encoder_overrides": str(encoder_overrides), "scaler": config["preprocessing"]["scaler"],
           "params": str(config["model"].get("params")), "tuned_params": str(study.best_params) if tuning_enabled else "",
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor, "imputation": config["preprocessing"]["imputation"]["numeric_strategy"], "anomaly": anomaly_method,
           **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)}}
    same, board, best_report = save_and_report_scores(
        config.get("output", {}).get("scoreboard", "results/runs.csv"), row
    )
    report += f"\nScoreboard:\n{board}\n"

    if cache_dir is not None:
        shutil.rmtree(cache_dir, ignore_errors=True)

    report += format_cleaning_report(df_repaired)

    folds = [f"fold_{i}" for i in range(1, len(cv) + 1)]
    if len(same) >= 2:
        ratio = sum(len(v) / len(t) for t, v in cv) / len(cv)
        paired = corrected_paired_test(same.iloc[-2][folds], same.iloc[-1][folds], test_train_ratio=ratio)
        report += f"\nCorrected paired test (last two comparable runs): {paired}\n"

    path = save_run(config.get("output", {}).get("results_dir", "results"), run, config, report)
    
    # The final fitted pipeline: what predict.py loads to predict new data.
    model_path = config.get("output", {}).get("model_path", "models/model.joblib")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    pipeline.set_params(memory=None)                # the cache folder was deleted; the saved model doesn't need it
    artifact = {
        "pipeline": pipeline,
        "decision_threshold": float(final_threshold) if final_threshold is not None else 0.5,
        "run": run,
        "model_type": model_type,
        "selection_metric": selection_metric,
        "cv_mean": float(final_scores["validation"].mean()),
        "config": config,
    }
    joblib.dump(artifact, model_path)

    if explain_enabled:
        from src.explain import explain_run

        row_ids = df_clean.loc[X_dev.index, config["diagnostics"]["id_column"]]
        explanation_text = explain_run(
            pipeline, X_dev, config, run, row_ids, task="classification",
        )

        append_run_section(path, explanation_text)

        print(explanation_text)



    # File Saving Summary and Run Info Printout

    print("\nSaved files")
    print(f"  Report:     {path}")
    print(f"  Scoreboard: {config.get('output', {}).get('scoreboard', 'results/runs.csv')}")
    print(f"  Model:      {model_path}")
    if submission_path is not None:
        print(f"  Submission: {submission_path}")

    print("\n" + best_report)


if __name__ == "__main__":
    main()
