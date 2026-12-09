"""
Entry point: `python main.py`.

load config -> load and clean data -> drop duplicate rows (training only) -> features/target
-> lock the test set -> cross-validate the pipeline on the development set
-> [if tuning is enabled: nested CV of the tuning procedure, then tuning on all development rows]
-> out-of-fold classification and fairness reports -> refit on all development rows -> save the report
"""
import optuna
from sklearn.metrics import roc_auc_score
import yaml
from datetime import datetime
import tempfile
import shutil
import pandas as pd
import sys
import os
import joblib

from src.customer_enrichment import enrich_with_customers
from src.data import load_data, drop_empty_rows, build_history, clean_data, prepare_transaction_features
from src.preprocessing import clean_dataset, drop_duplicate_rows, split_features_target, split_dev_test, build_cv
from src.model import build_pipeline
from src.evaluate import cross_validate_pipeline, cv_report, oof_classification_report, fairness_report, build_scorers, corrected_paired_test
from src.tuning import inner_cv_config, tune_pipeline, nested_cross_validate, tuning_report
from src.results import save_run, save_scores


def load_config(path: str = "config.yaml") -> dict:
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
    config_file = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    config = load_config(config_file)
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]

    cleaning_config = config.get("cleaning")
    df_raw = load_data(config["data"]["path"])
    df_raw, _ = drop_empty_rows(df_raw)                       # training only: rows with every feature missing
    df_raw = df_raw.reset_index(drop=True)
    history = build_history(df_raw, cleaning_config)          # earlier purchases of each customer (in memory)
    df_repaired = clean_data(df_raw, history, cleaning_config)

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
    customers_path=config["data"].get("customers_path"),
    date_col=config["data"]["date_column"],
)

    mnar_sources = config["preprocessing"].get(
        "mnar_indicator_sources", []
    )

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
    print(split_report)
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)
    selection_config = config.get("feature_selection") or {}
    selection_enabled = selection_config.get("enabled", False)
    anomaly_config = config.get("anomaly_config") or {}
    anomaly_method = anomaly_config.get("method", "none")
    print(f"Model: {model_type}   |   selection metric: {selection_metric}   |   "f"{cv_config['n_splits']}-fold CV")
    print(f"Data: {len(X_dev)} development rows | "
          + (f"{len(X_test)} holdout rows reserved for final evaluation" if holdout_enabled
             else "no internal holdout"))
    print(f"Feature selection: {'enabled' if selection_enabled else 'disabled'}   "
          f"min_votes={selection_config.get('min_votes', 2)}   "
          f"random_state={selection_config.get('random_state')}"
          f"Anomaly detection: {anomaly_method}")
    print("Input columns:", ", ".join(X_dev.columns))

    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")
    pipeline = build_pipeline(config["preprocessing"], config["model"], selection_config, memory=cache_dir, anomaly_config=config.get("anomaly_config"))
    floor_pipeline = build_pipeline(config["preprocessing"], {"type": "dummy"})
    floor_scores, _ = cross_validate_pipeline(floor_pipeline, X_dev, y_dev, cv,
                                              {selection_metric: scorers[selection_metric]}, selection_metric, n_jobs)
    fold_scores, oof_proba, oof_pred = cross_validate_pipeline(
        pipeline, X_dev, y_dev, cv, scorers, selection_metric, n_jobs, return_predictions=True)
    floor, untuned = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print("\nDefault hyperparameters")
    print(f"  {selection_metric}: {untuned:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
          f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")
    report = (split_report + "\n\n" + f"Hyperparameters: {config['model'].get('params')}\n"
              + f"Initial decision threshold: {getattr(pipeline, 'decision_threshold', 'native')}\n\n"
              + cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
              + f"\n\nNo-model floor (dummy, same folds): {selection_metric} = {floor:.3f}")
    final_scores = fold_scores

    tuning_config = config.get("tuning", {})
    tuning_enabled = tuning_config.get("enabled", False)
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
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        # Honest estimate on the same outer folds; its out-of-fold probabilities feed the reports.
        print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
        final_scores, oof_proba, oof_pred = nested_cross_validate(pipeline,X_dev,y_dev,extras_dev,cv,config,scorers,selection_metric,search_space,n_trials,tuning_seed,n_jobs=n_jobs, return_predictions=True)
        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)")
        inner_config = inner_cv_config(config)

        inner_cv = build_cv(X_dev, y_dev, extras_dev, inner_config, labels_known_by=holdout_start)

        # The hyperparameters that are kept: the same procedure, once, on all development rows.
        pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_cv, scorers[selection_metric],
                                        search_space, n_trials, tuning_seed, n_jobs=n_jobs)
        print("  Chosen hyperparameters:")
        for name, value in study.best_params.items():
            print(f"    {name.replace('model__', ''):<20s} {value:.4g}" if isinstance(value, float)
                  else f"    {name.replace('model__', ''):<20s} {value}")
        report += "\n\n" + tuning_report(study, final_scores, selection_metric)

    print(f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, mean ± std)")
    for name in metrics:
        print(f"  {name:<18s} {final_scores[name].mean():.3f} ± {final_scores[name].std(ddof=1):.3f}")
    report += "\n\nOut-of-fold predictions, development set:\n" + oof_classification_report(y_dev, oof_proba, predictions=oof_pred)
    report += "\n" + fairness_report(y_dev, oof_proba, extras_dev, sensitive_attr=config["data"]["sensitive_attr"], predictions=oof_pred)

    pipeline.fit(X_dev, y_dev)

    if holdout_enabled:
        holdout_scores = {
            name: scorer(pipeline, X_test, y_test)
            for name, scorer in scorers.items()
        }
        holdout_proba = pipeline.predict_proba(X_test)[:, 1]
        holdout_pred = pipeline.predict(X_test)
        holdout_report = (
            f"\nInternal temporal holdout ({len(X_test)} rows):\n"
            + "\n".join(
                f"  {name:<18s} {score:.4f}"
                for name, score in holdout_scores.items()
            )
            + "\n\n"
            + oof_classification_report(
                y_test, holdout_proba, predictions=holdout_pred
            )
        )
        print(holdout_report)
        report += "\n" + holdout_report + "\n"

    final_threshold = getattr(pipeline, "decision_threshold", None)
    threshold_report = f"Final decision threshold: {final_threshold if final_threshold is not None else 'native'}"
    print(threshold_report)
    report += "\n" + threshold_report + "\n"
    feature_names = pipeline[:-1].get_feature_names_out()
    selector = pipeline.named_steps.get("select")
    final_votes = selector.min_votes if selector is not None else None
    feature_report = f"Features kept ({len(feature_names)}): " + ", ".join(feature_names)
    if selector is not None:
        feature_report += f"\nFinal min_votes: {final_votes}; fallback used: {selector.fallback_used_}"
        names_before = pipeline[:-2].get_feature_names_out()
        feature_report += "\nFeature votes (final refit):\n" + "\n".join(
            f"  {name}: {votes}/3 {'kept' if kept else 'dropped'}"
            for name, votes, kept in zip(names_before, selector.votes_, selector.get_support())
        )
    print(feature_report)
    report += "\n\n" + feature_report
    refit = f"Final model: {model_type} refit on all {len(X_dev)} development rows."
    report += "\n" + refit + "\n"

    ext_test_cfg = config.get("testing") or {}
    if ext_test_cfg.get("enabled", False):
        ext_path = ext_test_cfg["path"]
        df_ext_raw = load_data(ext_path)
        df_ext_prepared = prepare_transaction_features(df_ext_raw)
        df_ext_clean = clean_dataset(df_ext_prepared, config["diagnostics"], config["data"])

        df_ext_clean = enrich_with_customers(
            df_ext_clean,
            customers_path=config["data"].get("customers_path"),
            date_col=config["data"]["date_column"],
        )
        X_ext, y_ext, extras_ext = split_features_target(df_ext_clean, config["data"], mnar_sources)
        ext_pred = pipeline.predict(X_ext)

        if y_ext is not None:
            ext_proba = pipeline.predict_proba(X_ext)[:, 1]
            ext_auc = roc_auc_score(y_ext, ext_proba)
            print(f"\nExternal test ({ext_path}) | ROC AUC: {ext_auc:.3f}")
            ext_report = (
                f"\nExternal test ({ext_path}) | ROC AUC: {ext_auc:.3f}\n"
                + oof_classification_report(y_ext, ext_proba, predictions=ext_pred)
                + "\n"
                + fairness_report(y_ext, ext_proba, extras_ext, sensitive_attr=config["data"]["sensitive_attr"], predictions=ext_pred)
            )
            print(ext_report)
            report += ext_report
        else:
            out_path = ext_test_cfg.get("predictions_output", f"results/test_predictions_{run}.csv")
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            pd.DataFrame({
                config["diagnostics"]["id_column"]: df_ext_raw[config["diagnostics"]["id_column"]],
                config["data"]["target"]: ext_pred,
            }).to_csv(out_path, index=False)
            msg = f"\nExternal test ({ext_path}): predictions saved to {out_path}\n"
            print(msg)
            report += msg

    cv_signature = repr((holdout_enabled, holdout_start, cv_config["method"],
                         [(dates.iloc[t].min().isoformat(), dates.iloc[t].max().isoformat(), len(t),
                           dates.iloc[v].min().isoformat(), dates.iloc[v].max().isoformat(), len(v))
                          for t, v in cv]))
    row = {"decision_threshold": final_threshold, "feature_selection": selection_enabled, "min_votes": final_votes,
           "n_features": len(feature_names), "cv_signature": cv_signature, "run": run, "data": config["data"]["path"], "model": model_type, "tuned": tuning_enabled,
           "encoder": config["preprocessing"]["encoder"], "scaler": config["preprocessing"]["scaler"],
           "params": str(config["model"].get("params")), "tuned_params": str(study.best_params) if tuning_enabled else "",
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor, "imputation": config["preprocessing"]["imputation"]["numeric_strategy"], "anomaly": anomaly_method,
           **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)}}
    runs = save_scores(config.get("output", {}).get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)
                & (runs["cv_signature"] == cv_signature)]
    board = (same.sort_values("mean", ascending=False)
             [["run", "model", "tuned", "decision_threshold", "feature_selection", "min_votes", "n_features", "encoder", "scaler", "mean", "std", "untuned", "floor", "imputation","anomaly"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (runs on the same data, metric and CV windows; best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    shutil.rmtree(cache_dir, ignore_errors=True)

    cleaning_sections = []
    cleaning_report = df_repaired.attrs.get("cleaning_report")
    if cleaning_report is not None:
        cleaning_sections.append(f"Cleaning report summary: {cleaning_report}")

    changes_df = df_repaired.attrs.get("audit_changes")
    if changes_df is not None and not changes_df.empty:
        cleaning_sections.append("Cleaning cell audit:\n" + changes_df.to_string())

    breakdown_df = df_repaired.attrs.get("missing_breakdown")
    if breakdown_df is not None and not breakdown_df.empty:
        cleaning_sections.append("History missing breakdown:\n" + breakdown_df.to_string())

    if cleaning_sections:
        report += "\n\n" + "\n\n".join(cleaning_sections) + "\n"
        
    path = save_run(config.get("output", {}).get("results_dir", "results"), run, config, report)
    print(f"\n{refit}\nFull report (per-fold tables, tuning, confusion matrix, fairness): {path}")

    folds = [f"fold_{i}" for i in range(1, len(cv) + 1)]
    if len(same) >= 2:
        ratio = sum(len(v) / len(t) for t, v in cv) / len(cv)
        paired_result = corrected_paired_test(same.iloc[-2][folds], same.iloc[-1][folds], test_train_ratio=ratio)
        print(paired_result)
        report += f"\nCorrected paired test (last two runs):\n{paired_result}\n"
    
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
    }
    joblib.dump(artifact, model_path)



if __name__ == "__main__":
    main()