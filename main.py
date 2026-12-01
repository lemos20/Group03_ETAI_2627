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
from sklearn.model_selection import StratifiedKFold
from datetime import datetime
import tempfile
import shutil
import pandas as pd
import sys
import os
import joblib

from src.data import load_data
from src.cleaning import configure_cleaning, apply_cleaning
from predict import prepare_prediction_features
from src.preprocessing import clean_dataset, drop_duplicate_rows, split_features_target, split_dev_test, build_cv
from src.model import build_pipeline
from src.evaluate import cross_validate_pipeline, cv_report, oof_classification_report, fairness_report, build_scorers, corrected_paired_test
from src.tuning import inner_cv_config, tune_pipeline, nested_cross_validate, tuning_report
from src.results import save_run, save_scores


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)



def run_holdout(config, run, X_train, y_train, X_val, y_val):
    """Fit once on eligible development rows and score the reserved holdout."""
    metrics = config["cv"]["metrics"]
    selection_metric = config["cv"]["selection_metric"]
    scorers = build_scorers(metrics)
    model_type = config["model"]["type"]
    cleaning_cfg = config.get("cleaning") or {}
    cleaning_enabled = cleaning_cfg.get("enabled", False)
    selection_config = config.get("feature_selection") or {}
    anomaly_config = config.get("anomaly_config") or {}

    if config.get("tuning", {}).get("enabled", False):
        print("Holdout mode: tuning is not run; model.params are used as configured.")

    pipeline = build_pipeline(
        config["preprocessing"], config["model"], selection_config,
        anomaly_config=anomaly_config,
    )
    floor_pipeline = build_pipeline(config["preprocessing"], {"type": "dummy"})
    pipeline.fit(X_train, y_train)
    floor_pipeline.fit(X_train, y_train)

    train_scores = {name: scorer(pipeline, X_train, y_train) for name, scorer in scorers.items()}
    val_scores = {name: scorer(pipeline, X_val, y_val) for name, scorer in scorers.items()}
    floor = scorers[selection_metric](floor_pipeline, X_val, y_val)
    table = pd.DataFrame({"train": train_scores, "holdout": val_scores})
    report = (
        f"Model: {model_type} | cleaning: {cleaning_enabled} | holdout only\n"
        f"Training rows: {len(X_train)} | holdout rows: {len(X_val)}\n"
        f"Selection metric: {selection_metric}\n\n"
        + table.to_string(float_format=lambda value: f"{value:.4f}")
        + f"\n\nDummy holdout {selection_metric}: {floor:.4f}"
        + "\n\n" + oof_classification_report(
            y_val, pipeline.predict_proba(X_val)[:, 1]
        ).replace("Out-of-fold predictions, development set", "Holdout predictions")
    )
    print(report)

    output = config.get("output") or {}
    split = config["test_set"]
    row = {
        "run": run, "data": config["data"]["path"], "model": model_type,
        "params": str(config["model"].get("params")), "cleaning": cleaning_enabled,
        "cleaning_features": cleaning_enabled and cleaning_cfg.get("add_features", True),
        "feature_selection": selection_config.get("enabled", False),
        "encoder": config["preprocessing"]["encoder"],
        "scaler": config["preprocessing"]["scaler"],
        "imputation": config["preprocessing"]["imputation"]["numeric_strategy"],
        "anomaly": anomaly_config.get("method", "none"),
        "split_method": split["method"], "validation_start": split.get("validation_start"),
        "validation_end": split.get("validation_end"), "gap_days": config["cv"].get("gap_days"),
        "train_rows": len(X_train), "holdout_rows": len(X_val),
        "metric": selection_metric, "score": val_scores[selection_metric], "floor": floor,
        **val_scores,
    }
    board_path = output.get("holdout_scoreboard", "results/holdout_runs.csv")
    save_scores(board_path, row)
    report_path = save_run(output.get("results_dir", "results"), run, config, report)

    model_path = output.get("model_path", "models/model.joblib")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"Holdout scoreboard: {board_path} | report: {report_path} | model: {model_path}")


def main():
    config_file = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    config = configure_cleaning(load_config(config_file))
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]

    df_raw = load_data(config["data"]["path"])

    df_clean = clean_dataset(
        df_raw,
        config["diagnostics"],
        config["data"]
    )

    df_clean = drop_duplicate_rows(
        df_clean,
        config["diagnostics"].get("id_column")
    )

    df_clean, cleaning_audit = apply_cleaning(df_clean, config)
    if cleaning_audit is not None:
        print("Cleaning | spend_365d:", cleaning_audit["status"].value_counts().to_dict())
        history_audit = cleaning_audit.attrs["historical_features"]
        print("Cleaning | historical features:", history_audit["action"].value_counts().to_dict())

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

    evaluation_method = config.get("evaluation", {}).get("method", "cv")
    if evaluation_method == "holdout":
        run_holdout(config, run, X_dev, y_dev, X_test, y_test)
        return
    if evaluation_method != "cv":
        raise ValueError(f"Unknown evaluation method: {evaluation_method}")

    cv_config = config["cv"]

    cv = build_cv(X_dev, y_dev, extras_dev, config)
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)
    selection_config = config.get("feature_selection") or {}
    selection_enabled = selection_config.get("enabled", False)
    anomaly_config = config.get("anomaly_config") or {}
    anomaly_method = anomaly_config.get("method", "none")
    print(f"Model: {model_type}   |   selection metric: {selection_metric}   |   "f"{cv_config['n_splits']}-fold CV")
    print(f"Data:  {len(X_dev)} development rows   |   {len(X_test)} test rows locked away (not used)")
    print(f"Feature selection: {'enabled' if selection_enabled else 'disabled'}   "
          f"min_votes={selection_config.get('min_votes', 2)}   "
          f"random_state={selection_config.get('random_state')}"
          f"Anomaly detection: {anomaly_method}")
    print("Features kept:", ", ".join(X_dev.columns))

    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")
    pipeline = build_pipeline(config["preprocessing"], config["model"], selection_config, memory=cache_dir, anomaly_config=config.get("anomaly_config"))
    floor_pipeline = build_pipeline(config["preprocessing"], {"type": "dummy"})
    floor_scores, _ = cross_validate_pipeline(floor_pipeline, X_dev, y_dev, cv,
                                              {selection_metric: scorers[selection_metric]}, selection_metric, n_jobs)
    fold_scores, oof_proba = cross_validate_pipeline(pipeline, X_dev, y_dev, cv, scorers, selection_metric, n_jobs)
    floor, untuned = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print("\nDefault hyperparameters")
    print(f"  {selection_metric}: {untuned:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
          f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")
    report = (f"Hyperparameters: {config['model'].get('params')}\n\n"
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
        search_space = search_spaces[model_type]
        n_trials = tuning_config["n_trials"]
        tuning_seed = tuning_config["random_state"]
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        # Honest estimate on the same outer folds; its out-of-fold probabilities feed the reports.
        print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
        final_scores, oof_proba = nested_cross_validate(pipeline,X_dev,y_dev,extras_dev,cv,config,scorers,selection_metric,search_space,n_trials,tuning_seed,n_jobs=n_jobs)
        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)")
        inner_config = inner_cv_config(config)

        inner_cv = build_cv(X_dev,y_dev,extras_dev,inner_config)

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
    report += "\n\n" + oof_classification_report(y_dev, oof_proba)
    report += "\n" + fairness_report(y_dev, oof_proba, extras_dev, sensitive_attr=config["data"]["sensitive_attr"])

    pipeline.fit(X_dev, y_dev)
    refit = f"Final model: {model_type} refit on all {len(X_dev)} development rows."
    report += "\n" + refit + "\n"

    ext_test_cfg = config.get("testing") or {}
    if ext_test_cfg.get("enabled", False):
        ext_path = ext_test_cfg["path"]
        df_ext_raw = load_data(ext_path)
        X_ext, y_ext, extras_ext = prepare_prediction_features(df_ext_raw, config, history=df_raw)

        if y_ext is not None:
            ext_proba = pipeline.predict_proba(X_ext)[:, 1]
            ext_auc = roc_auc_score(y_ext, ext_proba)
            print(f"\nExternal test ({ext_path}) | ROC AUC: {ext_auc:.3f}")
            ext_report = (
                f"\nExternal test ({ext_path}) | ROC AUC: {ext_auc:.3f}\n"
                + oof_classification_report(y_ext, ext_proba)
                + "\n"
                + fairness_report(y_ext, ext_proba, extras_ext, sensitive_attr=config["data"]["sensitive_attr"])
            )
            print(ext_report)
            report += ext_report
        else:
            ext_proba = pipeline.predict_proba(X_ext)[:, 1]
            out_path = ext_test_cfg.get("predictions_output", f"results/test_predictions_{run}.csv")
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            pd.DataFrame({
                "id": df_ext_raw[config["diagnostics"]["id_column"]],
                "pred": (ext_proba >= 0.5).astype(int),
            }).to_csv(out_path, index=False)
            msg = f"\nExternal test ({ext_path}): predictions saved to {out_path}\n"
            print(msg)
            report += msg

    row = {"run": run, "data": config["data"]["path"], "model": model_type, "tuned": tuning_enabled,
           "encoder": config["preprocessing"]["encoder"], "scaler": config["preprocessing"]["scaler"],
           "params": str(config["model"].get("params")), "tuned_params": str(study.best_params) if tuning_enabled else "",
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor, "imputation": config["preprocessing"]["imputation"]["numeric_strategy"], "anomaly": anomaly_method,
           **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)}}
    runs = save_scores(config.get("output", {}).get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)]
    board = (same.sort_values("mean", ascending=False)
             [["run", "model", "tuned", "encoder", "scaler", "mean", "std", "untuned", "floor", "imputation","anomaly"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (runs on the same data and metric; best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    shutil.rmtree(cache_dir, ignore_errors=True)
    path = save_run(config.get("output", {}).get("results_dir", "results"), run, config, report)
    print(f"\n{refit}\nFull report (per-fold tables, tuning, confusion matrix, fairness): {path}")

    runs = pd.read_csv(config["output"].get("scoreboard", "results/runs.csv"))
    folds = [c for c in runs.columns if c.startswith("fold_")]
    if len(runs) >= 2 and len(folds) > 0:
        print(corrected_paired_test(runs.iloc[-2][folds], runs.iloc[-1][folds], test_train_ratio=1 / 4))
    
    # The final fitted pipeline: what predict.py loads to predict new data.
    model_path = config.get("output", {}).get("model_path", "models/model.joblib")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    pipeline.set_params(memory=None)                # the cache folder was deleted; the saved model doesn't need it
    joblib.dump(pipeline, model_path)


if __name__ == "__main__":
    main()