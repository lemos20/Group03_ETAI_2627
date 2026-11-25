"""Saving each run's report and scoreboard row to disk."""
import os

import pandas as pd


def save_run(results_dir: str, run: str, config: dict, report_text: str, command: str = "") -> str:
    """
    Writes the run's settings and full report to `results_dir/run_<run>.txt` (the folder is
    created if needed) and returns the path.
    """
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"run_{run}.txt")

    clf = config["classification"]
    holdout = clf["holdout"]
    windows = clf.get("temporal_cv", {}).get("windows", [])
    preprocessing = config.get("preprocessing", {})
    imputation = preprocessing.get("imputation", {})
    tuning = config.get("tuning", {})
    header = (
        f"Run: {run}   command: {command}\n"
        f"Target: {clf['target']}   models: {list(clf.get('baselines', {}))}\n"
        f"Preprocessing: scaler={preprocessing.get('scaler', 'robust')}  "
        f"numeric imputation={imputation.get('numeric_strategy', 'median')}  "
        f"categorical imputation={imputation.get('categorical_strategy', 'most_frequent')}\n"
        f"Temporal CV: {len(windows)} expanding windows, "
        f"{holdout.get('horizon_days', 90)}-day label gap\n"
        f"Tuning: {tuning.get('n_trials', '-')} trials, {tuning.get('n_inner_folds', '-')} inner folds, "
        f"metric={tuning.get('selection_metric', 'roc_auc')}, random_state={tuning.get('random_state')}\n"
        f"Reserved holdout: [{holdout['validation_start']}, {holdout['validation_end']})\n"
        + "=" * 60 + "\n\n"
    )

    with open(path, "w") as f:
        f.write(header + report_text)
    return path


def save_scores(path: str, row: dict) -> pd.DataFrame:
    """Appends one run to the CSV at `path` (created if needed) and returns all runs."""
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs.to_csv(path, index=False)
    return runs