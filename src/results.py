"""Saving each run's report to disk."""
import os
from datetime import datetime
import pandas as pd


def save_run(results_dir: str, run: str, config: dict, report_text: str) -> str:
    """
    Writes the run's settings and full report to `results_dir/run_<run>.txt` (the folder is
    created if needed) and returns the path.
    """
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"run_{run}.txt")

    cv = config["cv"]
    tuning = config.get("tuning", {})
    tuning_line = (f"Optuna, {tuning['n_trials']} trials x {tuning['n_splits']} folds, nested CV  "
                   f"random_state={tuning['random_state']}" if tuning.get("enabled") else "off")
    selection = config.get("feature_selection") or {}
    selection_line = (f"VoteSelector, min_votes={selection.get('min_votes', 2)} (before tuning)"
                      if selection.get("enabled") else "off")
    evaluation = config.get("evaluation", {}).get("method", "cv")
    split = config["test_set"]
    if split["method"] == "temporal":
        split_line = (f"Temporal holdout: [{split['validation_start']}, {split['validation_end']}) "
                      f"gap_days={cv['gap_days']}")
    else:
        split_line = (f"Stratified holdout: size={split['size']} "
                      f"random_state={split['random_state']}")
    split_line += " (evaluated)" if evaluation == "holdout" else " (not evaluated)"
    cv_line = ("Holdout only; no cross-validation or tuning" if evaluation == "holdout" else
               f"CV: {cv['n_splits']} {cv['method']} folds  "
               f"gap_days={cv.get('gap_days')}  shuffle={cv.get('shuffle', True)}")
    header = (
        f"Run: {run}\n"
        f"Model: {config['model']['type']}  params={config['model'].get('params')}\n"
        f"Preprocessing: encoder={config['preprocessing']['encoder']}  "
        f"scaler={config['preprocessing']['scaler']}\n"
        f"{cv_line}\n"
        f"Cleaning: {config.get('cleaning', {})}\n"
        f"Metrics: {cv['metrics']}  selection metric: {cv['selection_metric']}\n"
        f"Feature selection: {selection_line}\n"
        f"Tuning: {'off (holdout mode)' if evaluation == 'holdout' else tuning_line}\n"
        f"{split_line}\n"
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