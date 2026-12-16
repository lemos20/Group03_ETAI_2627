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
    selection_line = (f"VoteSelector, min_votes={selection.get('min_votes', 2)} (initial setting; final value in report)"
                      if selection.get("enabled") else "off")
    test_set = config.get("test_set") or {}
    if test_set.get("enabled", True):
        test_line = (
            f"Locked temporal test set: [{test_set['validation_start']}, "
            f"{test_set['validation_end']})  gap_days={cv['gap_days']}"
        )
    else:
        test_line = (f"Internal holdout: disabled; final training cutoff: "
                     f"{config['data']['final_training_cutoff']}")
    cv_line = (f"CV: {cv['n_splits']} {cv['method']} folds"
               f"  gap_days={cv['gap_days']}  validation_days={cv['validation_days']}")
    if cv["method"] == "sliding_window":
        cv_line += f"  train_size={cv['train_size']}"

    header = (
        f"Run: {run}\n"
        f"Model: {config['model']['type']}  params={config['model'].get('params')}\n"
        f"Initial decision threshold: {config['model'].get('decision_threshold', 'native/default')}\n"
        f"Preprocessing: encoder={config['preprocessing']['encoder']}  "
        f"scaler={config['preprocessing']['scaler']}\n"
        f"Encoder overrides: {config['preprocessing'].get('encoder_overrides') or {}}\n"
        f"{cv_line}\n"
        f"Metrics: {cv['metrics']}  selection metric: {cv['selection_metric']}\n"
        f"Feature selection: {selection_line}\n"
        f"Tuning: {tuning_line}\n"
        f"{test_line}\n"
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