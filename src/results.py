"""Run reports, scoreboard persistence and cleaning audit formatting."""
import os
from ast import literal_eval
from pathlib import Path
from textwrap import fill
import pandas as pd
import yaml


CONFIGURATION_HEADING = "\n\n" + "=" * 70 + "\nEffective configuration (YAML):\n\n"


def append_run_section(path, text):
    """Add report-only details before the saved YAML footer."""
    path = Path(path)
    body = path.read_text(encoding="utf-8")
    report, separator, settings = body.rpartition(CONFIGURATION_HEADING)
    if separator:
        body = report + "\n\n" + text.strip("\n") + separator + settings
    else:
        body += "\n\n" + text.strip("\n") + "\n"
    path.write_text(body, encoding="utf-8")


def format_classifier_selection(pipeline):
    """Report fitted selector votes without refitting or changing its support."""
    selector = pipeline.named_steps.get("select")
    if selector is None:
        return "Final feature selection: disabled."
    names = pipeline.named_steps["prep"].get_feature_names_out()
    anomaly = pipeline.named_steps.get("anomaly")
    if anomaly is not None:
        names = anomaly.get_feature_names_out(names)
    table = pd.DataFrame({
        "feature": names, "votes": selector.votes_, "kept": selector.get_support(),
    })
    return ("Final feature selection:\n" + table.to_string(index=False)
            + f"\nFinal selector fallback: {selector.fallback_used_}")


def save_run(results_dir: str, run: str, config: dict, report_text: str) -> str:
    """
    Writes the run's settings, full report and effective YAML configuration to
    `results_dir/run_<run>.txt` (creating the folder if needed) and returns the path.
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

    settings = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)

    with open(path, "w", encoding="utf-8") as f:
        f.write(
            header
            + report_text
            + CONFIGURATION_HEADING
            + settings
        )
    return path

def save_scores(path: str, row: dict) -> pd.DataFrame:
    """Appends one run to the CSV at `path` (created if needed) and returns all runs."""
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs.to_csv(path, index=False)
    return runs


def save_and_report_scores(path: str, row: dict):
    """Save a run, print its comparable scoreboard, and return comparison/report data."""
    selection_metric = row["metric"]
    cv_signature = row["cv_signature"]
    run = row["run"]
    runs = save_scores(path, row)
    runs["n_features"] = runs["n_features"].astype("Int64")
    runs["min_votes"] = runs["min_votes"].astype("Int64")
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)
                & (runs["cv_signature"] == cv_signature)]
    board = (same.sort_values("mean", ascending=False)
             [["run", "model", "tuned", "decision_threshold", "feature_selection", "min_votes", "n_features", "encoder", "scaler", "mean", "std", "untuned", "floor", "imputation","anomaly"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    # Keep the complete scoreboard on disk; show only the most useful comparison columns.
    ranked = same.sort_values("mean", ascending=False).copy()
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    ranked["current"] = ranked["run"].astype(str).eq(run).map({True: "*", False: ""})
    compact = ranked.head(10)
    if not compact["current"].eq("*").any():
        compact = pd.concat([compact, ranked[ranked["current"].eq("*")]])
    compact = compact[["rank", "current", "model", "mean", "std", "decision_threshold",
                       "tuned", "feature_selection", "n_features", "encoder"]].rename(columns={
        "current": "", "mean": selection_metric, "decision_threshold": "thr",
        "feature_selection": "FS", "n_features": "n_feat"})
    print(f"\nScoreboard | Top {min(10, len(ranked))} of {len(ranked)} comparable runs | * current run")
    print(compact.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Best comparable run
    best_report = "Best comparable run: no valid scores available."
    valid_ranked = ranked.dropna(subset=["mean"])
    if not valid_ranked.empty:
        best = valid_ranked.iloc[0]
        current = " | current" if str(best["run"]) == run else ""
        best_lines = [
            f"Best run: {best['run']} | {best['model']} | "
            f"{selection_metric.upper()} {best['mean']:.3f} ± {best['std']:.3f}{current}"
        ]
        details = []
        for label, key in (("Thr", "decision_threshold"), ("Tuned", "tuned"),
                           ("FS", "feature_selection"), ("Votes", "min_votes"),
                           ("Features", "n_features"), ("Encoder", "encoder"),
                           ("Scaler", "scaler"), ("Imputation", "imputation"),
                           ("Anomaly", "anomaly")):
            value = best.get(key)
            if not pd.isna(value):
                details.append(f"{label}: {value}")
        if details:
            best_lines.append(fill(" | ".join(details), width=110,
                                   initial_indent="  ", subsequent_indent="  "))

        # Show the historical configured parameters and Optuna overrides inline.
        for label, key in (("Encoder overrides", "encoder_overrides"),
                           ("Params", "params"), ("Optuna overrides", "tuned_params")):
            stored = best.get(key)
            if pd.isna(stored) or not str(stored).strip():
                if key == "params":
                    best_lines.append("  Params: not recorded")
                continue
            try:
                params = literal_eval(str(stored))
            except (ValueError, SyntaxError):
                params = None
            if isinstance(params, dict):
                if not params and key in ("tuned_params", "encoder_overrides"):
                    continue
                text = ", ".join(f"{name}={value!r}" for name, value in params.items()) or "(none configured)"
            else:
                text = str(stored)
            best_lines.append(fill(f"{label}: {text}", width=110,
                                   initial_indent="  ", subsequent_indent="    ",
                                   break_long_words=False, break_on_hyphens=False))
        best_report = "\n".join(best_lines)
    return same, board, best_report


def format_cleaning_report(df_repaired) -> str:
    """Format the cleaning audit stored in the repaired dataframe attributes."""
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

    return "\n\n" + "\n\n".join(cleaning_sections) + "\n" if cleaning_sections else ""