"""Save one scoreboard and one text report per regression run."""

from pathlib import Path

import joblib
import yaml

from src.results import save_scores as append_regression_scoreboard
from src.regression_tuning import natural_regression_score


def _regression_output_path(path):
    """Create the destination parent and return its Path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    return path


def save_regression_table(path, table, *, index=False):
    """Save a requested batch-prediction table."""
    table.to_csv(
        _regression_output_path(path),
        index=index,
    )


def save_regression_pipeline(path, pipeline):
    """Save the latest fitted regression pipeline."""
    joblib.dump(
        pipeline,
        _regression_output_path(path),
    )


def save_regression_run(results_dir, run, config, report_text):
    """Save run details and the effective configuration in one text file."""
    path = _regression_output_path(
        Path(results_dir) / f"run_{run}.txt"
    )

    reg = config["regression"]

    header = (
        f"Run: {run}\n"
        "Task: conditional spend regression\n"
        f"Model: {reg['model']['type']}\n"
        f"Selection metric: {reg.get('selection_metric', 'mae')}\n"
        "MAE/RMSE: lower is better; R2: higher is better.\n"
        + "=" * 70
        + "\n\n"
    )

    settings = yaml.safe_dump(
        config,
        sort_keys=False,
        allow_unicode=True,
    )

    path.write_text(
        header
        + report_text
        + "\n\n"
        + "=" * 70
        + "\nEffective configuration (YAML):\n\n"
        + settings,
        encoding="utf-8",
    )

    return path


def format_trial_scores(study, metric):
    """Format shared Optuna trial scores with natural metric signs."""
    trials = study.trials_dataframe(
        attrs=("number", "value", "params", "user_attrs")
    )

    trials = trials.rename(
        columns={
            "number": "trial",
            "value": metric,
        }
    )

    if metric in trials.columns:
        trials[metric] = trials[metric].map(
            lambda value: natural_regression_score(value, metric)
        )

    return trials.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}",
    )