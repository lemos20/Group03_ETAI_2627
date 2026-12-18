from copy import deepcopy
from pathlib import Path
import warnings

import numpy as np
import joblib
import argparse
import pandas as pd
import yaml

from src.preprocessing import prepare_external_data, build_submission
from src.data import load_data
from src.regression_preprocessing import add_regression_spend_features, merge_regression_preprocessing

def load_model_artifact(model_path: str):
    """Load either a packed artifact dict or a raw sklearn pipeline (backward compatible)."""
    loaded = joblib.load(model_path)
    if isinstance(loaded, dict) and "pipeline" in loaded:
        return loaded["pipeline"], loaded.get("decision_threshold", 0.5), loaded
    return loaded, getattr(loaded, "decision_threshold", 0.5), {}

def prediction_config(artifact, fallback_config, task):
    """Prefer the training configuration; allow legacy joblib files with a warning."""
    saved_config = artifact.get("config")
    if saved_config is None:
        warnings.warn(
            f"{task}: legacy artifact without training configuration; "
            "using the supplied YAML. Retrain to save configuration.",
            UserWarning,
        )
        return fallback_config
    return saved_config


def predict(df: pd.DataFrame, pipeline, config: dict, threshold: float | None = None) -> pd.DataFrame:
    """Returns the ID, the probability of a repeat purchase and the decision for every row of `df`.

    Raw purchases are prepared without historical reconstruction; no row is dropped.
    """
    X, _, _ = prepare_external_data(df, config)
    probability = pipeline.predict_proba(X)[:, 1]
    if threshold is None:
        prediction = pipeline.predict(X)
    else:
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")
        prediction = (probability >= threshold).astype(int)
    output = build_submission(df, prediction, config)
    output.insert(1, "probability", probability)
    return output

def predict_combined(df, classifier, regressor, config, threshold=None,
                     regression_config=None):
    """Predict repeat purchases and conditional spend without refitting either model."""
    reg_config = deepcopy(regression_config if regression_config is not None else config)
    for key in ("target", "date_column", "prediction_horizon_days"):
        if config["data"][key] != reg_config["data"][key]:
            raise ValueError(f"Classification and regression configurations disagree on data.{key}.")
    if config["diagnostics"]["id_column"] != reg_config["diagnostics"]["id_column"]:
        raise ValueError("Classification and regression must use the same ID column.")

    output = predict(df, classifier, config, threshold)
    reg_config["preprocessing"] = merge_regression_preprocessing(reg_config)
    positive = output[config["data"]["target"]].to_numpy() == 1
    spend = np.zeros(len(df), dtype=float)
    if positive.any():
        X_reg, _, _ = prepare_external_data(
            df, reg_config, feature_builder=add_regression_spend_features,
        )
        X_reg = X_reg.drop(columns=["repeat_purchase_90d", "spend_next_90d"], errors="ignore")
        values = np.asarray(regressor.predict(X_reg.iloc[positive]), dtype=float)
        if values.shape != (int(positive.sum()),) or not np.isfinite(values).all():
            raise ValueError("Expected one finite spend prediction per predicted returner.")
        spend[positive] = (
            np.maximum(values, 0.0)
            if reg_config["regression"].get("nonnegative_predictions", True)
            else values
        )
    output[reg_config["regression"]["target"]] = spend
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict repeat purchases and conditional spend from a CSV.")
    parser.add_argument("input", help="CSV with the same columns as the training data (no target needed)")
    parser.add_argument("output", nargs="?", default="predictions.csv", help="where to write the predictions")
    parser.add_argument("--config", default="config.yaml", help="model paths and fallback config for legacy artifacts")
    parser.add_argument("--threshold", type=float, default=None, help="probability above which a repeat purchase is predicted")
    parser.add_argument("--submission", help="optional: also write the two-column Kaggle file (ID, repeat_purchase_90d)")
    parser.add_argument("--regression-output", type=Path,
                        help="also write ID, repeat decision and spend for predicted returners only")
    parser.add_argument("--classification-only", action="store_true", help="skip regression (legacy classification output)")
    parser.add_argument("--regression-config", help="optional regression model path and legacy fallback config")
    args = parser.parse_args()
    if args.regression_output:
        if args.classification_only:
            parser.error("--regression-output requires regression predictions")
        if args.regression_output.resolve() in {
            Path(p).resolve() for p in (args.input, args.output, args.submission) if p
        }:
            parser.error("--regression-output must use a separate CSV path")

    with open(args.config, encoding="utf-8") as f:
        requested_config = yaml.safe_load(f)

    pipeline, _, meta = load_model_artifact(requested_config["output"]["model_path"])
    config = prediction_config(meta, requested_config, "Classification")

    if args.threshold is not None:
        decision = f"threshold={args.threshold:.4f} [CLI override]"
    else:
        model_threshold = getattr(pipeline, "decision_threshold", None)
        rule = f"threshold={model_threshold:.4f}" if model_threshold is not None else "native decision rule"
        decision = f"{rule} [saved model (run={meta.get('run', 'legacy')})]"

    df = load_data(args.input)
    if args.classification_only:
        predictions = predict(df, pipeline, config, args.threshold)
    else:
        requested_reg_config = requested_config
        if args.regression_config:
            with open(args.regression_config, encoding="utf-8") as f:
                requested_reg_config = yaml.safe_load(f)
        regressor, _, reg_meta = load_model_artifact(
            requested_reg_config["regression"]["output"]["model_path"]
        )
        reg_config = prediction_config(reg_meta, requested_reg_config, "Regression")
        predictions = predict_combined(
            df, pipeline, regressor, config, args.threshold, reg_config
        )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    if args.submission:
        Path(args.submission).parent.mkdir(parents=True, exist_ok=True)
        predictions[[config["diagnostics"]["id_column"], config["data"]["target"]]].to_csv(args.submission, index=False)
    if args.regression_output:
        target = config["data"]["target"]
        columns = [config["diagnostics"]["id_column"], target, reg_config["regression"]["target"]]
        returners = predictions.loc[predictions[target].eq(1), columns]
        args.regression_output.parent.mkdir(parents=True, exist_ok=True)
        returners.to_csv(args.regression_output, index=False)
        print(f"{len(returners)} predicted returners -> {args.regression_output}")
    print(f"{len(predictions)} rows predicted using {decision} -> {args.output}")
