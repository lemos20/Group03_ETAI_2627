"""Predict label-free transactions with the same cleaning as training."""
import argparse
import os

import joblib
import pandas as pd
import yaml

from src.cleaning import configure_cleaning, apply_cleaning
from src.preprocessing import clean_dataset, drop_duplicate_rows, split_features_target


def prepare_prediction_features(df, config, history=None):
    """Keep every prediction row; use only strictly earlier purchases for repairs."""
    config = configure_cleaning(config)
    clean = clean_dataset(df, config["diagnostics"], config["data"]).reset_index(drop=True)
    if (config.get("cleaning") or {}).get("enabled", False):
        if history is not None:
            history = clean_dataset(history, config["diagnostics"], config["data"])
            id_column = config["diagnostics"]["id_column"]
            history = drop_duplicate_rows(history, id_column)
            history = history.loc[~history[id_column].isin(clean[id_column])]
            combined = pd.concat([history, clean], ignore_index=True)
            combined, _ = apply_cleaning(combined, config)
            clean = combined.iloc[len(history):].reset_index(drop=True)
        else:
            clean, _ = apply_cleaning(clean, config)
    return split_features_target(
        clean, config["data"], config["preprocessing"].get("mnar_indicator_sources", [])
    )


def predict(df, pipeline, config, history=None):
    if history is None and (config.get("cleaning") or {}).get("enabled", False):
        history = pd.read_csv(config["data"]["path"])
    X, _, _ = prepare_prediction_features(df, config, history)
    return pd.DataFrame({
        "id": df[config["diagnostics"]["id_column"]].to_numpy(),
        "pred": pipeline.predict(X),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict a CSV with the model saved by main.py.")
    parser.add_argument("input", help="CSV to predict")
    parser.add_argument("output", nargs="?", default=None, help="Submission CSV path")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    pipeline = joblib.load(config["output"]["model_path"])
    predictions = predict(pd.read_csv(args.input), pipeline, config)
    output = args.output or config.get("testing", {}).get("predictions_output", "predictions.csv")
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    predictions.to_csv(output, index=False)
    print(f"{len(predictions)} rows predicted -> {output}")
