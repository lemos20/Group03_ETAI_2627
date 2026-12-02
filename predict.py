import joblib
import argparse
import pandas as pd
import yaml

from src.preprocessing import clean_dataset, split_features_target

def predict(df: pd.DataFrame, pipeline, config: dict) -> pd.DataFrame:
    """Return id and prediction using the decision rule saved in the fitted model."""
    clean = clean_dataset(df, config["diagnostics"], config["data"])
    X, _, _ = split_features_target(clean, config["data"], config["preprocessing"].get("mnar_indicator_sources", []))
    return pd.DataFrame({"id": df[config["diagnostics"]["id_column"]],
                         "pred": pipeline.predict(X)})

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict a CSV with the model saved by main.py.")
    parser.add_argument("input", help="CSV with the same columns as the training data (no target needed)")
    parser.add_argument("output", nargs="?", default="predictions.csv", help="where to write the predictions")
    args = parser.parse_args()
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    pipeline = joblib.load(config["output"]["model_path"])
    predictions = predict(pd.read_csv(args.input), pipeline, config)
    predictions.to_csv(args.output, index=False)
    print(f"{len(predictions)} rows predicted -> {args.output}")