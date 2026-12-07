import joblib
import argparse
import pandas as pd
import yaml

from src.preprocessing import clean_dataset, split_features_target
from src.data import clean_data, load_data

def predict(df: pd.DataFrame, pipeline, history: pd.DataFrame, config: dict, threshold: float = 0.5) -> pd.DataFrame:
    """Returns the ID, the probability of a repeat purchase and the decision for every row of `df`.

    `df` holds raw purchases (no target needed, no row is ever dropped). The earlier purchases of each
    customer come only from `history`, the table saved from the training data, never from other rows of `df`.
    """
    repaired = clean_data(df, history, config.get("cleaning"))
    clean = clean_dataset(repaired, config["diagnostics"], config["data"])
    X, _, _ = split_features_target(clean, config["data"], config["preprocessing"].get("mnar_indicator_sources", []))
    probability = pipeline.predict_proba(X)[:, 1]
    id_column = config["diagnostics"]["id_column"]
    ids = df[id_column] if id_column in df.columns else pd.Series(range(len(df)), index=df.index)
    return pd.DataFrame({"ID": ids, "probability": probability,
                         "repeat_purchase_90d": (probability >= threshold).astype(int)})

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict a CSV with the model saved by main.py.")
    parser.add_argument("input", help="CSV with the same columns as the training data (no target needed)")
    parser.add_argument("output", nargs="?", default="predictions.csv", help="where to write the predictions")
    parser.add_argument("--config", default="config.yaml", help="the configuration used to train the model")
    parser.add_argument("--threshold", type=float, default=0.5, help="probability above which a repeat purchase is predicted")
    parser.add_argument("--submission", help="optional: also write the two-column Kaggle file (ID, repeat_purchase_90d)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    pipeline = joblib.load(config["output"]["model_path"])
    history = joblib.load(config["output"]["history_path"])
    predictions = predict(load_data(args.input), pipeline, history, config, args.threshold)
    predictions.to_csv(args.output, index=False)
    if args.submission:
        predictions[["ID", "repeat_purchase_90d"]].to_csv(args.submission, index=False)
    print(f"{len(predictions)} rows predicted -> {args.output}")
