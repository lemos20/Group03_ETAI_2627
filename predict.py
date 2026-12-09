import joblib
import argparse
import pandas as pd
import yaml

from src.preprocessing import prepare_external_data
from src.data import load_data

def load_model_artifact(model_path: str):
    """Load either a packed artifact dict or a raw sklearn pipeline (backward compatible)."""
    loaded = joblib.load(model_path)
    if isinstance(loaded, dict) and "pipeline" in loaded:
        return loaded["pipeline"], loaded.get("decision_threshold", 0.5), loaded
    return loaded, getattr(loaded, "decision_threshold", 0.5), {}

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
    id_column = config["diagnostics"]["id_column"]
    ids = df[id_column] if id_column in df.columns else pd.Series(range(len(df)), index=df.index)
    return pd.DataFrame({"ID": ids, "probability": probability,
                         "repeat_purchase_90d": prediction})

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict a CSV with the model saved by main.py.")
    parser.add_argument("input", help="CSV with the same columns as the training data (no target needed)")
    parser.add_argument("output", nargs="?", default="predictions.csv", help="where to write the predictions")
    parser.add_argument("--config", default="config.yaml", help="the configuration used to train the model")
    parser.add_argument("--threshold", type=float, default=None, help="probability above which a repeat purchase is predicted")
    parser.add_argument("--submission", help="optional: also write the two-column Kaggle file (ID, repeat_purchase_90d)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    pipeline, _, meta = load_model_artifact(config["output"]["model_path"])

    if args.threshold is not None:
        decision = f"threshold={args.threshold:.4f} [CLI override]"
    else:
        model_threshold = getattr(pipeline, "decision_threshold", None)
        rule = f"threshold={model_threshold:.4f}" if model_threshold is not None else "native decision rule"
        decision = f"{rule} [saved model (run={meta.get('run', 'legacy')})]"

    predictions = predict(load_data(args.input), pipeline, config, args.threshold)
    predictions.to_csv(args.output, index=False)
    if args.submission:
        predictions[["ID", "repeat_purchase_90d"]].to_csv(args.submission, index=False)
    print(f"{len(predictions)} rows predicted using {decision} -> {args.output}")