import joblib
import argparse
import pandas as pd
import yaml

from src.preprocessing import clean_dataset, split_features_target, add_engineered_features
from src.data import clean_data, load_data
from src.customer_enrichment import enrich_with_customers

def load_model_artifact(model_path: str):
    """Load either a packed artifact dict or a raw sklearn pipeline (backward compatible)."""
    loaded = joblib.load(model_path)
    if isinstance(loaded, dict) and "pipeline" in loaded:
        return loaded["pipeline"], loaded.get("decision_threshold", 0.5), loaded
    return loaded, getattr(loaded, "decision_threshold", 0.5), {}

def predict(df: pd.DataFrame, pipeline, history: pd.DataFrame, config: dict, threshold: float = 0.5) -> pd.DataFrame:
    """Returns the ID, the probability of a repeat purchase and the decision for every row of `df`.

    `df` holds raw purchases (no target needed, no row is ever dropped). The earlier purchases of each
    customer come only from `history`, the table saved from the training data, never from other rows of `df`.
    """
    repaired = clean_data(df, history, config.get("cleaning"))
    clean = clean_dataset(repaired, config["diagnostics"], config["data"])
    clean = enrich_with_customers(clean,customers_path=config["data"].get("customers_path"),date_col=config["data"]["date_column"],)
    clean = add_engineered_features(clean, date_col=config["data"]["date_column"])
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
    parser.add_argument("--threshold", type=float, default=None, help="probability above which a repeat purchase is predicted")
    parser.add_argument("--submission", help="optional: also write the two-column Kaggle file (ID, repeat_purchase_90d)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    pipeline, saved_threshold, meta = load_model_artifact(config["output"]["model_path"])
    history = joblib.load(config["output"]["history_path"])

    threshold = args.threshold if args.threshold is not None else saved_threshold
    source = "CLI override" if args.threshold is not None else f"saved artifact (run={meta.get('run', 'legacy')})"

    predictions = predict(load_data(args.input), pipeline, history, config, threshold)
    predictions.to_csv(args.output, index=False)
    if args.submission:
        predictions[["ID", "repeat_purchase_90d"]].to_csv(args.submission, index=False)
    print(f"{len(predictions)} rows predicted using threshold={threshold:.4f} [{source}] -> {args.output}")