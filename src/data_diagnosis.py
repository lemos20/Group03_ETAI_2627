"""
Descriptive diagnostics on the development data. Nothing here fits a model, changes a row or
chooses a split: it only describes dates, repeated customers and missing values.
"""
import pandas as pd

from src.data import DATE_COLUMN


def temporal_diagnostics(frame: pd.DataFrame) -> dict:
    """Describe dates and repeated customers before choosing a CV strategy."""
    required = {"customer_id", DATE_COLUMN}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"Temporal diagnostics require: {sorted(missing)}")
    dates = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
    counts = frame["customer_id"].value_counts(dropna=True)
    return {
        "n_rows": int(len(frame)),
        "n_customers": int(frame["customer_id"].nunique(dropna=True)),
        "customers_with_multiple_rows": int((counts > 1).sum()),
        "rows_with_repeated_customers": int(counts[counts > 1].sum()),
        "missing_or_invalid_purchase_dates": int(dates.isna().sum()),
        "earliest_purchase_date": str(dates.min().date()) if dates.notna().any() else None,
        "latest_purchase_date": str(dates.max().date()) if dates.notna().any() else None,
    }


def missingness_summary(X: pd.DataFrame, preprocessing_config: dict) -> pd.DataFrame:
    """Report missingness in the exact raw features passed to the preprocessor."""
    numerical = list(preprocessing_config["numeric_features"])
    categorical = list(preprocessing_config["categorical_features"])
    features = numerical + categorical
    if len(set(features)) != len(features):
        raise ValueError("Numeric and categorical feature lists overlap")
    missing = sorted(set(features) - set(X.columns))
    if missing:
        raise KeyError(f"Configured predictor columns not found: {missing}")
    summary = pd.DataFrame({
        "feature": features,
        "type": ["numeric"] * len(numerical) + ["categorical"] * len(categorical),
    })
    counts = X[features].isna().sum()
    summary["missing_count"] = [int(counts[f]) for f in features]
    summary["missing_pct"] = (
        summary["missing_count"] / len(X) * 100
        if len(X) else 0.0
    )
    return summary.sort_values(
        ["missing_count", "feature"], ascending=[False, True]
    ).reset_index(drop=True)


# Historical features that are structurally absent for a first (or second) purchase.
HISTORICAL_FEATURES = (
    "days_since_previous_purchase", "prior_mean_gap_days",
    "prior_std_gap_days", "prior_mean_purchase_value",
    "prior_std_purchase_value", "prior_min_purchase_value",
    "prior_max_purchase_value",
)


def print_missingness_report(X: pd.DataFrame, preprocessing_config: dict, audit: pd.DataFrame) -> pd.DataFrame:
    """
    Prints the development-only missing-value picture and returns `missingness_summary`:
    features with missing values, the spend_365d and historical-feature repairs made by
    cleaning (`audit`), and, for the historical features, whether the gap is structural
    (no earlier purchase to learn from) or a real hole.
    """
    summary = missingness_summary(X, preprocessing_config)
    with_missing = summary.loc[summary["missing_count"] > 0]
    print(f"Development observations: {len(X)}; features: {len(summary)}")
    print("Features with missing values:", len(with_missing))
    print("spend_365d reconstruction audit:", audit["status"].value_counts().to_dict())

    historical_audit = audit.attrs.get("historical_features")
    if historical_audit is not None and not historical_audit.empty:
        repaired = historical_audit.loc[
            historical_audit["action"].isin(["reconstructed", "corrected"])
        ]
        if not repaired.empty:
            count = repaired.groupby(["feature", "action"]).size().unstack(fill_value=0)
            print("Additional historical feature repairs (development only):")
            print(count.to_string())
        skipped = historical_audit.loc[historical_audit["action"] == "skipped"]
        if len(skipped):
            print("Historical reconstructions skipped as invalid:", len(skipped))

    if len(with_missing):
        print(with_missing.to_string(index=False, formatters={
            "missing_pct": lambda v: f"{v:.2f}%"
        }))
    else:
        print("No missing values in configured predictors.")

    # Structural absence: a first purchase has no previous gap/maximum;
    # a single prior purchase has no prior mean gap.
    if "prior_purchase_count" in X.columns:
        n = pd.to_numeric(X["prior_purchase_count"], errors="coerce")
        structural = []
        for feature in HISTORICAL_FEATURES:
            if feature not in X.columns:
                continue
            absent = X[feature].isna()
            if not absent.any():
                continue
            structural.append({
                "feature": feature,
                "no_prior_purchases": int((absent & n.eq(0)).sum()),
                "one_prior_purchase": int((absent & n.eq(1)).sum()),
                "two_or_more_prior_purchases": int((absent & n.ge(2)).sum()),
                "unknown_purchase_count": int((absent & n.isna()).sum()),
            })
        if structural:
            print("Missing historical features by number of earlier purchases:")
            print(pd.DataFrame(structural).to_string(index=False))
    return summary