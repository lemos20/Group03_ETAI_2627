"""Cleaning, past-only history reconstruction and the leak-safe preprocessor.

Everything here is unfitted or learns nothing from the rows it cleans, except
`build_preprocessor`, whose transformers are fit only inside each training fold's Pipeline.
"""
from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (enables IterativeImputer)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler


# Model-based numeric imputers, chosen with imputation.numeric_strategy. Their options come from
# the same `imputation` block (n_neighbors, max_iter, n_estimators); random_state from
# preprocessing.random_state. Anything else (median, mean, most_frequent, constant) goes to
# SimpleImputer.
_MODEL_BASED_IMPUTERS = {
    "knn": lambda opts, seed: KNNImputer(
        n_neighbors=opts.get("n_neighbors", 5), keep_empty_features=True,
        add_indicator=bool(opts.get("numeric_add_indicator", False))),
    "iterative": lambda opts, seed: IterativeImputer(
        max_iter=opts.get("max_iter", 10), random_state=seed, keep_empty_features=True,
        add_indicator=bool(opts.get("numeric_add_indicator", False))),
    "random_forest": lambda opts, seed: IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=opts.get("n_estimators", 50), min_samples_leaf=5,
                                        random_state=seed, n_jobs=-1),
        max_iter=opts.get("max_iter", 10), random_state=seed, keep_empty_features=True,
        add_indicator=bool(opts.get("numeric_add_indicator", False))),
}


def add_missingness_indicators(X: pd.DataFrame, mnar_indicator_sources: list) -> pd.DataFrame:
    """
    Adds a `<col>_was_missing` flag (0/1) for each listed column, computed before any
    imputation. Row-wise, so it learns nothing from the data. `build_preprocessor` passes the
    flags through to the model.
    """
    out = X.copy()
    missing = [c for c in mnar_indicator_sources if c not in out.columns]
    if missing:
        raise KeyError(f"mnar_indicator_sources not found in the features: {missing}")
    for col in mnar_indicator_sources:
        out[f"{col}_was_missing"] = out[col].isna().astype(int)
    return out


def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """
    Fit this transformer only within each training fold's model Pipeline.

    Reads from `preprocessing_config`: numeric_features, categorical_features, encoder
    (onehot only), scaler (none | standard | robust), imputation (numeric_strategy,
    categorical_strategy, categorical_fill_value, numeric_add_indicator and, for the
    model-based imputers, n_neighbors / max_iter / n_estimators), random_state and
    mnar_indicator_sources (the `<col>_was_missing` flags made by `add_missingness_indicators`).
    """
    num = list(preprocessing_config["numeric_features"])
    cat = list(preprocessing_config["categorical_features"])
    if not num or not cat or len(set(num + cat)) != len(num + cat):
        raise ValueError("Numeric and categorical feature lists must be nonempty and disjoint")
    forbidden = {"ID", "customer_id", "purchase_date", "repeat_purchase_90d", "spend_next_90d"}
    if forbidden.intersection(num + cat):
        raise ValueError("Identifiers, dates and target columns cannot be predictors")
    if preprocessing_config.get("encoder", "onehot") != "onehot":
        raise ValueError("Baseline only supports onehot encoding")
    scalers = {"none": "passthrough", "standard": StandardScaler, "robust": RobustScaler}
    scaler_name = preprocessing_config.get("scaler", "robust")
    if scaler_name not in scalers:
        raise ValueError(f"Unknown scaler: {scaler_name}")
    scaler_class = scalers[scaler_name]
    scaler = scaler_class() if callable(scaler_class) else scaler_class
    opts = preprocessing_config.get("imputation", {})
    seed = preprocessing_config.get("random_state")
    strategy = opts.get("numeric_strategy", "median")
    if strategy in _MODEL_BASED_IMPUTERS:
        # These imputers compare columns with each other, so scale first (scalers ignore NaN when fitting).
        numeric = Pipeline([
            ("scale", scaler),
            ("impute", _MODEL_BASED_IMPUTERS[strategy](opts, seed)),
        ])
    else:
        numeric = Pipeline([
            ("impute", SimpleImputer(strategy=strategy, keep_empty_features=True, add_indicator=bool(opts.get("numeric_add_indicator", False)))),
            ("scale", scaler),
        ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy=opts.get("categorical_strategy", "most_frequent"), fill_value=opts.get("categorical_fill_value", "Missing"), keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = [("numeric", numeric, num), ("categorical", categorical, cat)]
    indicators = [f"{c}_was_missing" for c in preprocessing_config.get("mnar_indicator_sources", [])]
    if indicators:
        transformers.append(("indicators", "passthrough", indicators))
    return ColumnTransformer(transformers, remainder="drop")


# --- Cleaning and auditable past-only historical reconstruction ---


def clean_transactions(frame: pd.DataFrame, *, drop_empty_rows: bool = True) -> pd.DataFrame:
    """Clean a copy; use drop_empty_rows=False for row-preserving inference.

    Default retains previous training behavior (drop rows with no predictors).
    """
    df = frame.copy()
    excluded = {"ID", "customer_id", "repeat_purchase_90d", "spend_next_90d"}
    predictors = [c for c in df.columns if c not in excluded]
    if not predictors:
        raise ValueError("No predictor columns available for empty-row detection")
    if drop_empty_rows:
        df = df.loc[~df[predictors].isna().all(axis=1)].copy()

    for col in ("N_ Detalhes", "invoice_count_current_purchase"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    if "invoice_count_current_purchase" in df:
        invoice = df["invoice_count_current_purchase"]
        df["invoice_grupo"] = pd.Series(
            np.where(invoice.isna(), None,
                     np.where(invoice.eq(1).fillna(False), "1", "2+")),
            index=df.index, dtype="object"
        )

    if {"Custo", "Total Liquido"}.issubset(df.columns):
        cost = pd.to_numeric(df["Custo"], errors="coerce")
        net = pd.to_numeric(df["Total Liquido"], errors="coerce")
        df["custo_zero"] = (cost == 0) & (net > 0)
        df["custo_superior_liquido"] = cost > net
        df["Custo"] = cost.mask(df["custo_zero"])

    if {"prior_mean_purchase_value", "prior_total_spend",
        "prior_purchase_count"}.issubset(df.columns):
        total = pd.to_numeric(df["prior_total_spend"], errors="coerce")
        count = pd.to_numeric(df["prior_purchase_count"], errors="coerce")
        df["prior_mean_purchase_value"] = total / count.replace(0, np.nan)

    for col in ("days_since_previous_purchase", "prior_mean_gap_days"):
        if col in df:
            values = pd.to_numeric(df[col], errors="coerce")
            df[col] = values.mask(values < 0)

    if {"prior_max_purchase_value", "prior_total_spend"}.issubset(df.columns):
        maximum = pd.to_numeric(df["prior_max_purchase_value"], errors="coerce")
        total = pd.to_numeric(df["prior_total_spend"], errors="coerce")
        df["prior_max_purchase_value"] = maximum.mask(maximum > total + 0.01)

    if {"spend_365d", "prior_total_spend"}.issubset(df.columns):
        annual = pd.to_numeric(df["spend_365d"], errors="coerce")
        lifetime = pd.to_numeric(df["prior_total_spend"], errors="coerce")
        invalid = annual.eq(1_000_000_000) | annual.lt(0) | (
            lifetime.notna() & annual.gt(lifetime + 0.01)
        )
        df["spend_365d"] = annual.mask(invalid)

    return df


# Historical summary reconstruction (original historical_features.py)

REQUIRED_COLUMNS = frozenset({
    "ID", "customer_id", "purchase_date", "Total a Pagar",
    "prior_purchase_count", "prior_total_spend", "customer_tenure_days",
    "prior_mean_gap_days", "days_since_previous_purchase",
    "prior_max_purchase_value", "prior_min_purchase_value",
    "prior_std_purchase_value",
})
AUDIT_COLUMNS = (
    "ID", "feature", "action", "method", "original_value", "new_value",
)


def reconstruct_historical_features(
    frame: pd.DataFrame, *, money_tolerance: float = 0.05
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruct missing historical gaps/maxima and correct proven max errors.

    Prefer same-row identities; use the previous *strictly earlier* customer
    occasion only if historical counts and cumulative spend are consistent.
    Never fabricate quantities for customers with insufficient purchase history.
    Return a copy and a row-level audit without adding temporary features.
    """
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise KeyError(f"Missing columns for historical reconstruction: {sorted(missing)}")
    if not frame.index.is_unique or not frame["ID"].is_unique:
        raise ValueError("Unique DataFrame index and ID are required")
    if not np.isfinite(money_tolerance) or money_tolerance < 0:
        raise ValueError("money_tolerance must be finite and non-negative")

    result = frame.copy()
    h = frame.copy()
    h["purchase_date"] = pd.to_datetime(h["purchase_date"], errors="coerce")
    h = h.sort_values(
        ["customer_id", "purchase_date", "ID"], kind="mergesort"
    )
    numerics = REQUIRED_COLUMNS - {"ID", "customer_id", "purchase_date"}
    for col in numerics:
        h[col] = pd.to_numeric(h[col], errors="coerce").astype(float)

    previous = h.groupby("customer_id", dropna=True, sort=False)
    for col in (
        "purchase_date", "prior_purchase_count", "prior_total_spend",
        "Total a Pagar",
    ):
        h[f"_prev_{col}"] = previous[col].shift(1)
    h["_gap_days"] = (h["purchase_date"] - h["_prev_purchase_date"]).dt.days
    strictly_earlier = h["_prev_purchase_date"].lt(h["purchase_date"])
    chained = (
        strictly_earlier
        & h["prior_purchase_count"].eq(h["_prev_prior_purchase_count"] + 1)
        & pd.Series(
            np.isclose(
                h["prior_total_spend"].to_numpy(dtype=float, na_value=np.nan),
                (h["_prev_prior_total_spend"] + h["_prev_Total a Pagar"])
                .to_numpy(dtype=float, na_value=np.nan),
                atol=money_tolerance,
                rtol=0,
            ),
            index=h.index,
        )
    )
    n = h["prior_purchase_count"]
    events = []

    def record(index, feature, action, method, old, new):
        events.append({
            "ID": result.at[index, "ID"],
            "feature": feature,
            "action": action,
            "method": method,
            "original_value": old,
            "new_value": new,
        })

    # Days since previous purchase: only for rows with a previous purchase.
    gap_candidates = (
        ("n=1_tenure", h["customer_tenure_days"].where(n.eq(1))),
        ("tenure_minus_past_gaps", (
            h["customer_tenure_days"] - h["prior_mean_gap_days"] * (n - 1)
        ).where(n.gt(1))),
        ("chained_previous_date", h["_gap_days"].where(chained)),
    )
    days = h["days_since_previous_purchase"].copy()
    for method, candidate in gap_candidates:
        candidate = candidate.where(np.isfinite(candidate) & candidate.ge(0))
        change = n.gt(0) & days.isna() & candidate.notna()
        for idx in h.index[change]:
            value = float(candidate.at[idx])
            record(idx, "days_since_previous_purchase", "reconstructed", method,
                   result.at[idx, "days_since_previous_purchase"], value)
            result.at[idx, "days_since_previous_purchase"] = value
            days.at[idx] = value

    # n purchases before the current event have exactly n-1 prior gaps.
    mean_candidate = (
        (h["customer_tenure_days"] - days) / (n - 1).replace(0, np.nan)
    ).where(n.gt(1))
    mean_candidate = mean_candidate.where(
        np.isfinite(mean_candidate) & mean_candidate.ge(0)
    )
    change = h["prior_mean_gap_days"].isna() & mean_candidate.notna()
    for idx in h.index[change]:
        value = float(mean_candidate.at[idx])
        record(idx, "prior_mean_gap_days", "reconstructed", "tenure_minus_latest_gap",
               result.at[idx, "prior_mean_gap_days"], value)
        result.at[idx, "prior_mean_gap_days"] = value

    # Recover the maximum from (n, total, minimum, sample std) or from
    # a proven consecutive customer purchase. The chosen candidate may also
    # correct a pre-existing maximum that contradicts these identities.
    prior_max = np.full(len(h), np.nan)
    records = list(h.itertuples(index=True, name=None))
    columns = list(h.columns)
    pos = {column: i + 1 for i, column in enumerate(columns)}
    for i, rec in enumerate(records):
        idx = rec[0]
        count = rec[pos["prior_purchase_count"]]
        total = rec[pos["prior_total_spend"]]
        minimum = rec[pos["prior_min_purchase_value"]]
        sd = rec[pos["prior_std_purchase_value"]]
        original = rec[pos["prior_max_purchase_value"]]
        previous_paid = rec[pos["_prev_Total a Pagar"]]
        candidate, method = np.nan, ""

        if count == 1 and np.isfinite(total):
            candidate, method = float(total), "n=1_total"
        elif count == 2 and np.isfinite(total) and np.isfinite(minimum):
            candidate, method = float(total - minimum), "n=2_total_minus_min"
        elif (count == 3 and np.isfinite(total) and np.isfinite(minimum)
              and np.isfinite(sd) and sd >= 0):
            s1 = total - minimum
            q = 2 * sd * sd + 3 * (total / 3) ** 2 - minimum ** 2
            discriminant = 2 * q - s1 ** 2
            tolerance = 1e-10 * max(1.0, abs(2 * q), abs(s1 ** 2))
            if np.isfinite(discriminant) and discriminant >= -tolerance:
                candidate = float((s1 + np.sqrt(max(0.0, discriminant))) / 2)
                method = "n=3_sample_std"
            else:
                record(idx, "prior_max_purchase_value", "skipped",
                       "invalid_n=3_discriminant", original, np.nan)

        if not np.isfinite(candidate) and bool(chained.at[idx]) and i > 0:
            if np.isfinite(prior_max[i - 1]) and np.isfinite(previous_paid):
                candidate = float(max(prior_max[i - 1], previous_paid))
                method = "chained_previous_max"

        # Only rely on observed values as fallback after plausibility checks.
        if not np.isfinite(candidate) and np.isfinite(original):
            candidate, method = float(original), "observed"

        # Refuse impossible values; never propagate them via a chain.
        plausible = (
            np.isfinite(candidate) and np.isfinite(total)
            and total >= -money_tolerance and candidate >= -money_tolerance
            and candidate <= total + money_tolerance
            and (not np.isfinite(minimum) or candidate >= minimum - money_tolerance)
        )
        if not plausible:
            candidate, method = np.nan, ""
        prior_max[i] = candidate

        if not (np.isfinite(count) and count > 0 and np.isfinite(candidate)):
            continue
        if pd.isna(original):
            record(idx, "prior_max_purchase_value", "reconstructed", method,
                   result.at[idx, "prior_max_purchase_value"], candidate)
            result.at[idx, "prior_max_purchase_value"] = candidate
        elif method != "observed" and not np.isclose(
            original, candidate, atol=money_tolerance, rtol=0,
        ):
            record(idx, "prior_max_purchase_value", "corrected", method,
                   result.at[idx, "prior_max_purchase_value"], candidate)
            result.at[idx, "prior_max_purchase_value"] = candidate

    audit = pd.DataFrame.from_records(events, columns=AUDIT_COLUMNS)
    return result, audit


# Annual spending and orchestration (original history_reconstruction.py)

def reconstruct_spend_365d(frame):
    """Repair annual spend only when past customer transactions support it.

    Return a repaired COPY and an audit of attempted repairs. Requires unique
    ID/index. Only purchase dates strictly earlier than the current row count.
    """
    required = ["ID", "customer_id", "purchase_date", "Total a Pagar",
                "spend_365d", "spend_180d", "prior_total_spend",
                "purchase_count_365d", "prior_purchase_count"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise KeyError(f"Missing history columns: {sorted(missing)}")
    if not frame.index.is_unique or not frame["ID"].is_unique:
        raise ValueError("Unique index and ID required")
    result = frame.copy()
    history = result.copy()
    history["purchase_date"] = pd.to_datetime(history["purchase_date"], errors="coerce")
    for name in required[3:]:
        history[name] = pd.to_numeric(history[name], errors="coerce")
    by_customer = dict(tuple(history.groupby("customer_id")))
    audit = []
    tol = 0.01
    for i, row in history.iterrows():
        date, cid = row["purchase_date"], row["customer_id"]
        original, lifetime = row["spend_365d"], row["prior_total_spend"]
        annual_valid = full_valid = False
        reconstructed = np.nan
        if pd.notna(date) and pd.notna(cid):
            transactions = by_customer[cid]
            prior = transactions.loc[transactions["purchase_date"] < date]
            annual = prior.loc[prior["purchase_date"] >= date - pd.Timedelta(days=365)]
            same_day = ((transactions["purchase_date"] == date) &
                        (transactions["ID"] != row["ID"])).any()
            reconstructed = annual["Total a Pagar"].sum(min_count=1) if len(annual) else 0.0
            annual_valid = (pd.notna(row["purchase_count_365d"]) and
                len(annual) == row["purchase_count_365d"] and
                annual["Total a Pagar"].notna().all() and not same_day and
                np.isfinite(reconstructed) and np.isfinite(row["spend_180d"]) and
                np.isfinite(lifetime) and 0 <= reconstructed and
                row["spend_180d"] - tol <= reconstructed <= lifetime + tol)
            full_valid = (pd.notna(row["prior_purchase_count"]) and
                len(prior) == row["prior_purchase_count"] and
                prior["Total a Pagar"].notna().all() and np.isfinite(lifetime) and
                abs(prior["Total a Pagar"].sum() - lifetime) <= tol)
        if pd.isna(original): issue = "missing"
        elif original == 1_000_000_000: issue = "placeholder"
        elif original < 0: issue = "negative"
        elif pd.notna(lifetime) and original > lifetime + tol: issue = "annual_above_lifetime"
        elif annual_valid and full_valid and abs(original - reconstructed) > tol:
            issue = "other_historical_mismatch"
        else: continue
        result.at[i, "spend_365d"] = float(reconstructed) if annual_valid else np.nan
        audit.append({"ID": row["ID"], "issue": issue,
                      "status": "reconstructed" if annual_valid else "unresolved",
                      "original_spend_365d": original,
                      "reconstructed_spend_365d": reconstructed if annual_valid else np.nan})
    return result, pd.DataFrame(audit, columns=["ID", "issue", "status",
        "original_spend_365d", "reconstructed_spend_365d"])


def clean_training_transactions(frame):
    """Drop unusable rows, reconstruct historical spend, then clean row-wise."""
    excluded = {"ID", "customer_id", "repeat_purchase_90d", "spend_next_90d"}
    predictors = [c for c in frame.columns if c not in excluded]
    if not predictors:
        raise ValueError("No predictors for empty-row detection")
    kept = frame.loc[~frame[predictors].isna().all(axis=1)].copy()
    repaired, audit = reconstruct_spend_365d(kept)
    cleaned = clean_transactions(repaired, drop_empty_rows=False)

    # Only run the newer reconstruction when its complete input schema is
    # available. This preserves support for minimal synthetic test frames.
    if REQUIRED_COLUMNS.issubset(cleaned.columns):
        cleaned, history_audit = reconstruct_historical_features(cleaned)
    else:
        history_audit = pd.DataFrame(columns=AUDIT_COLUMNS)

    # Preserve the existing two-value return interface: the first audit is
    # still exclusively spend_365d (used by the baseline CV and its tests).
    # The second audit is available for diagnostics without refitting data.
    audit.attrs["historical_features"] = history_audit
    return cleaned, audit


_ALLOWED_OVERRIDES = {
    "numeric_strategy", "categorical_strategy",
    "numeric_add_indicator", "categorical_fill_value",
}


def build_imputation_variants(preprocessing_config: dict) -> dict:
    """Copy the baseline configuration and override only imputation options."""
    experiments = preprocessing_config.get("imputation_experiments", {"baseline": {}})
    if not isinstance(experiments, dict) or not experiments:
        raise ValueError("imputation_experiments must be a nonempty mapping")
    variants = {}
    for name, overrides in experiments.items():
        if not isinstance(overrides, dict):
            raise ValueError(f"Imputation overrides for {name!r} must be a mapping")
        forbidden = set(overrides) - _ALLOWED_OVERRIDES
        if forbidden:
            raise ValueError(f"Unsupported imputation override(s): {sorted(forbidden)}")
        variant = deepcopy(preprocessing_config)
        variant["imputation"] = {**variant.get("imputation", {}), **overrides}
        variants[name] = variant
    return variants