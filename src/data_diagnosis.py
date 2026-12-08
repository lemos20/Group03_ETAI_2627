"""
Data diagnosis for the pipeline: functions that measure problems in the data and never change it.

They return boolean masks and small reports. data.py calls the mask functions to decide what
to repair, and the cleaning notebook, the tests and the audits call the report functions, so the
rules that detect a problem live in one place.
"""


import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ID_COLS = ["ID", "customer_id"]
TARGETS = ["repeat_purchase_90d", "spend_next_90d"]
DATE_COL = "purchase_date"

# A history value cannot exist when the customer has <= k earlier purchases (structural missing).
STRUCTURAL_K = {
    "days_since_previous_purchase": 0,
    "prior_mean_purchase_value": 0,
    "prior_min_purchase_value": 0,
    "prior_max_purchase_value": 0,
    "prior_mean_gap_days": 1,
    "prior_std_purchase_value": 1,
    "prior_std_gap_days": 2,
}


def _cramers_v(confusion_matrix: pd.DataFrame) -> float:
    """Bias-corrected Cramer's V effect size for a chi-square test of association."""
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2_corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    return float(np.sqrt(phi2_corr / min(k_corr - 1, r_corr - 1)))


def test_missingness_mechanism(df: pd.DataFrame, target_col: str, candidate_predictors: list) -> pd.DataFrame:
    """
    For `target_col`'s missing-value indicator, test association against each column in
    `candidate_predictors` via chi-square + Cramer's V. Returns one row per predictor,
    sorted by association strength (strongest first).

    Reading the verdict: a max Cramer's V well under 0.1 across every predictor reads as
    MCAR (missing completely at random -- safe to impute simply). Anything well above
    that (roughly >= 0.2) reads as MAR/MNAR, and the top predictor usually points at why.
    """
    indicator = df[target_col].isna()
    rows = []
    for predictor in candidate_predictors:
        if predictor == target_col or predictor not in df.columns:
            continue
        sub = pd.DataFrame({"missing": indicator, "predictor": df[predictor]}).dropna(subset=["predictor"])
        if sub["predictor"].nunique() < 2 or sub["missing"].nunique() < 2:
            continue
        table = pd.crosstab(sub["missing"], sub["predictor"])
        chi2, p, _, _ = chi2_contingency(table)
        v = _cramers_v(table)
        rows.append({"predictor": predictor, "cramers_v": round(v, 3), "p_value": p, "n": len(sub)})
    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False).reset_index(drop=True)


def flag_invalid_values(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Applies a dict of {column: {"min": ..., "max": ...}} domain rules (either bound is
    optional) and converts violations to NaN **in place** on `df`. An "impossible but
    not missing" value (an age of -3, a COMPAS decile score of 15) counts as missing
    once this runs -- `.isna()` alone would never have caught it.

    Returns a small report: how many violations were found per column.
    """
    report_rows = []
    for column, bounds in rules.items():
        if column not in df.columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        lower_ok = numeric >= bounds["min"] if "min" in bounds else pd.Series(True, index=numeric.index)
        upper_ok = numeric <= bounds["max"] if "max" in bounds else pd.Series(True, index=numeric.index)
        violations = numeric.notna() & ~(lower_ok & upper_ok)
        report_rows.append({"column": column, "rule": bounds, "violations": int(violations.sum())})
        df.loc[violations, column] = np.nan
    return pd.DataFrame(report_rows)


def find_duplicates(df: pd.DataFrame, id_column: str = None) -> dict:
    """
    Checks duplicates two ways: exact row duplication, and (if `id_column` is given)
    repeated identifiers. The two checks can disagree in general -- a duplicate case
    re-entered with even one typo'd field would only be caught by the id check -- so
    both are reported rather than trusting either one alone.
    """
    result = {"exact_row_duplicates": int(df.duplicated().sum())}
    if id_column and id_column in df.columns:
        result["repeated_ids"] = int(df[id_column].duplicated().sum())
    return result


def find_empty_rows(df: pd.DataFrame, id_cols: list = ID_COLS, target_cols: list = TARGETS) -> pd.Series:
    """Mask of the rows in which every feature is missing (identifiers and targets are not features)."""
    features = [c for c in df.columns if c not in id_cols + target_cols]
    return df[features].isna().all(axis=1)


def find_invalid_history_values(df: pd.DataFrame, tol: float = 0.01) -> pd.DataFrame:
    """
    Masks of impossible values in the customer-history variables, one column per variable:
    a negative number of days (the data uses -4 as a sentinel) in the two timing columns, and a
    largest prior purchase above the total spent (a single purchase cannot exceed the total).
    `tol` (EUR) avoids flagging floating-point rounding.
    """
    return pd.DataFrame({
        "days_since_previous_purchase": df["days_since_previous_purchase"] < 0,
        "prior_mean_gap_days": df["prior_mean_gap_days"] < 0,
        "prior_max_purchase_value": df["prior_max_purchase_value"] > df["prior_total_spend"] + tol,
    })


def find_unexpected_missing(df: pd.DataFrame, columns: list = None) -> pd.DataFrame:
    """
    Masks of the history values that are missing although they should exist: customers with
    more than `STRUCTURAL_K[column]` earlier purchases. Missing values below that count are
    structural (they cannot exist) and are not flagged.
    """
    columns = columns or ["days_since_previous_purchase", "prior_mean_gap_days", "prior_max_purchase_value"]
    n = df["prior_purchase_count"]
    return pd.DataFrame({c: (n > STRUCTURAL_K[c]) & df[c].isna() for c in columns})


def link_previous_occasion(df: pd.DataFrame, history: pd.DataFrame, chain_tol: float = 0.05) -> pd.DataFrame:
    """
    For each row, the customer's closest earlier purchase in `history` (strictly before its date),
    and whether it chains exactly to the row: one more prior purchase, and a prior total spend equal
    to the previous prior total plus the amount paid in the previous occasion.

    `history` has one row per purchase with the columns customer_id, ID, purchase_date,
    prior_purchase_count, prior_total_spend, "Total a Pagar" and prior_max_clean (see
    `data.build_history`). Returns a frame aligned with `df` with prev_ID, prev_n, prev_total,
    prev_paid, prev_max, prev_date, `chained` and `gap_days`.
    """
    left = pd.DataFrame({"pos": np.arange(len(df)), "customer_id": df["customer_id"].to_numpy(),
                         DATE_COL: df[DATE_COL].to_numpy()})
    left = left[left[DATE_COL].notna()].sort_values(DATE_COL)
    right = history.rename(columns={"ID": "prev_ID", "prior_purchase_count": "prev_n", "prior_total_spend": "prev_total",
                                    "Total a Pagar": "prev_paid", "prior_max_clean": "prev_max"})
    right = right.assign(prev_date=right[DATE_COL], ambiguous=right.duplicated(["customer_id", DATE_COL], keep=False)).sort_values(DATE_COL)
    merged = pd.merge_asof(left, right, on=DATE_COL, by="customer_id",
                           allow_exact_matches=False, direction="backward")
    prev = merged.set_index("pos").reindex(np.arange(len(df)))
    prev.index = df.index

    n = df["prior_purchase_count"].to_numpy(dtype=float)
    total = df["prior_total_spend"].to_numpy(dtype=float)
    prev["chained"] = (n == prev["prev_n"].to_numpy(dtype=float) + 1) & np.isclose(
        total, prev["prev_total"].to_numpy(dtype=float) + prev["prev_paid"].to_numpy(dtype=float), atol=chain_tol, rtol=0) & ~prev["ambiguous"].fillna(True).to_numpy(dtype=bool)
    prev["gap_days"] = (df[DATE_COL] - prev["prev_date"]).dt.days
    return prev


def purchase_chain_report(df: pd.DataFrame, chain_tol: float = 0.05, erased_customers=None) -> dict:
    """
    Is the purchase history complete and ordered? Compares each purchase with the previous one of
    the same customer inside `df` and counts how many chain exactly, how many break (and by how
    many purchases), and how many pairs share a date. `erased_customers` (the customers of the empty
    rows) lets the report say how many breaks happen in customers that own an erased row.
    """
    h = df.sort_values(["customer_id", DATE_COL, "ID"])
    g = h.groupby("customer_id")
    prev_n, prev_total, prev_paid = (g[c].shift(1) for c in ["prior_purchase_count", "prior_total_spend", "Total a Pagar"])
    has_prev = prev_n.notna()
    chained = (h["prior_purchase_count"] == prev_n + 1) & np.isclose(
        h["prior_total_spend"], prev_total + prev_paid, atol=chain_tol)
    breaks = has_prev & ~chained
    report = {
        "pairs": int(has_prev.sum()),
        "chained": int((has_prev & chained).sum()),
        "breaks": int(breaks.sum()),
        "jump_at_breaks": (h["prior_purchase_count"] - prev_n)[breaks].value_counts().to_dict(),
        "pairs_on_same_date": int((has_prev & (h[DATE_COL] == g[DATE_COL].shift(1))).sum()),
    }
    if erased_customers is not None:
        report["breaks_in_customers_with_erased_rows"] = int(h.loc[breaks, "customer_id"].isin(erased_customers).sum())
    return report


def relational_rule_report(df: pd.DataFrame, tol: float = 0.01) -> pd.Series:
    """
    Count the rows that break a relationship that must hold between the history variables:
    the tenure cannot be shorter than the days since the previous purchase, and
    min <= mean <= max <= total spent. `tol` (EUR) avoids flagging rounding, e.g. a customer
    whose purchases are all identical (mean, min and max then coincide up to floating point).
    """
    checks = {
        "tenure < days_since_previous_purchase": df["customer_tenure_days"] < df["days_since_previous_purchase"],
        "min purchase > mean purchase": df["prior_min_purchase_value"] > df["prior_mean_purchase_value"] + tol,
        "mean purchase > max purchase": df["prior_mean_purchase_value"] > df["prior_max_purchase_value"] + tol,
        "max purchase > total spend": df["prior_max_purchase_value"] > df["prior_total_spend"] + tol,
        "max purchase < min purchase": df["prior_max_purchase_value"] < df["prior_min_purchase_value"] - tol,
    }
    return pd.Series({name: int(mask.sum()) for name, mask in checks.items()}, name="violations")


def audit_changes(before: pd.DataFrame, after: pd.DataFrame, tol: float = 0.01) -> pd.DataFrame:
    """Cell-by-cell comparison of two frames with the same rows: per column, how many values became NaN,
    were filled, or changed. Columns that were not touched are not listed."""
    rows = []
    for col in before.columns:
        b, a = before[col], after[col]
        became_nan, filled, both = b.notna() & a.isna(), b.isna() & a.notna(), b.notna() & a.notna()
        if pd.api.types.is_numeric_dtype(b):
            changed = both & ~np.isclose(b.astype(float), a.astype(float), atol=tol, equal_nan=True)
        else:
            changed = both & (b != a)
        if became_nan.any() or filled.any() or changed.any():
            rows.append({"column": col, "value -> NaN": int(became_nan.sum()),
                         "NaN -> value": int(filled.sum()), "value changed": int(changed.sum())})
    return pd.DataFrame(rows).set_index("column")


def missing_breakdown(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """
    Where do the missing values of the history variables come from? For each variable: how many are
    structural (the value cannot exist), how many are invalid values turned into NaN, how many were
    already missing in the source although the value should exist ("extra"), and how many were recovered.
    """
    n = after["prior_purchase_count"]
    rows = []
    for col, k in STRUCTURAL_K.items():
        structural, missing_now, missing_src = n <= k, after[col].isna(), before[col].isna()
        rows.append({"column": col, "missing now": int(missing_now.sum()),
                     "structural": int((missing_now & structural).sum()),
                     "invalid set to NaN": int((missing_now & ~missing_src & ~structural).sum()),
                     "extra (missing in source)": int((missing_now & missing_src & ~structural).sum()),
                     "recovered": int((missing_src & ~missing_now).sum())})
    return pd.DataFrame(rows).set_index("column")