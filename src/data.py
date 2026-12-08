"""Data loading and cleaning
This module REPAIRS the data. What is wrong with it is decided by the read-only functions of
``data_diagnosis.py``, which return masks and reports and are also used by the notebooks and the tests.

Every rule below was derived and checked in ``notebooks/01_data_cleaning.ipynb``.
The rules use only (a) the row being cleaned and (b) the customer's *earlier*
purchases found in a ``history`` table built from the training data. They never
use the targets and never look at other rows of the data being cleaned, so the
same code can repair rows when an appropriate earlier-purchase history is available.
"""
import pandas as pd
import numpy as np
from src.data_diagnosis import (DATE_COL, ID_COLS, find_empty_rows, find_invalid_history_values, find_unexpected_missing, link_previous_occasion, relational_rule_report, audit_changes, missing_breakdown)
from pathlib import Path
import logging

DEFAULT_SETTINGS = {
    "tolerance": 0.01,                   # EUR, avoids flagging floating-point rounding
    "chain_tolerance": 0.05,             # EUR, tolerance when checking that two purchases chain
    "placeholder_value": 1_000_000_000,  # artificial sentinel found in spend_365d
    "annual_window_days": 365,
}

REQUIRED_COLUMNS = [
    "customer_id", DATE_COL, "Custo", "Total Liquido", "Total a Pagar",
    "N_ Detalhes", "invoice_count_current_purchase",
    "customer_tenure_days", "prior_purchase_count", "prior_total_spend",
    "prior_mean_purchase_value", "prior_std_purchase_value",
    "prior_min_purchase_value", "prior_max_purchase_value",
    "days_since_previous_purchase", "prior_mean_gap_days",
    "purchase_count_365d", "spend_180d", "spend_365d",
]

HISTORY_COLUMNS = [
    "customer_id", "ID", DATE_COL, "prior_purchase_count", "prior_total_spend",
    "Total a Pagar", "prior_max_clean",
]

logger = logging.getLogger(__name__)

def load_data(path: str) -> pd.DataFrame:
    """Load the raw dataset from a CSV file."""
    return pd.read_csv(path)

def load_raw(path: str | Path) -> pd.DataFrame:
    """Read a raw CSV (train or test) with the purchase date parsed."""
    return pd.read_csv(path, parse_dates=[DATE_COL])

def drop_empty_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split off the rows in which every feature is missing.

    These rows keep only their identifiers (and the target) and cannot be used
    for training. Use this on the training data only: at prediction time every
    row needs a prediction.

    Returns:
        ``(rows_kept, rows_excluded)``, both with the original index.
    """
    empty = find_empty_rows(df)
    logger.info("Empty rows excluded: %d of %d", empty.sum(), len(df))
    return df.loc[~empty], df.loc[empty]

def _settings(cfg: dict | None) -> dict:
    """Merge the user configuration over the defaults."""
    return {**DEFAULT_SETTINGS, **(cfg or {})}


def _require_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing from the input data: {missing}")

def _exact_prior_max(n: np.ndarray, total: np.ndarray, minimum: np.ndarray, std: np.ndarray, tol: float = 0.01) -> np.ndarray:
    """Maximum prior purchase that the row alone determines (NaN when it does not).

    With the purchase amounts as unknowns, the total, the minimum and the sample
    standard deviation fix the maximum only for small histories:
    n = 1 -> max = total; n = 2 -> max = total - min; n = 3 -> the two unknown
    purchases satisfy b + c = total - min and b^2 + c^2 = sum of squares - min^2,
    which has a single solution for the larger one.
    """
    out = np.full(len(n), np.nan)
    one = n == 1
    out[one] = total[one]
    two = (n == 2) & ~np.isnan(minimum)
    out[two] = total[two] - minimum[two]
    three = (n == 3) & ~np.isnan(minimum) & ~np.isnan(std)
    s1 = total[three] - minimum[three]                                              # b + c
    q = 2 * std[three] ** 2 + 3 * (total[three] / 3) ** 2 - minimum[three] ** 2     # b^2 + c^2
    disc = 2 * q - s1 ** 2
    valid = (disc >= -1e-10 * np.maximum(1, np.maximum(abs(2 * q), abs(s1 ** 2)))) & (std[three] >= 0)
    out[three] = np.where(valid, (s1 + np.sqrt(np.maximum(disc, 0))) / 2, np.nan)
    return _plausible_max(out, total, minimum, tol)


def _plausible_max(value, total, minimum, tol):
    valid = np.isfinite(value) & np.isfinite(total) & (value >= 0) & (value <= total + tol) & (np.isnan(minimum) | (value >= minimum - tol))
    return np.where(valid, value, np.nan)

def build_history(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Build the lookup table of past purchases from the (training) data.

    One row per purchase occasion, with the date, the amount paid, the purchase
    count and total before it, and the *trusted* prior maximum (rebuilt from the
    history, see ``clean_data``). The training workflow uses this table in memory.
    """
    s = _settings(cfg)
    _require_columns(df)
    h = df.assign(**{DATE_COL: pd.to_datetime(df[DATE_COL])}).sort_values(
        ["customer_id", DATE_COL, "ID"]).reset_index(drop=True)

    n = h["prior_purchase_count"].to_numpy(dtype=float)
    total = h["prior_total_spend"].to_numpy(dtype=float)
    observed = h["prior_max_purchase_value"].mask(
        h["prior_max_purchase_value"] > h["prior_total_spend"] + s["tolerance"]).to_numpy(dtype=float)
    exact = _exact_prior_max(n, total, h["prior_min_purchase_value"].to_numpy(dtype=float),
                             h["prior_std_purchase_value"].to_numpy(dtype=float), s["tolerance"])

    g = h.groupby("customer_id")
    prev_n = g["prior_purchase_count"].shift(1).to_numpy(dtype=float)
    prev_total = g["prior_total_spend"].shift(1).to_numpy(dtype=float)
    prev_paid = g["Total a Pagar"].shift(1).to_numpy(dtype=float)
    prev_date = g[DATE_COL].shift(1)
    ambiguous = h.duplicated(["customer_id", DATE_COL], keep=False)
    prev_ambiguous = ambiguous.groupby(h["customer_id"]).shift(1).fillna(True)
    chained = (n == prev_n + 1) & np.isclose(total, prev_total + prev_paid, atol=s["chain_tolerance"], rtol=0) & (h[DATE_COL] > prev_date).to_numpy() & ~prev_ambiguous.to_numpy(dtype=bool)
    minimum = h["prior_min_purchase_value"].to_numpy(dtype=float)

    trusted = np.full(len(h), np.nan)
    for i in range(len(h)):                      # sequential: each value feeds the next occasion
        v = exact[i]
        if np.isnan(v) and chained[i] and not np.isnan(trusted[i - 1]):
            v = max(trusted[i - 1], prev_paid[i])
        if np.isnan(v):
            v = observed[i]
        trusted[i] = _plausible_max(v, total[i], minimum[i], s["tolerance"])

    h["prior_max_clean"] = trusted
    return h[HISTORY_COLUMNS]

def _add_types_and_flags(out: pd.DataFrame, report: dict) -> None:
    """Integer counts, ``invoice_grupo`` and the cost flags; ``Custo`` becomes NaN when it was not recorded."""
    for col in ["N_ Detalhes", "invoice_count_current_purchase"]:
        out[col] = out[col].astype("Int64")
    out["invoice_grupo"] = np.where(
        out["invoice_count_current_purchase"].isna(), np.nan,
        np.where(out["invoice_count_current_purchase"].eq(1).fillna(False), "1", "2+").astype(object))

    # Flags are built from the ORIGINAL cost: afterwards "Custo == 0" no longer exists.
    out["custo_zero"] = (out["Custo"] == 0) & (out["Total Liquido"] > 0)
    out["custo_superior_liquido"] = out["Custo"] > out["Total Liquido"]
    out["Custo"] = out["Custo"].mask(out["custo_zero"])
    report["custo_set_to_nan"] = int(out["custo_zero"].sum())

def prepare_transaction_features(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Apply row-local types, cost cleaning and flags without purchase history."""
    out = df.copy()
    s = _settings(cfg)
    report = {}
    _add_types_and_flags(out, report)
    _fix_invalid_history(out, s["tolerance"], report)
    _recover_history_values(out, None, report, s)
    annual = out["spend_365d"]
    out["spend_365d"] = annual.mask((annual == s["placeholder_value"]) | (annual < 0) | (annual > out["prior_total_spend"] + s["tolerance"]))
    return out


def _fix_invalid_history(out: pd.DataFrame, tol: float, report: dict) -> None:
    """Recompute the mean purchase value and turn impossible history values into NaN."""
    # Mean purchase value = total / count (fixes sign flips, placeholders, inflated and missing values).
    out["prior_mean_purchase_value"] = out["prior_total_spend"] / out["prior_purchase_count"].replace(0, np.nan)

    # Impossible values (negative sentinel in the timing columns, a maximum above the total spent) -> NaN.
    invalid = find_invalid_history_values(out, tol)
    for col in invalid.columns:
        out[col] = out[col].mask(invalid[col])
    report["days_since_previous_purchase_sentinel_to_nan"] = int(invalid["days_since_previous_purchase"].sum())
    report["prior_mean_gap_days_sentinel_to_nan"] = int(invalid["prior_mean_gap_days"].sum())
    report["prior_max_above_total_to_nan"] = int(invalid["prior_max_purchase_value"].sum())


def _recover_history_values(out: pd.DataFrame, prev: pd.DataFrame | None, report: dict, s: dict) -> None:
    """Recompute the history values that are missing although the customer has history."""
    n = out["prior_purchase_count"]
    tenure = out["customer_tenure_days"]
    unexpected = find_unexpected_missing(out)       # computed before any value is filled

    # days_since_previous_purchase: M1 and M2 use only the row, M3 needs the previous occasion.
    m1 = tenure.where(n == 1)                                                                  # one prior purchase
    m2 = (tenure - out["prior_mean_gap_days"] * (n - 1)).where(n > 1)                          # gaps add up to tenure - days_since
    m3 = (prev["gap_days"].where(prev["chained"]) if prev is not None else pd.Series(np.nan, index=out.index))                                               # date - previous date
    m1, m2, m3 = (v.where(np.isfinite(v) & (v >= 0) & (v <= tenure)) for v in (m1, m2, m3))
    days_since_new = m1.fillna(m2).fillna(m3)
    missing_ds = unexpected["days_since_previous_purchase"]
    days_since = out["days_since_previous_purchase"].fillna(days_since_new)
    out.loc[missing_ds, "days_since_previous_purchase"] = days_since_new[missing_ds]

    # prior_mean_gap_days: the same identity solved for the mean gap.
    mean_gap_new = ((tenure - days_since) / (n - 1)).where(n > 1)
    mean_gap_new = mean_gap_new.where(np.isfinite(mean_gap_new) & (mean_gap_new >= 0))
    missing_mg = unexpected["prior_mean_gap_days"]
    out.loc[missing_mg, "prior_mean_gap_days"] = mean_gap_new[missing_mg]

    # prior_max_purchase_value: exact for n <= 3, otherwise from the previous occasion.
    observed = out["prior_max_purchase_value"].to_numpy(dtype=float)
    exact = _exact_prior_max(n.to_numpy(dtype=float), out["prior_total_spend"].to_numpy(dtype=float),
                             out["prior_min_purchase_value"].to_numpy(dtype=float),
                             out["prior_std_purchase_value"].to_numpy(dtype=float), s["tolerance"])
    candidate = exact
    if prev is not None:
        prev_max = prev["prev_max"].to_numpy(dtype=float)
        use_chain = np.isnan(exact) & prev["chained"].to_numpy(dtype=bool) & ~np.isnan(prev_max)
        candidate = np.where(use_chain, np.maximum(prev_max, prev["prev_paid"].to_numpy(dtype=float)), exact)
    candidate = _plausible_max(candidate, out["prior_total_spend"].to_numpy(dtype=float), out["prior_min_purchase_value"].to_numpy(dtype=float), s["tolerance"])
    reliable = ~np.isnan(candidate)                                 # exact or from the previous occasion
    max_new = np.where(reliable, candidate, observed)

    missing_mx = unexpected["prior_max_purchase_value"].to_numpy()
    hidden = ~np.isnan(observed) & reliable & ~np.isclose(max_new, observed, atol=s["chain_tolerance"], rtol=0)   # inflated, but below the total
    replace = missing_mx | hidden
    out.loc[replace, "prior_max_purchase_value"] = max_new[replace]

    report.update({"days_since_recovered": int((missing_ds & days_since_new.notna()).sum()), "mean_gap_recovered": int((missing_mg & mean_gap_new.notna()).sum()),
                   "prior_max_recovered": int((missing_mx & reliable).sum()), "prior_max_hidden_inflation": int(hidden.sum())})


def _clean_spend_365d(out: pd.DataFrame, history: pd.DataFrame, s: dict, report: dict) -> None:
    """Repair invalid and missing ``spend_365d`` from the customer's earlier purchases.

    The annual spend is the sum of ``Total a Pagar`` of the customer's purchases in
    ``[date - 365 days, date)``. A reconstruction is accepted only if the number of
    earlier rows in the window equals ``purchase_count_365d``, no amount is missing,
    no other purchase of the customer is on the same date, and the amount lies
    between ``spend_180d`` and ``prior_total_spend``. Suspicious values that cannot
    be validated become NaN; a replacement is never guessed.
    """
    tol, window = s["tolerance"], pd.Timedelta(days=s["annual_window_days"]).value

    # Per customer: sorted dates, IDs and cumulative sums of the amounts paid (NaN counted apart).
    lookup = {}
    for cid, grp in history.sort_values(DATE_COL).groupby("customer_id"):
        paid = grp["Total a Pagar"].to_numpy(dtype=float)
        lookup[cid] = (grp[DATE_COL].to_numpy().astype("datetime64[ns]").astype("int64"), grp["ID"].to_numpy(),
                       np.concatenate([[0.0], np.cumsum(np.nan_to_num(paid))]),
                       np.concatenate([[0], np.cumsum(np.isnan(paid))]))
    empty = (np.array([], dtype="int64"), np.array([]), np.zeros(1), np.zeros(1, dtype=int))

    original = out["spend_365d"].to_numpy(dtype=float)
    new_values, rows = original.copy(), []
    cust, ids = out["customer_id"].to_numpy(), (out["ID"].to_numpy() if "ID" in out else np.full(len(out), np.nan))
    dates = out[DATE_COL].to_numpy().astype("datetime64[ns]").astype("int64")
    n_prior, lifetime = out["prior_purchase_count"].to_numpy(dtype=float), out["prior_total_spend"].to_numpy(dtype=float)
    count_365, spend_180 = out["purchase_count_365d"].to_numpy(dtype=float), out["spend_180d"].to_numpy(dtype=float)

    for i in range(len(out)):
        if out[DATE_COL].iloc[i] is pd.NaT:
            continue
        d_arr, id_arr, csum, cnan = lookup.get(cust[i], empty)
        k = np.searchsorted(d_arr, dates[i], side="left")                    # earlier purchases: [0, k)
        j = np.searchsorted(d_arr, dates[i] - window, side="left")           # annual window: [j, k)
        r = np.searchsorted(d_arr, dates[i], side="right")
        same_day = bool(np.any(id_arr[k:r] != ids[i])) if r > k else False

        n_window = k - j
        reconstructed = csum[k] - csum[j] if n_window > 0 else 0.0
        annual_valid = bool(
            not np.isnan(count_365[i]) and n_window == count_365[i] and (cnan[k] - cnan[j]) == 0 and not same_day
            and np.isfinite(reconstructed) and np.isfinite(spend_180[i]) and np.isfinite(lifetime[i])
            and 0 <= reconstructed and spend_180[i] - tol <= reconstructed <= lifetime[i] + tol)
        full_history_valid = bool(
            not np.isnan(n_prior[i]) and k == n_prior[i] and cnan[k] == 0 and np.isfinite(lifetime[i])
            and abs(csum[k] - lifetime[i]) <= tol)

        value = original[i]
        if np.isnan(value):                                                  # mutually exclusive reasons, in priority order
            issue = "missing"
        elif value == s["placeholder_value"]:
            issue = "placeholder"
        elif value < 0:
            issue = "negative"
        elif np.isfinite(lifetime[i]) and value > lifetime[i] + tol:
            issue = "annual_above_lifetime"
        elif annual_valid and full_history_valid and abs(value - reconstructed) > tol:
            issue = "other_historical_mismatch"
        else:
            continue                                                         # not suspicious: leave unchanged
        new_values[i] = float(reconstructed) if annual_valid else np.nan
        rows.append((issue, "reconstructed" if annual_valid else "unresolved"))

    out["spend_365d"] = new_values
    counts = pd.Series(rows, dtype=object).value_counts().to_dict() if rows else {}
    report["spend_365d"] = {f"{issue}/{status}": int(c) for (issue, status), c in counts.items()}


def clean_data(df: pd.DataFrame, history: pd.DataFrame | None = None, cfg: dict | None = None) -> pd.DataFrame:
    """Apply every cleaning rule to raw purchase rows.

    Args:
        df: raw rows (training data without the empty rows, ``test.csv`` or one new
            purchase). Must contain the columns in ``REQUIRED_COLUMNS``. Rows are never
            dropped and the index is preserved.
        history: table from :func:`build_history` with the customer's earlier purchases
            (always built from the training data). If ``None`` it is built from ``df``
            itself, which is the right choice when cleaning the training set.
        cfg: optional overrides for ``DEFAULT_SETTINGS`` (the ``cleaning`` section of config.yaml).

    Returns:
        A cleaned copy. Values that cannot be recovered stay NaN (the modelling pipeline
        imputes them inside each training fold). A summary of what was changed is stored in
        ``result.attrs["cleaning_report"]``.
    """
    s = _settings(cfg)
    _require_columns(df)
    out = df.copy()
    out[DATE_COL] = pd.to_datetime(out[DATE_COL])
    history = build_history(df, cfg) if history is None else history
    report: dict = {}

    _add_types_and_flags(out, report)
    _fix_invalid_history(out, s["tolerance"], report)
    prev = link_previous_occasion(out, history, s["chain_tolerance"])
    _recover_history_values(out, prev, report, s)
    _clean_spend_365d(out, history, s, report)

    violations = relational_rule_report(out, s["tolerance"])           # sanity check: all rules should hold
    report["relational_rule_violations"] = int(violations.sum())
    if violations.sum():
        logger.warning("Rows still break history rules after cleaning: %s", violations[violations > 0].to_dict())

    common_cols = [c for c in df.columns if c in out.columns]
    out.attrs["cleaning_report"] = report
    out.attrs["audit_changes"] = audit_changes(df[common_cols], out[common_cols], s["tolerance"])
    history_cols = [c for c in missing_breakdown(df, out).index if c in df.columns and c in out.columns]
    if history_cols:
        out.attrs["missing_breakdown"] = missing_breakdown(
            df.assign(prior_purchase_count=out["prior_purchase_count"]),
            out,
        )
    logger.info("Cleaning report: %s", report)
    return out