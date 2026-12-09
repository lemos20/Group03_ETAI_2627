import numpy as np
import pandas as pd

CLIENT_USECOLS = [
    "customer_id",
    "country_or_region",
    "commercial_region",
    "municipality",
    "customer_since_year",
    "company_name",
]


def enrich_with_customers(
    df: pd.DataFrame,
    customers_path: str | None = None,
    date_col: str = "purchase_date",
) -> pd.DataFrame:
    """Left-join selected customer attributes onto transaction rows without leaking future info."""
    if not customers_path:
        return df

    clients = pd.read_csv(customers_path, usecols=lambda c: c in CLIENT_USECOLS)
    if "customer_id" not in clients.columns or "customer_id" not in df.columns:
        return df

    clients = clients.drop_duplicates(subset=["customer_id"], keep="first").copy()

    out = df.copy()
    before_len = len(out)
    out = out.merge(clients, on="customer_id", how="left")
    if len(out) != before_len:
        raise ValueError(f"Merge alterou o número de linhas: {before_len} -> {len(out)}")

    # Feature temporal segura: anos desde o início do cliente até à data da compra
    if "customer_since_year" in out.columns and date_col in out.columns:
        purchase_year = pd.to_datetime(out[date_col], errors="coerce").dt.year
        since_year = pd.to_numeric(out["customer_since_year"], errors="coerce")
        tenure_years = purchase_year - since_year
        # Se a data da compra for anterior ao ano registado, evita valor negativo e coloca NaN
        out["years_since_customer_start"] = np.where(
            tenure_years.notna() & (tenure_years < 0),
            np.nan,
            tenure_years,
        )
        out = out.drop(columns=["customer_since_year"])

    return out