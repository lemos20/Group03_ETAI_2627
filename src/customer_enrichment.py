import numpy as np
import pandas as pd

def enrich_with_customers(
    df: pd.DataFrame,
    join_config: dict,
    date_col: str,
) -> pd.DataFrame:
    """Left-join selected customer attributes and derive tenure at the purchase year.

    The customer table is not time-versioned here; callers must ensure its attributes
    were available at the relevant purchase date.
    """
    if not join_config["enabled"]:
        return df

    key = join_config["key"]
    columns = list(dict.fromkeys([key, *join_config["columns"]]))
    clients = pd.read_csv(join_config["path"], usecols=columns)
    clients = clients.drop_duplicates(subset=[key], keep="first").copy()

    out = df.copy()
    before_len = len(out)
    out = out.merge(clients, on=key, how="left")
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

    return out