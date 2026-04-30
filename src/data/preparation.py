"""Join, aggregate, and clean the master sell-out series."""
import logging
from typing import Optional

import numpy as np
import pandas as pd

from ..config import OUTLIER_Z_THRESH

logger = logging.getLogger(__name__)

CATALOG_COLS = [
    "upc", "prime_item_nbr", "lead_time_days", "moq", "safety_stock_days",
    "abc_class", "xyz_class", "avg_daily_sales", "std_daily_sales",
    "cv_demand", "avg_inventory",
]


def aggregate_inventory_to_dc(
    inventory: pd.DataFrame,
    store_catalog: pd.DataFrame,
) -> pd.DataFrame:
    """Sum store-level on-hand qty to distribution-center (cedis) level."""
    inv = inventory.merge(
        store_catalog[["store_nbr", "cedis"]],
        on="store_nbr",
        how="left",
    )
    unmapped = inv["cedis"].isna().sum()
    if unmapped:
        logger.warning("Inventory rows with unknown cedis: %s (dropped)", unmapped)
    inv = inv.dropna(subset=["cedis"])

    dc_inv = (
        inv.groupby(["date", "upc", "cedis"], as_index=False)["on_hand_qty"]
        .sum()
        .rename(columns={"on_hand_qty": "dc_inventory"})
    )
    logger.info("DC inventory: %s rows", f"{len(dc_inv):,}")
    return dc_inv


def build_master_series(
    sell_out: pd.DataFrame,
    dc_inventory: pd.DataFrame,
    upc_catalog: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join sell-out with DC inventory and UPC catalog attributes."""
    catalog = upc_catalog[[c for c in CATALOG_COLS if c in upc_catalog.columns]].copy()

    master = (
        sell_out
        .merge(dc_inventory, on=["date", "upc", "cedis"], how="left")
        .merge(catalog, on="upc", how="left")
    )
    master["dc_inventory"] = master["dc_inventory"].fillna(0)
    logger.info("Master series: %s rows", f"{len(master):,}")
    return master


def handle_outliers(
    df: pd.DataFrame,
    col: str = "sell_out_pzs",
    z_thresh: float = OUTLIER_Z_THRESH,
) -> pd.DataFrame:
    """Cap extreme values at z_thresh std-devs per (upc, cedis); flag them."""
    stats = (
        df.groupby(["upc", "cedis"])[col]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "_mean", "std": "_std"})
    )
    df = df.merge(stats, on=["upc", "cedis"], how="left")
    df["_std"] = df["_std"].fillna(0)
    df["_upper"] = df["_mean"] + z_thresh * df["_std"]
    df["is_outlier"] = (df[col] > df["_upper"]).astype(int)
    df[col] = np.minimum(df[col], df["_upper"])
    return df.drop(columns=["_mean", "_std", "_upper"])


def fill_missing_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex each (upc, cedis) to a contiguous daily range; fill gaps."""
    # Aggregate duplicate (upc, cedis, date) rows before reindexing
    agg_cols = {
        "sell_out_pzs": "sum",
        "promo_flag": "max",
        "final_price": "mean",
        "dc_inventory": "sum",
    }
    extra_cols = [c for c in df.columns if c not in list(agg_cols) + ["date", "upc", "cedis"]]
    for col in extra_cols:
        agg_cols[col] = "first"

    df = (
        df.groupby(["upc", "cedis", "date"], as_index=False)
        .agg({k: v for k, v in agg_cols.items() if k in df.columns})
    )

    filled = []
    for (upc, cedis), g in df.groupby(["upc", "cedis"]):
        g = g.set_index("date").sort_index()
        full_idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full_idx)
        g.index.name = "date"
        g["upc"] = upc
        g["cedis"] = cedis
        g["sell_out_pzs"] = g["sell_out_pzs"].fillna(0)
        g["promo_flag"] = g["promo_flag"].fillna(0).astype(int)
        g["final_price"] = g["final_price"].ffill().bfill()
        g["dc_inventory"] = g["dc_inventory"].ffill().fillna(0)
        filled.append(g.reset_index())
    result = pd.concat(filled, ignore_index=True)
    logger.info("After fill_missing_dates: %s rows", f"{len(result):,}")
    return result
