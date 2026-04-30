"""Load and validate all raw CSV datasets."""
import logging
from typing import Tuple

import pandas as pd

from ..config import INVENTORY_FILE, SELL_OUT_FILE, STORE_CATALOG_FILE, UPC_CATALOG_FILE

logger = logging.getLogger(__name__)


def load_sell_out() -> pd.DataFrame:
    df = pd.read_csv(SELL_OUT_FILE, parse_dates=["date"])
    df["upc"] = df["upc"].astype(str).str.strip()
    df["cedis"] = df["cedis"].astype(str).str.strip()
    df["sell_out_pzs"] = pd.to_numeric(df["sell_out_pzs"], errors="coerce")
    df["final_price"] = pd.to_numeric(df["final_price"], errors="coerce")
    df["promo_flag"] = df["promo_flag"].fillna(0).astype(int)
    # Drop rows with missing key fields
    df = df.dropna(subset=["date", "upc", "cedis", "sell_out_pzs"])
    # Remove returns / data errors
    df = df[df["sell_out_pzs"] >= 0]
    logger.info(
        "Sell-out: %s rows | %s UPCs | %s DCs | %s – %s",
        f"{len(df):,}",
        df["upc"].nunique(),
        df["cedis"].nunique(),
        df["date"].min().date(),
        df["date"].max().date(),
    )
    return df


def load_inventory() -> pd.DataFrame:
    df = pd.read_csv(INVENTORY_FILE, parse_dates=["date"])
    df["upc"] = df["upc"].astype(str).str.strip()
    df["store_nbr"] = pd.to_numeric(df["store_nbr"], errors="coerce").astype("Int64")
    df["on_hand_qty"] = pd.to_numeric(df["on_hand_qty"], errors="coerce").fillna(0)
    df["on_hand_qty"] = df["on_hand_qty"].clip(lower=0)
    df = df.dropna(subset=["date", "upc", "store_nbr"])
    logger.info(
        "Inventory: %s rows | %s stores | %s – %s",
        f"{len(df):,}",
        df["store_nbr"].nunique(),
        df["date"].min().date(),
        df["date"].max().date(),
    )
    return df


def load_store_catalog() -> pd.DataFrame:
    df = pd.read_csv(STORE_CATALOG_FILE)
    df["store_nbr"] = pd.to_numeric(df["store_nbr"], errors="coerce").astype("Int64")
    df["cedis"] = df["cedis"].astype(str).str.strip()
    logger.info("Store catalog: %s stores → %s DCs", len(df), df["cedis"].nunique())
    return df


def load_upc_catalog() -> pd.DataFrame:
    df = pd.read_csv(UPC_CATALOG_FILE)
    df["upc"] = df["upc"].astype(str).str.strip()
    for col in ["lead_time_days", "moq", "safety_stock_days", "avg_daily_sales",
                "std_daily_sales", "cv_demand", "avg_inventory"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["lead_time_days"] = df["lead_time_days"].fillna(7)
    df["moq"] = df["moq"].fillna(1).clip(lower=1)
    df["safety_stock_days"] = df["safety_stock_days"].fillna(7)
    logger.info("UPC catalog: %s SKUs", len(df))
    return df


def load_all() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sell_out = load_sell_out()
    inventory = load_inventory()
    store_catalog = load_store_catalog()
    upc_catalog = load_upc_catalog()
    return sell_out, inventory, store_catalog, upc_catalog
