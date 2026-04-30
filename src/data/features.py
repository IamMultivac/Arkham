"""Feature engineering: calendar, lags, rolling stats, price, ABC/XYZ encoding."""
from typing import List

import numpy as np
import pandas as pd


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["day_of_week"] = df["date"].dt.dayofweek          # 0=Mon
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month
    df["day_of_month"] = df["date"].dt.day
    df["quarter"] = df["date"].dt.quarter
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_month_start"] = (df["day_of_month"] <= 3).astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
    # Mexican paydays: 15th and last day of month
    df["is_payday"] = (
        (df["day_of_month"] == 15) | df["date"].dt.is_month_end
    ).astype(int)
    # Week-within-month (payroll cycle approximation)
    df["week_of_month"] = (df["day_of_month"] - 1) // 7 + 1
    return df


def add_lag_features(
    df: pd.DataFrame,
    lags: List[int] = [7, 14, 28],
    target_col: str = "sell_out_pzs",
) -> pd.DataFrame:
    df = df.sort_values(["upc", "cedis", "date"])
    grp = df.groupby(["upc", "cedis"])[target_col]
    for lag in lags:
        df[f"lag_{lag}"] = grp.shift(lag)
    return df


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str = "sell_out_pzs",
) -> pd.DataFrame:
    df = df.sort_values(["upc", "cedis", "date"])
    grp = df.groupby(["upc", "cedis"])[target_col]
    # shift(1) prevents data leakage
    df["roll_7_mean"] = grp.transform(
        lambda x: x.shift(1).rolling(7, min_periods=1).mean()
    )
    df["roll_28_mean"] = grp.transform(
        lambda x: x.shift(1).rolling(28, min_periods=7).mean()
    )
    df["roll_7_std"] = grp.transform(
        lambda x: x.shift(1).rolling(7, min_periods=2).std().fillna(0)
    )
    df["roll_28_std"] = grp.transform(
        lambda x: x.shift(1).rolling(28, min_periods=7).std().fillna(0)
    )
    return df


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(["upc", "cedis", "date"])
    grp_price = df.groupby(["upc", "cedis"])["final_price"]
    df["price_lag1"] = grp_price.shift(1)
    df["price_change_pct"] = (
        (df["final_price"] - df["price_lag1"]) / df["price_lag1"].clip(lower=0.01)
    ).fillna(0)
    df["price_roll7_mean"] = grp_price.transform(
        lambda x: x.shift(1).rolling(7, min_periods=1).mean()
    )
    df["price_norm"] = (
        df["final_price"] / df["price_roll7_mean"].clip(lower=0.01)
    ).fillna(1.0)
    return df


def encode_abc_xyz(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    abc_map = {"A": 3, "B": 2, "C": 1}
    xyz_map = {"X": 3, "Y": 2, "Z": 1}
    df["abc_enc"] = df["abc_class"].map(abc_map).fillna(1).astype(int)
    df["xyz_enc"] = df["xyz_class"].map(xyz_map).fillna(1).astype(int)
    return df


LGBM_FEATURE_COLS = [
    "day_of_week", "week_of_year", "month", "day_of_month", "quarter",
    "is_weekend", "is_month_start", "is_month_end", "is_payday", "week_of_month",
    "lag_7", "lag_14", "lag_28",
    "roll_7_mean", "roll_28_mean", "roll_7_std", "roll_28_std",
    "promo_flag", "price_norm", "price_change_pct",
    "abc_enc", "xyz_enc",
]


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_price_features(df)
    df = encode_abc_xyz(df)
    return df
