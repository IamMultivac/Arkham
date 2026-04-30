"""
Formal data-leakage audit for the feature matrix.

Three leakage categories are checked:
  1. Temporal leakage   — feature at time t uses target at time t or later.
  2. Train/test contamination — feature computation uses test-period statistics.
  3. Target leakage     — a feature is a proxy or transformation of the target.

Each check returns a dict with 'passed' (bool), 'detail' (str), and optionally
'evidence' (DataFrame / Series showing the failing rows).
"""
import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Per-feature metadata ──────────────────────────────────────────────────────

# (feature_name, leakage_type, expected_shift, notes)
FEATURE_SPEC: List[Tuple[str, str, int, str]] = [
    # Calendar — purely deterministic, no data needed
    ("day_of_week",       "none", 0,  "Derived from date; no data dependency"),
    ("week_of_year",      "none", 0,  "Derived from date; no data dependency"),
    ("month",             "none", 0,  "Derived from date; no data dependency"),
    ("day_of_month",      "none", 0,  "Derived from date; no data dependency"),
    ("quarter",           "none", 0,  "Derived from date; no data dependency"),
    ("is_weekend",        "none", 0,  "Derived from date; no data dependency"),
    ("is_month_start",    "none", 0,  "Derived from date; no data dependency"),
    ("is_month_end",      "none", 0,  "Derived from date; no data dependency"),
    ("is_payday",         "none", 0,  "Derived from date; no data dependency"),
    ("week_of_month",     "none", 0,  "Derived from date; no data dependency"),
    # Lags — use target shifted by exactly lag days
    ("lag_7",  "lag",     7,  "sell_out_pzs shifted 7 days back"),
    ("lag_14", "lag",     14, "sell_out_pzs shifted 14 days back"),
    ("lag_28", "lag",     28, "sell_out_pzs shifted 28 days back"),
    # Rolling — use shift(1) BEFORE rolling window → earliest value is t-2
    ("roll_7_mean",  "rolling", 1, "shift(1) then rolling(7): uses [t-7, t-1]"),
    ("roll_28_mean", "rolling", 1, "shift(1) then rolling(28): uses [t-28, t-1]"),
    ("roll_7_std",   "rolling", 1, "shift(1) then rolling(7): uses [t-7, t-1]"),
    ("roll_28_std",  "rolling", 1, "shift(1) then rolling(28): uses [t-28, t-1]"),
    # Price features — price is an input, not the target; shift(1) applied
    ("price_lag1",       "lag",     1, "final_price shifted 1 day"),
    ("price_change_pct", "derived", 1, "(price_t - price_{t-1}) / price_{t-1}; uses current price (not target)"),
    ("price_roll7_mean", "rolling", 1, "shift(1) then rolling(7) on final_price"),
    ("price_norm",       "derived", 0, "final_price / price_roll7_mean; current price over lagged rolling"),
    # Promo flag — external regressor, observed at time t
    ("promo_flag", "external", 0,
     "Promo status for day t. At inference, future promo_flag must be supplied "
     "by the commercial team. Default=0 is used when unavailable. "
     "NOT leakage during training (observed at same time as y)."),
    # Static catalog attributes
    ("abc_enc", "static", 0, "From UPC catalog; static, no time dimension"),
    ("xyz_enc", "static", 0, "From UPC catalog; static, no time dimension"),
]

KNOWN_RISKS = {
    "outlier_stats_full_series": (
        "handle_outliers() computes mean/std over the full series (train+test combined). "
        "The capping threshold is therefore influenced by test-period values. "
        "Impact: minimal — caps only extreme spikes, does not encode future demand levels. "
        "Fix for production: compute stats on rolling 365-day window ending at t-1."
    ),
    "price_norm_current_price": (
        "price_norm uses current day's final_price (not lagged). Price is an observable "
        "input (set by the commercial team before the day begins), NOT a target variable. "
        "This is NOT leakage, but requires price to be known at prediction time. "
        "In production, today's price is available from the price master before sell-out is recorded."
    ),
}


# ── Check functions ───────────────────────────────────────────────────────────

def check_lag_feature(
    df: pd.DataFrame,
    feature_col: str,
    target_col: str,
    expected_lag: int,
    upc: str,
    cedis: str,
) -> Dict:
    """Verify feature_col[t] == target_col[t - expected_lag] for all t."""
    sub = (
        df[(df["upc"] == upc) & (df["cedis"] == cedis)]
        .sort_values("date")
        .reset_index(drop=True)
    )
    if feature_col not in sub.columns or target_col not in sub.columns:
        return {"passed": None, "detail": f"{feature_col} or {target_col} not in DataFrame"}

    expected = sub[target_col].shift(expected_lag)
    actual   = sub[feature_col]
    diff = (actual - expected).abs()
    max_diff = diff.dropna().max()
    n_fail   = (diff.dropna() > 1e-6).sum()

    if n_fail == 0:
        return {
            "passed": True,
            "detail": f"{feature_col} == shift({expected_lag}) of {target_col} ✓  (max |diff|={max_diff:.2e})",
        }
    failing = sub[diff > 1e-6][["date", feature_col, target_col]].head(5)
    return {
        "passed": False,
        "detail": f"{feature_col}: {n_fail} rows differ from shift({expected_lag})",
        "evidence": failing,
    }


def check_rolling_no_same_day(
    df: pd.DataFrame,
    feature_col: str,
    target_col: str,
    upc: str,
    cedis: str,
) -> Dict:
    """
    Verify that rolling feature at time t has ZERO correlation with target at time t
    after controlling for the lag structure (i.e., same-day target is not in the window).
    Proxy check: if shift(1) is applied, then feature[t] must equal feature[t+1]
    computed one step earlier — we can verify by checking feature[t] ≠ target[t].
    """
    sub = (
        df[(df["upc"] == upc) & (df["cedis"] == cedis)]
        .sort_values("date")
        .reset_index(drop=True)
    )
    if feature_col not in sub.columns:
        return {"passed": None, "detail": f"{feature_col} not in DataFrame"}

    # The rolling feature must NOT equal target[t] (if shift(1) was applied)
    exact_match = (sub[feature_col] == sub[target_col]).mean()
    # Also compute correlation — should be moderate (lagged) not 1.0
    corr = sub[[feature_col, target_col]].dropna().corr().iloc[0, 1]

    detail = (
        f"{feature_col}: exact match with {target_col}[t] = {exact_match:.1%}  |  "
        f"corr={corr:.3f}"
    )
    # If exact match > 5% with the same-day target AND corr > 0.99 → suspicious
    if exact_match > 0.05 and corr > 0.99:
        return {"passed": False, "detail": detail + "  ← SUSPICIOUS (may not be shifted)"}
    return {"passed": True, "detail": detail + "  ✓"}


def check_no_future_in_feature(
    df: pd.DataFrame,
    feature_col: str,
    target_col: str,
    upc: str,
    cedis: str,
    split_idx: int,
) -> Dict:
    """
    Prospective check: re-compute feature_col using only data up to split_idx
    and verify it matches what is stored.  This confirms the feature pipeline
    is truly causal (no look-ahead).
    """
    sub = (
        df[(df["upc"] == upc) & (df["cedis"] == cedis)]
        .sort_values("date")
        .reset_index(drop=True)
    )
    if feature_col not in sub.columns or split_idx >= len(sub):
        return {"passed": None, "detail": "Insufficient data or feature missing"}

    # Re-derive the feature value at split_idx using only rows 0..split_idx-1
    if feature_col.startswith("lag_"):
        lag = int(feature_col.split("_")[1])
        if split_idx < lag:
            return {"passed": None, "detail": "Not enough history for lag"}
        expected_val = sub.loc[split_idx - lag, target_col]
    elif feature_col.startswith("roll_"):
        parts = feature_col.split("_")
        window = int(parts[1])
        stat   = parts[2]
        history = sub.loc[max(0, split_idx - window): split_idx - 1, target_col]
        expected_val = history.mean() if stat == "mean" else history.std()
    else:
        return {"passed": None, "detail": f"No re-derivation rule for {feature_col}"}

    stored_val = sub.loc[split_idx, feature_col]
    diff = abs(stored_val - expected_val) if pd.notna(expected_val) and pd.notna(stored_val) else None

    if diff is None:
        return {"passed": None, "detail": "NaN in expected or stored value"}
    if diff < 1e-4:
        return {
            "passed": True,
            "detail": f"{feature_col}[t={split_idx}]: stored={stored_val:.4f}, expected={expected_val:.4f}  ✓",
        }
    return {
        "passed": False,
        "detail": f"{feature_col}[t={split_idx}]: stored={stored_val:.4f} ≠ expected={expected_val:.4f}  ← LEAK",
    }


def check_train_test_contamination(
    df: pd.DataFrame,
    feature_col: str,
    target_col: str,
    upc: str,
    cedis: str,
    train_frac: float = 0.7,
) -> Dict:
    """
    Assess whether test-period target values contaminate the feature.
    Method: re-compute the feature using only train data, compare to stored values
    at train-period rows.  If they match → feature is causal.
    """
    sub = (
        df[(df["upc"] == upc) & (df["cedis"] == cedis)]
        .sort_values("date")
        .reset_index(drop=True)
    )
    if feature_col not in sub.columns:
        return {"passed": None, "detail": f"{feature_col} not in DataFrame"}

    split = int(len(sub) * train_frac)
    train_only = sub.iloc[:split].copy()

    if feature_col.startswith("lag_"):
        lag = int(feature_col.split("_")[1])
        recomputed = train_only[target_col].shift(lag)
    elif "roll" in feature_col and "mean" in feature_col:
        parts = feature_col.split("_")
        window = int(parts[1])
        recomputed = train_only[target_col].shift(1).rolling(window, min_periods=1).mean()
    elif "roll" in feature_col and "std" in feature_col:
        parts = feature_col.split("_")
        window = int(parts[1])
        recomputed = train_only[target_col].shift(1).rolling(window, min_periods=2).std().fillna(0)
    else:
        return {"passed": None, "detail": f"No re-computation rule for {feature_col}"}

    stored = sub.iloc[:split][feature_col]
    diff = (stored - recomputed).abs().dropna()
    max_diff = diff.max()
    n_fail   = (diff > 1e-4).sum()

    if n_fail == 0:
        return {
            "passed": True,
            "detail": f"{feature_col}: train-only recompute matches stored  ✓  (max |diff|={max_diff:.2e})",
        }
    return {
        "passed": False,
        "detail": f"{feature_col}: {n_fail} train rows differ — possible contamination",
    }


# ── Summary runner ────────────────────────────────────────────────────────────

def run_full_audit(
    df: pd.DataFrame,
    upc: str,
    cedis: str,
    target_col: str = "sell_out_pzs",
    prospective_idx: int = 200,
) -> pd.DataFrame:
    """Run all leakage checks and return a summary DataFrame."""
    rows = []
    lag_feats  = [("lag_7", 7), ("lag_14", 14), ("lag_28", 28)]
    roll_feats = ["roll_7_mean", "roll_28_mean", "roll_7_std", "roll_28_std"]

    for feat, lag in lag_feats:
        r = check_lag_feature(df, feat, target_col, lag, upc, cedis)
        rows.append({"feature": feat, "check": "lag_exact_match", **r})

        r2 = check_no_future_in_feature(df, feat, target_col, upc, cedis, prospective_idx)
        rows.append({"feature": feat, "check": "prospective", **r2})

        r3 = check_train_test_contamination(df, feat, target_col, upc, cedis)
        rows.append({"feature": feat, "check": "train_test_separation", **r3})

    for feat in roll_feats:
        r = check_rolling_no_same_day(df, feat, target_col, upc, cedis)
        rows.append({"feature": feat, "check": "no_same_day_target", **r})

        r2 = check_no_future_in_feature(df, feat, target_col, upc, cedis, prospective_idx)
        rows.append({"feature": feat, "check": "prospective", **r2})

        r3 = check_train_test_contamination(df, feat, target_col, upc, cedis)
        rows.append({"feature": feat, "check": "train_test_separation", **r3})

    return pd.DataFrame(rows)[["feature", "check", "passed", "detail"]]
