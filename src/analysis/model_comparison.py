"""
Model comparison utilities: baselines, Diebold-Mariano test,
prediction-interval calibration, and side-by-side visualisation.
"""
import logging
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

from ..models.evaluation import bias, mape, pinball_loss, rmse, service_level_coverage, wape

logger = logging.getLogger(__name__)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

PALETTE = {
    "lgbm":            "#2C7BB6",
    "prophet":         "#D7191C",
    "seasonal_naive":  "#1A9641",
    "moving_average":  "#F46D43",
    "hist_mean":       "#7B2D8B",
}
LINE_STYLES = {
    "lgbm":            "-",
    "prophet":         "--",
    "seasonal_naive":  "-.",
    "moving_average":  ":",
    "hist_mean":       (0, (3, 1, 1, 1)),
}


# ── Baseline models ───────────────────────────────────────────────────────────

def predict_seasonal_naive(train: pd.DataFrame, horizon_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Forecast = same weekday, previous week (lag_7 of the last known values)."""
    tail = train.set_index("date")["sell_out_pzs"]
    std  = float(tail.std()) * 0.3
    preds = []
    for d in horizon_dates:
        ref = d - pd.Timedelta(weeks=1)
        val = float(tail.get(ref, tail.iloc[-1]))
        preds.append({"date": d, "yhat": val,
                      "yhat_lower": max(0.0, val - 1.28 * std),
                      "yhat_upper": val + 1.28 * std})
    return pd.DataFrame(preds)


def predict_moving_average(train: pd.DataFrame, horizon_dates: pd.DatetimeIndex,
                           window: int = 28) -> pd.DataFrame:
    """Forecast = rolling mean of the last `window` training days."""
    val = float(train["sell_out_pzs"].tail(window).mean())
    std = float(train["sell_out_pzs"].tail(window).std()) * 0.5
    return pd.DataFrame([
        {"date": d, "yhat": val,
         "yhat_lower": max(0.0, val - 1.28 * std),
         "yhat_upper": val + 1.28 * std}
        for d in horizon_dates
    ])


def predict_hist_mean(train: pd.DataFrame, horizon_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Forecast = mean of the full training history (naive constant)."""
    val = float(train["sell_out_pzs"].mean())
    std = float(train["sell_out_pzs"].std()) * 0.5
    return pd.DataFrame([
        {"date": d, "yhat": val,
         "yhat_lower": max(0.0, val - 1.28 * std),
         "yhat_upper": val + 1.28 * std}
        for d in horizon_dates
    ])


# ── Full backtest runner ───────────────────────────────────────────────────────

def run_all_models_backtest(
    df_sku: pd.DataFrame,
    upc: str,
    cedis: str,
    n_folds: int = 4,
    horizon_days: int = 42,
    min_train: int = 60,
    include_prophet: bool = True,
) -> pd.DataFrame:
    """
    Expand-window backtest for all models.
    Returns long DataFrame: one row per (model, fold, date).
    """
    from ..models.lgbm_model import LGBMForecaster

    df_sku = df_sku.sort_values("date").reset_index(drop=True)
    n = len(df_sku)
    fold_size = max((n - min_train) // n_folds, horizon_days)
    records = []

    for fold in range(n_folds):
        train_end = min_train + fold * fold_size
        test_end  = min(train_end + horizon_days, n)
        if test_end <= train_end:
            continue

        train = df_sku.iloc[:train_end]
        test  = df_sku.iloc[train_end:test_end].copy()
        horizon_dates = pd.DatetimeIndex(test["date"])
        actual = test["sell_out_pzs"].values
        train_end_date = train["date"].max()

        # Baselines (always run)
        baselines = [
            ("seasonal_naive", predict_seasonal_naive(train, horizon_dates)),
            ("moving_average", predict_moving_average(train, horizon_dates)),
            ("hist_mean",      predict_hist_mean(train, horizon_dates)),
        ]

        # LightGBM
        try:
            m = LGBMForecaster(upc=upc, cedis=cedis)
            m.fit(train)
            fc = m.predict(horizon_dates)
            baselines.append(("lgbm", fc))
        except Exception as exc:
            logger.debug("LGBM fold %d: %s", fold, exc)

        # Prophet (optional)
        if include_prophet:
            try:
                from ..models.prophet_model import ProphetForecaster
                pm = ProphetForecaster(upc=upc, cedis=cedis)
                pm.fit(train)
                fc = pm.predict(horizon_dates)
                baselines.append(("prophet", fc))
            except Exception as exc:
                logger.debug("Prophet fold %d: %s", fold, exc)

        for name, fc_df in baselines:
            sub = test[["date", "sell_out_pzs"]].copy().reset_index(drop=True)
            sub["yhat"]       = fc_df["yhat"].values
            sub["yhat_lower"] = fc_df["yhat_lower"].values
            sub["yhat_upper"] = fc_df["yhat_upper"].values
            sub["residual"]   = sub["sell_out_pzs"] - sub["yhat"]
            sub["model"]      = name
            sub["fold"]       = fold
            sub["train_end_date"] = train_end_date
            sub["day_in_horizon"] = range(1, len(sub) + 1)
            records.append(sub)

    return pd.concat(records, ignore_index=True) if records else pd.DataFrame()


# ── Diebold-Mariano test ───────────────────────────────────────────────────────

def diebold_mariano(
    e1: np.ndarray,
    e2: np.ndarray,
    h: int = 1,
    alternative: str = "less",
) -> Tuple[float, float]:
    """
    Diebold-Mariano test for equal predictive accuracy.

    H0: E[L(e1)] = E[L(e2)]   (both models equally accurate)
    H1 (alternative='less'): E[L(e1)] < E[L(e2)]  (model 1 is better)

    Loss function: squared error.
    Uses Harvey-Leybourne-Newbold small-sample correction.

    Returns (DM statistic, p-value).
    """
    from scipy import stats

    d  = e1 ** 2 - e2 ** 2          # loss differential
    T  = len(d)
    d_bar = d.mean()

    # Newey-West long-run variance up to lag h-1
    gamma_0 = np.var(d, ddof=1)
    gamma_sum = sum(
        (1 - j / h) * np.cov(d[j:], d[:-j], ddof=1)[0, 1]
        for j in range(1, h)
    ) if h > 1 else 0.0
    sigma2 = (gamma_0 + 2 * gamma_sum) / T

    if sigma2 <= 0:
        return np.nan, np.nan

    dm_stat = d_bar / np.sqrt(sigma2)

    # HLN small-sample correction
    k = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm_corrected = dm_stat * k

    # t-distribution with T-1 df
    if alternative == "less":
        p_val = float(stats.t.cdf(dm_corrected, df=T - 1))
    elif alternative == "greater":
        p_val = float(1 - stats.t.cdf(dm_corrected, df=T - 1))
    else:
        p_val = float(2 * stats.t.cdf(-abs(dm_corrected), df=T - 1))

    return float(dm_corrected), p_val


def pairwise_dm(bt: pd.DataFrame, reference: str = "lgbm") -> pd.DataFrame:
    """
    DM test: reference model vs every other model.
    H1: reference has lower squared error than competitor.
    """
    models = [m for m in bt["model"].unique() if m != reference]
    ref_errors = bt[bt["model"] == reference]["residual"].values

    rows = []
    for m in models:
        comp_errors = bt[bt["model"] == m]["residual"].values
        n = min(len(ref_errors), len(comp_errors))
        dm, p = diebold_mariano(ref_errors[:n], comp_errors[:n])
        rows.append({
            "reference": reference,
            "competitor": m,
            "DM_stat": dm,
            "p_value": p,
            "significant_0.05": p < 0.05 if not np.isnan(p) else False,
            "conclusion": (
                f"{reference} significantly better than {m}" if p < 0.05
                else "No significant difference"
            ),
        })
    return pd.DataFrame(rows)


# ── Calibration ───────────────────────────────────────────────────────────────

def calibration_by_quantile(
    bt: pd.DataFrame,
    model: str,
    quantiles: Optional[List[float]] = None,
) -> pd.DataFrame:
    """
    Reliability diagram data: for each nominal quantile q, compute actual coverage.
    We re-derive intervals at each quantile using the stored residual std
    (Gaussian assumption for LightGBM, or use the stored lower/upper for Prophet).
    """
    from scipy import stats as sp_stats

    sub = bt[bt["model"] == model].copy()
    resid = sub["residual"].values
    resid_std = np.std(resid)

    if quantiles is None:
        quantiles = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

    rows = []
    for q in quantiles:
        z = sp_stats.norm.ppf((1 + q) / 2)
        upper = sub["yhat"] + z * resid_std
        coverage = float((sub["sell_out_pzs"] <= upper).mean())
        rows.append({"nominal_quantile": q, "actual_coverage": coverage})
    return pd.DataFrame(rows)


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_all_model_forecasts(
    bt: pd.DataFrame,
    history: pd.DataFrame,
    fold: int,
    title: str = "",
    save_path=None,
) -> None:
    """Overlay all model forecasts for a single fold."""
    models = bt["model"].unique()
    fold_bt = bt[bt["fold"] == fold].sort_values("date")
    if fold_bt.empty:
        return

    train_end = fold_bt["train_end_date"].iloc[0]
    ctx = history[history["date"] <= train_end].tail(90)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(ctx["date"], ctx["sell_out_pzs"], color="#CCCCCC", lw=1, label="Training context")
    ax.axvline(train_end, color="#AAAAAA", lw=1, linestyle=":")

    # Actual
    test_actual = fold_bt.drop_duplicates("date").sort_values("date")
    ax.plot(test_actual["date"], test_actual["sell_out_pzs"],
            color="black", lw=2, label="Actual", zorder=10)

    for model in models:
        sub = fold_bt[fold_bt["model"] == model].sort_values("date")
        c = PALETTE.get(model, "#888888")
        ls = LINE_STYLES.get(model, "-")
        ax.plot(sub["date"], sub["yhat"], color=c, lw=1.8, linestyle=ls, label=model)

    ax.set_title(title or f"All models — fold {fold + 1}", fontsize=12, fontweight="bold")
    ax.set_ylabel("pzs")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    plt.tight_layout()
    _save(fig, save_path)


def plot_metric_comparison(
    bt: pd.DataFrame,
    metrics: Optional[List[str]] = None,
    save_path=None,
) -> pd.DataFrame:
    """Bar chart comparing all models on all metrics; also returns the summary table."""
    if metrics is None:
        metrics = ["wape", "mape", "bias", "rmse", "service_level_coverage"]

    model_order = ["hist_mean", "moving_average", "seasonal_naive", "lgbm", "prophet"]
    present_models = [m for m in model_order if m in bt["model"].unique()]

    rows = []
    for model in bt["model"].unique():
        sub = bt[bt["model"] == model]
        row = {"model": model}
        a, p, u = sub["sell_out_pzs"].values, sub["yhat"].values, sub["yhat_upper"].values
        row["wape"]   = wape(a, p)
        row["mape"]   = mape(a, p)
        row["bias"]   = bias(a, p)
        row["rmse"]   = rmse(a, p)
        row["pinball_80"] = pinball_loss(a, p, 0.80)
        row["sl_coverage"] = service_level_coverage(a, u)
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("model")

    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, metric in zip(axes, metrics):
        vals = summary.reindex(present_models)[metric].dropna()
        colors = [PALETTE.get(m, "#888888") for m in vals.index]
        bars = ax.bar(vals.index, vals.values, color=colors, alpha=0.85, width=0.6)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=7)
        ax.set_title(metric.upper(), fontsize=10, fontweight="bold")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=30)
        ax.axhline(0, color="black", lw=0.5)

    fig.suptitle("Model comparison — all metrics", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, save_path)
    return summary.reset_index()


def plot_calibration(
    bt: pd.DataFrame,
    models: Optional[List[str]] = None,
    save_path=None,
) -> None:
    """Reliability diagram: nominal PI quantile vs actual coverage."""
    if models is None:
        models = list(bt["model"].unique())

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], color="black", lw=1.5, linestyle="--", label="Perfect calibration")

    for model in models:
        if model not in bt["model"].values:
            continue
        cal = calibration_by_quantile(bt, model)
        c = PALETTE.get(model, "#888888")
        ax.plot(cal["nominal_quantile"], cal["actual_coverage"],
                color=c, lw=2, marker="o", ms=6, label=model)

    ax.fill_between([0, 1], [0, 1], [0, 1], alpha=0.05, color="green")
    ax.set_xlabel("Nominal quantile (PI half-width)")
    ax.set_ylabel("Actual coverage")
    ax.set_title("Prediction interval calibration\n(above diagonal = conservative, below = over-confident)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.0, 1.05)
    plt.tight_layout()
    _save(fig, save_path)


def plot_wape_by_horizon(
    bt: pd.DataFrame,
    save_path=None,
) -> None:
    """WAPE by forecast day (1→H) for each model — shows how accuracy decays."""
    models = bt["model"].unique()
    max_day = bt["day_in_horizon"].max()

    fig, ax = plt.subplots(figsize=(11, 5))
    for model in models:
        sub = bt[bt["model"] == model]
        day_metrics = []
        for day in range(1, max_day + 1):
            d = sub[sub["day_in_horizon"] == day]
            if len(d) < 2:
                continue
            day_metrics.append({"day": day,
                                 "wape": wape(d["sell_out_pzs"].values, d["yhat"].values)})
        if not day_metrics:
            continue
        dm = pd.DataFrame(day_metrics)
        c  = PALETTE.get(model, "#888888")
        ls = LINE_STYLES.get(model, "-")
        ax.plot(dm["day"], dm["wape"], color=c, lw=1.8, linestyle=ls, label=model)

    ax.axvline(7, color="#AAAAAA", lw=0.8, linestyle="--")
    ax.axvline(14, color="#AAAAAA", lw=0.8, linestyle=":")
    ax.axvline(28, color="#AAAAAA", lw=0.8, linestyle="-.")
    ax.set_xlabel("Forecast day in horizon (1 = day after last training observation)")
    ax.set_ylabel("WAPE")
    ax.set_title("Accuracy decay by forecast horizon — all models", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, ncol=2)
    plt.tight_layout()
    _save(fig, save_path)


def _save(fig, save_path):
    if save_path:
        from pathlib import Path
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
