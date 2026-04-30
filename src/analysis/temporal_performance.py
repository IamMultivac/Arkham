"""Model performance over time: rolling metrics, fold comparison, bias drift."""
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..models.evaluation import bias, mape, wape

logger = logging.getLogger(__name__)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

PALETTE = ["#2C7BB6", "#D7191C", "#1A9641", "#F46D43", "#7B2D8B"]


def run_expanding_backtest(
    df_sku: pd.DataFrame,
    upc: str,
    cedis: str,
    n_folds: int = 4,
    horizon_days: int = 42,
    min_train: int = 60,
    use_prophet: bool = False,
) -> pd.DataFrame:
    """
    Return a long DataFrame with one row per (fold, date) containing
    actual, yhat, yhat_lower, yhat_upper, residual, and fold metrics.
    """
    from ..models.lgbm_model import LGBMForecaster
    from ..models.prophet_model import ProphetForecaster

    df_sku = df_sku.sort_values("date").reset_index(drop=True)
    n = len(df_sku)
    fold_size = max((n - min_train) // n_folds, horizon_days)

    records = []
    for fold in range(n_folds):
        train_end = min_train + fold * fold_size
        test_end = min(train_end + horizon_days, n)
        if test_end <= train_end:
            continue

        train = df_sku.iloc[:train_end]
        test = df_sku.iloc[train_end:test_end].copy()

        for Cls, name in [(LGBMForecaster, "lgbm")] + (
            [(ProphetForecaster, "prophet")] if use_prophet else []
        ):
            try:
                m = Cls(upc=upc, cedis=cedis)
                m.fit(train)
                fc = m.predict(pd.DatetimeIndex(test["date"]))
                sub = test[["date", "sell_out_pzs"]].copy()
                sub["yhat"] = fc["yhat"].values
                sub["yhat_lower"] = fc["yhat_lower"].values
                sub["yhat_upper"] = fc["yhat_upper"].values
                sub["residual"] = sub["sell_out_pzs"] - sub["yhat"]
                sub["fold"] = fold
                sub["model"] = name
                sub["train_end_date"] = train["date"].max()
                records.append(sub)
            except Exception as exc:
                logger.debug("Fold %d %s %s/%s: %s", fold, name, upc, cedis, exc)

    return pd.concat(records, ignore_index=True) if records else pd.DataFrame()


def compute_rolling_metrics(
    bt: pd.DataFrame,
    window: int = 30,
    model: str = "lgbm",
) -> pd.DataFrame:
    """Rolling WAPE and bias over the concatenated backtest horizon."""
    sub = bt[bt["model"] == model].sort_values("date").copy()
    results = []
    dates = sub["date"].sort_values().unique()
    for i in range(window, len(dates) + 1):
        w = sub[sub["date"].isin(dates[i - window: i])]
        if len(w) < 5:
            continue
        results.append({
            "date": dates[i - 1],
            "wape": wape(w["sell_out_pzs"].values, w["yhat"].values),
            "bias": bias(w["sell_out_pzs"].values, w["yhat"].values),
            "mape": mape(w["sell_out_pzs"].values, w["yhat"].values),
            "n": len(w),
        })
    return pd.DataFrame(results)


def plot_fold_comparison(
    bt: pd.DataFrame,
    history: pd.DataFrame,
    title: str = "",
    save_path: Optional[Path] = None,
) -> None:
    """
    One panel per fold: historical context (grey) + actual (green dashed)
    + forecast band (blue) with per-fold WAPE annotation.
    """
    folds = sorted(bt["fold"].unique())
    n = len(folds)
    fig, axes = plt.subplots(n, 1, figsize=(13, 3.5 * n), sharex=False)
    if n == 1:
        axes = [axes]

    for ax, fold in zip(axes, folds):
        sub = bt[bt["fold"] == fold].sort_values("date")
        if sub.empty:
            continue

        train_end = sub["train_end_date"].iloc[0]
        ctx = history[history["date"] <= train_end].tail(90)

        ax.plot(ctx["date"], ctx["sell_out_pzs"],
                color="#AAAAAA", lw=1, label="Training context")
        ax.axvline(train_end, color="#AAAAAA", lw=1, linestyle=":")

        ax.fill_between(sub["date"], sub["yhat_lower"], sub["yhat_upper"],
                        alpha=0.25, color=PALETTE[0], label="80% PI")
        ax.plot(sub["date"], sub["yhat"],
                color=PALETTE[0], lw=2, label="Forecast")
        ax.plot(sub["date"], sub["sell_out_pzs"],
                color=PALETTE[2], lw=1.5, linestyle="--", label="Actual")

        w = wape(sub["sell_out_pzs"].values, sub["yhat"].values)
        b = bias(sub["sell_out_pzs"].values, sub["yhat"].values)
        ax.set_title(
            f"Fold {fold + 1}  |  train through {train_end.date()}  "
            f"|  WAPE = {w:.3f}  |  bias = {b:+.1f} pzs/day",
            fontsize=10, fontweight="bold",
        )
        ax.set_ylabel("pzs")
        ax.legend(fontsize=8, loc="upper left")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, save_path)


def plot_rolling_metrics(
    rolling: pd.DataFrame,
    window: int = 30,
    title: str = "",
    save_path: Optional[Path] = None,
) -> None:
    """Two-panel: rolling WAPE (top) and rolling bias (bottom)."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    axes[0].plot(rolling["date"], rolling["wape"], color=PALETTE[0], lw=1.5)
    axes[0].axhline(rolling["wape"].mean(), color=PALETTE[0], lw=0.8,
                    linestyle="--", alpha=0.6, label=f"mean = {rolling['wape'].mean():.3f}")
    axes[0].set_ylabel(f"Rolling {window}-day WAPE")
    axes[0].set_title(title or f"Model performance over time (rolling {window} days)",
                      fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=9)
    axes[0].set_ylim(bottom=0)

    axes[1].plot(rolling["date"], rolling["bias"], color=PALETTE[1], lw=1.5)
    axes[1].axhline(0, color="black", lw=0.8, linestyle="--")
    axes[1].axhline(rolling["bias"].mean(), color=PALETTE[1], lw=0.8,
                    linestyle="--", alpha=0.6, label=f"mean bias = {rolling['bias'].mean():+.1f}")
    axes[1].set_ylabel(f"Rolling {window}-day bias (pzs/day)")
    axes[1].set_xlabel("Date")
    axes[1].legend(fontsize=9)

    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()
    _save(fig, save_path)


def plot_residual_analysis(
    bt: pd.DataFrame,
    model: str = "lgbm",
    title: str = "",
    save_path: Optional[Path] = None,
) -> None:
    """Four-panel residual diagnostic: scatter, histogram, ACF, QQ."""
    from scipy import stats

    sub = bt[bt["model"] == model].sort_values("date")
    resid = sub["residual"].dropna().values

    fig = plt.figure(figsize=(13, 9))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)

    # 1. Residuals over time
    ax1 = fig.add_subplot(gs[0, :])
    ax1.scatter(sub["date"], sub["residual"], alpha=0.35, s=10,
                c=sub["fold"].map({f: PALETTE[i % len(PALETTE)]
                                   for i, f in enumerate(sorted(sub["fold"].unique()))}))
    ax1.axhline(0, color="black", lw=0.8, linestyle="--")
    # Colour legend by fold
    for i, fold in enumerate(sorted(sub["fold"].unique())):
        ax1.scatter([], [], color=PALETTE[i % len(PALETTE)],
                    label=f"Fold {fold + 1}", s=20)
    ax1.legend(fontsize=8, ncol=4, loc="upper right")
    ax1.set_ylabel("Actual − Forecast  (pzs)")
    ax1.set_title("Residuals over time (coloured by fold)", fontsize=10, fontweight="bold")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    # 2. Histogram
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.hist(resid, bins=40, color=PALETTE[0], edgecolor="white", alpha=0.8)
    ax2.axvline(0, color="black", lw=0.8, linestyle="--")
    ax2.axvline(resid.mean(), color=PALETTE[1], lw=1.5,
                linestyle="--", label=f"mean={resid.mean():+.1f}")
    ax2.set_xlabel("Residual (pzs)")
    ax2.set_ylabel("Count")
    ax2.set_title("Residual distribution", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8)

    # 3. ACF (manual — avoids statsmodels import overhead)
    ax3 = fig.add_subplot(gs[1, 1])
    max_lag = min(30, len(resid) // 3)
    lags = range(1, max_lag + 1)
    acf_vals = [pd.Series(resid).autocorr(lag=l) for l in lags]
    ax3.bar(list(lags), acf_vals, color=PALETTE[0], alpha=0.7)
    ci = 1.96 / np.sqrt(len(resid))
    ax3.axhline(ci, color=PALETTE[1], linestyle="--", lw=0.8, label="95% CI")
    ax3.axhline(-ci, color=PALETTE[1], linestyle="--", lw=0.8)
    ax3.axhline(0, color="black", lw=0.5)
    ax3.set_xlabel("Lag (days)")
    ax3.set_ylabel("Autocorrelation")
    ax3.set_title("Residual ACF — are errors structured?", fontsize=10, fontweight="bold")
    ax3.legend(fontsize=8)

    fig.suptitle(title or "Residual diagnostics", fontsize=13, fontweight="bold")
    _save(fig, save_path)


def plot_metrics_by_fold(
    bt: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> None:
    """Bar chart: WAPE per fold per model side-by-side."""
    models = bt["model"].unique()
    folds = sorted(bt["fold"].unique())
    fold_metrics = []
    for model in models:
        for fold in folds:
            sub = bt[(bt["model"] == model) & (bt["fold"] == fold)]
            if sub.empty:
                continue
            fold_metrics.append({
                "model": model, "fold": fold + 1,
                "wape": wape(sub["sell_out_pzs"].values, sub["yhat"].values),
                "bias": bias(sub["sell_out_pzs"].values, sub["yhat"].values),
            })
    df_fm = pd.DataFrame(fold_metrics)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, label in [
        (axes[0], "wape", "WAPE"),
        (axes[1], "bias", "Bias (pzs/day)"),
    ]:
        pivot = df_fm.pivot(index="fold", columns="model", values=metric)
        pivot.plot(kind="bar", ax=ax, color=PALETTE[:len(models)],
                   edgecolor="white", width=0.6)
        ax.set_xlabel("Fold")
        ax.set_ylabel(label)
        ax.set_title(f"{label} by fold", fontsize=11, fontweight="bold")
        ax.axhline(0, color="black", lw=0.5)
        ax.legend(title="Model", fontsize=8)
        ax.tick_params(axis="x", rotation=0)

    plt.tight_layout()
    _save(fig, save_path)


def _save(fig: plt.Figure, save_path: Optional[Path]) -> None:
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved: %s", save_path)
    else:
        plt.show()
