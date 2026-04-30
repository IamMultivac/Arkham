"""Visualization utilities: forecast plots, residuals, risk flags."""
import logging
from pathlib import Path
from typing import Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def plot_forecast(
    train: pd.DataFrame,
    forecast: pd.DataFrame,
    actual_test: Optional[pd.DataFrame] = None,
    title: str = "",
    save_path: Optional[Path] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(train["date"], train["sell_out_pzs"],
            label="Historical", color="#2c7bb6", lw=1.2, alpha=0.8)
    ax.plot(forecast["date"], forecast["yhat"],
            label="Forecast", color="#d7191c", lw=2)
    ax.fill_between(
        forecast["date"],
        forecast["yhat_lower"],
        forecast["yhat_upper"],
        alpha=0.25, color="#d7191c", label="80% PI",
    )
    if actual_test is not None and len(actual_test) > 0:
        ax.plot(actual_test["date"], actual_test["sell_out_pzs"],
                label="Actual (test)", color="#1a9641", lw=1.5, linestyle="--")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Units sold (pzs)")
    ax.legend(loc="upper left", fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()
    _save_or_show(fig, save_path)


def plot_residuals(
    df: pd.DataFrame,
    title: str = "",
    save_path: Optional[Path] = None,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(df["date"], df["residual"], color="#7b2d8b", lw=1)
    axes[0].axhline(0, color="black", lw=0.8, linestyle="--")
    axes[0].set_title(f"Residuals — {title}", fontweight="bold")
    axes[0].set_ylabel("Actual − Forecast")

    axes[1].hist(df["residual"].dropna(), bins=30, color="#7b2d8b", edgecolor="white", alpha=0.8)
    axes[1].axvline(0, color="black", lw=0.8, linestyle="--")
    axes[1].set_title("Residual distribution", fontweight="bold")

    plt.tight_layout()
    _save_or_show(fig, save_path)


def plot_risk_flags(
    df: pd.DataFrame,
    title: str = "",
    save_path: Optional[Path] = None,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    axes[0].plot(df["date"], df["sell_out_pzs"], color="#2c7bb6", lw=1, label="Sell-out pzs")
    alerts = df[df.get("doc_alert", pd.Series(0, index=df.index)) == 1]
    if len(alerts):
        axes[0].scatter(alerts["date"], alerts["sell_out_pzs"],
                        color="red", s=12, zorder=5, label="Risk alert")
    axes[0].set_ylabel("Units sold")
    axes[0].set_title(title, fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=9)

    if "days_of_cover" in df.columns:
        axes[1].plot(df["date"], df["days_of_cover"], color="#f46d43", lw=1.5, label="Days of Cover")
        if "risk_threshold_days" in df.columns:
            thr = df["risk_threshold_days"].iloc[0]
            axes[1].axhline(thr, color="red", linestyle="--", lw=1.2,
                            label=f"Risk threshold ({thr:.0f} days)")
        axes[1].set_ylabel("Days of Cover")
        axes[1].legend(fontsize=9)
    else:
        axes[1].set_visible(False)

    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()
    _save_or_show(fig, save_path)


def plot_model_comparison(
    metrics_df: pd.DataFrame,
    metric: str = "wape",
    save_path: Optional[Path] = None,
) -> None:
    """Bar chart comparing models by a given metric across SKUs."""
    pivot = metrics_df.pivot_table(
        index="model", values=metric, aggfunc="mean"
    ).sort_values(metric)
    fig, ax = plt.subplots(figsize=(7, 4))
    pivot[metric].plot(kind="barh", ax=ax, color=["#2c7bb6", "#d7191c", "#1a9641"])
    ax.set_title(f"Average {metric.upper()} by model", fontweight="bold")
    ax.set_xlabel(metric.upper())
    plt.tight_layout()
    _save_or_show(fig, save_path)


def plot_supply_orders(
    orders_df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> None:
    top = orders_df.nlargest(20, "order_qty")
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = top["upc"] + "\n" + top["cedis"]
    x = np.arange(len(top))
    ax.bar(x, top["order_qty"], label="Model-driven order", color="#2c7bb6")
    ax.bar(x, top["order_qty_naive"], label="Naive baseline", color="#d7191c", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Order quantity (units)")
    ax.set_title("Top-20 SKUs by recommended order qty", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    _save_or_show(fig, save_path)


def _save_or_show(fig: plt.Figure, save_path: Optional[Path]) -> None:
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        logger.info("Plot saved: %s", save_path)
    else:
        plt.show()
