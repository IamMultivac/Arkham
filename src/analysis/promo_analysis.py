"""Promotional effect analysis: lift, event study, price elasticity."""
import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

PALETTE = {
    "promo": "#D7191C",
    "no_promo": "#2C7BB6",
    "neutral": "#AAAAAA",
    "teal": "#1A9641",
    "orange": "#F46D43",
}


def compute_promo_lift(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per (upc, cedis): mean sell-out on promo vs non-promo days and lift %.
    Requires columns: upc, cedis, sell_out_pzs, promo_flag.
    """
    agg = (
        df.groupby(["upc", "cedis", "promo_flag"])["sell_out_pzs"]
        .agg(["mean", "median", "std", "count"])
        .reset_index()
    )
    promo = agg[agg["promo_flag"] == 1].rename(
        columns={"mean": "promo_mean", "median": "promo_median",
                 "std": "promo_std", "count": "promo_days"}
    )
    base = agg[agg["promo_flag"] == 0].rename(
        columns={"mean": "base_mean", "median": "base_median",
                 "std": "base_std", "count": "base_days"}
    )
    merged = base.merge(promo[["upc", "cedis", "promo_mean", "promo_median", "promo_days"]],
                        on=["upc", "cedis"], how="left")
    merged["lift_pct"] = (
        (merged["promo_mean"] - merged["base_mean"]) / merged["base_mean"].clip(lower=0.01) * 100
    )
    return merged.drop(columns=["promo_flag"])


def plot_promo_distribution(
    df: pd.DataFrame,
    upc: str,
    cedis: str,
    save_path: Optional[Path] = None,
) -> None:
    """Box + strip plot: sell-out distribution on promo vs non-promo days."""
    sub = df[(df["upc"] == upc) & (df["cedis"] == cedis)].copy()
    promo = sub[sub["promo_flag"] == 1]["sell_out_pzs"].dropna()
    base = sub[sub["promo_flag"] == 0]["sell_out_pzs"].dropna()

    fig, ax = plt.subplots(figsize=(7, 5))
    positions = [1, 2]
    bp = ax.boxplot([base, promo], positions=positions, widths=0.4,
                    patch_artist=True, notch=False,
                    medianprops=dict(color="white", lw=2))
    bp["boxes"][0].set_facecolor(PALETTE["no_promo"])
    bp["boxes"][1].set_facecolor(PALETTE["promo"])

    # Jitter strip
    for vals, pos in [(base, 1), (promo, 2)]:
        jitter = np.random.uniform(-0.15, 0.15, size=min(len(vals), 400))
        sample = vals.sample(min(len(vals), 400), random_state=42)
        ax.scatter(pos + jitter, sample, alpha=0.2, s=6,
                   color=PALETTE["no_promo"] if pos == 1 else PALETTE["promo"],
                   zorder=3)

    lift = (promo.mean() - base.mean()) / base.mean() * 100 if base.mean() > 0 else 0
    ax.set_xticks(positions)
    ax.set_xticklabels([
        f"Non-promo\n(n={len(base):,} days)",
        f"Promo\n(n={len(promo):,} days)",
    ])
    ax.set_ylabel("Daily sell-out (pzs)")
    ax.set_title(
        f"Promo effect — {upc} / {cedis}\n"
        f"Lift: {lift:+.1f}%  |  "
        f"Non-promo mean: {base.mean():.0f}  |  Promo mean: {promo.mean():.0f}",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    _save(fig, save_path)


def plot_promo_event_study(
    df: pd.DataFrame,
    upc: str,
    cedis: str,
    window: int = 14,
    save_path: Optional[Path] = None,
) -> None:
    """
    Event study: average sell-out in [-window, +window] days around
    each promo start event (0→1 transition in promo_flag).
    Shows demand build-up before, spike during, and decay after.
    """
    sub = (
        df[(df["upc"] == upc) & (df["cedis"] == cedis)]
        .sort_values("date")
        .reset_index(drop=True)
        .copy()
    )
    sub["promo_start"] = (sub["promo_flag"] == 1) & (sub["promo_flag"].shift(1) == 0)
    event_indices = sub.index[sub["promo_start"]].tolist()

    if not event_indices:
        logger.warning("No promo starts found for %s/%s", upc, cedis)
        return

    offset_range = range(-window, window + 1)
    buckets = {o: [] for o in offset_range}

    for ei in event_indices:
        for offset in offset_range:
            idx = ei + offset
            if 0 <= idx < len(sub):
                buckets[offset].append(sub.loc[idx, "sell_out_pzs"])

    offsets = list(offset_range)
    means = [np.mean(buckets[o]) if buckets[o] else np.nan for o in offsets]
    sems = [np.std(buckets[o]) / np.sqrt(len(buckets[o])) if len(buckets[o]) > 1 else 0
            for o in offsets]

    fig, ax = plt.subplots(figsize=(10, 4))
    means_arr = np.array(means)
    sems_arr = np.array(sems)

    color_arr = [PALETTE["promo"] if o >= 0 else PALETTE["no_promo"] for o in offsets]
    ax.bar(offsets, means_arr, color=color_arr, alpha=0.7, width=0.85)
    ax.errorbar(offsets, means_arr, yerr=1.96 * sems_arr,
                fmt="none", color="#333333", capsize=3, lw=1)
    ax.axvline(-0.5, color="black", lw=1.5, linestyle="--", label="Promo start")
    ax.set_xlabel("Days relative to promo start")
    ax.set_ylabel("Avg sell-out (pzs)")
    ax.set_title(
        f"Promo event study — {upc} / {cedis}\n"
        f"{len(event_indices)} promo events, ±{window} day window",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=9)
    plt.tight_layout()
    _save(fig, save_path)


def plot_price_elasticity(
    df: pd.DataFrame,
    upc: str,
    cedis: str,
    save_path: Optional[Path] = None,
) -> None:
    """Scatter of normalised price vs sell-out, split by promo flag."""
    sub = df[(df["upc"] == upc) & (df["cedis"] == cedis)].copy()
    sub = sub[sub["sell_out_pzs"] > 0].dropna(subset=["final_price", "sell_out_pzs"])

    if len(sub) < 10:
        logger.warning("Insufficient data for price elasticity plot: %s/%s", upc, cedis)
        return

    # Normalise price so multiple SKUs are comparable
    p_mean = sub["final_price"].mean()
    sub["price_norm_plot"] = sub["final_price"] / p_mean

    fig, ax = plt.subplots(figsize=(8, 5))
    for flag, label, color in [
        (0, "Non-promo", PALETTE["no_promo"]),
        (1, "Promo", PALETTE["promo"]),
    ]:
        s = sub[sub["promo_flag"] == flag]
        if s.empty:
            continue
        ax.scatter(s["price_norm_plot"], s["sell_out_pzs"],
                   alpha=0.3, s=12, color=color, label=label)
        # Regression line — skip if price has no meaningful variation
        if len(s) > 5 and s["price_norm_plot"].std() > 0.01:
            m, b = np.polyfit(s["price_norm_plot"], s["sell_out_pzs"], 1)
            x_range = np.linspace(s["price_norm_plot"].min(), s["price_norm_plot"].max(), 100)
            ax.plot(x_range, m * x_range + b, color=color, lw=2)

    ax.set_xlabel(f"Price (normalised to mean = {p_mean:.2f})")
    ax.set_ylabel("Daily sell-out (pzs)")
    ax.set_title(f"Price elasticity — {upc} / {cedis}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    _save(fig, save_path)


def plot_portfolio_lift(
    lift_df: pd.DataFrame,
    top_n: int = 20,
    save_path: Optional[Path] = None,
) -> None:
    """Horizontal bar chart: promo lift % by SKU-DC pair, sorted by lift."""
    plot_df = lift_df.dropna(subset=["lift_pct"]).copy()
    plot_df["label"] = plot_df["upc"].astype(str) + " / " + plot_df["cedis"]
    plot_df = plot_df.nlargest(top_n, "lift_pct").sort_values("lift_pct")

    fig, ax = plt.subplots(figsize=(9, max(4, len(plot_df) * 0.45)))
    colors = [PALETTE["teal"] if v >= 0 else PALETTE["promo"] for v in plot_df["lift_pct"]]
    bars = ax.barh(plot_df["label"], plot_df["lift_pct"], color=colors, alpha=0.85)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Promo lift (%)")
    ax.set_title(f"Top-{top_n} SKU-DC pairs by promo lift", fontsize=11, fontweight="bold")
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
