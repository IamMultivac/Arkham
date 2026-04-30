"""SHAP-based feature importance analysis for LightGBM forecasters."""
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data.features import LGBM_FEATURE_COLS

logger = logging.getLogger(__name__)

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

PALETTE = {
    "navy": "#1B2A4A",
    "blue": "#2C7BB6",
    "teal": "#1A9641",
    "orange": "#F46D43",
    "red": "#D7191C",
    "light": "#F5F7FA",
}


def compute_shap(
    model,  # fitted LGBMForecaster
    df: pd.DataFrame,
    max_rows: int = 2000,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Return (shap_values array, X DataFrame) for a fitted LGBMForecaster."""
    import shap

    feats = [c for c in LGBM_FEATURE_COLS if c in df.columns]
    X = df[feats].dropna().tail(max_rows)

    explainer = shap.TreeExplainer(model._model)
    sv = explainer.shap_values(X)
    return sv, X


def plot_importance_bar(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    top_n: int = 15,
    title: str = "Mean |SHAP| — global feature importance",
    save_path: Optional[Path] = None,
) -> None:
    """Horizontal bar chart of mean absolute SHAP value per feature."""
    mean_abs = pd.Series(np.abs(shap_values).mean(axis=0), index=X.columns)
    top = mean_abs.nlargest(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(8, top_n * 0.45 + 1))
    bars = ax.barh(top.index, top.values, color=PALETTE["blue"], alpha=0.85)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set_xlabel("Mean |SHAP value|  (impact on model output, units = pzs)")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.axvline(0, color="black", lw=0.5)
    plt.tight_layout()
    _save(fig, save_path)


def plot_beeswarm(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    top_n: int = 15,
    title: str = "SHAP summary — feature impact distribution",
    save_path: Optional[Path] = None,
) -> None:
    """Dot-plot (beeswarm approximation) coloured by feature value."""
    import shap

    mean_abs = pd.Series(np.abs(shap_values).mean(axis=0), index=X.columns)
    top_feats = mean_abs.nlargest(top_n).index.tolist()
    idx = [list(X.columns).index(f) for f in top_feats]

    sv_top = shap_values[:, idx]
    X_top = X[top_feats]

    fig, ax = plt.subplots(figsize=(10, top_n * 0.45 + 1.5))
    shap.summary_plot(
        sv_top, X_top,
        plot_type="dot",
        show=False,
        color_bar=True,
        plot_size=None,
    )
    plt.title(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, save_path)


def plot_waterfall(
    model,
    X: pd.DataFrame,
    row_idx: int = -1,
    title: str = "SHAP waterfall — single-prediction decomposition",
    save_path: Optional[Path] = None,
) -> None:
    """Waterfall chart for one prediction: how each feature pushed the output."""
    import shap

    explainer = shap.TreeExplainer(model._model)
    row = X.iloc[[row_idx]]
    sv = explainer(row)

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.waterfall_plot(sv[0], show=False, max_display=15)
    plt.title(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, save_path)


def plot_dependence(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    feature: str,
    interaction_feature: str = "promo_flag",
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
) -> None:
    """Scatter: feature value vs SHAP value, coloured by an interaction feature."""
    if feature not in X.columns:
        logger.warning("Feature %s not in X", feature)
        return

    feat_idx = list(X.columns).index(feature)
    sv_feat = shap_values[:, feat_idx]
    feat_vals = X[feature].values

    color_vals = X[interaction_feature].values if interaction_feature in X.columns else None

    fig, ax = plt.subplots(figsize=(8, 4))
    sc = ax.scatter(
        feat_vals, sv_feat,
        c=color_vals, cmap="RdYlGn", alpha=0.4, s=12, rasterized=True,
    )
    if color_vals is not None:
        plt.colorbar(sc, ax=ax, label=interaction_feature)
    ax.axhline(0, color="black", lw=0.8, linestyle="--")
    ax.set_xlabel(feature)
    ax.set_ylabel(f"SHAP value for {feature}  (Δ pzs)")
    ax.set_title(title or f"SHAP dependence: {feature} (coloured by {interaction_feature})",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    _save(fig, save_path)


def plot_top_dependences(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    top_n: int = 4,
    interaction_feature: str = "promo_flag",
    save_path_prefix: Optional[Path] = None,
) -> None:
    """Dependence plots for the top-N most important features."""
    mean_abs = pd.Series(np.abs(shap_values).mean(axis=0), index=X.columns)
    top_feats = mean_abs.nlargest(top_n).index.tolist()
    for feat in top_feats:
        sp = save_path_prefix.parent / f"{save_path_prefix.name}_{feat}.png" if save_path_prefix else None
        plot_dependence(shap_values, X, feat, interaction_feature, save_path=sp)


def _save(fig: plt.Figure, save_path: Optional[Path]) -> None:
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved: %s", save_path)
    else:
        plt.show()
