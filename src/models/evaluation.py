"""Forecast evaluation metrics: WAPE, MAPE, bias, pinball loss, service-level coverage."""
from typing import Dict

import numpy as np
import pandas as pd


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Weighted Absolute Percentage Error — robust to zero actuals."""
    denom = np.abs(actual).sum()
    return float(np.abs(actual - predicted).sum() / denom) if denom > 0 else np.nan


def mape(actual: np.ndarray, predicted: np.ndarray, eps: float = 1.0) -> float:
    """Mean Absolute Percentage Error clipped at eps to avoid division-by-zero."""
    denom = np.maximum(np.abs(actual), eps)
    return float(np.mean(np.abs(actual - predicted) / denom))


def bias(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean signed error: positive = systematic over-forecast."""
    return float((predicted - actual).mean())


def pinball_loss(actual: np.ndarray, predicted: np.ndarray, quantile: float = 0.80) -> float:
    errors = actual - predicted
    return float(np.mean(np.where(errors >= 0, quantile * errors, (quantile - 1) * errors)))


def service_level_coverage(actual: np.ndarray, upper: np.ndarray) -> float:
    """Fraction of actuals below the upper prediction interval."""
    return float(np.mean(actual <= upper))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def evaluate(
    actual: np.ndarray,
    predicted: np.ndarray,
    upper: np.ndarray,
    quantile: float = 0.80,
) -> Dict[str, float]:
    return {
        "wape": wape(actual, predicted),
        "mape": mape(actual, predicted),
        "bias": bias(actual, predicted),
        f"pinball_{int(quantile*100)}": pinball_loss(actual, predicted, quantile),
        "service_level_coverage": service_level_coverage(actual, upper),
        "rmse": rmse(actual, predicted),
        "n_samples": len(actual),
    }


def aggregate_backtest_metrics(records: list) -> pd.DataFrame:
    """Summarise per-fold metrics into a mean ± std table."""
    df = pd.DataFrame(records)
    numeric = df.select_dtypes(include="number").columns.tolist()
    return df.groupby(["upc", "cedis", "model"])[numeric].mean().reset_index()
