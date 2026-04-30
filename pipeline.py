"""
End-to-end pipeline: ingest → features → backtest → forecast → stock-out → supply order.

Usage:
    python pipeline.py [--skip-prophet] [--max-skus N]

Outputs (in ./outputs/):
    supply_order_recommendation.csv  — primary deliverable
    forecasts.csv                    — per-SKU daily forecasts
    backtest_metrics.csv             — per-fold evaluation metrics
    model_selection.csv              — chosen model per SKU-DC pair
    stockout_metrics.csv             — stock-out detection performance
    plots/                           — forecast, residual, risk-flag charts
"""
import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.config import (
    BACKTEST_FOLDS,
    FORECAST_HORIZON_WEEKS,
    MIN_TRAIN_ROWS,
    OUTPUT_DIR,
    PLOTS_DIR,
)
from src.data.features import build_feature_matrix
from src.data.ingestion import load_all
from src.data.preparation import (
    aggregate_inventory_to_dc,
    build_master_series,
    fill_missing_dates,
    handle_outliers,
)
from src.models.evaluation import aggregate_backtest_metrics, evaluate
from src.models.stockout import (
    evaluate_stockout_detection,
    flag_stockout_risk,
    isolation_forest_alerts,
)
from src.reporting.plots import (
    plot_forecast,
    plot_model_comparison,
    plot_risk_flags,
    plot_supply_orders,
)
from src.supply_order import generate_supply_orders

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("pipeline")


# ─── Backtest ─────────────────────────────────────────────────────────────────

def _run_backtest_for_sku(
    df_sku: pd.DataFrame,
    upc: str,
    cedis: str,
    use_prophet: bool = True,
    n_folds: int = BACKTEST_FOLDS,
    horizon_weeks: int = FORECAST_HORIZON_WEEKS,
) -> Dict[str, List[dict]]:
    from src.models.lgbm_model import LGBMForecaster
    from src.models.prophet_model import ProphetForecaster

    horizon_days = horizon_weeks * 7
    df_sku = df_sku.sort_values("date").reset_index(drop=True)
    n = len(df_sku)
    fold_size = max((n - MIN_TRAIN_ROWS) // n_folds, horizon_days)
    results: Dict[str, List[dict]] = {"lgbm": []}
    if use_prophet:
        results["prophet"] = []

    candidates = {"lgbm": LGBMForecaster}
    if use_prophet:
        candidates["prophet"] = ProphetForecaster

    for fold in range(n_folds):
        train_end = MIN_TRAIN_ROWS + fold * fold_size
        test_end = min(train_end + horizon_days, n)
        if test_end <= train_end or train_end >= n:
            continue

        train = df_sku.iloc[:train_end]
        test = df_sku.iloc[train_end:test_end]
        if len(test) == 0:
            continue

        horizon_dates = pd.DatetimeIndex(test["date"])
        actual = test["sell_out_pzs"].values

        for key, Cls in candidates.items():
            try:
                m = Cls(upc=upc, cedis=cedis)
                m.fit(train)
                fc = m.predict(horizon_dates)
                metrics = evaluate(actual, fc["yhat"].values, fc["yhat_upper"].values)
                metrics.update({"fold": fold, "upc": upc, "cedis": cedis, "model": key})
                results[key].append(metrics)
            except Exception as exc:
                logger.debug("[%s] fold=%d %s/%s: %s", key, fold, upc, cedis, exc)

    return results


def _select_best_model(results: Dict[str, List[dict]]) -> str:
    best, best_wape = "lgbm", float("inf")
    for model_name, folds in results.items():
        if not folds:
            continue
        avg_wape = np.mean([f["wape"] for f in folds if not np.isnan(f.get("wape", np.nan))])
        if avg_wape < best_wape:
            best_wape = avg_wape
            best = model_name
    return best


# ─── Main ─────────────────────────────────────────────────────────────────────

def main(use_prophet: bool = True, max_skus: int = 0) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)

    # ── 1. Ingest ──────────────────────────────────────────────────────────────
    logger.info("=== STEP 1: Data ingestion ===")
    sell_out, inventory, store_catalog, upc_catalog = load_all()

    # ── 2. Prepare ─────────────────────────────────────────────────────────────
    logger.info("=== STEP 2: Data preparation ===")
    dc_inventory = aggregate_inventory_to_dc(inventory, store_catalog)
    master = build_master_series(sell_out, dc_inventory, upc_catalog)
    master = handle_outliers(master)
    master = fill_missing_dates(master)
    master = build_feature_matrix(master)

    # ── 3. SKU list ────────────────────────────────────────────────────────────
    sku_pairs: List[Tuple[str, str]] = list(
        master.groupby(["upc", "cedis"]).groups.keys()
    )
    if max_skus:
        sku_pairs = sku_pairs[:max_skus]
    logger.info("SKU-DC pairs to model: %s", len(sku_pairs))

    # ── 4. Backtest + final forecast ───────────────────────────────────────────
    logger.info("=== STEP 3: Backtesting & forecasting ===")
    all_backtest: List[dict] = []
    all_forecasts: Dict[Tuple[str, str], pd.DataFrame] = {}
    model_selections: List[dict] = []

    sku_groups = master.groupby(["upc", "cedis"])

    for upc, cedis in sku_pairs:
        df_sku = sku_groups.get_group((upc, cedis)).copy()
        if len(df_sku) < MIN_TRAIN_ROWS:
            logger.info("Skip %s/%s: only %d rows", upc, cedis, len(df_sku))
            continue

        logger.info("Modeling %s / %s (%d rows)", upc, cedis, len(df_sku))
        bt = _run_backtest_for_sku(df_sku, upc, cedis, use_prophet=use_prophet)

        for folds in bt.values():
            all_backtest.extend(folds)

        best = _select_best_model(bt)
        model_selections.append({"upc": upc, "cedis": cedis, "selected_model": best})

        # Final forecast on full data
        horizon_dates = pd.date_range(
            df_sku["date"].max() + pd.Timedelta(days=1),
            periods=FORECAST_HORIZON_WEEKS * 7,
        )
        try:
            from src.models.lgbm_model import LGBMForecaster
            from src.models.prophet_model import ProphetForecaster

            Cls = ProphetForecaster if best == "prophet" else LGBMForecaster
            m = Cls(upc=upc, cedis=cedis)
            m.fit(df_sku)
            fc = m.predict(horizon_dates)
            fc["upc"] = upc
            fc["cedis"] = cedis
            fc["model"] = best
            all_forecasts[(upc, cedis)] = fc

            plot_forecast(
                train=df_sku.tail(120),
                forecast=fc,
                title=f"{upc} / {cedis} — {best}",
                save_path=PLOTS_DIR / f"forecast_{upc}_{cedis}.png",
            )
        except Exception as exc:
            logger.error("Final forecast failed %s/%s: %s", upc, cedis, exc)

    # ── 5. Stock-out risk ──────────────────────────────────────────────────────
    logger.info("=== STEP 4: Stock-out risk detection ===")
    catalog_idx = upc_catalog.set_index("upc")
    stockout_results: List[dict] = []

    for upc, cedis in sku_pairs:
        df_sku = sku_groups.get_group((upc, cedis)).copy()
        if upc not in catalog_idx.index:
            continue
        cat = catalog_idx.loc[upc]
        df_sku = flag_stockout_risk(
            df_sku,
            lead_time_days=float(cat["lead_time_days"]),
            safety_stock_days=float(cat["safety_stock_days"]),
            avg_daily_demand=float(cat["avg_daily_sales"]),
        )

        # Isolation Forest on sell-out + days-of-cover features
        df_sku["iso_alert"] = isolation_forest_alerts(
            df_sku,
            feature_cols=[c for c in ["sell_out_pzs", "days_of_cover", "promo_flag"]
                          if c in df_sku.columns],
        )

        so_metrics = evaluate_stockout_detection(df_sku)
        so_metrics.update({"upc": upc, "cedis": cedis})
        stockout_results.append(so_metrics)

        plot_risk_flags(
            df_sku,
            title=f"Risk flags — {upc} / {cedis}",
            save_path=PLOTS_DIR / f"risk_{upc}_{cedis}.png",
        )

    # ── 6. Supply orders ───────────────────────────────────────────────────────
    logger.info("=== STEP 5: Supply order generation ===")
    supply_orders = generate_supply_orders(master, all_forecasts, upc_catalog)
    supply_orders.to_csv(OUTPUT_DIR / "supply_order_recommendation.csv", index=False)
    logger.info(
        "Supply orders: %s rows saved → %s",
        len(supply_orders),
        OUTPUT_DIR / "supply_order_recommendation.csv",
    )

    # ── 7. Summary outputs ─────────────────────────────────────────────────────
    logger.info("=== STEP 6: Saving outputs ===")
    if all_backtest:
        bt_df = pd.DataFrame(all_backtest)
        bt_df.to_csv(OUTPUT_DIR / "backtest_metrics.csv", index=False)
        summary = aggregate_backtest_metrics(all_backtest)
        summary.to_csv(OUTPUT_DIR / "backtest_summary.csv", index=False)
        plot_model_comparison(
            bt_df, metric="wape",
            save_path=PLOTS_DIR / "model_comparison_wape.png",
        )

    if all_forecasts:
        fc_all = pd.concat(all_forecasts.values(), ignore_index=True)
        fc_all.to_csv(OUTPUT_DIR / "forecasts.csv", index=False)

    pd.DataFrame(model_selections).to_csv(OUTPUT_DIR / "model_selection.csv", index=False)
    if stockout_results:
        pd.DataFrame(stockout_results).to_csv(OUTPUT_DIR / "stockout_metrics.csv", index=False)

    if not supply_orders.empty:
        plot_supply_orders(
            supply_orders, save_path=PLOTS_DIR / "supply_order_top20.png"
        )

    logger.info("=== Pipeline complete. All outputs in: %s ===", OUTPUT_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demand forecasting pipeline")
    parser.add_argument(
        "--skip-prophet", action="store_true",
        help="Skip Prophet (faster; LightGBM only)",
    )
    parser.add_argument(
        "--max-skus", type=int, default=0,
        help="Limit number of SKU-DC pairs (0 = all; useful for quick testing)",
    )
    args = parser.parse_args()
    main(use_prophet=not args.skip_prophet, max_skus=args.max_skus)
