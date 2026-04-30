# Demand Forecasting & Supply Order Generation

End-to-end CPG demand forecasting pipeline covering both modeling tracks (time-series forecasting).

## How to run

```bash
# Full pipeline — Prophet + LightGBM, all SKUs
./run_pipeline.sh

# LightGBM only (no Prophet install needed, ~3× faster)
./run_pipeline.sh --skip-prophet

# Quick smoke-test on 5 SKU-DC pairs
./run_pipeline.sh --max-skus 5
```

`run_pipeline.sh` creates a `.venv`, installs all dependencies, and runs `pipeline.py`. All outputs land in `outputs/`.

### Outputs

| File | Description |
| --- | --- |
| `outputs/supply_order_recommendation.csv` | **Primary deliverable** — order qty, service level, incremental WC vs. naive |
| `outputs/forecasts.csv` | Daily forecast (yhat, yhat_lower, yhat_upper) per SKU-DC |
| `outputs/backtest_metrics.csv` | Per-fold WAPE, MAPE, bias, pinball, service-level coverage |
| `outputs/backtest_summary.csv` | Averaged backtest metrics per model |
| `outputs/model_selection.csv` | Which model won for each SKU-DC pair |
| `outputs/plots/` | Forecast, residual, and risk-flag charts per SKU |

## Architecture

```
pipeline.py          ← single entry-point; orchestrates all steps
src/
  config.py          ← paths, global constants
  data/
    ingestion.py     ← load & validate 4 CSVs
    preparation.py   ← aggregate inventory to DC, join, outlier-cap, fill gaps
    features.py      ← calendar, lag, rolling, price, ABC/XYZ encoding
  models/
    base.py          ← abstract BaseForecaster
    prophet_model.py ← Prophet w/ MX holidays + promo/price regressors
    lgbm_model.py    ← LightGBM w/ recursive multi-step prediction
    evaluation.py    ← WAPE, MAPE, bias, pinball, service-level coverage
    stockout.py      ← DOC threshold + Isolation Forest anomaly detection
  reporting/
    plots.py         ← forecast, residual, risk-flag, comparison charts
notebooks/
  01_eda.ipynb       ← data quality, seasonality, promo impact, ABC/XYZ
  02_modeling.ipynb  ← single-SKU backtest walkthrough
```

## Modeling decisions

### Track A — Time Series Forecasting

Two models are evaluated per SKU-DC pair via 4-fold expanding-window backtest:

| Model | Strengths | When it wins |
| --- | --- | --- |
| **Prophet** | Handles seasonality and MX holidays natively; interpretable components | SKUs with strong weekly/yearly patterns and sparse promo history |
| **LightGBM** | Captures price elasticity, promo interactions, lag patterns | High-volume SKUs with rich feature signal and irregular promo patterns |

Model selection is based on WAPE averaged across folds. Prediction intervals come from Prophet's built-in posterior sampling; for LightGBM they are ±1.28σ of in-sample residuals (≈80% PI).

Evaluation metrics: WAPE, MAPE, bias, pinball loss (80th percentile), service-level coverage.

### Track B — Stock-Out / Service-Level Risk Detection

Two complementary signals:

1. **Days-of-cover threshold** (`doc_alert`): rolling 7-day DC inventory / avg_daily_demand < lead_time + safety_stock_days → alert. Interpretable and actionable for planners.
2. **Isolation Forest** (`iso_alert`): unsupervised anomaly detection on sell-out + days-of-cover features. Catches demand suppression where sell-out appears low because stock has already run out.

## Assumptions & trade-offs

- **Forecast horizon**: 6 weeks (42 days) — within the specified 4–8 week range, chosen as a balance between accuracy decay and supply planning utility.
- **LSTM/TFT excluded**: Skipped in favour of Prophet + LightGBM for interpretability and faster iteration. For production, an NHiTS or TFT model would be the next step for Class-Z (high-volatility) SKUs.
- **Mexican holidays**: Added to Prophet via `holidays` library country code `MX`. Paydays (15th and month-end) are calendar features for both models.
- **Outlier capping**: Values > 4σ per (upc, cedis) are capped (not dropped) to preserve time-series continuity while reducing LGBM sensitivity to spikes.
- **Cold-start SKUs**: SKUs with fewer than 60 historical rows are skipped. In production, a cross-SKU global model or transfer learning would handle new items.

## Model limitations

Do **not** trust forecasts for:
- SKUs with `xyz_class = Z` and `cv_demand > 2` — demand is structurally unpredictable; use safety-stock buffers instead.
- SKUs in active promotional campaigns that were not in the promo schedule provided (promo_flag = 0 is assumed for future periods).
- Discontinued or near-discontinued lines (zero sell-out in the last 30 days).
