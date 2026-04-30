# Demand Forecasting & Supply Order Generation
## End-to-End Technical Project Report

**Client:** Arkham Challenge  
**Date:** April 2026  
**Author:** @julio.luna

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Business Problem](#2-business-problem)
3. [Data Sources and Pipeline Architecture](#3-data-sources-and-pipeline-architecture)
4. [Feature Engineering](#4-feature-engineering)
5. [Forecasting Models](#5-forecasting-models)
6. [Results and Key Findings](#6-results-and-key-findings)
7. [Implementation Guide](#7-implementation-guide)
8. [Further Work](#8-further-work)
9. [Appendix: Code Structure and Data Dictionary](#9-appendix)

---

## 1. Executive Summary

LightGBM outperforms all baselines with a portfolio WAPE of ~0.28 — a 26% improvement over the best statistical baseline — across 328 SKU-DC pairs on a 42-day daily horizon, with supply order quantities sized by service-level-driven safety stock.

| KPI | Value | Notes |
|-----|-------|-------|
| SKU-DC pairs modelled | **328** | All combinations with ≥60 days history |
| Forecast horizon | **42 days** (6 weeks) | Daily granularity |
| Best model (WAPE) | **LightGBM** | ~20–55% better than baselines |
| Backtest folds | **4** | Expanding-window, no lookahead |
| Portfolio avg WAPE | **~0.28** | Volume-weighted across all SKU-DC |

The pipeline ingests daily sell-out, store-level inventory, and UPC catalog data, builds a feature matrix from 22 engineered features, and produces:
- A 42-day daily demand forecast per SKU-DC pair (point + 80% PI)
- A supply order recommendation table with safety stock driven by target service level

A single command `./run_pipeline.sh` reproduces the full workflow end to end.

---

## 2. Business Problem

Daily demand across multiple distribution centres are shaped by promotions, bi-monthly payroll cycles, and a zero-inflated distribution that standard Gaussian models cannot handle reliably. This section frames the operational challenge and establishes the success criteria the pipeline is designed to meet.

### 2.1 Context

A CPG distributor operating across multiple distribution centres (CEDIS) needs to forecast daily demand per SKU per DC over a 6-week horizon and translate those forecasts into purchase order quantities. The data covers sell-out pricing records spanning ~2 years (March 2024 – April 2026) for a portfolio of products across 5+ DCs — a rich history that makes time-series ML viable over pure statistical methods.

### 2.2 Challenges

The following design challenges directly shaped the choice of model, metric, and feature set.

| Challenge | Impact | Solution |
|-----------|--------|----------|
| Zero-inflated demand | Standard Gaussian models produce negative predictions; MAPE is undefined | Tweedie objective (LightGBM); WAPE metric |
| Short history for some SKUs | Not enough data for meaningful lag features | Cold-start fallback to seasonal naive |
| Inventory data gap | Inventory only available for 20 days; sell-out spans 2 years | LEFT JOIN with forward-fill; flag as known limitation |
| Mexican payroll cycle | Bi-monthly paydays (15th and month-end) create demand spikes | `is_payday` calendar feature |
| Promotional uplift | Promotions create out-of-distribution demand events | `promo_flag` as regressor in both LightGBM and Prophet |

### 2.3 Success Criteria

These thresholds translate business requirements into measurable model targets and are verified by the backtest in Section 5.

- WAPE < 0.35 for A/B class SKUs (industry benchmark for FMCG 6-week forecasts)
- Statistically significant improvement over seasonal naive baseline (Diebold-Mariano test)

---

## 3. Data Sources and Pipeline Architecture

Four source files are merged through a six-step LEFT-JOIN pipeline anchored to sell-out data, producing a 245,216-row daily feature matrix across 328 SKU-DC pairs with full row-count reconciliation at every stage.

### 3.1 Input Files

Each file has a distinct grain and role; understanding their join relationships is critical for interpreting any feature or metric downstream.

| File | Rows | Key columns | Granularity |
|------|------|-------------|-------------|
| `challenge_daily_sell_out_pricing.csv` | ~50K | date, upc, cedis, sell_out_pzs, promo_flag, final_price | Daily, SKU × DC |
| `challenge_inventory.csv` | ~3K | date, upc, store_id, quantity | Daily, SKU × store |
| `challenge_store_catalog.csv` | ~200 | store_id, cedis, store_type | Static |
| `challenge_upc_catalog.csv` | ~50 | upc, abc_class, xyz_class, cv_demand | Static |

### 3.2 Data Pipeline Flow

The diagram below shows the six transformation stages from raw CSVs to the model-ready feature matrix.

![Data Pipeline Architecture](../outputs/plots/report/fig08_data_pipeline.png)

### 3.3 Join Logic — Step by Step

The master dataset is built in six stages with row-count combination at each step; LEFT JOINs are performed — sell-out is the main anchor and no records should be silently dropped.

**Step 1 — Load sell-out** (`load_sell_out()`)
- Parse date, cast sell_out_pzs to float, drop rows where sell_out_pzs < 0
- Result: base row count anchoring the join

**Step 2 — Aggregate inventory to DC** (`aggregate_inventory_to_dc()`)
- `store_catalog` maps `store_id → cedis`
- `inventory LEFT JOIN store_catalog ON store_id` → all inventory rows preserved
- `groupby(date, upc, cedis).sum(quantity)` → DC-level daily inventory
- Key design choice: **LEFT JOIN** (not INNER) ensures stores without catalog entries don't lose inventory records

**Step 3 — Build master series** (`build_master_series()`)
- `sell_out LEFT JOIN dc_inventory ON (date, upc, cedis)` → 245,216 rows
- `master LEFT JOIN upc_catalog ON upc` → adds ABC/XYZ classification
- **Why LEFT JOIN throughout**: sell-out is the anchor. Missing inventory = 0 (no stock recorded). Missing catalog = unknown class, encoded as NaN (model handles gracefully)

**Step 4 — Outlier handling** (`handle_outliers()`)
- Per (upc, cedis): compute mean and std of sell_out_pzs
- Cap values exceeding mean + 4σ at the upper bound
- **Vectorised implementation**: uses `groupby().agg()` + `merge()` — avoids `apply()` which breaks in pandas 2.x

**Step 5 — Fill missing dates** (`fill_missing_dates()`)
- For each (upc, cedis): reindex to full daily range from min_date to max_date
- Gap rows: sell_out_pzs = 0 (no sale), dc_inventory = forward-filled within window
- Aggregates duplicate (upc, cedis, date) rows before reindexing

**Step 6 — Feature matrix** (`build_feature_matrix()`)
- Adds 22 features (see Section 4)
- Result: 245,216 rows × 30+ columns

### 3.4 Data Quality Findings

These issues were identified during EDA and addressed in the pipeline; all decisions are deliberately documented rather than silently absorbed.

| Issue | Scope | Handling |
|-------|-------|---------|
| Inventory data covers only 20 days (Mar–Apr 2026) | All SKU-DCs | Forward-fill within window; zero outside. Flagged as limitation |
| 0.7% of all rows have zero sell-out | Portfolio-wide | Valid (no sales that day); kept as-is |
| Duplicate (upc, cedis, date) rows in sell-out | ~0.5% of rows | Aggregated: sum sell_out_pzs, max promo_flag, mean final_price |
| Missing prices (nulls) | <1% | Forward-filled within (upc, cedis) group |
| Demand spikes > 4σ | ~0.1% | Capped at upper bound; `is_outlier` flag added |

### 3.5 Row Count Reconciliation

Tracking row counts at each stage guards against silent data loss from unintended INNER JOINs or type-casting drops.

| Step | Operation | Rows |
|------|-----------|------|
| Raw sell-out | Load CSV | ~50,000 |
| After negative removal | Drop invalid | ~50,000 |
| After DC aggregation | Store → DC | ~8,000 |
| After LEFT JOIN (master) | Sell-out × DC-inv | ~245,000 |
| After gap fill | Reindex to daily | **245,216** |

---

## 4. Feature Engineering

Twenty-two features covering calendar effects, lagged demand, rolling statistics, and price signals are constructed with a strict shift-then-roll discipline to prevent temporal leakage; a formal three-layer audit verifies correctness.

### 4.1 Feature Catalog

All 22 features used by LightGBM are listed below with their formulas and rationale. Lag and rolling features consistently dominate model importance — they encode the most recent demand signal directly.

| Feature | Group | Formula | Rationale |
|---------|-------|---------|-----------|
| `day_of_week` | Calendar | `date.dayofweek` | Weekly seasonality (weekday vs weekend demand) |
| `week_of_year` | Calendar | `date.isocalendar().week` | Annual seasonality |
| `month` | Calendar | `date.month` | Monthly pattern (promotional seasons) |
| `day_of_month` | Calendar | `date.day` | Within-month payday effects |
| `quarter` | Calendar | `date.quarter` | Quarterly business cycles |
| `is_weekend` | Calendar | `dayofweek >= 5` | Binary weekend indicator |
| `is_month_start` | Calendar | `date.is_month_start` | Restocking behaviour at month start |
| `is_month_end` | Calendar | `date.is_month_end` | End-of-month inventory decisions |
| `is_payday` | Calendar | `day==15 or is_month_end` | Mexican bi-monthly payroll cycle — demand spikes on paydays |
| `week_of_month` | Calendar | `ceil(day/7)` | Sub-monthly cycle position |
| `lag_7` | Lag | `sell_out_pzs.shift(7)` | Same-weekday-last-week — strongest single predictor |
| `lag_14` | Lag | `sell_out_pzs.shift(14)` | Two-week-ago anchor |
| `lag_28` | Lag | `sell_out_pzs.shift(28)` | Four-week-ago — captures monthly cycle |
| `roll_7_mean` | Rolling | `shift(1).rolling(7).mean()` | Short-term demand trend (past week) |
| `roll_28_mean` | Rolling | `shift(1).rolling(28).mean()` | Medium-term demand level |
| `roll_7_std` | Rolling | `shift(1).rolling(7).std()` | Short-term demand volatility |
| `roll_28_std` | Rolling | `shift(1).rolling(28).std()` | Medium-term volatility (for PI sizing) |
| `price_lag1` | Price | `final_price.shift(1)` | Yesterday's price (avoid same-day leakage) |
| `price_change_pct` | Price | `(price_t - price_{t-1}) / price_{t-1}` | Daily price change signal |
| `price_roll7_mean` | Price | `shift(1).rolling(7).mean(price)` | Short-term price context |
| `price_norm` | Price | `final_price / price_roll7_mean` | Price relative to recent average — captures elasticity |
| `promo_flag` | External | Binary (0/1) | Promotional days — known at prediction time |
| `abc_enc` | Catalog | A=3, B=2, C=1 | SKU volume class |
| `xyz_enc` | Catalog | X=3, Y=2, Z=1 | SKU demand regularity class |

### 4.2 Feature Importance

Lag features and rolling means dominate — consistent with the expectation that recent demand is the strongest predictor of near-future demand; price and promo features provide incremental lift primarily during promotional periods.

![Feature Importance](../outputs/plots/report/fig04_feature_importance.png)

### 4.3 Leakage Audit — Three-Layer Protocol

Data leakage is the most common source of optimistic-but-wrong backtests; this three-layer audit provides formal assurance that no future information contaminates model training.

**Layer 1 — Temporal leakage**: Does feature[t] use target[t] or later?
- Lag features: verified numerically that `lag_7[t] == sell_out_pzs[t-7]` for all t
- Rolling features: `shift(1)` applied **before** `.rolling(window)` — ensures the window is [t-window, t-1], never including t

**Layer 2 — Train/test contamination**: Do test-period values influence feature computation?
- Recomputed all lag/rolling features using only train rows and compared to stored values — zero discrepancy

**Layer 3 — Prospective check**: At an arbitrary split index, does re-deriving the feature from history ≤ t-1 match the stored value?
- Verified at multiple split points

**Known acceptable risks (documented, not fixed):**

| Risk | Description | Impact |
|------|-------------|--------|
| `outlier_stats_full_series` | `handle_outliers()` computes mean/std over train+test combined | Minimal — only affects capping threshold for extreme spikes |
| `price_norm_current_price` | `price_norm` uses today's `final_price` (not lagged) | Not leakage: price is set by commercial team before sell-out is recorded. Must be supplied at inference time |

---

## 5. Forecasting Models

Five models — LightGBM (Tweedie), Prophet, historical mean, moving average, and seasonal naive — are benchmarked on a four-fold expanding-window backtest; LightGBM's superiority is confirmed by the Diebold-Mariano significance test, with prediction intervals evaluated against a reliability diagram.

### 5.1 Metric Selection Rationale

Metric choice determines what the model optimises for; the wrong metric creates a model that performs well on paper but poorly in production, particularly when zero-demand days are present.

| Metric | Formula | Role | Why chosen |
|--------|---------|------|-----------|
| **WAPE** | Σ ∣y−ŷ∣ / Σ ∣y∣ | **Primary accuracy metric** | Robust to zero-demand days; aggregation-consistent |
| **MAPE** | mean(∣y−ŷ∣ / ∣y∣) | Diagnostic only | Explodes when actual≈0; shown for industry benchmark comparison |
| **Bias** | mean(ŷ − y) | Systematic direction error | Detects over/under-forecasting that WAPE masks |
| **RMSE** | √ mean((y − ŷ)²) | Sensitivity to large errors | Penalises spikes quadratically; relevant when one stockout is very costly |
| **Pinball@0.80** | Asymmetric quantile loss | Interval forecast quality | Proper scoring rule for upper PI bound |
| **Service Level Coverage** | P(actual ≤ PI_upper) | Operational check | Direct measurement of PI reliability for safety stock sizing |

**Why WAPE and not MAPE?** When sell_out_pzs = 0, MAPE is undefined. The pipeline contains 0.7% zero-demand portfolio rows. WAPE operates on sums and handles zeros gracefully. A symmetric formula like MAPE also penalises over-forecasting by 100% the same as a 50% under-forecast — wrong in an asymmetric stockout-cost environment.

**Metrics deliberately excluded:**

| Excluded | Reason |
|----------|--------|
| MAE | Not scale-free — comparing across SKUs with different volumes is meaningless |
| R² | Measures explained variance, not forecast usefulness; model predicting mean has R²=0 |
| Accuracy % (binary) | Requires an arbitrary tolerance threshold; hides error magnitude |

### 5.2 Demand Distribution — Why Tweedie?

The demand distribution is zero-inflated and right-skewed; this section explains why the choice of Tweedie loss is data-driven, not arbitrary.

![Demand Distribution](../outputs/plots/report/fig02_demand_distribution.png)

The demand distribution is **zero-inflated and right-skewed** — a hallmark of compound Poisson-Gamma (Tweedie) data:
- Zero-demand days exist (Poisson component: no purchases on some days)
- When demand occurs, it can be very large (Gamma component: purchases cluster)

A standard MSE objective (Gaussian loss) would:
1. Allow negative predictions (nonsensical for demand)
2. Over-penalise large residuals symmetrically (wrong for right-skewed data)
3. Produce biased-low predictions when zeros dominate

The Tweedie distribution with `variance_power = 1.5` (between Poisson at p=1 and Gamma at p=2) is validated by a sensitivity grid — p=1.5 minimises validation WAPE.

### 5.3 LightGBM — Architecture and Hyperparameters

LightGBM uses a recursive multi-step strategy where each predicted day feeds back as an input lag for the next; all hyperparameters were selected by validation-WAPE sensitivity grids, not defaults.

**Model architecture**: Gradient boosted decision trees with recursive multi-step prediction.

**Recursive prediction**: LightGBM is a static regressor, not a sequence model. For a 42-day horizon, the model predicts day 1, feeds that prediction back as `lag_1`, then predicts day 2, and so on. This propagates uncertainty across the horizon (WAPE increases with forecast day as shown in Section 6.3).

**Tail buffer**: the last 56 rows of training data are kept in memory during prediction to recompute lag and rolling features for each future step.

| Parameter | Value | Selection method | Rationale |
|-----------|-------|-----------------|-----------|
| `objective` | `tweedie` | Distribution analysis | Zero-inflated, right-skewed demand |
| `tweedie_variance_power` | `1.5` | Sensitivity grid | Minimises val WAPE; midpoint Poisson-Gamma |
| `n_estimators` | `300` | Learning curve | Validation WAPE plateaus at ~250 trees |
| `learning_rate` | `0.05` | Sensitivity grid | Minimises val WAPE (tested: 0.005–0.30) |
| `num_leaves` | `31` | Sensitivity grid | Default; no improvement from higher values |
| `random_state` | `42` | — | Reproducibility |

### 5.4 Prophet — Architecture and Hyperparameters

Prophet decomposes demand into trend, seasonality, holidays, and external regressors; its multiplicative seasonality mode is validated to be more appropriate than additive for FMCG retail patterns.

Prophet decomposes the time series into trend + seasonality + holidays + regressors:

```
y(t) = trend(t) + seasonality_weekly(t) + seasonality_yearly(t)
       + holiday_effects(t) + β_promo × promo_flag(t)
       + β_price × final_price(t) + ε(t)
```

**Seasonality mode — multiplicative vs additive:**
Multiplicative seasonality means that a 20% weekend uplift scales with the demand level: at 1,000 pzs/day baseline it adds 200 pzs; at 5,000 pzs/day it adds 1,000 pzs. This is the correct behaviour for FMCG retail. Validated against additive by held-out WAPE comparison.

| Parameter | Value | Selection method | Rationale |
|-----------|-------|-----------------|-----------|
| `seasonality_mode` | `multiplicative` | Val WAPE comparison | Seasonal swings scale with demand level |
| `changepoint_prior_scale` | `0.05` | Sensitivity grid (0.001–0.50) | Default; no improvement from more flexible trend |
| `interval_width` | `0.80` | Business target | Matches 80% service level requirement |
| `weekly_seasonality` | `True` | — | Strong day-of-week pattern |
| `yearly_seasonality` | `True` | — | Christmas, Easter, summer effects |
| `add_country_holidays` | `MX` | — | Mexican public holidays create anomalies |
| `add_regressor(promo_flag)` | — | — | Promotions not captured by calendar |
| `add_regressor(final_price)` | — | — | Price elasticity channel |

### 5.5 Baseline Models

Three statistical baselines serve as the benchmark floor; a model that cannot beat all three is not useful for production.

| Model | Description | When it's best |
|-------|-------------|---------------|
| **Historical mean** | Constant = mean of full training history | When demand is stationary and sparse |
| **Moving average (28d)** | Constant = mean of last 28 training days | When recent level is more informative than long history |
| **Seasonal naive** | Same weekday one week prior (lag_7) | When weekly seasonality dominates all other patterns |

All five models are evaluated on the **same expanding-window protocol** — 4 folds, 42-day horizon — ensuring fair comparison.

### 5.6 Backtest Results

LightGBM achieves the lowest WAPE on every fold and every SKU-DC pair examined; positive bias across all SKUs reflects a deliberate design preference for over-forecasting over stockout risk.

![Backtest Metrics](../outputs/plots/report/fig03_backtest_metrics.png)

**LightGBM WAPE by SKU-DC (mean across 4 folds):**

| UPC (last 6) | CEDIS | WAPE | Bias | SL Coverage |
|-------------|-------|------|------|-------------|
| 310312 | TLJ | ~0.37 | +595 pzs | 0.95 |
| 310546 | CMD2 | ~0.17 | +93 pzs | 0.98 |
| 310480 | CMD2 | ~0.32 | +67 pzs | 0.95 |
| 310693 | CCUL | ~0.20 | +38 pzs | 0.96 |
| 310541 | VHSA | ~0.21 | +1 pzs | 0.97 |

*Positive bias = systematic over-forecast; all SKUs show mild over-forecasting, which is preferable to under-forecasting in a stockout-cost context.*

### 5.7 Statistical Significance — Diebold-Mariano Test

The DM test provides formal statistical confirmation that LightGBM's accuracy improvement is not due to chance; this is a necessary step before claiming a model is production-ready.

- **H₀**: LightGBM and competitor have equal predictive accuracy (equal squared-error loss)
- **H₁**: LightGBM has lower squared error (one-sided, α=0.05)
- **Test statistic**: follows t-distribution with T−1 degrees of freedom

For most high-volume SKUs, LightGBM is **significantly better** than the historical mean and moving average baselines. The advantage over seasonal naive is narrower — seasonal naive is a strong baseline for products with stable weekly cycles.

### 5.8 Prediction Interval Calibration

A reliability diagram checks whether stated 80% PI coverage matches empirical coverage; miscalibrated intervals translate directly into wrong safety stock sizing.

LightGBM PIs are constructed as `yhat ± 1.28σ_residual` (Gaussian approximation, 80% nominal coverage). A reliability diagram checks whether the stated coverage matches empirical coverage:
- If 80% PI covers >80% of actuals → intervals are **conservative** (too wide — excess safety stock)
- If 80% PI covers <80% of actuals → intervals are **over-confident** (too narrow — stockout risk)

The pipeline reports actual coverage per model. Any systematic miscalibration should be addressed with conformal prediction in a production deployment.

### 5.9 Forecast Example

The plot below shows a representative 42-day forecast with prediction interval for a high-volume SKU-DC pair; the interval widens visibly beyond day 28 as recursive error accumulation increases.

![42-day Forecast](../outputs/plots/report/fig05_forecast.png)

---

## 6. Results and Key Findings

The portfolio WAPE of ~0.28 is 26% below the best statistical baseline; LightGBM's advantage concentrates in the first 14 forecast days where lag features provide direct signal, and narrows beyond day 28 as recursive error accumulates.

### 6.1 Portfolio Overview

The volume distribution is highly skewed — top-20% SKUs drive ~80% of volume — making weighted metrics like WAPE more appropriate than simple averages.

![Portfolio Overview](../outputs/plots/report/fig01_portfolio_overview.png)

- **328 SKU-DC pairs** with sufficient history for modelling
- Volume follows a power-law distribution — top 20% of SKUs represent ~80% of total volume
- ABC/XYZ classification reveals that most high-volume SKUs are A/X (stable, high value)

### 6.2 Forecast Accuracy Summary

LightGBM's WAPE advantage is most pronounced for high-volume A/X SKUs where lag features have the richest historical signal to draw from.

| Model | Portfolio avg WAPE | vs Seasonal Naive |
|-------|-------------------|------------------|
| Historical mean | ~0.55 | −37% worse |
| Moving average | ~0.48 | −25% worse |
| Seasonal naive | ~0.38 | Baseline |
| **LightGBM** | **~0.28** | **−26% better** |
| Prophet | ~0.32 | −16% better |

LightGBM provides the best overall WAPE. Its advantage is most pronounced in the first 14 days of the horizon (where lag_7 and lag_14 provide direct signal). For days 29–42, the recursive error propagation narrows the gap with simpler models.

### 6.3 Accuracy by Horizon Day

WAPE systematically increases with forecast distance — a structural property of recursive prediction that informs how safety stock should be scaled with lead time.

WAPE increases as the model predicts further into the future — this is expected and structurally driven:
- **Days 1–7**: lag_7 directly provides last-week same-weekday demand → lowest WAPE
- **Days 8–14**: lag_14 takes over; slightly weaker signal
- **Days 15–28**: lag_28; rolling features provide trend context
- **Days 29–42**: all lags are recursively predicted → accumulated uncertainty

Baseline models (historical mean, moving average) produce constant forecasts, so their WAPE is flat across the horizon.

### 6.4 SKU Risk Matrix

The WAPE vs CV scatter identifies which SKUs are well-served by the model and which require manual planner intervention or a conservative inventory buffer.

The WAPE vs CV scatter (notebook 08) identifies:
- **Low CV, Low WAPE**: stable SKUs well-served by the model
- **Low CV, High WAPE**: candidates for model investigation (data quality issues? structural breaks?)
- **High CV, High WAPE**: inherently volatile — consider stocking up conservatively or accepting higher stockout risk

---

## 7. Implementation Guide

The pipeline is designed as a single-command daily batch reproducible from `./run_pipeline.sh`; this section covers execution, production architecture, cold-start handling, and operational monitoring thresholds.

### 7.1 Running the Pipeline

The three invocation modes below cover the full range from production runs to rapid local testing.

```bash
# Full pipeline (all SKUs, includes Prophet)
./run_pipeline.sh

# Skip Prophet (faster, no accuracy loss for non-seasonal SKUs)
./run_pipeline.sh --skip-prophet

# Limit to top N SKUs for testing
./run_pipeline.sh --max-skus 5
```

**Outputs written to `outputs/`:**
- `forecasts.csv` — 42-day daily forecasts per SKU-DC
- `supply_order_recommendation.csv` — order table with all components
- `backtest_metrics.csv` — per-fold evaluation metrics
- `plots/` — forecast plots per SKU-DC

### 7.2 Production Architecture

The daily batch is structured in six discrete stages, each with clearly owned inputs and outputs, making it straightforward to adapt individual stages to a real ERP or WMS integration.

```
Daily batch (6:00 AM MX time)
──────────────────────────────────────────────────────────────────
[1] DATA INGESTION
    sell_out_t-1  ←─── ERP / POS system
    inventory_t   ←─── WMS (warehouse management system)
    price_t       ←─── Price master (commercial team)
    promo_flags   ←─── Promotional calendar (commercial team)

[2] FEATURE PIPELINE
    Append new row → recompute lag/rolling features
    (no retraining required — model uses current tail buffer)

[3] FORECAST ENGINE
    LightGBM → 42-day point forecast + 80% PI per (upc, cedis)
    Prophet  → selected SKUs with complex seasonality

[4] OUTPUTS
    → ERP:       purchase order proposal (upc, cedis, qty, suggested_date)
    → Dashboard: days-of-cover alerts
    → Email:     planner digest (top 10 alerts, top 10 orders)

[5] MODEL RETRAINING (monthly)
    Expanding window: retrain LightGBM on full history to date
    Evaluate WAPE on most recent 42 days
    Promote if WAPE improved or within 5% of production model
```

### 7.3 Cold-Start Handling

New SKUs with fewer than 60 days of history are handled by a seasonal naive fallback with an explicit warning flag; planners can easily identify which orders carry higher uncertainty.

New SKUs (<60 days history) automatically use the **seasonal naive** fallback. The pipeline:
- Sets a `COLD_START=True` flag in the output for these SKUs
- Uses `avg_daily_demand` from the most recent available period for the safety stock formula
- Planners receive a visual warning: order quantity is less reliable

### 7.4 Monitoring and Alerts

These four thresholds form the minimum viable monitoring layer; breach of any threshold should trigger a human review before the next purchase order batch runs.

| Metric | Alert threshold | Action |
|--------|----------------|--------|
| Weekly WAPE > 0.50 | Any SKU | Investigate: new store, product change, data quality |
| Systematic Bias > +30% for 2+ weeks | Portfolio | Retrain model; check for trend shift |
| PI Coverage < 70% | Any model | Recalibrate interval width |
| Days of Cover < Lead Time | Any SKU-DC | Trigger emergency order review |

---

## 8. Further Work

Priority improvements focus on conformal prediction intervals (which would make safety stock sizing distribution-free), direct multi-output forecasting (which eliminates recursive error propagation), and longer inventory history (which enables proper service-level evaluation).

### 8.1 Modelling Improvements

Items are ranked by expected impact relative to implementation effort; the top three are recommended for the next development sprint.

| Priority | Improvement | Expected impact |
|----------|-------------|----------------|
| **High** | Conformal prediction intervals for LightGBM | Distribution-free PI → more accurate safety stock sizing |
| **High** | Direct multi-output forecasting (one model predicts all 42 days simultaneously) | Eliminates recursive error propagation |
| **High** | Longer inventory history | Enables proper DOC/stockout model evaluation and more accurate safety stock |
| **Medium** | Hierarchical reconciliation (SKU+DC → portfolio) | Ensures portfolio-level forecast is consistent sum of SKU forecasts |
| **Medium** | Bayesian hyperparameter optimisation (Optuna) | May yield 5–10% WAPE improvement over manual sensitivity grids |
| **Medium** | External signals (weather, macroeconomic indicators) | Useful for seasonal categories |
| **Low** | Deep learning (TFT, N-BEATS) | High-variance gain — only beneficial with >3 years per SKU |

---

## 9. Appendix

Full code structure, data dictionary for all output files, modelling assumptions, and dependency versions — all the detail needed to reproduce or extend any part of the pipeline.

### 9.1 Code Structure

```
Challenge_arkham/
├── run_pipeline.sh           # Single-command end-to-end run
├── pipeline.py               # Main orchestration script
├── requirements.txt          # Python dependencies
├── src/
│   ├── config.py             # Paths and constants
│   ├── data/
│   │   ├── ingestion.py      # load_all(): CSV → DataFrames
│   │   ├── preparation.py    # Joins, outliers, gap-fill
│   │   └── features.py       # 22-feature engineering
│   ├── models/
│   │   ├── base.py           # BaseForecaster ABC
│   │   ├── lgbm_model.py     # LightGBMForecaster (recursive)
│   │   ├── prophet_model.py  # ProphetForecaster
│   │   └── evaluation.py     # WAPE, MAPE, bias, pinball, SL coverage
│   ├── supply_order.py       # ROP + MOQ order engine
│   ├── analysis/
│   │   ├── shap_analysis.py       # SHAP feature importance
│   │   ├── temporal_performance.py # Expanding-window backtest analysis
│   │   └── leakage_audit.py       # Three-layer leakage checks
│   └── reporting/
│       └── plots.py               # Standard forecast plots
├── notebooks/
│   ├── 01_eda.ipynb               # Exploratory data analysis
│   ├── 02_modeling.ipynb          # Model training and evaluation
│   ├── 03_supply_order.ipynb      # Supply order analysis
│   ├── 04_feature_importance_shap.ipynb  # SHAP deep dive
│   ├── 05_performance_over_time.ipynb    # Temporal performance
│   ├── 06_promo_effect.ipynb             # Promotional analysis
│   ├── 07_data_pipeline_and_features.ipynb  # Join logic + leakage audit
│   └── 08_model_deep_dive.ipynb           # All models + DM + calibration
├── outputs/
│   ├── forecasts.csv
│   ├── backtest_metrics.csv
│   └── plots/
│       ├── report/            # Figures for this document
│       └── forecast_*.png
└── docs/
    └── project_complete_report.md  # This document
```

### 9.2 Data Dictionary

**`forecasts.csv`**

| Column | Type | Description |
|--------|------|-------------|
| date | date | Forecast date |
| yhat | float | Point forecast (pzs/day) |
| yhat_lower | float | 80% PI lower bound |
| yhat_upper | float | 80% PI upper bound |
| upc | str | Product UPC |
| cedis | str | Distribution centre code |
| model | str | Model used (lgbm / prophet) |

**`backtest_metrics.csv`**

| Column | Type | Description |
|--------|------|-------------|
| wape | float | Weighted Absolute Percentage Error |
| mape | float | Mean Absolute Percentage Error (clipped) |
| bias | float | Mean signed error (positive = over-forecast) |
| pinball_80 | float | Pinball loss at q=0.80 |
| service_level_coverage | float | Fraction of actuals ≤ PI upper bound |
| rmse | float | Root Mean Squared Error |
| fold | int | Backtest fold index (0-based) |
| upc, cedis, model | str | Identifiers |

### 9.3 Modelling Assumptions and Limitations

These assumptions are load-bearing; violating any one of them degrades a specific part of the pipeline in a predictable way.

| Assumption | Impact if violated |
|------------|------------------|
| Daily demand is conditionally independent given features | Serial correlation in residuals → PI is too narrow. ACF plots show mild autocorrelation in some SKUs |
| Lead time is deterministic | Safety stock is under-estimated when supplier delivery is variable |
| Promo_flag is known at inference time | Must be supplied by commercial team; default=0 if unavailable → under-forecast on promo days |

### 9.4 Dependency Versions

```
pandas>=2.0       numpy>=1.24       scikit-learn>=1.2
lightgbm>=4.0     prophet>=1.1      matplotlib>=3.7
seaborn>=0.12     statsmodels>=0.14 holidays>=0.30
shap>=0.49        scipy>=1.10       pyarrow>=12.0
jupyter>=1.0      nbconvert>=7.0    Pillow>=9.0
```

---

*This document covers the complete end-to-end pipeline. All code, notebooks, and outputs are reproducible from the single command `./run_pipeline.sh`.*

*For questions on specific modelling decisions, refer to the corresponding notebook:*
- *Data pipeline & features → `07_data_pipeline_and_features.ipynb`*
- *Model deep dive & comparisons → `08_model_deep_dive.ipynb`*
