"""Generate all figures needed for the final markdown report."""
import sys
import warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parents[2]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
from scipy import stats as sp_stats
from pathlib import Path

# ── Setup ─────────────────────────────────────────────────────────────────────
OUT = Path(__file__).parents[2] / 'outputs' / 'plots' / 'report'
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'figure.dpi': 150, 'axes.spines.top': False, 'axes.spines.right': False,
    'font.size': 10, 'axes.titlesize': 11,
})
BLUE, RED, GREEN, ORANGE, PURPLE = '#2C7BB6', '#D7191C', '#1A9641', '#F46D43', '#7B2D8B'

from src.data.ingestion import load_all
from src.data.preparation import aggregate_inventory_to_dc, build_master_series, handle_outliers, fill_missing_dates
from src.data.features import build_feature_matrix
from src.models.evaluation import wape, bias
from src.supply_order_advanced import safety_stock_from_forecast, service_level_table, economic_order_quantity, z_score_for_sl

print('Loading data...')
sell_out, inventory, store_catalog, upc_catalog = load_all()
dc_inv = aggregate_inventory_to_dc(inventory, store_catalog)
master = build_master_series(sell_out, dc_inv, upc_catalog)
master = handle_outliers(master)
master = fill_missing_dates(master)
master = build_feature_matrix(master)

# Top SKU
top = master.groupby(['upc','cedis'])['sell_out_pzs'].sum().nlargest(1).reset_index()
UPC, CEDIS = top['upc'].values[0], top['cedis'].values[0]
sku = master[(master['upc']==UPC) & (master['cedis']==CEDIS)].sort_values('date').reset_index(drop=True)
avg_daily = float(sku['sell_out_pzs'].mean())
std_daily  = float(sku['sell_out_pzs'].std())

LEAD_TIME, SL_TARGET, MOQ, UNIT_COST, ORDER_COST, HOLD_PCT = 7.0, 0.90, 100.0, 50.0, 500.0, 0.20

print('Generating plots...')

# ── Fig 1: Portfolio overview ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 1a: Daily sell-out for top SKU
ax = axes[0]
ax.fill_between(sku['date'], sku['sell_out_pzs'], alpha=0.3, color=BLUE)
ax.plot(sku['date'], sku['sell_out_pzs'], color=BLUE, lw=0.8, alpha=0.7)
roll = sku['sell_out_pzs'].rolling(28, center=True).mean()
ax.plot(sku['date'], roll, color=RED, lw=2, label='28-day rolling mean')
ax.set_ylabel('pzs/day'); ax.set_title(f'Daily sell-out — top SKU\n{UPC}/{CEDIS}', fontweight='bold')
ax.legend(fontsize=8); ax.tick_params(axis='x', rotation=20, labelsize=8)

# 1b: Volume distribution across SKU-DC pairs
vols = master.groupby(['upc','cedis'])['sell_out_pzs'].sum().sort_values(ascending=False)
axes[1].bar(range(len(vols)), vols.values, color=BLUE, alpha=0.7, width=1.0)
axes[1].set_xlabel('SKU-DC rank (by volume)'); axes[1].set_ylabel('Total sell-out (pzs)')
axes[1].set_title(f'Volume distribution\n{len(vols)} SKU-DC pairs', fontweight='bold')
axes[1].set_yscale('log')

# 1c: ABC/XYZ heatmap
if 'abc_class' in master.columns and 'xyz_class' in master.columns:
    abc_xyz = (master.groupby(['abc_class','xyz_class'])['sell_out_pzs'].sum()
               .unstack(fill_value=0))
    axes[2].imshow(abc_xyz.values, cmap='Blues', aspect='auto')
    axes[2].set_xticks(range(len(abc_xyz.columns))); axes[2].set_xticklabels(abc_xyz.columns)
    axes[2].set_yticks(range(len(abc_xyz.index))); axes[2].set_yticklabels(abc_xyz.index)
    axes[2].set_xlabel('XYZ class'); axes[2].set_ylabel('ABC class')
    axes[2].set_title('SKU volume by ABC/XYZ class\n(colour intensity = total pzs)', fontweight='bold')
    for i in range(len(abc_xyz.index)):
        for j in range(len(abc_xyz.columns)):
            axes[2].text(j, i, f'{abc_xyz.values[i,j]:,.0f}', ha='center', va='center', fontsize=8)
else:
    axes[2].text(0.5, 0.5, 'ABC/XYZ data\nnot available', ha='center', va='center',
                 transform=axes[2].transAxes)

plt.suptitle('Portfolio Overview', fontsize=13, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / 'fig01_portfolio_overview.png', bbox_inches='tight')
plt.close(fig)
print('  Fig 1 done')

# ── Fig 2: Demand distribution ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
y = sku['sell_out_pzs'].values

axes[0].hist(y, bins=60, color=BLUE, alpha=0.75, edgecolor='white', lw=0.4)
axes[0].set_xlabel('sell_out_pzs'); axes[0].set_ylabel('Count')
axes[0].set_title('Marginal distribution\n(zero-inflated, right-skewed)', fontweight='bold')
zero_pct = (y == 0).mean()
axes[0].text(0.97, 0.95, f'Zero days: {zero_pct:.1%}', transform=axes[0].transAxes,
             ha='right', va='top', fontsize=9, bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

nonzero = y[y > 0]
axes[1].hist(nonzero, bins=50, color=BLUE, alpha=0.75, edgecolor='white', lw=0.4)
axes[1].set_xscale('log'); axes[1].set_xlabel('pzs (log, non-zero only)'); axes[1].set_ylabel('Count')
axes[1].set_title('Non-zero demand\n(log scale — heavy right tail)', fontweight='bold')

sp_stats.probplot(nonzero, dist='norm', plot=axes[2])
axes[2].set_title('Normal Q-Q (non-zero)\n→ Tweedie objective justified', fontweight='bold')
axes[2].get_lines()[0].set(markersize=3, alpha=0.5, color=BLUE)
axes[2].get_lines()[1].set(color=RED, lw=1.5)

plt.suptitle(f'Demand distribution analysis — {UPC}/{CEDIS}', fontsize=12, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / 'fig02_demand_distribution.png', bbox_inches='tight')
plt.close(fig)
print('  Fig 2 done')

# ── Fig 3: Backtest metrics ───────────────────────────────────────────────────
try:
    bt = pd.read_csv(Path(__file__).parents[2] / 'outputs' / 'backtest_metrics.csv')
    bt_agg = bt.groupby(['upc','cedis','model'])[['wape','bias','service_level_coverage']].mean().reset_index()
    bt_agg['sku'] = bt_agg['upc'].astype(str).str[-6:] + '/' + bt_agg['cedis']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    sku_labels = bt_agg['sku'].unique()
    x = np.arange(len(sku_labels)); width = 0.18
    colors_bt = [BLUE, RED, GREEN, ORANGE, PURPLE]
    models_bt = bt_agg['model'].unique()

    for metric, ax, ylabel in [('wape','WAPE',axes[0]), ('bias','Bias (pzs)',axes[1]),
                                 ('service_level_coverage','SL Coverage',axes[2])]:
        for i, (model, color) in enumerate(zip(models_bt, colors_bt)):
            vals = [float(bt_agg[(bt_agg['sku']==s) & (bt_agg['model']==model)][metric].iloc[0])
                    if len(bt_agg[(bt_agg['sku']==s) & (bt_agg['model']==model)]) > 0 else 0
                    for s in sku_labels]
            ax.bar(x + i*width, vals, width, label=model, color=color, alpha=0.8)
        ax.set_xticks(x + width*len(models_bt)/2)
        ax.set_xticklabels(sku_labels, rotation=30, ha='right', fontsize=8)
        ax.set_ylabel(ylabel); ax.set_title(metric.upper(), fontweight='bold')
        if metric == 'wape': ax.legend(fontsize=7, ncol=2)
        if metric == 'bias': ax.axhline(0, color='black', lw=0.8)

    plt.suptitle('Backtest metrics by SKU-DC (mean across folds)', fontsize=12, fontweight='bold')
    plt.tight_layout()
    fig.savefig(OUT / 'fig03_backtest_metrics.png', bbox_inches='tight')
    plt.close(fig)
    print('  Fig 3 done')
except Exception as e:
    print(f'  Fig 3 skipped: {e}')

# ── Fig 4: Feature importance (from backtest residuals proxy) ─────────────────
try:
    import lightgbm as lgb
    from src.data.features import LGBM_FEATURE_COLS
    split = int(len(sku) * 0.7)
    tr = sku.iloc[:split]; vl = sku.iloc[split:]
    feats = [c for c in LGBM_FEATURE_COLS if c in tr.columns]
    mask = tr[feats].notna().all(axis=1)
    X_tr = tr.loc[mask, feats]; y_tr = tr.loc[mask, 'sell_out_pzs'].values
    m_lgb = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                               objective='tweedie', tweedie_variance_power=1.5,
                               n_jobs=-1, random_state=42, verbose=-1)
    m_lgb.fit(X_tr, y_tr)
    imp = pd.DataFrame({'feature': feats, 'importance': m_lgb.feature_importances_})
    imp = imp.sort_values('importance', ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors_imp = [GREEN if 'lag' in f or 'roll' in f else
                  ORANGE if 'price' in f else
                  BLUE if 'promo' in f else
                  '#AAAAAA' for f in imp['feature']]
    bars = ax.barh(imp['feature'], imp['importance'], color=colors_imp, alpha=0.85, height=0.6)
    ax.set_xlabel('Feature importance (LightGBM gain)')
    ax.set_title(f'LightGBM feature importance — {UPC}/{CEDIS}\n(top 15)', fontweight='bold')
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=GREEN, label='Lag/Rolling features'),
                       Patch(facecolor=ORANGE, label='Price features'),
                       Patch(facecolor=BLUE, label='Promo flag'),
                       Patch(facecolor='#AAAAAA', label='Calendar / Catalog')]
    ax.legend(handles=legend_elements, fontsize=8, loc='lower right')
    plt.tight_layout()
    fig.savefig(OUT / 'fig04_feature_importance.png', bbox_inches='tight')
    plt.close(fig)
    print('  Fig 4 done')
except Exception as e:
    print(f'  Fig 4 skipped: {e}')

# ── Fig 5: Forecast vs actual ─────────────────────────────────────────────────
try:
    forecasts = pd.read_csv(Path(__file__).parents[2] / 'outputs' / 'forecasts.csv', parse_dates=['date'])
    fc_top = forecasts[(forecasts['upc'].astype(str)==str(UPC)) & (forecasts['cedis']==CEDIS)]

    fig, ax = plt.subplots(figsize=(13, 4))
    hist_tail = sku.tail(120)
    ax.fill_between(hist_tail['date'], hist_tail['sell_out_pzs'], alpha=0.15, color='grey')
    ax.plot(hist_tail['date'], hist_tail['sell_out_pzs'], color='grey', lw=1, label='Historical (last 120d)')
    if len(fc_top) > 0:
        ax.fill_between(fc_top['date'], fc_top['yhat_lower'], fc_top['yhat_upper'],
                        alpha=0.2, color=BLUE, label='80% PI')
        ax.plot(fc_top['date'], fc_top['yhat'], color=BLUE, lw=2.5, label='Forecast (42d)')
    ax.axvline(hist_tail['date'].max(), color='black', lw=1, linestyle='--', alpha=0.5)
    ax.set_ylabel('pzs'); ax.set_title(f'42-day forecast — {UPC}/{CEDIS}', fontweight='bold')
    ax.legend(fontsize=9); ax.tick_params(axis='x', rotation=20)
    plt.tight_layout()
    fig.savefig(OUT / 'fig05_forecast.png', bbox_inches='tight')
    plt.close(fig)
    print('  Fig 5 done')
except Exception as e:
    print(f'  Fig 5 skipped: {e}')

# ── Fig 6: Service level vs safety stock ──────────────────────────────────────
sl_table = service_level_table(std_daily, LEAD_TIME, avg_daily)
sl_table['holding_cost'] = sl_table['safety_stock'] * HOLD_PCT * UNIT_COST

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(sl_table['service_level'], sl_table['safety_stock'], color=BLUE, lw=2.5, marker='o', ms=5)
axes[0].axvline(SL_TARGET, color=RED, lw=1.5, linestyle='--', label=f'Chosen SL={SL_TARGET:.0%}')
axes[0].axhline(avg_daily * 7, color=ORANGE, lw=1.2, linestyle=':', label='7-day rule-of-thumb')
axes[0].set_xlabel('Cycle Service Level')
axes[0].set_ylabel('Safety Stock (pzs)')
axes[0].set_title('Service level vs safety stock\n(statistical vs rule-of-thumb)', fontweight='bold')
axes[0].legend(fontsize=8)
axes[0].xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

axes[1].bar(sl_table['service_level'].astype(str), sl_table['holding_cost'], color=ORANGE, alpha=0.8)
axes[1].set_xlabel('Cycle Service Level')
axes[1].set_ylabel('Annual holding cost (MXN)')
axes[1].set_title(f'Annual SS holding cost by SL target\n({HOLD_PCT:.0%} rate × MXN {UNIT_COST}/unit)', fontweight='bold')
axes[1].tick_params(axis='x', rotation=40)

plt.suptitle('Service Level ↔ Safety Stock ↔ Cost Trade-off', fontsize=12, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / 'fig06_service_level_tradeoff.png', bbox_inches='tight')
plt.close(fig)
print('  Fig 6 done')

# ── Fig 7: EOQ total cost curve ───────────────────────────────────────────────
annual_demand = avg_daily * 365
H = HOLD_PCT * UNIT_COST
eoq_res = economic_order_quantity(annual_demand, ORDER_COST, HOLD_PCT, UNIT_COST, MOQ)
eoq_val = float(eoq_res['eoq'])
q_range = np.linspace(max(MOQ, 50), annual_demand * 0.25, 300)
ordering_c = (annual_demand / q_range) * ORDER_COST
holding_c  = (q_range / 2) * H
total_c    = ordering_c + holding_c

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(q_range, ordering_c, color=RED, lw=1.8, linestyle='--', label='Ordering cost')
ax.plot(q_range, holding_c,  color=ORANGE, lw=1.8, linestyle=':', label='Holding cost')
ax.plot(q_range, total_c,    color=BLUE, lw=2.5, label='Total cost')
ax.axvline(eoq_val, color='black', lw=1.5, linestyle='-.', label=f'EOQ = {eoq_val:,.0f} pzs')
ax.axvline(float(eoq_res['eoq_rounded']), color=GREEN, lw=1.5,
           label=f"EOQ (MOQ-rounded) = {eoq_res['eoq_rounded']:,.0f} pzs")
ax.set_xlabel('Order quantity Q (pzs)'); ax.set_ylabel('Annual cost (MXN)')
ax.set_title('Economic Order Quantity — total cost curve\n(ordering + holding cost minimised at EOQ)', fontweight='bold')
ax.legend(fontsize=9)
plt.tight_layout()
fig.savefig(OUT / 'fig07_eoq_curve.png', bbox_inches='tight')
plt.close(fig)
print('  Fig 7 done')

# ── Fig 8: Data pipeline flow ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis('off')

boxes = [
    (1, 6.5, 'sell_out_pricing.csv\n(daily sell-out + price)', BLUE),
    (5, 6.5, 'inventory.csv\n(store-level stocks)', BLUE),
    (8.5, 6.5, 'store_catalog.csv\ncedis mapping', BLUE),
    (3, 5.0, 'aggregate_inventory_to_dc()\nstore → DC groupby sum', GREEN),
    (5, 3.5, 'build_master_series()\nLEFT JOIN: sell-out ⋈ dc_inv ⋈ upc_catalog\n245,216 rows | 328 SKU-DC pairs', ORANGE),
    (5, 2.0, 'handle_outliers() + fill_missing_dates()\nCap z>4σ | Reindex to daily | Forward-fill inventory', PURPLE),
    (5, 0.7, 'build_feature_matrix()\n22 features: lag_7/14/28 · roll_7/28 · price · promo · calendar', RED),
]

for x, y, text, color in boxes:
    ax.text(x, y, text, ha='center', va='center', fontsize=8.5, fontweight='bold' if x==5 else 'normal',
            bbox=dict(boxstyle='round,pad=0.5', facecolor=color, alpha=0.15, edgecolor=color, lw=1.5),
            color='black')

arrows = [(1, 6.2, 5, 5.3), (5, 6.2, 3, 5.3), (8.5, 6.2, 3, 5.3),
          (3, 4.7, 5, 3.8), (5, 3.2, 5, 2.3), (5, 1.7, 5, 0.95)]
for x1, y1, x2, y2 in arrows:
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='#555555', lw=1.5))

ax.text(8.2, 6.3, 'upc_catalog.csv\nABC/XYZ classification', ha='center', fontsize=7.5,
        bbox=dict(boxstyle='round,pad=0.3', facecolor=BLUE, alpha=0.12, edgecolor=BLUE), color='black')
ax.text(9.3, 5.5, '', ha='left', fontsize=7)
ax.annotate('', xy=(7, 3.5), xytext=(8.5, 5.5),
            arrowprops=dict(arrowstyle='->', color='#555555', lw=1.5))

ax.set_title('Data Pipeline Architecture — Join Flow', fontsize=13, fontweight='bold', pad=10)
plt.tight_layout()
fig.savefig(OUT / 'fig08_data_pipeline.png', bbox_inches='tight')
plt.close(fig)
print('  Fig 8 done')

# ── Fig 9: ROP simulation ─────────────────────────────────────────────────────
np.random.seed(42)
days_sim = 90
daily_demand_sim = np.random.normal(avg_daily, std_daily, days_sim).clip(0)
ss = safety_stock_from_forecast(std_daily, LEAD_TIME, SL_TARGET)
rop = avg_daily * LEAD_TIME + ss
order_q = float(np.ceil(max(0, avg_daily * 42 + ss) / MOQ) * MOQ)
init_inv = rop * 2

inv_level = [init_inv]
orders_placed, deliveries = [], {}
for day in range(1, days_sim + 1):
    recv = deliveries.pop(day, 0)
    new_inv = max(0, inv_level[-1] - daily_demand_sim[day-1]) + recv
    inv_level.append(new_inv)
    if new_inv <= rop:
        d_day = day + int(LEAD_TIME)
        if d_day not in deliveries:
            deliveries[d_day] = max(order_q, MOQ)
            orders_placed.append(day)

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(range(len(inv_level)), inv_level, color=BLUE, lw=2, label='Inventory level')
ax.axhline(rop, color=RED, lw=1.5, linestyle='--', label=f'ROP = {rop:,.0f} pzs')
ax.axhline(ss, color=ORANGE, lw=1, linestyle=':', label=f'Safety stock = {ss:,.0f} pzs')
ax.axhline(0, color='black', lw=0.8)
ax.fill_between(range(len(inv_level)), 0, ss, alpha=0.07, color=ORANGE)
for op in orders_placed:
    ax.axvline(op, color=GREEN, lw=0.8, alpha=0.5)
ax.set_xlabel('Day'); ax.set_ylabel('Inventory (pzs)')
ax.set_title(f'Continuous-review (s, Q) ROP policy simulation\n'
             f'Lead time={int(LEAD_TIME)}d | SL={SL_TARGET:.0%} | MOQ={MOQ:,.0f}', fontweight='bold')
ax.legend(fontsize=9)
plt.tight_layout()
fig.savefig(OUT / 'fig09_rop_simulation.png', bbox_inches='tight')
plt.close(fig)
print('  Fig 9 done')

# ── Fig 10: Supply order results ──────────────────────────────────────────────
try:
    reco = pd.read_csv(Path(__file__).parents[2] / 'outputs' / 'supply_order_recommendation.csv')
    reco['label'] = reco['upc'].astype(str).str[-6:] + '\n' + reco['cedis']

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x_r = np.arange(len(reco))
    width_r = 0.35
    b1 = axes[0].bar(x_r - width_r/2, reco['order_qty'], width_r,
                     label='Forecast-driven order', color=BLUE, alpha=0.85)
    b2 = axes[0].bar(x_r + width_r/2, reco['order_qty_naive'], width_r,
                     label='Naive order', color=ORANGE, alpha=0.75)
    axes[0].set_xticks(x_r); axes[0].set_xticklabels(reco['label'], fontsize=9)
    axes[0].set_ylabel('Order quantity (pzs)'); axes[0].set_title('Order qty: Forecast vs Naive', fontweight='bold')
    axes[0].legend(fontsize=9)

    colors_inc = [GREEN if v >= 0 else RED for v in reco['incremental_qty_vs_naive']]
    axes[1].bar(x_r, reco['incremental_qty_vs_naive'], color=colors_inc, alpha=0.85, width=0.5)
    axes[1].axhline(0, color='black', lw=0.8)
    axes[1].set_xticks(x_r); axes[1].set_xticklabels(reco['label'], fontsize=9)
    axes[1].set_ylabel('Incremental qty (pzs)'); axes[1].set_title('Incremental order vs naive\n(green = forecast orders MORE)', fontweight='bold')

    plt.suptitle('Supply Order Recommendations', fontsize=12, fontweight='bold')
    plt.tight_layout()
    fig.savefig(OUT / 'fig10_supply_orders.png', bbox_inches='tight')
    plt.close(fig)
    print('  Fig 10 done')
except Exception as e:
    print(f'  Fig 10 skipped: {e}')

# ── Fig 11: Stock-out risk examples ──────────────────────────────────────────
try:
    import glob
    risk_files = list((Path(__file__).parents[2] / 'outputs' / 'plots').glob('risk_*.png'))
    if risk_files:
        from PIL import Image
        imgs = [Image.open(p) for p in risk_files[:4]]
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        for ax_img, img in zip(axes.flatten(), imgs):
            ax_img.imshow(np.array(img)); ax_img.axis('off')
        for ax_img in axes.flatten()[len(imgs):]:
            ax_img.axis('off')
        plt.suptitle('Stock-out Risk Detection — Sample SKU-DC Pairs', fontsize=12, fontweight='bold')
        plt.tight_layout()
        fig.savefig(OUT / 'fig11_stockout_risk.png', bbox_inches='tight')
        plt.close(fig)
        print('  Fig 11 done (PIL composite)')
except Exception as e:
    print(f'  Fig 11 skipped: {e}')

print(f'\nAll report plots saved to: {OUT}')
print('Files:')
for f in sorted(OUT.glob('*.png')):
    print(f'  {f.name}')
