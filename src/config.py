from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR
OUTPUT_DIR = ROOT_DIR / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"

SELL_OUT_FILE = DATA_DIR / "challenge_daily_sell_out_pricing.csv"
INVENTORY_FILE = DATA_DIR / "challenge_inventory.csv"
STORE_CATALOG_FILE = DATA_DIR / "challenge_store_catalog.csv"
UPC_CATALOG_FILE = DATA_DIR / "challenge_upc_catalog.csv"

# Forecast settings
FORECAST_HORIZON_WEEKS = 6
BACKTEST_FOLDS = 4
CONFIDENCE_LEVEL = 0.80

# Minimum training rows before modeling
MIN_TRAIN_ROWS = 60

# Outlier detection
OUTLIER_Z_THRESH = 4.0
