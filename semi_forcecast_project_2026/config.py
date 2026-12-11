"""Paths, series IDs, release lags and evaluation settings in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[0]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
RESULTS = REPORTS / "results"
NEWSLETTERS = REPORTS / "newsletters"

SEED = 42
HORIZONS = (1, 3, 6)
START, END = "2003-01-01", None  # None = use all available data

# FRED series. lag = months from reference month to public release;
# group = feature group used in ablations.
FRED_SERIES = {
    "ip_semis":      dict(id="IPG3344S",        lag=2, group="macro"),    # industrial production
    "ppi_semis":     dict(id="PCU334413334413", lag=2, group="macro"),    # producer prices
    "mfg_inventory": {'id': 'AMTMTI', 'lag': 2, 'group': 'macro'},
    "mfg_sales":     {'id': 'AMTMVS', 'lag': 2, 'group': 'macro'},
    "new_orders":    dict(id="AMTMNO",          lag=2, group="macro"),    # new orders
}
GSCPI_URL = ("https://www.newyorkfed.org/medialibrary/research/interactives/"
             "gscpi/downloads/gscpi_data.xlsx")
GSCPI_LAG = 1
TARGET = "chip_sales"          # manual CSV, see README
TARGET_LAG = 2
GSCPI = "gscpi"

# Evaluation
TRAIN_START_END = "2014-12-01"  # end of first training window
REGIME_TRAIN_END = "2019-12-01"
SHOCK = ("2020-01-01", "2022-12-01")
STRESS_SD = 1.0
STRESS_SENSITIVITY = (0.75, 1.0, 1.5)

LAGS = (1, 2, 3, 6, 12)
ROLL_WINDOWS = (3, 6, 12)

# LLM. This is what I would use if I had API
LLM_MODEL = "claude-sonnet-5-5"
