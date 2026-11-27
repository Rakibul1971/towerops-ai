"""Central configuration: paths, random seed and billing constants.

Every module imports from here so that a single change (e.g. the VAT rate)
propagates through the whole pipeline.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (pathlib keeps everything cross-platform, including Windows)
# --------------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parent
RAW_DIR: Path = ROOT_DIR / "data" / "raw"
WAREHOUSE_DIR: Path = ROOT_DIR / "warehouse"
DB_PATH: Path = WAREHOUSE_DIR / "towerops.db"
SQL_DIR: Path = ROOT_DIR / "sql"
SCHEMA_PATH: Path = SQL_DIR / "schema.sql"
OUTPUT_DIR: Path = ROOT_DIR / "outputs"
FIGURES_DIR: Path = OUTPUT_DIR / "figures"

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED: int = 42

# --------------------------------------------------------------------------
# Data-generation scope
# --------------------------------------------------------------------------
N_SITES: int = 200
N_TENANTS: int = 3
YEAR: int = 2025
MONTHS: list = [f"{YEAR}-{m:02d}" for m in range(1, 13)]

# --------------------------------------------------------------------------
# Billing constants
# --------------------------------------------------------------------------
SLA_UPTIME_TARGET: float = 0.995
VAT_RATE: float = 0.15

# (lower uptime bound inclusive, credit rate). Checked top-down: the first
# tier whose bound the uptime meets decides the credit.
SLA_CREDIT_TIERS: list = [
    (0.995, 0.00),  # uptime >= 99.5%          -> no credit
    (0.990, 0.05),  # 99.0% <= uptime < 99.5%  -> 5% of base rent
    (0.980, 0.10),  # 98.0% <= uptime < 99.0%  -> 10%
    (0.000, 0.20),  # uptime < 98.0%           -> 20% (cap)
]
MAX_SLA_CREDIT_RATE: float = 0.20

# --------------------------------------------------------------------------
# ETL validation rules
# --------------------------------------------------------------------------
MAX_ALARM_MINUTES: int = 1440  # one alarm cannot last longer than a day


def ensure_dirs() -> None:
    """Create every output directory the pipeline writes to."""
    for d in (RAW_DIR, WAREHOUSE_DIR, OUTPUT_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
