"""
Configuration for the SABR project.

All paths, constants, and conventions are centralised here so that nothing
is hard-coded across the codebase.
"""

from pathlib import Path


# ---------------------------------------------------------------------------
# Directory layout — override with environment variables or edit here
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Where raw Excel swaption files live after renaming
INPUT_DIR = PROJECT_ROOT / "data" / "input"

# Where derived CSVs are written
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"

# ---------------------------------------------------------------------------
# File-naming conventions for the raw Excel data
# ---------------------------------------------------------------------------
FILE_PREFIX = "SWPN"

# ---------------------------------------------------------------------------
# Excel cell references inside swaption workbooks
# ---------------------------------------------------------------------------
CELL_DATE = "H1"          # observation date
CELL_EXPIRY = "K35"       # expiry label  (e.g. "2Y")
ZERO_CURVE_SHEET = "Zero Curves"

RANGE_TENORS = "G37:G50"          # swap tenors
RANGE_MONEYNESS = "H36:R36"       # moneyness labels
RANGE_NORMAL_VOLS = "H37:R50"     # normal vol grid (bp)

# ---------------------------------------------------------------------------
# Market conventions
# ---------------------------------------------------------------------------
FIXED_LEG_FREQ_PER_YEAR = 1   # 1 = annual, 2 = semiannual

# ---------------------------------------------------------------------------
# Calibration defaults
# ---------------------------------------------------------------------------
DEFAULT_BETA = 0.0             # CEV exponent — β=0 (stochastic normal) for normal-vol / negative-rate data
RHO_BOUNDS = (-0.999, 0.999)
NU_BOUNDS = (0.01, 5.0)
CALIBRATION_TOL = 1e-14
MAX_NEWTON_ITER = 50

# ---------------------------------------------------------------------------
# Output file names
# ---------------------------------------------------------------------------
ATMF_CSV = "atmf_table.csv"
SURFACE_CSV = "surface_data.csv"
STATIC_CALIB_CSV = "sabr_calibrated.csv"
DYNAMIC_CALIB_CSV = "sabr_dynamic.csv"
