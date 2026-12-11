"""Project-wide settings: file paths, random seed and cleaning constants.

Every notebook and script imports from here, so a value (for example the
random seed) only has to be changed in one place.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"
SLIDES_DIR = PROJECT_ROOT / "slides"

TRAIN_FILE = RAW_DIR / "application_train.csv"
TEST_FILE = RAW_DIR / "application_test.csv"
DICTIONARY_FILE = RAW_DIR / "HomeCredit_columns_description.csv"

# Shapes promised by the assignment PDF ("Dataset Files & Scale" table)
EXPECTED_SHAPES = {
    "application_train.csv": (307_511, 122),
    "application_test.csv": (48_744, 121),
}

# ---------------------------------------------------------------- general
RANDOM_STATE = 42          # one seed for every split / model -> reproducible
TARGET = "TARGET"
ID_COLUMN = "SK_ID_CURR"

# Stratified 70 / 15 / 15 train / validation / test split
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

# ---------------------------------------------------------------- cleaning
DAYS_EMPLOYED_SENTINEL = 365243   # "1000 years" placeholder used by the data provider
DAYS_PER_YEAR = 365.25

# Columns with more missing values than this (in %, measured on the
# training split) are dropped unless they are explicitly kept below.
MISSING_DROP_THRESHOLD = 60.0

# Columns kept even if very sparse because they carry strong signal.
# (EXT_SOURCE_1 is 56 % missing -> under the threshold anyway, listed for clarity.)
ALWAYS_KEEP = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]

# Percentile limits used for Winsorization (capping) of skewed money columns
WINSOR_LOWER_PCT = 0.01
WINSOR_UPPER_PCT = 0.99
MONEY_COLUMNS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]


def ensure_directories() -> None:
    """Create output folders if they do not exist yet."""
    for folder in (PROCESSED_DIR, FIGURES_DIR, RESULTS_DIR, SLIDES_DIR):
        folder.mkdir(parents=True, exist_ok=True)
