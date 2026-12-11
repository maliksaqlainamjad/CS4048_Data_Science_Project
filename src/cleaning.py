"""Phase 1 - data cleaning.

Two kinds of cleaning steps live here:

1. *Row-wise (stateless) fixes* - e.g. replacing the 365243 sentinel or turning
   negative day counts into positive years. They look at one row at a time and
   learn nothing from the rest of the data, so they can safely be applied
   before the train/validation/test split without leaking information.

2. *Learned (stateful) steps* - anything that computes a statistic from the
   data (drop decisions, percentile caps, medians...). These are only ever
   computed on the TRAINING split and then re-used on validation/test.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src import config

# Negative "days before application" columns -> positive years
DAYS_TO_YEARS = {
    "DAYS_BIRTH": "AGE_YEARS",
    "DAYS_EMPLOYED": "YEARS_EMPLOYED",
    "DAYS_ID_PUBLISH": "YEARS_ID_PUBLISH",
    "DAYS_REGISTRATION": "YEARS_REGISTRATION",
    "DAYS_LAST_PHONE_CHANGE": "YEARS_LAST_PHONE_CHANGE",
}

BUILDING_SUFFIXES = ("_AVG", "_MODE", "_MEDI")


# =====================================================================
# Missing-value audit
# =====================================================================
def missing_value_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Number and percentage of missing values for EVERY column."""
    table = pd.DataFrame({
        "dtype": frame.dtypes.astype(str),
        "missing_count": frame.isna().sum(),
        "missing_pct": frame.isna().mean() * 100,
    })
    return table.sort_values("missing_pct", ascending=False)


def building_columns(frame: pd.DataFrame) -> list:
    """The 47 columns that describe the applicant's building (AVG/MODE/MEDI)."""
    return [c for c in frame.columns if c.endswith(BUILDING_SUFFIXES)]


def missingness_evidence(frame: pd.DataFrame, columns, observed_columns) -> pd.DataFrame:
    """Evidence about WHY values are missing.

    For each column we build a 0/1 "is missing" indicator and measure
      * the default rate when the value is missing vs. present, and
      * the largest absolute correlation between the indicator and a few
        fully observed columns (age, income, credit, ...).

    Honest limitation: data alone can never PROVE that values are Missing
    Completely At Random (MCAR). If missingness is linked to observed columns
    it is at least Missing At Random (MAR); if it is linked to the unobserved
    value itself (MNAR) we cannot tell from this table.
    """
    rows = []
    for column in columns:
        is_missing = frame[column].isna()
        if is_missing.sum() == 0:
            continue
        indicator = is_missing.astype(float)
        correlations = {obs: abs(indicator.corr(frame[obs].astype(float))) for obs in observed_columns}
        strongest = max(correlations, key=lambda k: np.nan_to_num(correlations[k]))
        rows.append({
            "column": column,
            "missing_pct": is_missing.mean() * 100,
            "default_rate_if_missing": frame.loc[is_missing, config.TARGET].mean() * 100,
            "default_rate_if_present": frame.loc[~is_missing, config.TARGET].mean() * 100,
            "max_abs_corr_with_observed": correlations[strongest],
            "most_related_observed_column": strongest,
        })
    table = pd.DataFrame(rows)
    table["default_rate_gap_pp"] = table["default_rate_if_missing"] - table["default_rate_if_present"]
    return table.sort_values("missing_pct", ascending=False).reset_index(drop=True)


def label_missingness(evidence: pd.DataFrame, structural: dict, n_rows: int,
                      corr_cutoff: float = 0.05, gap_cutoff_pp: float = 1.0,
                      min_missing_rows: int = 1000) -> pd.DataFrame:
    """Attach a cautious missingness label to each column.

    * "Structural"            - a known rule explains the gap (e.g. no car -> no car age).
    * "Too few to judge"      - fewer than `min_missing_rows` missing values: a default
                                 rate measured on a few rows is too noisy to mean anything.
    * "Not MCAR (MAR/MNAR)"   - missingness is clearly linked to observed data or to
                                 TARGET, so it is NOT completely random.
    * "MCAR plausible"        - no link found; MCAR cannot be ruled out but is unproven.
    The cut-offs are simple, documented rules of thumb, not formal statistical tests.
    """
    labelled = evidence.copy()

    def _label(row):
        if row["column"] in structural:
            return "Structural"
        if row["missing_pct"] / 100 * n_rows < min_missing_rows:
            return "Too few to judge (MCAR not ruled out)"
        if (row["max_abs_corr_with_observed"] >= corr_cutoff
                or abs(row["default_rate_gap_pp"]) >= gap_cutoff_pp):
            return "Not MCAR (MAR/MNAR)"
        return "MCAR plausible (unproven)"

    labelled["missingness_type"] = labelled.apply(_label, axis=1)
    labelled["reason"] = labelled["column"].map(structural).fillna("")
    return labelled


# =====================================================================
# Row-wise (stateless) fixes - safe before the split
# =====================================================================
def flag_days_employed_anomaly(frame: pd.DataFrame) -> pd.DataFrame:
    """DAYS_EMPLOYED == 365243 is a placeholder, not a real duration (~1000 years).

    Keep the information in a 0/1 column DAYS_EMPLOYED_ANOM and replace the
    placeholder with NaN so it no longer distorts averages and models.
    """
    frame = frame.copy()
    is_anomaly = frame["DAYS_EMPLOYED"] == config.DAYS_EMPLOYED_SENTINEL
    frame["DAYS_EMPLOYED_ANOM"] = is_anomaly.astype(int)
    frame.loc[is_anomaly, "DAYS_EMPLOYED"] = np.nan
    return frame


def convert_days_to_years(frame: pd.DataFrame) -> pd.DataFrame:
    """Negative 'days before application' -> positive number of years.

    Example: DAYS_BIRTH = -12,000  ->  AGE_YEARS = 12,000 / 365.25 = 32.9
    The original DAYS_* columns are dropped because the new ones hold the same
    information on a readable scale.
    """
    frame = frame.copy()
    for days_column, years_column in DAYS_TO_YEARS.items():
        # "+ 0.0" turns the cosmetic -0.0 (from -0 / 365.25) into 0.0
        frame[years_column] = -frame[days_column] / config.DAYS_PER_YEAR + 0.0
    return frame.drop(columns=list(DAYS_TO_YEARS))


def fix_categorical_anomalies(frame: pd.DataFrame) -> pd.DataFrame:
    """Recode placeholder categories.

    * CODE_GENDER 'XNA' (4 rows) and NAME_FAMILY_STATUS 'Unknown' (2 rows) are
      meaningless placeholders -> NaN, later filled with the most frequent value.
    * ORGANIZATION_TYPE 'XNA' occurs exactly for the DAYS_EMPLOYED sentinel rows
      (pensioners / unemployed). It is real information ("no employer"),
      so it becomes its own readable category instead of being discarded.
    """
    frame = frame.copy()
    frame["CODE_GENDER"] = frame["CODE_GENDER"].replace("XNA", np.nan)
    frame["NAME_FAMILY_STATUS"] = frame["NAME_FAMILY_STATUS"].replace("Unknown", np.nan)
    frame["ORGANIZATION_TYPE"] = frame["ORGANIZATION_TYPE"].replace("XNA", "Not employed")
    return frame


def add_missing_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """Binary flags that record *that* a value was missing before imputation.

    The audit shows missingness itself is predictive (e.g. no EXT_SOURCE_3 ->
    higher default rate), so imputing alone would throw that signal away.
    """
    frame = frame.copy()
    for column in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
        frame[f"{column}_MISSING"] = frame[column].isna().astype(int)
    # All six AMT_REQ_CREDIT_BUREAU_* columns are missing together.
    frame["BUREAU_REQUESTS_MISSING"] = frame["AMT_REQ_CREDIT_BUREAU_YEAR"].isna().astype(int)
    # The building block: flag rows where no building information at all was given.
    avg_columns = [c for c in frame.columns if c.endswith("_AVG")]
    frame["HOUSING_INFO_MISSING"] = frame[avg_columns].isna().all(axis=1).astype(int)
    return frame


def apply_row_wise_cleaning(frame: pd.DataFrame) -> pd.DataFrame:
    """Run every stateless fix in a fixed order (used for train AND test files)."""
    frame = flag_days_employed_anomaly(frame)
    frame = fix_categorical_anomalies(frame)
    frame = add_missing_indicators(frame)
    frame = convert_days_to_years(frame)
    return frame


# =====================================================================
# Learned decisions - computed on the TRAINING split only
# =====================================================================
def select_columns_to_drop(train_frame: pd.DataFrame,
                           threshold_pct: float = config.MISSING_DROP_THRESHOLD) -> dict:
    """Decide which columns to drop, using the training split only.

    Returns a dict {reason: [columns]} so every decision is documented.
    """
    missing_pct = train_frame.isna().mean() * 100
    too_sparse = [c for c in missing_pct.index
                  if missing_pct[c] > threshold_pct and c not in config.ALWAYS_KEEP]

    # Building measurements come in three versions (average / mode / median) of the
    # same quantity and are almost perfectly correlated. Keep the _AVG version and
    # drop numeric _MODE/_MEDI twins. Categorical _MODE columns have no twin -> kept.
    redundant = []
    for column in building_columns(train_frame):
        if column.endswith(("_MODE", "_MEDI")) and pd.api.types.is_numeric_dtype(train_frame[column]):
            twin = column.rsplit("_", 1)[0] + "_AVG"
            if twin in train_frame.columns:
                redundant.append(column)
    redundant = [c for c in redundant if c not in too_sparse]

    return {
        f"more than {threshold_pct:.0f}% missing": sorted(too_sparse),
        "redundant building MODE/MEDI duplicate of an _AVG column": sorted(redundant),
    }


def outlier_summary(frame: pd.DataFrame, columns) -> pd.DataFrame:
    """IQR rule and percentile view of extreme values.

    IQR rule: a value is an outlier if it lies below Q1 - 1.5*IQR or above
    Q3 + 1.5*IQR, where IQR = Q3 - Q1 (the spread of the middle 50 %).
    """
    rows = []
    for column in columns:
        values = frame[column].dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append({
            "column": column, "min": values.min(),
            "p1": values.quantile(config.WINSOR_LOWER_PCT), "Q1": q1, "median": values.median(),
            "Q3": q3, "p99": values.quantile(config.WINSOR_UPPER_PCT), "max": values.max(),
            "IQR_lower_fence": lower, "IQR_upper_fence": upper,
            "n_IQR_outliers": int(((values < lower) | (values > upper)).sum()),
            "pct_IQR_outliers": ((values < lower) | (values > upper)).mean() * 100,
            "n_above_p99": int((values > values.quantile(config.WINSOR_UPPER_PCT)).sum()),
            "skewness": values.skew(),
        })
    return pd.DataFrame(rows).set_index("column")


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Winsorization as a scikit-learn transformer.

    fit():       learns the 1st and 99th percentile of every column (training data only)
    transform(): caps values outside those limits at the limits

    Because it is a transformer it can sit inside a Pipeline, so in
    cross-validation the limits are re-learned on each training fold only.
    """

    def __init__(self, lower: float = config.WINSOR_LOWER_PCT, upper: float = config.WINSOR_UPPER_PCT):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        self.lower_limits_ = np.nanquantile(values, self.lower, axis=0)
        self.upper_limits_ = np.nanquantile(values, self.upper, axis=0)
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        return np.clip(values, self.lower_limits_, self.upper_limits_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features) if input_features is not None else None
