"""Phase 3 - the leakage-free preprocessing pipeline (scikit-learn ColumnTransformer).

Every step below LEARNS something from data (a median, a percentile, a category
list, a frequency, a mean/std). Because they all live inside one Pipeline that is
fitted with `.fit(X_train, y_train)`, they only ever see training rows. During
cross-validation scikit-learn re-fits the whole pipeline inside each fold, so the
held-out fold never influences its own preprocessing.

Column groups and their treatment
---------------------------------
skewed numeric   : median impute -> Winsorize p1/p99 -> log1p -> StandardScaler
other numeric    : median impute -> StandardScaler            (incl. 0/1 flags)
categorical, few missing (<1 %) : mode impute     -> One-Hot Encoding (drop first)
categorical, many missing       : "Missing" label -> One-Hot Encoding (drop first)
high-cardinality (ORGANIZATION_TYPE) : frequency encoding -> StandardScaler
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config
from src.cleaning import PercentileClipper
from src.data_loading import categorical_columns

# "unknown category at transform time -> all zeros" is the intended behaviour
warnings.filterwarnings("ignore", message="Found unknown categories")

HIGH_CARDINALITY = ["ORGANIZATION_TYPE"]
SKEWED_NUMERIC = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
                  "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "INCOME_PER_PERSON"]


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category by its share of the TRAINING rows.

    Example: if 22 % of training applicants have ORGANIZATION_TYPE = 'Business
    Entity Type 3', that category becomes 0.22. One numeric column instead of 58
    one-hot columns, and TARGET is never used, so it cannot leak the label.
    Categories never seen in training (or missing) get frequency 0.
    """

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.columns_ = list(frame.columns)
        self.frequencies_ = {col: frame[col].fillna("Missing").value_counts(normalize=True).to_dict()
                             for col in frame.columns}
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, X):
        frame = pd.DataFrame(X, columns=self.columns_)
        encoded = [frame[col].fillna("Missing").map(self.frequencies_[col]).fillna(0.0).astype(float)
                   for col in self.columns_]
        return np.column_stack(encoded)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_FREQ" for c in self.columns_])


def split_feature_groups(train_frame: pd.DataFrame, exclude) -> dict:
    """Assign every modelling column to a preprocessing group (decided on training data)."""
    candidates = [c for c in train_frame.columns if c not in set(exclude) | {config.TARGET}]
    categorical = [c for c in categorical_columns(train_frame[candidates]) if c not in HIGH_CARDINALITY]
    missing_share = train_frame[categorical].isna().mean()
    numeric = [c for c in candidates if c not in categorical and c not in HIGH_CARDINALITY]
    return {
        "skewed_numeric": [c for c in SKEWED_NUMERIC if c in numeric],
        "numeric": [c for c in numeric if c not in SKEWED_NUMERIC],
        "categorical_mode": [c for c in categorical if missing_share[c] < 0.01],
        "categorical_missing_label": [c for c in categorical if missing_share[c] >= 0.01],
        "high_cardinality": [c for c in HIGH_CARDINALITY if c in candidates],
    }


def build_preprocessor(groups: dict) -> ColumnTransformer:
    one_hot = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    transformers = [
        ("skewed", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("winsorize", PercentileClipper()),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]), groups["skewed_numeric"]),
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), groups["numeric"]),
        ("cat_mode", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", one_hot),
        ]), groups["categorical_mode"]),
        ("cat_missing", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]), groups["categorical_missing_label"]),
        ("high_card", Pipeline([
            ("frequency", FrequencyEncoder()),
            ("scale", StandardScaler()),
        ]), groups["high_cardinality"]),
    ]
    # verbose_feature_names_out=False keeps readable names such as "AMT_CREDIT"
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def class_weights(y) -> dict:
    """Weights used by class_weight='balanced': w_k = n_samples / (2 * n_k).

    The rare class gets a large weight, so in the cross-entropy loss each
    defaulter counts as much as ~11 non-defaulters in total -> the model cannot
    'win' by ignoring the minority class.
    """
    y = np.asarray(y)
    n = len(y)
    return {int(k): n / (2 * (y == k).sum()) for k in (0, 1)}
