"""Phase 3 - domain feature engineering.

Every engineered feature is a ROW-WISE formula (it only uses values from the same
applicant), so it can be computed before or after the split without leakage.
Missing inputs simply give a missing result, which the imputer handles later.
"""
import numpy as np
import pandas as pd

from src import config

# name -> (formula, purpose). Used in the notebook, the report and the viva guide.
FEATURE_DEFINITIONS = {
    "CREDIT_INCOME_RATIO": (
        "AMT_CREDIT / AMT_INCOME_TOTAL",
        "Loan size relative to yearly income - how many years of income the loan represents."),
    "ANNUITY_INCOME_RATIO": (
        "AMT_ANNUITY / AMT_INCOME_TOTAL",
        "Share of income needed for the yearly loan payment (a debt-to-income / affordability measure)."),
    "CREDIT_TERM": (
        "AMT_ANNUITY / AMT_CREDIT",
        "Payment rate: the fraction of the loan repaid per year (1 / CREDIT_TERM ~ loan length in years)."),
    "CREDIT_GOODS_RATIO": (
        "AMT_CREDIT / AMT_GOODS_PRICE",
        "Loan-to-value: > 1 means the client borrows more than the price of the goods (fees, insurance)."),
    "EMPLOYED_AGE_RATIO": (
        "YEARS_EMPLOYED / AGE_YEARS",
        "Share of life spent in the current job - a stability measure that is fair across ages."),
    "INCOME_PER_PERSON": (
        "AMT_INCOME_TOTAL / CNT_FAM_MEMBERS",
        "Income available per family member - household financial pressure."),
    "EXT_SOURCE_MEAN": (
        "mean(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3), ignoring missing ones",
        "Aggregated external credit score; uses whatever scores are available for the applicant."),
    "DOCUMENT_COUNT": (
        "sum of the 20 FLAG_DOCUMENT_* flags",
        "Number of documents provided - aggregates many individually near-empty flags."),
}

ENGINEERED_FEATURES = list(FEATURE_DEFINITIONS)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Division that returns NaN instead of +/- infinity when the denominator is 0."""
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["CREDIT_INCOME_RATIO"] = _safe_divide(frame["AMT_CREDIT"], frame["AMT_INCOME_TOTAL"])
    frame["ANNUITY_INCOME_RATIO"] = _safe_divide(frame["AMT_ANNUITY"], frame["AMT_INCOME_TOTAL"])
    frame["CREDIT_TERM"] = _safe_divide(frame["AMT_ANNUITY"], frame["AMT_CREDIT"])
    frame["CREDIT_GOODS_RATIO"] = _safe_divide(frame["AMT_CREDIT"], frame["AMT_GOODS_PRICE"])
    frame["EMPLOYED_AGE_RATIO"] = _safe_divide(frame["YEARS_EMPLOYED"], frame["AGE_YEARS"])
    frame["INCOME_PER_PERSON"] = _safe_divide(frame["AMT_INCOME_TOTAL"], frame["CNT_FAM_MEMBERS"])
    frame["EXT_SOURCE_MEAN"] = frame[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)
    document_columns = [c for c in frame.columns if c.startswith("FLAG_DOCUMENT")]
    frame["DOCUMENT_COUNT"] = frame[document_columns].sum(axis=1)
    return frame


def near_constant_columns(train_frame: pd.DataFrame, share: float = 0.999) -> list:
    """Columns where one value covers more than `share` of the TRAINING rows.
    They carry almost no information (e.g. a document almost nobody provides)."""
    result = []
    for column in train_frame.columns:
        if column in (config.TARGET, config.ID_COLUMN):
            continue
        top_share = train_frame[column].value_counts(normalize=True, dropna=False).iloc[0]
        if top_share > share:
            result.append(column)
    return result


# FLAG_EMP_PHONE is exactly 1 - DAYS_EMPLOYED_ANOM (Phase 2: r = -1.00) -> redundant
REDUNDANT_COLUMNS = ["FLAG_EMP_PHONE"]


def columns_to_remove(train_frame: pd.DataFrame) -> dict:
    """Columns excluded from modelling, decided on the training split, with reasons."""
    near_constant = near_constant_columns(train_frame)
    return {
        "identifier (not a feature)": [config.ID_COLUMN],
        "exact duplicate of DAYS_EMPLOYED_ANOM": [c for c in REDUNDANT_COLUMNS if c not in near_constant],
        "near-constant (>99.9% one value in training split)": near_constant,
    }
