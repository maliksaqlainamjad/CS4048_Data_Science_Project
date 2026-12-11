"""One function that builds the model-ready train / validation / test sets.

Used by the Phase 3, 4 and 5 notebooks so they all work on identical data.
"""
import numpy as np
import pandas as pd

from src import config, features, preprocessing, splitting
from src.data_loading import categorical_columns


def _as_object(frame: pd.DataFrame) -> pd.DataFrame:
    """Text columns -> plain Python objects with np.nan for missing values
    (the format scikit-learn's imputers and encoders expect)."""
    frame = frame.copy()
    for column in categorical_columns(frame):
        is_missing = frame[column].isna()
        frame[column] = frame[column].astype(object)
        frame.loc[is_missing, column] = np.nan
    return frame


def load_modelling_data() -> dict:
    clean = pd.read_csv(config.PROCESSED_DIR / "application_train_clean.csv")
    clean = _as_object(features.add_engineered_features(clean))
    parts = splitting.load_split_frames(clean)

    removed = features.columns_to_remove(parts["train"])      # decided on train only
    exclude = [c for cols in removed.values() for c in cols]
    groups = preprocessing.split_feature_groups(parts["train"], exclude)
    feature_columns = [c for cols in groups.values() for c in cols]

    data = {"groups": groups, "removed": removed, "feature_columns": feature_columns}
    for name, part in parts.items():
        data[f"X_{name}"] = part[feature_columns]
        data[f"y_{name}"] = part[config.TARGET].astype(int)
        data[f"ids_{name}"] = part[config.ID_COLUMN]
    return data


def load_unlabelled_test(feature_columns) -> pd.DataFrame:
    """application_test.csv after the same row-wise cleaning + features (no TARGET)."""
    test = pd.read_csv(config.PROCESSED_DIR / "application_test_clean.csv")
    test = _as_object(features.add_engineered_features(test))
    return test[[config.ID_COLUMN] + list(feature_columns)]
