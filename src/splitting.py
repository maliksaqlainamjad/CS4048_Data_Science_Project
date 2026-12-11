"""Stratified train / validation / test split.

Stratified = every part keeps the same share of defaulters (~8.07 %), which
matters a lot when the positive class is rare.

Roles:
  train      - fit preprocessing and models, run 5-fold cross-validation
  validation - choose hyper-parameters (C, tree depth) and the decision threshold
  test       - touched ONCE at the very end to report final, unbiased scores
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

SPLIT_FILE = config.PROCESSED_DIR / "split_assignment.csv"


def make_stratified_split(frame: pd.DataFrame) -> pd.Series:
    """Return a Series (indexed like `frame`) with values 'train' / 'validation' / 'test'."""
    rest, test = train_test_split(
        frame.index, test_size=config.TEST_SIZE,
        stratify=frame[config.TARGET], random_state=config.RANDOM_STATE)
    # validation share of the remaining 85 % so that it is 15 % of the whole
    validation_share = config.VALIDATION_SIZE / (1 - config.TEST_SIZE)
    train, validation = train_test_split(
        rest, test_size=validation_share,
        stratify=frame.loc[rest, config.TARGET], random_state=config.RANDOM_STATE)

    split = pd.Series("train", index=frame.index, name="split")
    split.loc[validation] = "validation"
    split.loc[test] = "test"
    return split


def save_split(frame: pd.DataFrame, split: pd.Series) -> None:
    """Store which SK_ID_CURR belongs to which split, so every notebook reuses it."""
    pd.DataFrame({config.ID_COLUMN: frame[config.ID_COLUMN], "split": split}).to_csv(SPLIT_FILE, index=False)


def load_split_frames(clean_frame: pd.DataFrame) -> dict:
    """Split an already-cleaned frame using the saved assignment."""
    assignment = pd.read_csv(SPLIT_FILE)
    merged = clean_frame.merge(assignment, on=config.ID_COLUMN, how="left", validate="one_to_one")
    return {name: merged[merged["split"] == name].drop(columns="split").reset_index(drop=True)
            for name in ("train", "validation", "test")}
