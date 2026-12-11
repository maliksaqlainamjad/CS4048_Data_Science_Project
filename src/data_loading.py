"""Loading the raw CSV files and checking them against the assignment."""
import pandas as pd

from src import config


def load_application_train() -> pd.DataFrame:
    """Labelled data: 307,511 loan applications incl. the TARGET column."""
    return pd.read_csv(config.TRAIN_FILE)


def load_application_test() -> pd.DataFrame:
    """Unlabelled data (no TARGET) - only used for optional inference."""
    return pd.read_csv(config.TEST_FILE)


def load_data_dictionary() -> pd.DataFrame:
    """Official column descriptions. The file is not UTF-8, hence latin-1."""
    dictionary = pd.read_csv(config.DICTIONARY_FILE, encoding="latin-1")
    dictionary = dictionary.drop(columns=["Unnamed: 0"], errors="ignore")
    # Keep only the rows describing the two application tables we actually have.
    return dictionary[dictionary["Table"].str.startswith("application")].reset_index(drop=True)


def verify_shapes(frames: dict) -> pd.DataFrame:
    """Compare the shapes we received with the shapes stated in the PDF."""
    rows = []
    for file_name, frame in frames.items():
        expected = config.EXPECTED_SHAPES[file_name]
        rows.append({
            "file": file_name,
            "expected_rows": expected[0], "actual_rows": frame.shape[0],
            "expected_columns": expected[1], "actual_columns": frame.shape[1],
            "matches": frame.shape == expected,
        })
    return pd.DataFrame(rows)


def describe_columns(dictionary: pd.DataFrame, columns) -> pd.DataFrame:
    """Look up the official description of the given columns."""
    subset = dictionary[dictionary["Row"].isin(columns)][["Row", "Description", "Special"]]
    return subset.drop_duplicates("Row").set_index("Row").reindex(columns)


def categorical_columns(frame: pd.DataFrame) -> list:
    """Text (non-numeric) columns. Works for both object and pandas 'str' dtypes."""
    return [c for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]


def numeric_columns(frame: pd.DataFrame, exclude=(config.TARGET, config.ID_COLUMN)) -> list:
    return [c for c in frame.columns
            if pd.api.types.is_numeric_dtype(frame[c]) and c not in exclude]
