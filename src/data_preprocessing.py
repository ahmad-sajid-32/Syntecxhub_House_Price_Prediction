# src/data_preprocessing.py
"""
Data loading, validation, audit, and preprocessing utilities for the
Syntecxhub House Price Prediction project.

This module is the dataset gatekeeper for the project. Its job is to:

1. Load the housing CSV file.
2. Enforce the dataset contract.
3. Standardize categorical values.
4. Validate numeric and categorical data quality.
5. Build an audit report for inspection.
6. Split the dataset into train and test sets.
7. Build the scikit-learn preprocessing transformer required by model training.

Integration notes:
- This file must be used before any training code.
- The training file should import this module to prepare the dataset.
- Binary yes/no features are converted to 1/0 here.
- The furnishingstatus column is left as a clean categorical column here and is
  one-hot encoded by the returned preprocessor.
- Duplicate rows are reported, not automatically removed. Reporting is honest.
  Silent deletion would be an assumption, and that would be bad engineering.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

logger = logging.getLogger(__name__)

TARGET_COLUMN = "price"

NUMERIC_FEATURE_COLUMNS = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking",
]

BINARY_FEATURE_COLUMNS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]

CATEGORICAL_FEATURE_COLUMNS = [
    "furnishingstatus",
]

REQUIRED_COLUMNS = [
    TARGET_COLUMN,
    *NUMERIC_FEATURE_COLUMNS,
    *BINARY_FEATURE_COLUMNS,
    *CATEGORICAL_FEATURE_COLUMNS,
]

YES_NO_MAPPING = {
    "yes": 1,
    "no": 0,
}

VALID_FURNISHING_VALUES = {
    "furnished",
    "semi-furnished",
    "unfurnished",
}


@dataclass(frozen=True)
class DatasetAuditReport:
    """
    Summary of the dataset after cleaning and validation.

    Attributes:
        row_count: Total number of rows in the cleaned dataset.
        column_names: Ordered list of column names.
        missing_value_counts: Missing-value count per column.
        duplicate_row_count: Number of fully duplicated rows.
        invalid_numeric_counts: Number of invalid numeric rows by rule.
        binary_value_summary: Unique numeric values found in binary columns.
        furnishing_values: Unique furnishingstatus values after normalization.
    """

    row_count: int
    column_names: list[str]
    missing_value_counts: dict[str, int]
    duplicate_row_count: int
    invalid_numeric_counts: dict[str, int]
    binary_value_summary: dict[str, list[int]]
    furnishing_values: list[str]


@dataclass(frozen=True)
class PreparedDataset:
    """
    Container holding model-ready train/test data and preprocessing objects.

    Attributes:
        X_train: Training feature DataFrame.
        X_test: Testing feature DataFrame.
        y_train: Training target Series.
        y_test: Testing target Series.
        preprocessor: Scikit-learn preprocessing transformer.
        audit_report: Cleaned dataset audit report.
    """

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer
    audit_report: DatasetAuditReport


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """
    Load the housing dataset from disk.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        Loaded pandas DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the CSV is empty.
        pd.errors.ParserError: If pandas cannot parse the CSV.
    """

    path = Path(csv_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"Dataset is empty: {path}")

    logger.info(
        "HPP: dataset loaded",
        extra={
            "path": str(path),
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
        },
    )

    return df


def validate_dataset_schema(df: pd.DataFrame) -> None:
    """
    Validate that the dataset contains the required project columns.

    Args:
        df: Raw dataset.

    Raises:
        ValueError: If required columns are missing.
    """

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]

    if missing_columns:
        raise ValueError(
            "Dataset schema validation failed. Missing required columns: "
            f"{missing_columns}"
        )

    logger.info(
        "HPP: dataset schema validated",
        extra={
            "required_column_count": len(REQUIRED_COLUMNS),
            "present_column_count": len(df.columns),
        },
    )


def normalize_categorical_strings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize categorical string columns by trimming whitespace and lowercasing.

    This makes values like ' Yes ', 'YES', and 'yes' become the same thing.
    Machines hate messy spelling differences.

    Args:
        df: Input dataset.

    Returns:
        Copy of the dataset with normalized categorical text columns.
    """

    normalized_df = df.copy()

    categorical_columns = BINARY_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS

    for column in categorical_columns:
        normalized_df[column] = (
            normalized_df[column]
            .astype(str)
            .str.strip()
            .str.lower()
        )

    logger.info(
        "HPP: categorical strings normalized",
        extra={"categorical_column_count": len(categorical_columns)},
    )

    return normalized_df


def convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert numeric columns and target column to numeric types.

    Args:
        df: Dataset with raw column values.

    Returns:
        Copy of the dataset with numeric columns converted.

    Raises:
        ValueError: If a numeric column contains non-numeric garbage.
    """

    converted_df = df.copy()
    numeric_columns = [TARGET_COLUMN, *NUMERIC_FEATURE_COLUMNS]

    for column in numeric_columns:
        try:
            converted_df[column] = pd.to_numeric(converted_df[column], errors="raise")
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"Numeric conversion failed for column '{column}'. "
                "The column contains invalid non-numeric values."
            ) from exc

    logger.info(
        "HPP: numeric columns converted",
        extra={"numeric_column_count": len(numeric_columns)},
    )

    return converted_df


def encode_binary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert yes/no columns into 1/0.

    Args:
        df: Dataset with normalized string values.

    Returns:
        Copy of the dataset with binary columns encoded as integers.

    Raises:
        ValueError: If any binary column contains invalid values.
    """

    encoded_df = df.copy()
    invalid_values: dict[str, list[str]] = {}

    for column in BINARY_FEATURE_COLUMNS:
        observed_values = set(encoded_df[column].dropna().unique().tolist())
        unexpected_values = sorted(observed_values - set(YES_NO_MAPPING.keys()))

        if unexpected_values:
            invalid_values[column] = unexpected_values
            continue

        encoded_df[column] = encoded_df[column].map(YES_NO_MAPPING).astype("Int64")

    if invalid_values:
        raise ValueError(
            "Binary column validation failed. Unexpected values found: "
            f"{invalid_values}"
        )

    logger.info(
        "HPP: binary columns encoded",
        extra={"binary_column_count": len(BINARY_FEATURE_COLUMNS)},
    )

    return encoded_df


def validate_furnishingstatus(df: pd.DataFrame) -> None:
    """
    Validate the furnishingstatus column.

    Args:
        df: Dataset with normalized categorical strings.

    Raises:
        ValueError: If furnishingstatus contains unexpected values.
    """

    observed_values = set(df["furnishingstatus"].dropna().unique().tolist())
    unexpected_values = sorted(observed_values - VALID_FURNISHING_VALUES)

    if unexpected_values:
        raise ValueError(
            "Categorical validation failed for 'furnishingstatus'. "
            f"Unexpected values found: {unexpected_values}"
        )

    logger.info(
        "HPP: furnishingstatus validated",
        extra={"observed_values": sorted(observed_values)},
    )


def validate_missing_values(df: pd.DataFrame) -> None:
    """
    Check for missing values in the dataset.

    Args:
        df: Cleaned dataset.

    Raises:
        ValueError: If missing values are found.
    """

    missing_counts = df.isna().sum()
    missing_columns = {
        column: int(count)
        for column, count in missing_counts.items()
        if int(count) > 0
    }

    if missing_columns:
        raise ValueError(
            "Missing-value validation failed. Missing values found: "
            f"{missing_columns}"
        )

    logger.info("HPP: missing-value validation passed", extra={"missing_columns": 0})


def validate_numeric_sanity(df: pd.DataFrame) -> dict[str, int]:
    """
    Validate simple numeric sanity rules.

    Rules:
    - price must be greater than 0
    - area must be greater than 0
    - bedrooms, bathrooms, stories, parking must be >= 0

    Args:
        df: Cleaned dataset.

    Returns:
        Dictionary containing invalid row counts by rule.

    Raises:
        ValueError: If any rule is violated.
    """

    invalid_counts = {
        "price_non_positive": int((df[TARGET_COLUMN] <= 0).sum()),
        "area_non_positive": int((df["area"] <= 0).sum()),
        "bedrooms_negative": int((df["bedrooms"] < 0).sum()),
        "bathrooms_negative": int((df["bathrooms"] < 0).sum()),
        "stories_negative": int((df["stories"] < 0).sum()),
        "parking_negative": int((df["parking"] < 0).sum()),
    }

    failing_rules = {rule: count for rule, count in invalid_counts.items() if count > 0}

    if failing_rules:
        raise ValueError(
            "Numeric sanity validation failed. Invalid rows found: "
            f"{failing_rules}"
        )

    logger.info(
        "HPP: numeric sanity validation passed",
        extra={**invalid_counts},
    )

    return invalid_counts


def audit_dataset(df: pd.DataFrame) -> DatasetAuditReport:
    """
    Build a dataset audit report.

    Important:
    Duplicate rows are reported, not removed. That is deliberate.
    Reporting facts is honest. Deleting rows automatically would be an assumption.

    Args:
        df: Cleaned dataset.

    Returns:
        DatasetAuditReport containing inspection details.
    """

    missing_value_counts = {
        column: int(count)
        for column, count in df.isna().sum().items()
    }

    duplicate_row_count = int(df.duplicated().sum())

    binary_value_summary = {
        column: sorted(pd.Series(df[column].dropna().unique()).astype(int).tolist())
        for column in BINARY_FEATURE_COLUMNS
    }

    invalid_numeric_counts = {
        "price_non_positive": int((df[TARGET_COLUMN] <= 0).sum()),
        "area_non_positive": int((df["area"] <= 0).sum()),
        "bedrooms_negative": int((df["bedrooms"] < 0).sum()),
        "bathrooms_negative": int((df["bathrooms"] < 0).sum()),
        "stories_negative": int((df["stories"] < 0).sum()),
        "parking_negative": int((df["parking"] < 0).sum()),
    }

    report = DatasetAuditReport(
        row_count=int(len(df)),
        column_names=df.columns.tolist(),
        missing_value_counts=missing_value_counts,
        duplicate_row_count=duplicate_row_count,
        invalid_numeric_counts=invalid_numeric_counts,
        binary_value_summary=binary_value_summary,
        furnishing_values=sorted(df["furnishingstatus"].dropna().unique().tolist()),
    )

    logger.info(
        "HPP: dataset audited",
        extra={
            "rows": report.row_count,
            "duplicate_rows": report.duplicate_row_count,
            "furnishing_values": report.furnishing_values,
        },
    )

    return report


def separate_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Split the cleaned dataset into features and target.

    Args:
        df: Cleaned dataset.

    Returns:
        Tuple of (X, y), where X is feature DataFrame and y is target Series.
    """

    X = df.drop(columns=[TARGET_COLUMN]).copy()
    y = df[TARGET_COLUMN].copy()

    logger.info(
        "HPP: features and target separated",
        extra={
            "feature_count": int(X.shape[1]),
            "target_column": TARGET_COLUMN,
        },
    )

    return X, y


def build_preprocessor() -> ColumnTransformer:
    """
    Build the scikit-learn preprocessing transformer.

    Design:
    - Numeric columns are passed through unchanged.
    - Binary columns are passed through unchanged because they are already 0/1.
    - furnishingstatus is one-hot encoded with one dropped category.

    Returns:
        Configured ColumnTransformer.
    """

    passthrough_columns = NUMERIC_FEATURE_COLUMNS + BINARY_FEATURE_COLUMNS

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric_binary", "passthrough", passthrough_columns),
            (
                "furnishingstatus",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                CATEGORICAL_FEATURE_COLUMNS,
            ),
        ],
        remainder="drop",
    )

    logger.info(
        "HPP: preprocessor built",
        extra={
            "passthrough_column_count": len(passthrough_columns),
            "one_hot_column_count": len(CATEGORICAL_FEATURE_COLUMNS),
        },
    )

    return preprocessor


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split features and target into training and testing sets.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        test_size: Fraction of data reserved for testing.
        random_state: Fixed seed for reproducibility.

    Returns:
        Tuple containing X_train, X_test, y_train, y_test.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    logger.info(
        "HPP: train test split created",
        extra={
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": float(test_size),
            "random_state": int(random_state),
        },
    )

    return X_train, X_test, y_train, y_test


def clean_and_validate_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, DatasetAuditReport]:
    """
    Run the full cleaning and validation sequence for the raw dataset.

    Sequence:
    1. Validate schema.
    2. Normalize categorical strings.
    3. Convert numeric columns.
    4. Validate furnishingstatus values.
    5. Encode yes/no columns to 1/0.
    6. Validate missing values.
    7. Validate numeric sanity.
    8. Build audit report.

    Args:
        df: Raw dataset.

    Returns:
        Tuple of cleaned DataFrame and DatasetAuditReport.
    """

    validate_dataset_schema(df)

    cleaned_df = normalize_categorical_strings(df)
    cleaned_df = convert_numeric_columns(cleaned_df)
    validate_furnishingstatus(cleaned_df)
    cleaned_df = encode_binary_columns(cleaned_df)
    validate_missing_values(cleaned_df)
    validate_numeric_sanity(cleaned_df)

    audit_report = audit_dataset(cleaned_df)

    logger.info(
        "HPP: dataset cleaning and validation completed",
        extra={
            "rows": audit_report.row_count,
            "duplicate_rows": audit_report.duplicate_row_count,
        },
    )

    return cleaned_df, audit_report


def prepare_training_data(
    csv_path: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreparedDataset:
    """
    Load, clean, validate, split, and prepare the dataset for model training.

    This is the main entry point the training script should call.

    Args:
        csv_path: Path to the housing CSV file.
        test_size: Fraction of data reserved for testing.
        random_state: Fixed seed for reproducibility.

    Returns:
        PreparedDataset object containing train/test sets, preprocessor,
        and audit report.
    """

    raw_df = load_dataset(csv_path)
    cleaned_df, audit_report = clean_and_validate_dataset(raw_df)
    X, y = separate_features_and_target(cleaned_df)
    X_train, X_test, y_train, y_test = split_train_test(
        X=X,
        y=y,
        test_size=test_size,
        random_state=random_state,
    )
    preprocessor = build_preprocessor()

    logger.info(
        "HPP: training data prepared",
        extra={
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "duplicate_rows_reported": audit_report.duplicate_row_count,
        },
    )

    return PreparedDataset(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor=preprocessor,
        audit_report=audit_report,
    )


def audit_report_to_dict(report: DatasetAuditReport) -> dict[str, Any]:
    """
    Convert a DatasetAuditReport into a plain dictionary.

    Args:
        report: Dataset audit report instance.

    Returns:
        Dictionary version of the report.
    """

    report_dict = {
        "row_count": report.row_count,
        "column_names": report.column_names,
        "missing_value_counts": report.missing_value_counts,
        "duplicate_row_count": report.duplicate_row_count,
        "invalid_numeric_counts": report.invalid_numeric_counts,
        "binary_value_summary": report.binary_value_summary,
        "furnishing_values": report.furnishing_values,
    }

    logger.info(
        "HPP: audit report serialized",
        extra={"row_count": report.row_count},
    )

    return report_dict