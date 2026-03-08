# src/feature_engineering.py
"""
Deterministic feature engineering utilities for the Syntecxhub House Price
Prediction project.

This module creates additional model features from the already cleaned housing
dataset. Its purpose is to strengthen the learning signal before model
benchmarking and best-model selection.

This file does not load raw CSV files and does not perform schema cleaning.
That responsibility stays in src.data_preprocessing.

This file does:
1. Validate that required source columns exist for feature engineering.
2. Create deterministic engineered features.
3. Protect ratio features from divide-by-zero errors.
4. Return a new DataFrame without mutating the caller's input.
5. Build a feature engineering summary for artifact reporting.

Planned engineered features:
- total_rooms_proxy = bedrooms + bathrooms
- area_per_bedroom = area / max(bedrooms, 1)
- bathrooms_per_bedroom = bathrooms / max(bedrooms, 1)
- parking_per_bedroom = parking / max(bedrooms, 1)
- amenity_count = sum(mainroad, guestroom, basement, hotwaterheating,
  airconditioning, prefarea)

Integration notes:
- Input to this module is expected to come from src.data_preprocessing after
  categorical normalization and binary yes/no encoding.
- Binary amenity columns are expected to already be numeric 0/1 values.
- This file is intentionally deterministic. It does not learn anything from
  the data. It only creates reproducible new columns.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_SOURCE_COLUMNS = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking",
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]

ENGINEERED_FEATURE_COLUMNS = [
    "total_rooms_proxy",
    "area_per_bedroom",
    "bathrooms_per_bedroom",
    "parking_per_bedroom",
    "amenity_count",
]

AMENITY_COLUMNS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]


@dataclass(frozen=True)
class FeatureEngineeringSummary:
    """
    Summary of the feature engineering step.

    Attributes:
        input_row_count: Number of rows received.
        input_column_count: Number of columns received.
        output_row_count: Number of rows returned.
        output_column_count: Number of columns returned.
        engineered_columns: Ordered list of newly created feature columns.
        amenity_columns_used: Ordered list of binary amenity columns used to
            calculate amenity_count.
    """

    input_row_count: int
    input_column_count: int
    output_row_count: int
    output_column_count: int
    engineered_columns: list[str]
    amenity_columns_used: list[str]


def validate_feature_engineering_inputs(df: pd.DataFrame) -> None:
    """
    Validate that the DataFrame contains all columns required to build the
    engineered features.

    Args:
        df: Input feature DataFrame.

    Returns:
        None

    Raises:
        ValueError: If one or more required columns are missing.
    """

    missing_columns = [
        column for column in REQUIRED_SOURCE_COLUMNS if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Feature engineering validation failed. Missing required source "
            f"columns: {missing_columns}"
        )

    logger.info(
        "HPP-FE: feature engineering inputs validated",
        extra={
            "row_count": int(len(df)),
            "column_count": int(len(df.columns)),
            "required_source_column_count": len(REQUIRED_SOURCE_COLUMNS),
        },
    )


def _safe_denominator(series: pd.Series) -> pd.Series:
    """
    Replace zero values with one to prevent divide-by-zero errors in ratio
    features.

    Simple meaning:
    If bedrooms is zero, dividing by zero would break the math.
    So this helper uses 1 instead of 0 for the denominator.

    Args:
        series: Numeric Series intended to be used as a denominator.

    Returns:
        Safe denominator Series with zeros replaced by ones.
    """

    safe_series = series.copy()
    safe_series = safe_series.replace(0, 1)

    return safe_series


def create_total_rooms_proxy(df: pd.DataFrame) -> pd.Series:
    """
    Create a simple combined room count proxy.

    Formula:
        bedrooms + bathrooms

    Args:
        df: Input feature DataFrame.

    Returns:
        Engineered Series named total_rooms_proxy.
    """

    total_rooms_proxy = df["bedrooms"] + df["bathrooms"]
    total_rooms_proxy.name = "total_rooms_proxy"

    return total_rooms_proxy


def create_area_per_bedroom(df: pd.DataFrame) -> pd.Series:
    """
    Create the average area available per bedroom.

    Formula:
        area / max(bedrooms, 1)

    Args:
        df: Input feature DataFrame.

    Returns:
        Engineered Series named area_per_bedroom.
    """

    denominator = _safe_denominator(df["bedrooms"])
    area_per_bedroom = df["area"] / denominator
    area_per_bedroom.name = "area_per_bedroom"

    return area_per_bedroom


def create_bathrooms_per_bedroom(df: pd.DataFrame) -> pd.Series:
    """
    Create the bathroom-to-bedroom ratio.

    Formula:
        bathrooms / max(bedrooms, 1)

    Args:
        df: Input feature DataFrame.

    Returns:
        Engineered Series named bathrooms_per_bedroom.
    """

    denominator = _safe_denominator(df["bedrooms"])
    bathrooms_per_bedroom = df["bathrooms"] / denominator
    bathrooms_per_bedroom.name = "bathrooms_per_bedroom"

    return bathrooms_per_bedroom


def create_parking_per_bedroom(df: pd.DataFrame) -> pd.Series:
    """
    Create the parking-to-bedroom ratio.

    Formula:
        parking / max(bedrooms, 1)

    Args:
        df: Input feature DataFrame.

    Returns:
        Engineered Series named parking_per_bedroom.
    """

    denominator = _safe_denominator(df["bedrooms"])
    parking_per_bedroom = df["parking"] / denominator
    parking_per_bedroom.name = "parking_per_bedroom"

    return parking_per_bedroom


def create_amenity_count(df: pd.DataFrame) -> pd.Series:
    """
    Create a simple amenity score by summing binary amenity columns.

    Expected behavior:
    Since the source columns are binary 0/1 values, the resulting count shows
    how many amenities are present for that house.

    Args:
        df: Input feature DataFrame.

    Returns:
        Engineered Series named amenity_count.

    Raises:
        ValueError: If amenity columns contain values outside 0/1.
    """

    invalid_amenity_columns: dict[str, list[int]] = {}

    for column in AMENITY_COLUMNS:
        unique_values = sorted(
            pd.Series(df[column].dropna().unique()).astype(int).tolist()
        )
        unexpected_values = [value for value in unique_values if value not in (0, 1)]

        if unexpected_values:
            invalid_amenity_columns[column] = unexpected_values

    if invalid_amenity_columns:
        raise ValueError(
            "Amenity count generation failed. Binary amenity columns must "
            f"contain only 0/1 values. Invalid values found: "
            f"{invalid_amenity_columns}"
        )

    amenity_count = df[AMENITY_COLUMNS].sum(axis=1)
    amenity_count.name = "amenity_count"

    return amenity_count


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create deterministic engineered features and return a new DataFrame.

    Important:
    This function does not mutate the caller's DataFrame. It returns a new
    DataFrame with additional columns.

    Args:
        df: Input feature DataFrame.

    Returns:
        DataFrame containing the original columns plus engineered columns.
    """

    validate_feature_engineering_inputs(df)

    engineered_df = df.copy()

    engineered_df["total_rooms_proxy"] = create_total_rooms_proxy(engineered_df)
    engineered_df["area_per_bedroom"] = create_area_per_bedroom(engineered_df)
    engineered_df["bathrooms_per_bedroom"] = create_bathrooms_per_bedroom(
        engineered_df
    )
    engineered_df["parking_per_bedroom"] = create_parking_per_bedroom(engineered_df)
    engineered_df["amenity_count"] = create_amenity_count(engineered_df)

    logger.info(
        "HPP-FE: engineered features created",
        extra={
            "input_column_count": int(df.shape[1]),
            "output_column_count": int(engineered_df.shape[1]),
            "engineered_column_count": len(ENGINEERED_FEATURE_COLUMNS),
            "engineered_columns": ENGINEERED_FEATURE_COLUMNS,
        },
    )

    return engineered_df


def build_feature_engineering_summary(
    input_df: pd.DataFrame,
    output_df: pd.DataFrame,
) -> FeatureEngineeringSummary:
    """
    Build a summary describing the feature engineering transformation.

    Args:
        input_df: Original input feature DataFrame.
        output_df: Feature DataFrame after engineered columns are added.

    Returns:
        FeatureEngineeringSummary describing the transformation.
    """

    summary = FeatureEngineeringSummary(
        input_row_count=int(len(input_df)),
        input_column_count=int(input_df.shape[1]),
        output_row_count=int(len(output_df)),
        output_column_count=int(output_df.shape[1]),
        engineered_columns=ENGINEERED_FEATURE_COLUMNS.copy(),
        amenity_columns_used=AMENITY_COLUMNS.copy(),
    )

    logger.info(
        "HPP-FE: feature engineering summary built",
        extra={
            "input_row_count": summary.input_row_count,
            "output_row_count": summary.output_row_count,
            "engineered_column_count": len(summary.engineered_columns),
        },
    )

    return summary


def run_feature_engineering(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, FeatureEngineeringSummary]:
    """
    Execute the complete feature engineering workflow.

    Args:
        df: Input feature DataFrame.

    Returns:
        Tuple containing:
        - engineered feature DataFrame
        - feature engineering summary
    """

    input_df = df.copy()
    output_df = engineer_features(input_df)
    summary = build_feature_engineering_summary(input_df=input_df, output_df=output_df)

    logger.info(
        "HPP-FE: feature engineering workflow completed",
        extra={
            "input_column_count": int(input_df.shape[1]),
            "output_column_count": int(output_df.shape[1]),
        },
    )

    return output_df, summary


def feature_engineering_summary_to_dict(
    summary: FeatureEngineeringSummary,
) -> dict[str, Any]:
    """
    Convert a FeatureEngineeringSummary object into a plain dictionary.

    Args:
        summary: Feature engineering summary object.

    Returns:
        Dictionary version of the summary.
    """

    summary_dict = asdict(summary)

    logger.info(
        "HPP-FE: feature engineering summary serialized",
        extra={
            "engineered_column_count": len(summary.engineered_columns),
        },
    )

    return summary_dict


def get_engineered_numeric_feature_columns() -> list[str]:
    """
    Return the engineered columns that should be treated as numeric features.

    Returns:
        Ordered list of engineered numeric feature columns.
    """

    return ENGINEERED_FEATURE_COLUMNS.copy()