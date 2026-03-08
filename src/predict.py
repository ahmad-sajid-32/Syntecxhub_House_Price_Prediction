# src/predict.py
"""
Inference and prediction workflow for the Syntecxhub House Price Prediction
project.

This module turns the trained project into a reusable prediction interface.

This file does:
1. Load the saved best-model pipeline from disk.
2. Accept a new house input from CLI flags or a JSON file.
3. Validate and normalize the input so it matches the project data contract.
4. Apply deterministic feature engineering to the input row.
5. Run prediction using the saved best model pipeline.
6. Optionally surface explanation signals:
   - local linear contributions when the selected model is linear
   - global explainability artifacts when available from previous runs

This file does not train models.
This file does not benchmark models.
This file does not select models.

Integration notes:
- The saved model is expected to be the full Pipeline created by src.train_model.
- Raw input must match the original project feature contract, not the internal
  transformed feature space.
- Feature engineering is applied here before calling the saved pipeline because
  the trained pipeline expects engineered input columns.
- If explainability artifacts exist, they are used as optional context only.
  Prediction does not depend on them.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data_preprocessing import (
    BINARY_FEATURE_COLUMNS,
    CATEGORICAL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    VALID_FURNISHING_VALUES,
    YES_NO_MAPPING,
)
from src.feature_engineering import run_feature_engineering

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path("models/best_model.pkl")
DEFAULT_MODEL_SELECTION_SUMMARY_PATH = Path("results/model_selection_summary.json")
DEFAULT_EXPLAINABILITY_SUMMARY_PATH = Path("results/explainability_summary.json")
DEFAULT_PERMUTATION_IMPORTANCE_PATH = Path("results/permutation_importance.csv")
DEFAULT_EXPLAINABILITY_COEFFICIENTS_PATH = Path(
    "results/explainability_coefficients.csv"
)
DEFAULT_EXPLAINABILITY_NATIVE_IMPORTANCE_PATH = Path(
    "results/explainability_native_feature_importance.csv"
)
DEFAULT_TRAINING_COEFFICIENTS_PATH = Path("results/best_model_coefficients.csv")
DEFAULT_TRAINING_NATIVE_IMPORTANCE_PATH = Path(
    "results/best_model_native_feature_importance.csv"
)

REQUIRED_PREDICTION_COLUMNS = [
    *NUMERIC_FEATURE_COLUMNS,
    *BINARY_FEATURE_COLUMNS,
    *CATEGORICAL_FEATURE_COLUMNS,
]


@dataclass(frozen=True)
class PredictionSummary:
    """
    Structured summary of a single prediction run.

    Attributes:
        selected_model_name: Stable internal model name when available.
        selected_display_name: Human-readable model name when available.
        selected_stage: Selection stage for the loaded model when available.
        estimator_class_name: Python class name of the loaded final estimator.
        predicted_price: Predicted house price.
        local_contribution_available: Whether local linear contributions were
            computed for this prediction.
        global_explanation_source: Which global explanation artifact was used
            when available.
    """

    selected_model_name: str
    selected_display_name: str
    selected_stage: str
    estimator_class_name: str
    predicted_price: float
    local_contribution_available: bool
    global_explanation_source: str


def configure_logging() -> None:
    """
    Configure local logging once.

    Returns:
        None
    """

    root_logger = logging.getLogger()

    if root_logger.handlers:
        return

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def load_pickle_object(file_path: str | Path) -> Any:
    """
    Load a pickled Python object from disk.

    Args:
        file_path: Path to the pickle file.

    Returns:
        Deserialized Python object.

    Raises:
        FileNotFoundError: If the file does not exist.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Pickle file not found: {path}")

    with path.open("rb") as file_handle:
        obj = pickle.load(file_handle)

    logger.info(
        "HPP-PRED: pickle object loaded",
        extra={"path": str(path)},
    )

    return obj


def load_json_if_exists(file_path: str | Path) -> dict[str, Any] | None:
    """
    Load a JSON file if it exists.

    Args:
        file_path: Path to the JSON file.

    Returns:
        Parsed dictionary if the file exists, otherwise None.
    """

    path = Path(file_path)

    if not path.exists():
        logger.info(
            "HPP-PRED: optional json not found",
            extra={"path": str(path)},
        )
        return None

    with path.open("r", encoding="utf-8") as file_handle:
        data = json.load(file_handle)

    logger.info(
        "HPP-PRED: optional json loaded",
        extra={"path": str(path)},
    )

    return data


def load_csv_if_exists(file_path: str | Path) -> pd.DataFrame | None:
    """
    Load a CSV file if it exists.

    Args:
        file_path: Path to the CSV file.

    Returns:
        DataFrame if the file exists, otherwise None.
    """

    path = Path(file_path)

    if not path.exists():
        logger.info(
            "HPP-PRED: optional csv not found",
            extra={"path": str(path)},
        )
        return None

    df = pd.read_csv(path)

    logger.info(
        "HPP-PRED: optional csv loaded",
        extra={
            "path": str(path),
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
        },
    )

    return df


def load_selected_model_pipeline(model_path: str | Path) -> Pipeline:
    """
    Load and validate the saved best-model pipeline.

    Args:
        model_path: Path to the saved best model pickle file.

    Returns:
        Fitted scikit-learn Pipeline.

    Raises:
        TypeError: If the loaded object is not a Pipeline.
        ValueError: If the pipeline is missing required steps.
    """

    model_object = load_pickle_object(model_path)

    if not isinstance(model_object, Pipeline):
        raise TypeError(
            "Saved model validation failed. Expected a scikit-learn Pipeline."
        )

    if "preprocessor" not in model_object.named_steps:
        raise ValueError(
            "Saved model validation failed. Pipeline is missing the "
            "'preprocessor' step."
        )

    if "model" not in model_object.named_steps:
        raise ValueError(
            "Saved model validation failed. Pipeline is missing the 'model' step."
        )

    logger.info(
        "HPP-PRED: selected model pipeline validated",
        extra={
            "estimator_class_name": model_object.named_steps["model"].__class__.__name__,
        },
    )

    return model_object


def normalize_binary_value(value: Any, column_name: str) -> int:
    """
    Normalize one binary yes/no input into 1/0.

    Args:
        value: Raw input value.
        column_name: Column name for error reporting.

    Returns:
        Integer 1 or 0.

    Raises:
        ValueError: If the value is not a valid yes/no indicator.
    """

    if isinstance(value, bool):
        return int(value)

    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return int(value)

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in YES_NO_MAPPING:
            return int(YES_NO_MAPPING[normalized])

        if normalized in {"0", "1"}:
            return int(normalized)

    raise ValueError(
        f"Prediction input validation failed for '{column_name}'. "
        "Expected yes/no or 1/0."
    )


def normalize_numeric_value(value: Any, column_name: str) -> float:
    """
    Normalize one numeric input into a float.

    Args:
        value: Raw input value.
        column_name: Column name for error reporting.

    Returns:
        Numeric value as float.

    Raises:
        ValueError: If conversion fails or value is invalid.
    """

    try:
        numeric_value = float(value)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"Prediction input validation failed for '{column_name}'. "
            "Expected a numeric value."
        ) from exc

    if column_name == "area" and numeric_value <= 0:
        raise ValueError(
            "Prediction input validation failed for 'area'. "
            "Area must be greater than 0."
        )

    if column_name in {"bedrooms", "bathrooms", "stories", "parking"} and numeric_value < 0:
        raise ValueError(
            f"Prediction input validation failed for '{column_name}'. "
            "Value cannot be negative."
        )

    return numeric_value


def normalize_furnishingstatus(value: Any) -> str:
    """
    Normalize furnishingstatus into the allowed project values.

    Args:
        value: Raw furnishingstatus value.

    Returns:
        Normalized furnishingstatus string.

    Raises:
        ValueError: If the value is not allowed.
    """

    normalized = str(value).strip().lower()

    if normalized not in VALID_FURNISHING_VALUES:
        raise ValueError(
            "Prediction input validation failed for 'furnishingstatus'. "
            f"Allowed values: {sorted(VALID_FURNISHING_VALUES)}"
        )

    return normalized


def validate_and_normalize_prediction_payload(
    payload: dict[str, Any],
) -> dict[str, Any]:
    """
    Validate and normalize the raw input payload for one house.

    Args:
        payload: Raw house feature payload.

    Returns:
        Normalized payload ready for DataFrame construction.

    Raises:
        ValueError: If required fields are missing or invalid.
    """

    missing_columns = [
        column for column in REQUIRED_PREDICTION_COLUMNS if column not in payload
    ]

    if missing_columns:
        raise ValueError(
            "Prediction input validation failed. Missing required fields: "
            f"{missing_columns}"
        )

    normalized_payload: dict[str, Any] = {}

    for column in NUMERIC_FEATURE_COLUMNS:
        numeric_value = normalize_numeric_value(payload[column], column)

        if float(numeric_value).is_integer():
            normalized_payload[column] = int(numeric_value)
        else:
            normalized_payload[column] = float(numeric_value)

    for column in BINARY_FEATURE_COLUMNS:
        normalized_payload[column] = normalize_binary_value(payload[column], column)

    normalized_payload["furnishingstatus"] = normalize_furnishingstatus(
        payload["furnishingstatus"]
    )

    logger.info(
        "HPP-PRED: prediction payload validated and normalized",
        extra={"column_count": len(normalized_payload)},
    )

    return normalized_payload


def build_prediction_dataframe(payload: dict[str, Any]) -> pd.DataFrame:
    """
    Build a single-row DataFrame for prediction.

    Args:
        payload: Normalized house feature payload.

    Returns:
        Single-row DataFrame in the required feature order.
    """

    input_df = pd.DataFrame([payload], columns=REQUIRED_PREDICTION_COLUMNS)

    logger.info(
        "HPP-PRED: prediction DataFrame built",
        extra={
            "row_count": int(len(input_df)),
            "column_count": int(input_df.shape[1]),
        },
    )

    return input_df


def get_transformed_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """
    Extract transformed feature names from the fitted preprocessing pipeline.

    Args:
        fitted_pipeline: Fitted saved pipeline.

    Returns:
        Ordered list of transformed feature names.

    Raises:
        ValueError: If feature names cannot be extracted.
    """

    preprocessor = fitted_pipeline.named_steps["preprocessor"]

    try:
        feature_names = preprocessor.get_feature_names_out().tolist()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            "Failed to extract transformed feature names. "
            "Make sure the saved pipeline is fitted."
        ) from exc

    logger.info(
        "HPP-PRED: transformed feature names extracted",
        extra={"feature_count": len(feature_names)},
    )

    return feature_names


def compute_local_linear_contributions(
    fitted_pipeline: Pipeline,
    engineered_input_df: pd.DataFrame,
) -> pd.DataFrame | None:
    """
    Compute local per-feature contributions for one prediction when the final
    estimator is linear.

    Formula:
        transformed_value * coefficient

    Important:
    This is available only for estimators that expose coef_.
    For non-linear models, this returns None.

    Args:
        fitted_pipeline: Fitted saved pipeline.
        engineered_input_df: Single-row engineered input DataFrame.

    Returns:
        Contribution DataFrame sorted by absolute contribution, or None if the
        model is not linear.
    """

    estimator = fitted_pipeline.named_steps["model"]

    if not hasattr(estimator, "coef_"):
        logger.info(
            "HPP-PRED: local linear contributions skipped",
            extra={"reason": "estimator_has_no_coef"},
        )
        return None

    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    transformed_feature_names = get_transformed_feature_names(fitted_pipeline)
    transformed_matrix = preprocessor.transform(engineered_input_df)

    if hasattr(transformed_matrix, "toarray"):
        transformed_matrix = transformed_matrix.toarray()

    transformed_row = np.asarray(transformed_matrix)[0]
    coefficients = np.asarray(estimator.coef_).ravel()
    contributions = transformed_row * coefficients

    contribution_df = pd.DataFrame(
        {
            "feature": transformed_feature_names,
            "transformed_value": transformed_row,
            "coefficient": coefficients,
            "contribution": contributions,
            "abs_contribution": np.abs(contributions),
        }
    ).sort_values(by="abs_contribution", ascending=False)

    logger.info(
        "HPP-PRED: local linear contributions computed",
        extra={"feature_count": int(len(contribution_df))},
    )

    return contribution_df


def get_global_explanation_artifact() -> tuple[pd.DataFrame | None, str]:
    """
    Load the best available global explanation artifact if one exists.

    Priority order:
    1. permutation importance
    2. explainability coefficients
    3. explainability native feature importance
    4. training-time coefficients
    5. training-time native feature importance

    Returns:
        Tuple of:
        - explanation DataFrame or None
        - source label string
    """

    artifact_candidates = [
        ("permutation_importance", DEFAULT_PERMUTATION_IMPORTANCE_PATH),
        ("explainability_coefficients", DEFAULT_EXPLAINABILITY_COEFFICIENTS_PATH),
        (
            "explainability_native_feature_importance",
            DEFAULT_EXPLAINABILITY_NATIVE_IMPORTANCE_PATH,
        ),
        ("training_coefficients", DEFAULT_TRAINING_COEFFICIENTS_PATH),
        (
            "training_native_feature_importance",
            DEFAULT_TRAINING_NATIVE_IMPORTANCE_PATH,
        ),
    ]

    for source_name, path in artifact_candidates:
        df = load_csv_if_exists(path)
        if df is not None and not df.empty:
            logger.info(
                "HPP-PRED: global explanation artifact selected",
                extra={"source_name": source_name, "path": str(path)},
            )
            return df, source_name

    logger.info(
        "HPP-PRED: no global explanation artifact available",
        extra={},
    )

    return None, "none"


def parse_cli_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments for prediction input.

    Returns:
        Parsed argparse namespace.
    """

    parser = argparse.ArgumentParser(
        description="Run a house price prediction using the saved best model."
    )

    parser.add_argument(
        "--input-json-file",
        type=str,
        default=None,
        help="Optional path to a JSON file containing the house features.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the saved best model pickle file.",
    )

    parser.add_argument("--area", type=float, default=None)
    parser.add_argument("--bedrooms", type=float, default=None)
    parser.add_argument("--bathrooms", type=float, default=None)
    parser.add_argument("--stories", type=float, default=None)
    parser.add_argument("--parking", type=float, default=None)

    parser.add_argument("--mainroad", type=str, default=None)
    parser.add_argument("--guestroom", type=str, default=None)
    parser.add_argument("--basement", type=str, default=None)
    parser.add_argument("--hotwaterheating", type=str, default=None)
    parser.add_argument("--airconditioning", type=str, default=None)
    parser.add_argument("--prefarea", type=str, default=None)

    parser.add_argument("--furnishingstatus", type=str, default=None)

    return parser.parse_args()


def load_payload_from_json_file(file_path: str | Path) -> dict[str, Any]:
    """
    Load a prediction payload from a JSON file.

    Args:
        file_path: JSON file path.

    Returns:
        Parsed payload dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the loaded JSON is not a dictionary.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Input JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as file_handle:
        payload = json.load(file_handle)

    if not isinstance(payload, dict):
        raise ValueError(
            "Prediction input file is invalid. Expected a JSON object at the top level."
        )

    logger.info(
        "HPP-PRED: prediction payload loaded from json file",
        extra={"path": str(path)},
    )

    return payload


def build_payload_from_cli_args(args: argparse.Namespace) -> dict[str, Any]:
    """
    Build a raw prediction payload from individual CLI flags.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Raw payload dictionary.

    Raises:
        ValueError: If required CLI fields are missing.
    """

    payload = {
        "area": args.area,
        "bedrooms": args.bedrooms,
        "bathrooms": args.bathrooms,
        "stories": args.stories,
        "parking": args.parking,
        "mainroad": args.mainroad,
        "guestroom": args.guestroom,
        "basement": args.basement,
        "hotwaterheating": args.hotwaterheating,
        "airconditioning": args.airconditioning,
        "prefarea": args.prefarea,
        "furnishingstatus": args.furnishingstatus,
    }

    missing_fields = [
        key for key, value in payload.items() if value is None
    ]

    if missing_fields:
        raise ValueError(
            "Prediction CLI input is incomplete. Missing required flags: "
            f"{missing_fields}"
        )

    logger.info(
        "HPP-PRED: prediction payload built from cli flags",
        extra={"field_count": len(payload)},
    )

    return payload


def resolve_input_payload(args: argparse.Namespace) -> dict[str, Any]:
    """
    Resolve the raw prediction payload from either a JSON file or CLI flags.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Raw prediction payload dictionary.
    """

    if args.input_json_file:
        return load_payload_from_json_file(args.input_json_file)

    return build_payload_from_cli_args(args)


def build_prediction_summary(
    fitted_pipeline: Pipeline,
    predicted_price: float,
    local_contributions_df: pd.DataFrame | None,
    global_explanation_source: str,
    selection_metadata: dict[str, Any] | None,
) -> PredictionSummary:
    """
    Build a structured summary of the prediction workflow.

    Args:
        fitted_pipeline: Fitted saved pipeline.
        predicted_price: Predicted price for the input house.
        local_contributions_df: Local linear contribution DataFrame when available.
        global_explanation_source: Which global explanation artifact was used.
        selection_metadata: Optional selected-model metadata loaded from disk.

    Returns:
        PredictionSummary object.
    """

    estimator = fitted_pipeline.named_steps["model"]

    selected_model_name = str(
        (selection_metadata or {}).get("selected_model_name", estimator.__class__.__name__)
    )
    selected_display_name = str(
        (selection_metadata or {}).get(
            "selected_display_name",
            estimator.__class__.__name__,
        )
    )
    selected_stage = str(
        (selection_metadata or {}).get("selected_stage", "unknown")
    )

    summary = PredictionSummary(
        selected_model_name=selected_model_name,
        selected_display_name=selected_display_name,
        selected_stage=selected_stage,
        estimator_class_name=estimator.__class__.__name__,
        predicted_price=float(predicted_price),
        local_contribution_available=bool(local_contributions_df is not None),
        global_explanation_source=global_explanation_source,
    )

    logger.info(
        "HPP-PRED: prediction summary built",
        extra={
            "selected_model_name": summary.selected_model_name,
            "predicted_price": summary.predicted_price,
            "local_contribution_available": summary.local_contribution_available,
            "global_explanation_source": summary.global_explanation_source,
        },
    )

    return summary


def print_prediction_summary(
    summary: PredictionSummary,
    normalized_payload: dict[str, Any],
    local_contributions_df: pd.DataFrame | None,
    global_explanation_df: pd.DataFrame | None,
) -> None:
    """
    Print a compact terminal summary for local inference.

    Args:
        summary: Structured prediction summary.
        normalized_payload: Normalized one-house input payload.
        local_contributions_df: Local linear contribution DataFrame when available.
        global_explanation_df: Global explanation DataFrame when available.

    Returns:
        None
    """

    print("\n=== Syntecxhub House Price Prediction: Prediction Summary ===")
    print(f"Selected Model: {summary.selected_display_name}")
    print(f"Stage: {summary.selected_stage}")
    print(f"Estimator Class: {summary.estimator_class_name}")
    print(f"Predicted Price: {summary.predicted_price:.2f}")

    print("\nInput House Features:")
    for key, value in normalized_payload.items():
        print(f"- {key}: {value}")

    if local_contributions_df is not None:
        print("\nTop Local Linear Contributions:")
        print(
            local_contributions_df[
                ["feature", "transformed_value", "coefficient", "contribution"]
            ].head(10).to_string(index=False)
        )

    if global_explanation_df is not None:
        print(f"\nTop Global Explanation Signals ({summary.global_explanation_source}):")
        print(global_explanation_df.head(10).to_string(index=False))


def run_prediction_workflow(
    raw_payload: dict[str, Any],
    model_path: str | Path = DEFAULT_MODEL_PATH,
    model_selection_summary_path: str | Path = DEFAULT_MODEL_SELECTION_SUMMARY_PATH,
    explainability_summary_path: str | Path = DEFAULT_EXPLAINABILITY_SUMMARY_PATH,
) -> dict[str, Any]:
    """
    Execute the full prediction workflow for one house input.

    Workflow:
    1. Load the saved best-model pipeline.
    2. Validate and normalize the raw input payload.
    3. Apply deterministic feature engineering.
    4. Predict the house price.
    5. Compute local linear contributions when available.
    6. Load optional global explanation artifacts when available.

    Args:
        raw_payload: Raw house feature payload.
        model_path: Path to the saved best model pipeline.
        model_selection_summary_path: Optional selected-model summary path.
        explainability_summary_path: Optional explainability summary path.

    Returns:
        Dictionary containing the prediction summary and optional explanation data.
    """

    logger.info(
        "HPP-PRED: prediction workflow started",
        extra={"model_path": str(model_path)},
    )

    fitted_pipeline = load_selected_model_pipeline(model_path)
    selection_metadata = load_json_if_exists(model_selection_summary_path)
    _ = load_json_if_exists(explainability_summary_path)

    normalized_payload = validate_and_normalize_prediction_payload(raw_payload)
    input_df = build_prediction_dataframe(normalized_payload)
    engineered_input_df, _ = run_feature_engineering(input_df)

    predicted_price = float(fitted_pipeline.predict(engineered_input_df)[0])

    local_contributions_df = compute_local_linear_contributions(
        fitted_pipeline=fitted_pipeline,
        engineered_input_df=engineered_input_df,
    )

    global_explanation_df, global_explanation_source = get_global_explanation_artifact()

    summary = build_prediction_summary(
        fitted_pipeline=fitted_pipeline,
        predicted_price=predicted_price,
        local_contributions_df=local_contributions_df,
        global_explanation_source=global_explanation_source,
        selection_metadata=selection_metadata,
    )

    print_prediction_summary(
        summary=summary,
        normalized_payload=normalized_payload,
        local_contributions_df=local_contributions_df,
        global_explanation_df=global_explanation_df,
    )

    result = {
        "summary": asdict(summary),
        "normalized_input": normalized_payload,
        "local_linear_contributions": (
            local_contributions_df.head(10).to_dict(orient="records")
            if local_contributions_df is not None
            else None
        ),
        "global_explanation_preview": (
            global_explanation_df.head(10).to_dict(orient="records")
            if global_explanation_df is not None
            else None
        ),
    }

    logger.info(
        "HPP-PRED: prediction workflow completed",
        extra={
            "predicted_price": predicted_price,
            "local_contribution_available": bool(local_contributions_df is not None),
            "global_explanation_source": global_explanation_source,
        },
    )

    return result


def main() -> None:
    """
    Command-line entry point for one-house prediction.

    Returns:
        None
    """

    configure_logging()
    args = parse_cli_arguments()
    raw_payload = resolve_input_payload(args)
    run_prediction_workflow(
        raw_payload=raw_payload,
        model_path=args.model_path,
    )


if __name__ == "__main__":
    main()