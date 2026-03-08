# src/train_model.py
"""
Benchmark-driven model training, tuning, evaluation, artifact export, and
best-model persistence for the Syntecxhub House Price Prediction project.

This module upgrades the original single-model workflow into a stronger ML
system. Its job is to:

1. Prepare the cleaned dataset through src.data_preprocessing.
2. Apply deterministic engineered features through src.feature_engineering.
3. Build per-model preprocessing + estimator pipelines.
4. Benchmark candidate models with cross-validation.
5. Tune tuning-enabled models with RandomizedSearchCV.
6. Select the best candidate using cross-validated RMSE.
7. Fit or reuse the selected best estimator on the full training set.
8. Evaluate the selected model on the untouched holdout test set.
9. Save the best model and all benchmark/test artifacts.

Integration notes:
- This file depends on:
  - src.data_preprocessing
  - src.feature_engineering
  - src.model_registry
- This file is the orchestration layer for the upgraded project.
- The selected saved model is a full pipeline, so later inference can load one
  object and call predict directly.
- This refined version also performs artifact cleanup so stale baseline files
  and stale optional best-model signal files do not survive between runs.
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_preprocessing import (
    BINARY_FEATURE_COLUMNS,
    CATEGORICAL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    PreparedDataset,
    prepare_training_data,
)
from src.feature_engineering import (
    feature_engineering_summary_to_dict,
    get_engineered_numeric_feature_columns,
    run_feature_engineering,
)
from src.model_registry import (
    BenchmarkConfig,
    ModelSpec,
    benchmark_config_to_dict,
    get_default_benchmark_config,
    get_model_registry,
    model_registry_to_dict,
)

logger = logging.getLogger(__name__)

DEFAULT_RANDOM_STATE = 42

DEFAULT_DATASET_PATH = Path("data/Housing.csv")
DEFAULT_BEST_MODEL_PATH = Path("models/best_model.pkl")

DEFAULT_MODEL_BENCHMARK_PATH = Path("results/model_benchmark.csv")
DEFAULT_SELECTED_MODEL_SUMMARY_PATH = Path("results/model_selection_summary.json")
DEFAULT_BEST_MODEL_TEST_METRICS_PATH = Path("results/best_model_test_metrics.json")
DEFAULT_BEST_MODEL_SAMPLE_PREDICTIONS_PATH = Path(
    "results/best_model_sample_predictions.csv"
)
DEFAULT_DATASET_AUDIT_PATH = Path("results/dataset_audit.json")
DEFAULT_FEATURE_ENGINEERING_SUMMARY_PATH = Path(
    "results/feature_engineering_summary.json"
)
DEFAULT_MODEL_REGISTRY_PATH = Path("results/model_registry.json")
DEFAULT_BENCHMARK_CONFIG_PATH = Path("results/benchmark_config.json")
DEFAULT_BEST_MODEL_COEFFICIENTS_PATH = Path("results/best_model_coefficients.csv")
DEFAULT_BEST_MODEL_NATIVE_IMPORTANCE_PATH = Path(
    "results/best_model_native_feature_importance.csv"
)

LEGACY_BASELINE_ARTIFACT_PATHS = [
    Path("models/linear_regression_model.pkl"),
    Path("results/metrics.json"),
    Path("results/coefficients.csv"),
    Path("results/sample_predictions.csv"),
]


@dataclass(frozen=True)
class ModelBenchmarkResult:
    """
    Structured benchmark or tuning result for one model candidate.

    Attributes:
        candidate_id: Stable unique identifier including stage.
        model_name: Stable internal model name.
        display_name: Human-readable model name.
        stage: Benchmark stage, such as 'baseline_cv' or 'tuned_search'.
        requires_scaling: Whether numeric scaling was applied.
        tuned: Whether this result came from hyperparameter tuning.
        cv_train_rmse_mean: Mean training RMSE across CV folds.
        cv_train_rmse_std: Standard deviation of training RMSE across CV folds.
        cv_test_rmse_mean: Mean validation RMSE across CV folds.
        cv_test_rmse_std: Standard deviation of validation RMSE across CV folds.
        cv_train_r2_mean: Mean training R² across CV folds.
        cv_train_r2_std: Standard deviation of training R² across CV folds.
        cv_test_r2_mean: Mean validation R² across CV folds.
        cv_test_r2_std: Standard deviation of validation R² across CV folds.
        mean_fit_time: Mean fit time across CV folds.
        mean_score_time: Mean score time across CV folds.
        best_params: Best hyperparameters if tuning was used.
    """

    candidate_id: str
    model_name: str
    display_name: str
    stage: str
    requires_scaling: bool
    tuned: bool
    cv_train_rmse_mean: float
    cv_train_rmse_std: float
    cv_test_rmse_mean: float
    cv_test_rmse_std: float
    cv_train_r2_mean: float
    cv_train_r2_std: float
    cv_test_r2_mean: float
    cv_test_r2_std: float
    mean_fit_time: float
    mean_score_time: float
    best_params: dict[str, Any]


@dataclass(frozen=True)
class ModelSelectionSummary:
    """
    Summary describing which model candidate won the selection process.

    Attributes:
        selected_candidate_id: Unique identifier of the selected candidate.
        selected_model_name: Stable internal model name.
        selected_display_name: Human-readable model name.
        selected_stage: Selection stage, such as baseline or tuned.
        selected_cv_rmse: Cross-validated RMSE used for selection.
        selected_cv_r2: Cross-validated R² associated with the selected model.
        best_params: Best hyperparameters if the selected model was tuned.
    """

    selected_candidate_id: str
    selected_model_name: str
    selected_display_name: str
    selected_stage: str
    selected_cv_rmse: float
    selected_cv_r2: float
    best_params: dict[str, Any]


@dataclass(frozen=True)
class BestModelTestReport:
    """
    Holdout test-set evaluation report for the selected best model.

    Attributes:
        selected_model_name: Stable internal model name.
        selected_display_name: Human-readable model name.
        selected_stage: Selection stage for the model.
        rmse: Holdout test RMSE.
        r2_score_value: Holdout test R².
        train_row_count: Number of rows in the training set.
        test_row_count: Number of rows in the test set.
        raw_feature_count: Number of features before engineering.
        engineered_feature_count: Number of features after engineering.
        transformed_feature_count: Number of features after preprocessing.
    """

    selected_model_name: str
    selected_display_name: str
    selected_stage: str
    rmse: float
    r2_score_value: float
    train_row_count: int
    test_row_count: int
    raw_feature_count: int
    engineered_feature_count: int
    transformed_feature_count: int


@dataclass(frozen=True)
class TuningOutcome:
    """
    Container for the output of RandomizedSearchCV.

    Attributes:
        benchmark_result: Best cross-validated result extracted from the search.
        fitted_search: Fitted RandomizedSearchCV object.
    """

    benchmark_result: ModelBenchmarkResult
    fitted_search: RandomizedSearchCV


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


def ensure_parent_directory(file_path: str | Path) -> None:
    """
    Ensure the parent directory of a file path exists.

    Args:
        file_path: Target file path.

    Returns:
        None
    """

    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(
        "HPP: ensured output directory",
        extra={"path": str(path.parent)},
    )


def save_pickle_object(obj: Any, file_path: str | Path) -> None:
    """
    Save a Python object as a pickle file.

    Args:
        obj: Object to serialize.
        file_path: Destination file path.

    Returns:
        None
    """

    ensure_parent_directory(file_path)

    with Path(file_path).open("wb") as file_handle:
        pickle.dump(obj, file_handle)

    logger.info(
        "HPP: pickle artifact saved",
        extra={"path": str(file_path)},
    )


def save_json(data: dict[str, Any], file_path: str | Path) -> None:
    """
    Save a dictionary as a JSON file.

    Args:
        data: Dictionary to serialize.
        file_path: Destination JSON path.

    Returns:
        None
    """

    ensure_parent_directory(file_path)

    with Path(file_path).open("w", encoding="utf-8") as file_handle:
        json.dump(data, file_handle, indent=4)

    logger.info(
        "HPP: json artifact saved",
        extra={"path": str(file_path)},
    )


def save_dataframe(df: pd.DataFrame, file_path: str | Path) -> None:
    """
    Save a DataFrame as a CSV file.

    Args:
        df: DataFrame to save.
        file_path: Destination CSV path.

    Returns:
        None
    """

    ensure_parent_directory(file_path)
    df.to_csv(file_path, index=False)

    logger.info(
        "HPP: dataframe artifact saved",
        extra={
            "path": str(file_path),
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
        },
    )


def delete_file_if_exists(file_path: str | Path) -> bool:
    """
    Delete a file if it exists.

    Args:
        file_path: Path to the file that may need deletion.

    Returns:
        True if the file existed and was deleted, otherwise False.
    """

    path = Path(file_path)

    if not path.exists():
        logger.info(
            "HPP: artifact cleanup skipped for missing file",
            extra={"path": str(path)},
        )
        return False

    path.unlink()

    logger.info(
        "HPP: artifact deleted",
        extra={"path": str(path)},
    )

    return True


def cleanup_legacy_baseline_artifacts() -> list[str]:
    """
    Remove obsolete artifacts left over from the old baseline project version.

    These files belong to the previous single-model workflow and should not
    survive in the upgraded project output set.

    Returns:
        List of deleted artifact paths.
    """

    deleted_paths: list[str] = []

    for path in LEGACY_BASELINE_ARTIFACT_PATHS:
        if delete_file_if_exists(path):
            deleted_paths.append(str(path))

    logger.info(
        "HPP: legacy baseline artifact cleanup completed",
        extra={"deleted_count": len(deleted_paths)},
    )

    return deleted_paths


def cleanup_optional_best_model_signal_artifacts(
    coefficients_output_path: str | Path,
    native_importance_output_path: str | Path,
) -> list[str]:
    """
    Remove stale optional best-model signal artifacts before saving fresh ones.

    Reason:
    The selected model type can change across runs. For example, one run may
    select Ridge and produce coefficients, while a later run may select a tree
    model and produce native feature importance instead. Without cleanup, stale
    files from the previous run would remain and lie about the current state.

    Args:
        coefficients_output_path: Path to the best-model coefficients CSV.
        native_importance_output_path: Path to the best-model native importance
            CSV.

    Returns:
        List of deleted artifact paths.
    """

    deleted_paths: list[str] = []

    for path in [coefficients_output_path, native_importance_output_path]:
        if delete_file_if_exists(path):
            deleted_paths.append(str(path))

    logger.info(
        "HPP: optional best-model signal artifact cleanup completed",
        extra={"deleted_count": len(deleted_paths)},
    )

    return deleted_paths


def _to_builtin(value: Any) -> Any:
    """
    Convert NumPy and pandas scalar types into plain Python values.

    Args:
        value: Input value.

    Returns:
        Plain Python-compatible value.
    """

    if isinstance(value, dict):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_builtin(item) for item in value]
    if isinstance(value, tuple):
        return [_to_builtin(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)

    return value


def prepare_engineered_datasets(
    prepared_data: PreparedDataset,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Apply deterministic feature engineering to the train and test feature sets.

    Args:
        prepared_data: Prepared clean dataset from the preprocessing module.

    Returns:
        Tuple containing:
        - engineered training feature DataFrame
        - engineered testing feature DataFrame
        - serializable feature engineering summary dictionary
    """

    X_train_engineered, train_summary = run_feature_engineering(prepared_data.X_train)
    X_test_engineered, test_summary = run_feature_engineering(prepared_data.X_test)

    summary_dict = {
        "train_summary": feature_engineering_summary_to_dict(train_summary),
        "test_summary": feature_engineering_summary_to_dict(test_summary),
        "engineered_numeric_feature_columns": get_engineered_numeric_feature_columns(),
    }

    logger.info(
        "HPP: engineered train and test features prepared",
        extra={
            "train_input_columns": int(prepared_data.X_train.shape[1]),
            "train_output_columns": int(X_train_engineered.shape[1]),
            "test_input_columns": int(prepared_data.X_test.shape[1]),
            "test_output_columns": int(X_test_engineered.shape[1]),
        },
    )

    return X_train_engineered, X_test_engineered, summary_dict


def build_model_preprocessor(model_spec: ModelSpec) -> ColumnTransformer:
    """
    Build the model-specific preprocessing transformer.

    Design:
    - numeric + engineered numeric columns may be scaled if the model requires it
    - binary columns pass through unchanged
    - furnishingstatus is one-hot encoded with one category dropped

    Args:
        model_spec: Candidate model specification.

    Returns:
        Configured ColumnTransformer.
    """

    numeric_engineered_columns = (
        NUMERIC_FEATURE_COLUMNS + get_engineered_numeric_feature_columns()
    )

    numeric_transformer: Any
    if model_spec.requires_scaling:
        numeric_transformer = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
            ]
        )
    else:
        numeric_transformer = "passthrough"

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric_engineered",
                numeric_transformer,
                numeric_engineered_columns,
            ),
            (
                "binary",
                "passthrough",
                BINARY_FEATURE_COLUMNS,
            ),
            (
                "categorical",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURE_COLUMNS,
            ),
        ],
        remainder="drop",
    )

    logger.info(
        "HPP: model preprocessor built",
        extra={
            "model_name": model_spec.name,
            "requires_scaling": model_spec.requires_scaling,
            "numeric_engineered_column_count": len(numeric_engineered_columns),
            "binary_column_count": len(BINARY_FEATURE_COLUMNS),
            "categorical_column_count": len(CATEGORICAL_FEATURE_COLUMNS),
        },
    )

    return preprocessor


def build_training_pipeline(model_spec: ModelSpec) -> Pipeline:
    """
    Build a full preprocessing + estimator training pipeline for one model.

    Args:
        model_spec: Candidate model specification.

    Returns:
        Configured scikit-learn Pipeline.
    """

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_model_preprocessor(model_spec)),
            ("model", model_spec.estimator),
        ]
    )

    logger.info(
        "HPP: training pipeline built",
        extra={
            "model_name": model_spec.name,
            "requires_scaling": model_spec.requires_scaling,
        },
    )

    return pipeline


def _build_benchmark_result_from_cv_scores(
    model_spec: ModelSpec,
    scores: dict[str, np.ndarray],
    stage: str,
    tuned: bool,
    best_params: dict[str, Any] | None = None,
) -> ModelBenchmarkResult:
    """
    Convert cross-validation score arrays into a structured benchmark result.

    Args:
        model_spec: Candidate model specification.
        scores: Output from cross_validate.
        stage: Result stage name.
        tuned: Whether tuning was used.
        best_params: Best hyperparameters if applicable.

    Returns:
        Structured benchmark result.
    """

    train_rmse_values = -scores["train_rmse"]
    test_rmse_values = -scores["test_rmse"]

    result = ModelBenchmarkResult(
        candidate_id=f"{model_spec.name}__{stage}",
        model_name=model_spec.name,
        display_name=model_spec.display_name,
        stage=stage,
        requires_scaling=model_spec.requires_scaling,
        tuned=tuned,
        cv_train_rmse_mean=float(np.mean(train_rmse_values)),
        cv_train_rmse_std=float(np.std(train_rmse_values)),
        cv_test_rmse_mean=float(np.mean(test_rmse_values)),
        cv_test_rmse_std=float(np.std(test_rmse_values)),
        cv_train_r2_mean=float(np.mean(scores["train_r2"])),
        cv_train_r2_std=float(np.std(scores["train_r2"])),
        cv_test_r2_mean=float(np.mean(scores["test_r2"])),
        cv_test_r2_std=float(np.std(scores["test_r2"])),
        mean_fit_time=float(np.mean(scores["fit_time"])),
        mean_score_time=float(np.mean(scores["score_time"])),
        best_params=_to_builtin(best_params or {}),
    )

    logger.info(
        "HPP: benchmark result built from CV scores",
        extra={
            "candidate_id": result.candidate_id,
            "cv_test_rmse_mean": result.cv_test_rmse_mean,
            "cv_test_r2_mean": result.cv_test_r2_mean,
        },
    )

    return result


def benchmark_single_model(
    model_spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    benchmark_config: BenchmarkConfig,
) -> ModelBenchmarkResult:
    """
    Benchmark one model using cross-validation on the training set.

    Args:
        model_spec: Candidate model specification.
        X_train: Engineered training features.
        y_train: Training target.
        benchmark_config: Shared benchmarking configuration.

    Returns:
        Cross-validated benchmark result for the model.
    """

    pipeline = build_training_pipeline(model_spec)

    scores = cross_validate(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        scoring=benchmark_config.scoring,
        cv=benchmark_config.cv_folds,
        n_jobs=-1,
        return_train_score=True,
        error_score="raise",
    )

    result = _build_benchmark_result_from_cv_scores(
        model_spec=model_spec,
        scores=scores,
        stage="baseline_cv",
        tuned=False,
    )

    logger.info(
        "HPP: single model benchmark completed",
        extra={
            "candidate_id": result.candidate_id,
            "cv_test_rmse_mean": result.cv_test_rmse_mean,
            "cv_test_r2_mean": result.cv_test_r2_mean,
        },
    )

    return result


def benchmark_all_models(
    model_registry: dict[str, ModelSpec],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    benchmark_config: BenchmarkConfig,
) -> list[ModelBenchmarkResult]:
    """
    Benchmark all candidate models using default hyperparameters.

    Args:
        model_registry: Mapping of model names to model specs.
        X_train: Engineered training features.
        y_train: Training target.
        benchmark_config: Shared benchmarking configuration.

    Returns:
        Ordered list of benchmark results.
    """

    results: list[ModelBenchmarkResult] = []

    for model_name, model_spec in model_registry.items():
        logger.info(
            "HPP: benchmarking model",
            extra={"model_name": model_name},
        )

        result = benchmark_single_model(
            model_spec=model_spec,
            X_train=X_train,
            y_train=y_train,
            benchmark_config=benchmark_config,
        )
        results.append(result)

    logger.info(
        "HPP: all baseline model benchmarks completed",
        extra={"model_count": len(results)},
    )

    return results


def tune_single_model(
    model_spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    benchmark_config: BenchmarkConfig,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> TuningOutcome:
    """
    Tune one model with RandomizedSearchCV.

    Args:
        model_spec: Candidate model specification.
        X_train: Engineered training features.
        y_train: Training target.
        benchmark_config: Shared benchmarking configuration.
        random_state: Reproducibility seed.

    Returns:
        TuningOutcome containing the best result and fitted search object.
    """

    if not model_spec.enabled_for_tuning:
        raise ValueError(
            f"Model '{model_spec.name}' is not enabled for hyperparameter tuning."
        )

    pipeline = build_training_pipeline(model_spec)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=model_spec.param_distributions,
        n_iter=benchmark_config.randomized_search_iterations,
        scoring=benchmark_config.scoring,
        refit=benchmark_config.primary_refit_metric,
        cv=benchmark_config.tuning_cv_folds,
        n_jobs=-1,
        random_state=random_state,
        return_train_score=True,
        error_score="raise",
    )

    search.fit(X_train, y_train)

    best_index = int(search.best_index_)
    cv_results = search.cv_results_

    result = ModelBenchmarkResult(
        candidate_id=f"{model_spec.name}__tuned_search",
        model_name=model_spec.name,
        display_name=model_spec.display_name,
        stage="tuned_search",
        requires_scaling=model_spec.requires_scaling,
        tuned=True,
        cv_train_rmse_mean=float(-cv_results["mean_train_rmse"][best_index]),
        cv_train_rmse_std=float(cv_results["std_train_rmse"][best_index]),
        cv_test_rmse_mean=float(-cv_results["mean_test_rmse"][best_index]),
        cv_test_rmse_std=float(cv_results["std_test_rmse"][best_index]),
        cv_train_r2_mean=float(cv_results["mean_train_r2"][best_index]),
        cv_train_r2_std=float(cv_results["std_train_r2"][best_index]),
        cv_test_r2_mean=float(cv_results["mean_test_r2"][best_index]),
        cv_test_r2_std=float(cv_results["std_test_r2"][best_index]),
        mean_fit_time=float(cv_results["mean_fit_time"][best_index]),
        mean_score_time=float(cv_results["mean_score_time"][best_index]),
        best_params=_to_builtin(search.best_params_),
    )

    logger.info(
        "HPP: model tuning completed",
        extra={
            "candidate_id": result.candidate_id,
            "cv_test_rmse_mean": result.cv_test_rmse_mean,
            "cv_test_r2_mean": result.cv_test_r2_mean,
        },
    )

    return TuningOutcome(
        benchmark_result=result,
        fitted_search=search,
    )


def tune_all_eligible_models(
    model_registry: dict[str, ModelSpec],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    benchmark_config: BenchmarkConfig,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, TuningOutcome]:
    """
    Tune all models that are enabled for hyperparameter search.

    Args:
        model_registry: Mapping of model names to model specs.
        X_train: Engineered training features.
        y_train: Training target.
        benchmark_config: Shared benchmarking configuration.
        random_state: Reproducibility seed.

    Returns:
        Mapping of model name to tuning outcome.
    """

    tuning_outcomes: dict[str, TuningOutcome] = {}

    for model_name, model_spec in model_registry.items():
        if not model_spec.enabled_for_tuning:
            continue

        logger.info(
            "HPP: tuning model",
            extra={"model_name": model_name},
        )

        tuning_outcomes[model_name] = tune_single_model(
            model_spec=model_spec,
            X_train=X_train,
            y_train=y_train,
            benchmark_config=benchmark_config,
            random_state=random_state,
        )

    logger.info(
        "HPP: all eligible model tuning completed",
        extra={"tuned_model_count": len(tuning_outcomes)},
    )

    return tuning_outcomes


def benchmark_results_to_dataframe(
    benchmark_results: list[ModelBenchmarkResult],
) -> pd.DataFrame:
    """
    Convert benchmark results into a sortable DataFrame.

    Args:
        benchmark_results: Structured benchmark results.

    Returns:
        DataFrame sorted by validation RMSE ascending, then validation R²
        descending.
    """

    benchmark_df = pd.DataFrame([asdict(result) for result in benchmark_results])

    benchmark_df = benchmark_df.sort_values(
        by=["cv_test_rmse_mean", "cv_test_r2_mean"],
        ascending=[True, False],
    ).reset_index(drop=True)

    logger.info(
        "HPP: benchmark results converted to DataFrame",
        extra={"row_count": int(len(benchmark_df))},
    )

    return benchmark_df


def select_best_candidate(
    benchmark_results: list[ModelBenchmarkResult],
) -> ModelSelectionSummary:
    """
    Select the best candidate using the lowest cross-validated validation RMSE.

    Tie-break rule:
    If RMSE is equal, choose the higher validation R².

    Args:
        benchmark_results: Combined list of baseline and tuned benchmark results.

    Returns:
        ModelSelectionSummary describing the winner.
    """

    if not benchmark_results:
        raise ValueError("Model selection failed: no benchmark results provided.")

    sorted_results = sorted(
        benchmark_results,
        key=lambda item: (item.cv_test_rmse_mean, -item.cv_test_r2_mean),
    )
    winner = sorted_results[0]

    summary = ModelSelectionSummary(
        selected_candidate_id=winner.candidate_id,
        selected_model_name=winner.model_name,
        selected_display_name=winner.display_name,
        selected_stage=winner.stage,
        selected_cv_rmse=winner.cv_test_rmse_mean,
        selected_cv_r2=winner.cv_test_r2_mean,
        best_params=winner.best_params,
    )

    logger.info(
        "HPP: best candidate selected",
        extra={
            "selected_candidate_id": summary.selected_candidate_id,
            "selected_cv_rmse": summary.selected_cv_rmse,
            "selected_cv_r2": summary.selected_cv_r2,
        },
    )

    return summary


def fit_selected_model(
    selection_summary: ModelSelectionSummary,
    model_registry: dict[str, ModelSpec],
    tuning_outcomes: dict[str, TuningOutcome],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[Pipeline, ModelSpec]:
    """
    Fit or reuse the selected best model.

    Behavior:
    - If the winner came from tuning, reuse search.best_estimator_.
    - If the winner came from baseline benchmarking, fit a fresh pipeline on the
      full training set.

    Args:
        selection_summary: Selected model summary.
        model_registry: Full model registry.
        tuning_outcomes: Fitted tuning outcomes by model name.
        X_train: Engineered training features.
        y_train: Training target.

    Returns:
        Tuple of fitted pipeline and the selected model spec.
    """

    model_spec = model_registry[selection_summary.selected_model_name]

    if selection_summary.selected_stage == "tuned_search":
        if selection_summary.selected_model_name not in tuning_outcomes:
            raise ValueError(
                "Selected tuned model is missing from tuning outcomes. "
                f"Missing model: {selection_summary.selected_model_name}"
            )

        fitted_pipeline = tuning_outcomes[
            selection_summary.selected_model_name
        ].fitted_search.best_estimator_

        logger.info(
            "HPP: selected tuned model reused from search refit",
            extra={"selected_candidate_id": selection_summary.selected_candidate_id},
        )

        return fitted_pipeline, model_spec

    fitted_pipeline = build_training_pipeline(model_spec)
    fitted_pipeline.fit(X_train, y_train)

    logger.info(
        "HPP: selected baseline model fitted on full training set",
        extra={"selected_candidate_id": selection_summary.selected_candidate_id},
    )

    return fitted_pipeline, model_spec


def get_transformed_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """
    Extract transformed feature names from the fitted preprocessing step.

    Args:
        fitted_pipeline: Fitted training pipeline.

    Returns:
        Ordered list of transformed feature names.

    Raises:
        ValueError: If the pipeline is missing the preprocessing step or if the
            pipeline is not fitted.
    """

    if "preprocessor" not in fitted_pipeline.named_steps:
        raise ValueError("Pipeline does not contain a 'preprocessor' step.")

    preprocessor = fitted_pipeline.named_steps["preprocessor"]

    try:
        feature_names = preprocessor.get_feature_names_out().tolist()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            "Failed to extract transformed feature names. "
            "Make sure the selected pipeline is fitted before calling this."
        ) from exc

    logger.info(
        "HPP: transformed feature names extracted",
        extra={"feature_count": len(feature_names)},
    )

    return feature_names


def evaluate_selected_model(
    fitted_pipeline: Pipeline,
    selected_model_spec: ModelSpec,
    selection_summary: ModelSelectionSummary,
    prepared_data: PreparedDataset,
    X_test_engineered: pd.DataFrame,
) -> BestModelTestReport:
    """
    Evaluate the selected best model on the untouched holdout test set.

    Args:
        fitted_pipeline: Fitted selected pipeline.
        selected_model_spec: Selected model specification.
        selection_summary: Selected model summary.
        prepared_data: Original prepared dataset container.
        X_test_engineered: Engineered test feature DataFrame.

    Returns:
        Holdout test report for the selected model.
    """

    predictions = fitted_pipeline.predict(X_test_engineered)

    rmse = float(np.sqrt(mean_squared_error(prepared_data.y_test, predictions)))
    r2_value = float(r2_score(prepared_data.y_test, predictions))
    transformed_feature_count = int(len(get_transformed_feature_names(fitted_pipeline)))

    report = BestModelTestReport(
        selected_model_name=selected_model_spec.name,
        selected_display_name=selected_model_spec.display_name,
        selected_stage=selection_summary.selected_stage,
        rmse=rmse,
        r2_score_value=r2_value,
        train_row_count=int(len(prepared_data.X_train)),
        test_row_count=int(len(prepared_data.X_test)),
        raw_feature_count=int(prepared_data.X_train.shape[1]),
        engineered_feature_count=int(X_test_engineered.shape[1]),
        transformed_feature_count=transformed_feature_count,
    )

    logger.info(
        "HPP: selected model evaluated on holdout test set",
        extra={
            "selected_model_name": report.selected_model_name,
            "rmse": report.rmse,
            "r2_score": report.r2_score_value,
        },
    )

    return report


def create_sample_predictions(
    fitted_pipeline: Pipeline,
    selection_summary: ModelSelectionSummary,
    prepared_data: PreparedDataset,
    X_test_engineered: pd.DataFrame,
    sample_size: int = 10,
) -> pd.DataFrame:
    """
    Create a small holdout-test prediction sample for inspection.

    Args:
        fitted_pipeline: Fitted selected pipeline.
        selection_summary: Selected model summary.
        prepared_data: Original prepared dataset container.
        X_test_engineered: Engineered test feature DataFrame.
        sample_size: Number of rows to include.

    Returns:
        DataFrame containing actual prices, predicted prices, and error columns.
    """

    predictions = fitted_pipeline.predict(X_test_engineered)
    sample_count = min(sample_size, len(X_test_engineered))

    prediction_df = X_test_engineered.copy().reset_index(drop=True)
    prediction_df["selected_model_name"] = selection_summary.selected_model_name
    prediction_df["actual_price"] = prepared_data.y_test.reset_index(drop=True)
    prediction_df["predicted_price"] = predictions
    prediction_df["prediction_error"] = (
        prediction_df["actual_price"] - prediction_df["predicted_price"]
    )
    prediction_df["absolute_error"] = prediction_df["prediction_error"].abs()

    sample_predictions_df = prediction_df.head(sample_count).copy()

    logger.info(
        "HPP: best model sample predictions created",
        extra={"sample_size": int(sample_count)},
    )

    return sample_predictions_df


def extract_coefficients(fitted_pipeline: Pipeline) -> pd.DataFrame:
    """
    Extract coefficients from a fitted linear model pipeline.

    Args:
        fitted_pipeline: Fitted selected pipeline.

    Returns:
        DataFrame with feature names and coefficient values.

    Raises:
        ValueError: If the final estimator does not expose coefficients.
    """

    model = fitted_pipeline.named_steps["model"]

    if not hasattr(model, "coef_"):
        raise ValueError("Selected model does not expose coefficients.")

    feature_names = get_transformed_feature_names(fitted_pipeline)
    coefficients = np.asarray(model.coef_).ravel()

    coefficient_df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "abs_coefficient": np.abs(coefficients),
        }
    ).sort_values(by="abs_coefficient", ascending=False)

    logger.info(
        "HPP: coefficient artifact created",
        extra={"row_count": int(len(coefficient_df))},
    )

    return coefficient_df


def extract_native_feature_importance(fitted_pipeline: Pipeline) -> pd.DataFrame:
    """
    Extract native feature importances from a fitted tree-based model pipeline.

    Args:
        fitted_pipeline: Fitted selected pipeline.

    Returns:
        DataFrame with feature names and importance values.

    Raises:
        ValueError: If the final estimator does not expose feature_importances_.
    """

    model = fitted_pipeline.named_steps["model"]

    if not hasattr(model, "feature_importances_"):
        raise ValueError("Selected model does not expose native feature importances.")

    feature_names = get_transformed_feature_names(fitted_pipeline)
    importances = np.asarray(model.feature_importances_).ravel()

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    ).sort_values(by="importance", ascending=False)

    logger.info(
        "HPP: native feature importance artifact created",
        extra={"row_count": int(len(importance_df))},
    )

    return importance_df


def maybe_save_model_signal_artifact(
    fitted_pipeline: Pipeline,
    selected_model_spec: ModelSpec,
    coefficients_output_path: str | Path,
    native_importance_output_path: str | Path,
) -> dict[str, str | None]:
    """
    Save the best available built-in feature signal artifact for the selected model.

    Behavior:
    - stale optional files are deleted before saving fresh ones
    - linear models save coefficients
    - tree models save native feature importance
    - other models save nothing here

    Args:
        fitted_pipeline: Fitted selected pipeline.
        selected_model_spec: Selected model specification.
        coefficients_output_path: Output path for coefficient CSV.
        native_importance_output_path: Output path for native importance CSV.

    Returns:
        Dictionary describing which optional artifact paths were created.
    """

    cleanup_optional_best_model_signal_artifacts(
        coefficients_output_path=coefficients_output_path,
        native_importance_output_path=native_importance_output_path,
    )

    artifact_paths = {
        "coefficients": None,
        "native_feature_importance": None,
    }

    if selected_model_spec.supports_coefficients:
        coefficient_df = extract_coefficients(fitted_pipeline)
        save_dataframe(coefficient_df, coefficients_output_path)
        artifact_paths["coefficients"] = str(coefficients_output_path)

    if selected_model_spec.supports_native_feature_importance:
        importance_df = extract_native_feature_importance(fitted_pipeline)
        save_dataframe(importance_df, native_importance_output_path)
        artifact_paths["native_feature_importance"] = str(
            native_importance_output_path
        )

    logger.info(
        "HPP: optional model signal artifacts processed",
        extra={
            "supports_coefficients": selected_model_spec.supports_coefficients,
            "supports_native_feature_importance": (
                selected_model_spec.supports_native_feature_importance
            ),
        },
    )

    return artifact_paths


def print_training_summary(
    benchmark_df: pd.DataFrame,
    selection_summary: ModelSelectionSummary,
    test_report: BestModelTestReport,
    sample_predictions_df: pd.DataFrame,
) -> None:
    """
    Print a compact terminal summary for local inspection.

    Args:
        benchmark_df: Full benchmark results DataFrame.
        selection_summary: Selected model summary.
        test_report: Holdout test report.
        sample_predictions_df: Small holdout prediction sample.

    Returns:
        None
    """

    summary_columns = [
        "candidate_id",
        "display_name",
        "stage",
        "cv_test_rmse_mean",
        "cv_test_r2_mean",
        "tuned",
    ]

    print("\n=== Syntecxhub House Price Prediction: Benchmark Summary ===")
    print(benchmark_df[summary_columns].head(10).to_string(index=False))

    print("\n=== Selected Best Model ===")
    print(f"Candidate ID: {selection_summary.selected_candidate_id}")
    print(f"Model: {selection_summary.selected_display_name}")
    print(f"Stage: {selection_summary.selected_stage}")
    print(f"Selected CV RMSE: {selection_summary.selected_cv_rmse:.4f}")
    print(f"Selected CV R²: {selection_summary.selected_cv_r2:.4f}")

    print("\n=== Holdout Test Metrics ===")
    print(f"Test RMSE: {test_report.rmse:.4f}")
    print(f"Test R² Score: {test_report.r2_score_value:.4f}")
    print(f"Train Rows: {test_report.train_row_count}")
    print(f"Test Rows: {test_report.test_row_count}")
    print(f"Raw Feature Count: {test_report.raw_feature_count}")
    print(f"Engineered Feature Count: {test_report.engineered_feature_count}")
    print(f"Transformed Feature Count: {test_report.transformed_feature_count}")

    print("\n=== Sample Predictions ===")
    print(
        sample_predictions_df[
            [
                "actual_price",
                "predicted_price",
                "prediction_error",
                "absolute_error",
            ]
        ].to_string(index=False)
    )


def run_training_workflow(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    best_model_output_path: str | Path = DEFAULT_BEST_MODEL_PATH,
    model_benchmark_output_path: str | Path = DEFAULT_MODEL_BENCHMARK_PATH,
    selected_model_summary_output_path: str | Path = DEFAULT_SELECTED_MODEL_SUMMARY_PATH,
    best_model_test_metrics_output_path: str | Path = DEFAULT_BEST_MODEL_TEST_METRICS_PATH,
    best_model_sample_predictions_output_path: str | Path = DEFAULT_BEST_MODEL_SAMPLE_PREDICTIONS_PATH,
    dataset_audit_output_path: str | Path = DEFAULT_DATASET_AUDIT_PATH,
    feature_engineering_summary_output_path: str | Path = DEFAULT_FEATURE_ENGINEERING_SUMMARY_PATH,
    model_registry_output_path: str | Path = DEFAULT_MODEL_REGISTRY_PATH,
    benchmark_config_output_path: str | Path = DEFAULT_BENCHMARK_CONFIG_PATH,
    best_model_coefficients_output_path: str | Path = DEFAULT_BEST_MODEL_COEFFICIENTS_PATH,
    best_model_native_importance_output_path: str | Path = DEFAULT_BEST_MODEL_NATIVE_IMPORTANCE_PATH,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """
    Execute the full upgraded training workflow.

    Workflow:
    1. Clean obsolete baseline artifacts.
    2. Load and validate dataset.
    3. Engineer deterministic features.
    4. Benchmark all candidate models.
    5. Tune tuning-enabled models.
    6. Select the best candidate by CV RMSE.
    7. Fit or reuse the selected pipeline.
    8. Evaluate on the untouched holdout test set.
    9. Save all required artifacts.

    Args:
        dataset_path: Source housing CSV path.
        best_model_output_path: Destination path for the selected best model.
        model_benchmark_output_path: Destination CSV path for benchmark results.
        selected_model_summary_output_path: Destination JSON path for the
            selected model summary.
        best_model_test_metrics_output_path: Destination JSON path for holdout
            test metrics.
        best_model_sample_predictions_output_path: Destination CSV path for
            holdout sample predictions.
        dataset_audit_output_path: Destination JSON path for dataset audit.
        feature_engineering_summary_output_path: Destination JSON path for
            feature engineering summary.
        model_registry_output_path: Destination JSON path for serialized
            model registry.
        benchmark_config_output_path: Destination JSON path for serialized
            benchmark config.
        best_model_coefficients_output_path: Destination CSV path for best-model
            coefficients when available.
        best_model_native_importance_output_path: Destination CSV path for
            best-model native feature importance when available.
        random_state: Reproducibility seed.

    Returns:
        Dictionary containing selected model information, metrics, and artifact
        paths.
    """

    logger.info(
        "HPP: upgraded training workflow started",
        extra={"dataset_path": str(dataset_path)},
    )

    deleted_legacy_paths = cleanup_legacy_baseline_artifacts()

    benchmark_config = get_default_benchmark_config()
    model_registry = get_model_registry(random_state=random_state)

    prepared_data = prepare_training_data(dataset_path)
    X_train_engineered, X_test_engineered, feature_engineering_summary = (
        prepare_engineered_datasets(prepared_data)
    )

    baseline_results = benchmark_all_models(
        model_registry=model_registry,
        X_train=X_train_engineered,
        y_train=prepared_data.y_train,
        benchmark_config=benchmark_config,
    )

    tuning_outcomes = tune_all_eligible_models(
        model_registry=model_registry,
        X_train=X_train_engineered,
        y_train=prepared_data.y_train,
        benchmark_config=benchmark_config,
        random_state=random_state,
    )

    combined_results = baseline_results + [
        outcome.benchmark_result for outcome in tuning_outcomes.values()
    ]

    benchmark_df = benchmark_results_to_dataframe(combined_results)
    selection_summary = select_best_candidate(combined_results)

    fitted_best_pipeline, selected_model_spec = fit_selected_model(
        selection_summary=selection_summary,
        model_registry=model_registry,
        tuning_outcomes=tuning_outcomes,
        X_train=X_train_engineered,
        y_train=prepared_data.y_train,
    )

    test_report = evaluate_selected_model(
        fitted_pipeline=fitted_best_pipeline,
        selected_model_spec=selected_model_spec,
        selection_summary=selection_summary,
        prepared_data=prepared_data,
        X_test_engineered=X_test_engineered,
    )

    sample_predictions_df = create_sample_predictions(
        fitted_pipeline=fitted_best_pipeline,
        selection_summary=selection_summary,
        prepared_data=prepared_data,
        X_test_engineered=X_test_engineered,
    )

    save_pickle_object(fitted_best_pipeline, best_model_output_path)
    save_dataframe(benchmark_df, model_benchmark_output_path)
    save_json(asdict(selection_summary), selected_model_summary_output_path)
    save_json(asdict(test_report), best_model_test_metrics_output_path)
    save_dataframe(
        sample_predictions_df,
        best_model_sample_predictions_output_path,
    )
    save_json(asdict(prepared_data.audit_report), dataset_audit_output_path)
    save_json(
        feature_engineering_summary,
        feature_engineering_summary_output_path,
    )
    save_json(
        model_registry_to_dict(model_registry),
        model_registry_output_path,
    )
    save_json(
        benchmark_config_to_dict(benchmark_config),
        benchmark_config_output_path,
    )

    optional_signal_artifact_paths = maybe_save_model_signal_artifact(
        fitted_pipeline=fitted_best_pipeline,
        selected_model_spec=selected_model_spec,
        coefficients_output_path=best_model_coefficients_output_path,
        native_importance_output_path=best_model_native_importance_output_path,
    )

    print_training_summary(
        benchmark_df=benchmark_df,
        selection_summary=selection_summary,
        test_report=test_report,
        sample_predictions_df=sample_predictions_df,
    )

    result = {
        "selected_model": asdict(selection_summary),
        "test_metrics": asdict(test_report),
        "cleanup": {
            "deleted_legacy_baseline_artifacts": deleted_legacy_paths,
        },
        "artifact_paths": {
            "best_model": str(best_model_output_path),
            "model_benchmark": str(model_benchmark_output_path),
            "selected_model_summary": str(selected_model_summary_output_path),
            "best_model_test_metrics": str(best_model_test_metrics_output_path),
            "best_model_sample_predictions": str(
                best_model_sample_predictions_output_path
            ),
            "dataset_audit": str(dataset_audit_output_path),
            "feature_engineering_summary": str(
                feature_engineering_summary_output_path
            ),
            "model_registry": str(model_registry_output_path),
            "benchmark_config": str(benchmark_config_output_path),
            "best_model_coefficients": optional_signal_artifact_paths["coefficients"],
            "best_model_native_feature_importance": (
                optional_signal_artifact_paths["native_feature_importance"]
            ),
        },
    }

    logger.info(
        "HPP: upgraded training workflow completed",
        extra={
            "selected_candidate_id": selection_summary.selected_candidate_id,
            "selected_model_name": selection_summary.selected_model_name,
            "test_rmse": test_report.rmse,
            "test_r2_score": test_report.r2_score_value,
            "deleted_legacy_baseline_artifact_count": len(deleted_legacy_paths),
        },
    )

    return result


if __name__ == "__main__":
    configure_logging()
    run_training_workflow()