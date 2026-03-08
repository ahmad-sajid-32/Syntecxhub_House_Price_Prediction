# src/model_registry.py
"""
Model registry and benchmarking configuration for the Syntecxhub House Price
Prediction project.

This module is the single source of truth for:
1. Candidate regression models used in benchmarking.
2. Hyperparameter search spaces for tunable models.
3. Benchmark scoring configuration.
4. Metadata describing model behavior, such as whether scaling is required.

This file does not train models.
This file does not load datasets.
This file does not perform preprocessing.

Its only job is to define which models exist, how they should be compared,
and how they should be tuned.

Integration notes:
- src.train_model.py should import this file to get all candidate models.
- Search-space parameter names are prefixed with 'model__' because the final
  estimators will live inside a scikit-learn Pipeline step named 'model'.
- Regularized linear models are marked as requiring scaling because penalties
  are sensitive to feature scale.
- Tree-based models are marked as not requiring scaling.
- The Lasso search space is intentionally tightened to avoid unstable,
  near-zero regularization settings that tend to trigger convergence warnings.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge

logger = logging.getLogger(__name__)

DEFAULT_RANDOM_STATE = 42

DEFAULT_SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

DEFAULT_PRIMARY_REFIT_METRIC = "rmse"


@dataclass(frozen=True)
class ModelSpec:
    """
    Immutable description of a candidate regression model.

    Attributes:
        name: Stable internal model name.
        display_name: Human-readable model name for reports.
        estimator: Unfitted scikit-learn estimator instance.
        param_distributions: Hyperparameter search space for RandomizedSearchCV.
            Keys must target the pipeline step name 'model'.
        requires_scaling: Whether numeric scaling should be applied before the
            estimator for fair and stable training.
        supports_coefficients: Whether the fitted estimator exposes coefficients
            that can be interpreted directly.
        supports_native_feature_importance: Whether the fitted estimator exposes
            native feature_importances_.
        enabled_for_tuning: Whether this model should participate in
            hyperparameter search.
    """

    name: str
    display_name: str
    estimator: Any
    param_distributions: dict[str, list[Any]]
    requires_scaling: bool
    supports_coefficients: bool
    supports_native_feature_importance: bool
    enabled_for_tuning: bool


@dataclass(frozen=True)
class BenchmarkConfig:
    """
    Benchmarking and tuning configuration shared across model comparison.

    Attributes:
        cv_folds: Number of cross-validation folds for model benchmarking.
        tuning_cv_folds: Number of cross-validation folds for hyperparameter
            search.
        randomized_search_iterations: Number of sampled hyperparameter
            combinations for RandomizedSearchCV.
        scoring: Mapping of friendly metric names to scikit-learn scoring keys.
        primary_refit_metric: Scoring key used to select and refit the best
            hyperparameter configuration.
    """

    cv_folds: int
    tuning_cv_folds: int
    randomized_search_iterations: int
    scoring: dict[str, str]
    primary_refit_metric: str


def _build_linear_regression_spec() -> ModelSpec:
    """
    Build the baseline Linear Regression model specification.

    Returns:
        ModelSpec for ordinary least squares regression.
    """

    spec = ModelSpec(
        name="linear_regression",
        display_name="Linear Regression",
        estimator=LinearRegression(),
        param_distributions={},
        requires_scaling=False,
        supports_coefficients=True,
        supports_native_feature_importance=False,
        enabled_for_tuning=False,
    )

    logger.info(
        "HPP-MR: model spec built",
        extra={
            "model_name": spec.name,
            "enabled_for_tuning": spec.enabled_for_tuning,
        },
    )

    return spec


def _build_ridge_spec(random_state: int = DEFAULT_RANDOM_STATE) -> ModelSpec:
    """
    Build the Ridge regression specification.

    Args:
        random_state: Reproducibility seed for compatible Ridge solvers.

    Returns:
        ModelSpec for Ridge regression.
    """

    spec = ModelSpec(
        name="ridge",
        display_name="Ridge Regression",
        estimator=Ridge(random_state=random_state),
        param_distributions={
            "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
            "model__solver": ["auto", "svd", "cholesky", "lsqr", "sag"],
            "model__tol": [1e-4, 1e-3, 1e-2],
        },
        requires_scaling=True,
        supports_coefficients=True,
        supports_native_feature_importance=False,
        enabled_for_tuning=True,
    )

    logger.info(
        "HPP-MR: model spec built",
        extra={
            "model_name": spec.name,
            "enabled_for_tuning": spec.enabled_for_tuning,
            "search_parameter_count": len(spec.param_distributions),
        },
    )

    return spec


def _build_lasso_spec(random_state: int = DEFAULT_RANDOM_STATE) -> ModelSpec:
    """
    Build the Lasso regression specification.

    Design note:
    The previous search space allowed extremely weak regularization values and
    broader solver behavior that produced repeated convergence warnings for this
    dataset. This refined version makes Lasso more disciplined by:
    - using a stronger default alpha
    - increasing the default iteration budget
    - using a slightly looser default tolerance
    - removing the unstable near-zero alpha values from tuning
    - restricting selection to the deterministic cyclic strategy

    Args:
        random_state: Reproducibility seed used by scikit-learn when applicable.

    Returns:
        ModelSpec for Lasso regression.
    """

    spec = ModelSpec(
        name="lasso",
        display_name="Lasso Regression",
        estimator=Lasso(
            alpha=0.1,
            max_iter=50000,
            tol=1e-3,
            selection="cyclic",
            random_state=random_state,
        ),
        param_distributions={
            "model__alpha": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0],
            "model__max_iter": [20000, 50000, 100000],
            "model__tol": [1e-3, 1e-2],
            "model__selection": ["cyclic"],
        },
        requires_scaling=True,
        supports_coefficients=True,
        supports_native_feature_importance=False,
        enabled_for_tuning=True,
    )

    logger.info(
        "HPP-MR: model spec built",
        extra={
            "model_name": spec.name,
            "enabled_for_tuning": spec.enabled_for_tuning,
            "search_parameter_count": len(spec.param_distributions),
        },
    )

    return spec


def _build_random_forest_spec(
    random_state: int = DEFAULT_RANDOM_STATE,
) -> ModelSpec:
    """
    Build the Random Forest regressor specification.

    Args:
        random_state: Reproducibility seed.

    Returns:
        ModelSpec for RandomForestRegressor.
    """

    spec = ModelSpec(
        name="random_forest",
        display_name="Random Forest Regressor",
        estimator=RandomForestRegressor(
            random_state=random_state,
            n_jobs=-1,
        ),
        param_distributions={
            "model__n_estimators": [100, 200, 300, 500],
            "model__max_depth": [None, 5, 10, 20, 30],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [1.0, "sqrt", 0.75, 0.5],
            "model__bootstrap": [True],
        },
        requires_scaling=False,
        supports_coefficients=False,
        supports_native_feature_importance=True,
        enabled_for_tuning=True,
    )

    logger.info(
        "HPP-MR: model spec built",
        extra={
            "model_name": spec.name,
            "enabled_for_tuning": spec.enabled_for_tuning,
            "search_parameter_count": len(spec.param_distributions),
        },
    )

    return spec


def _build_gradient_boosting_spec(
    random_state: int = DEFAULT_RANDOM_STATE,
) -> ModelSpec:
    """
    Build the Gradient Boosting regressor specification.

    Args:
        random_state: Reproducibility seed.

    Returns:
        ModelSpec for GradientBoostingRegressor.
    """

    spec = ModelSpec(
        name="gradient_boosting",
        display_name="Gradient Boosting Regressor",
        estimator=GradientBoostingRegressor(random_state=random_state),
        param_distributions={
            "model__loss": ["squared_error", "huber"],
            "model__n_estimators": [100, 200, 300],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [2, 3, 4],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__subsample": [0.7, 0.85, 1.0],
        },
        requires_scaling=False,
        supports_coefficients=False,
        supports_native_feature_importance=True,
        enabled_for_tuning=True,
    )

    logger.info(
        "HPP-MR: model spec built",
        extra={
            "model_name": spec.name,
            "enabled_for_tuning": spec.enabled_for_tuning,
            "search_parameter_count": len(spec.param_distributions),
        },
    )

    return spec


def validate_model_spec(spec: ModelSpec) -> None:
    """
    Validate a single model specification.

    Validation rules:
    - name must not be blank
    - display_name must not be blank
    - all hyperparameter keys must start with 'model__'
    - tuning-enabled models must have at least one search parameter

    Args:
        spec: Model specification to validate.

    Returns:
        None

    Raises:
        ValueError: If the model specification is invalid.
    """

    if not spec.name.strip():
        raise ValueError("Model specification validation failed: blank model name.")

    if not spec.display_name.strip():
        raise ValueError(
            "Model specification validation failed: blank display name."
        )

    invalid_keys = [
        key for key in spec.param_distributions.keys() if not key.startswith("model__")
    ]
    if invalid_keys:
        raise ValueError(
            "Model specification validation failed. All hyperparameter keys "
            f"must start with 'model__'. Invalid keys: {invalid_keys}"
        )

    if spec.enabled_for_tuning and not spec.param_distributions:
        raise ValueError(
            "Model specification validation failed. Tuning-enabled model "
            f"'{spec.name}' has no search parameters."
        )

    logger.info(
        "HPP-MR: model spec validated",
        extra={
            "model_name": spec.name,
            "enabled_for_tuning": spec.enabled_for_tuning,
        },
    )


def validate_model_registry(registry: dict[str, ModelSpec]) -> None:
    """
    Validate the full model registry.

    Validation rules:
    - registry must not be empty
    - registry keys must match spec.name
    - model names must be unique
    - every spec must pass individual validation

    Args:
        registry: Mapping of model name to ModelSpec.

    Returns:
        None

    Raises:
        ValueError: If the registry is invalid.
    """

    if not registry:
        raise ValueError("Model registry validation failed: registry is empty.")

    seen_names: set[str] = set()

    for registry_key, spec in registry.items():
        validate_model_spec(spec)

        if registry_key != spec.name:
            raise ValueError(
                "Model registry validation failed. Registry key does not match "
                f"spec.name: key='{registry_key}', spec.name='{spec.name}'"
            )

        if spec.name in seen_names:
            raise ValueError(
                "Model registry validation failed. Duplicate model name found: "
                f"{spec.name}"
            )

        seen_names.add(spec.name)

    logger.info(
        "HPP-MR: model registry validated",
        extra={"model_count": len(registry)},
    )


def get_model_registry(
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, ModelSpec]:
    """
    Build and return the full candidate model registry.

    Args:
        random_state: Reproducibility seed passed to compatible estimators.

    Returns:
        Dictionary keyed by stable model name containing ModelSpec objects.
    """

    registry = {
        "linear_regression": _build_linear_regression_spec(),
        "ridge": _build_ridge_spec(random_state=random_state),
        "lasso": _build_lasso_spec(random_state=random_state),
        "random_forest": _build_random_forest_spec(random_state=random_state),
        "gradient_boosting": _build_gradient_boosting_spec(
            random_state=random_state
        ),
    }

    validate_model_registry(registry)

    logger.info(
        "HPP-MR: model registry built",
        extra={
            "model_count": len(registry),
            "model_names": list(registry.keys()),
        },
    )

    return registry


def get_model_spec(
    model_name: str,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> ModelSpec:
    """
    Fetch one model specification by name.

    Args:
        model_name: Stable internal model name.
        random_state: Reproducibility seed used when the registry is built.

    Returns:
        ModelSpec for the requested model.

    Raises:
        ValueError: If the requested model name does not exist.
    """

    registry = get_model_registry(random_state=random_state)

    if model_name not in registry:
        raise ValueError(
            f"Unknown model name '{model_name}'. "
            f"Valid model names: {list(registry.keys())}"
        )

    spec = registry[model_name]

    logger.info(
        "HPP-MR: model spec fetched",
        extra={"model_name": model_name},
    )

    return spec


def get_tunable_model_registry(
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, ModelSpec]:
    """
    Return only the models enabled for hyperparameter tuning.

    Args:
        random_state: Reproducibility seed used when the registry is built.

    Returns:
        Dictionary of tuning-enabled model specs.
    """

    full_registry = get_model_registry(random_state=random_state)
    tunable_registry = {
        name: spec
        for name, spec in full_registry.items()
        if spec.enabled_for_tuning
    }

    logger.info(
        "HPP-MR: tunable model registry built",
        extra={
            "tunable_model_count": len(tunable_registry),
            "tunable_model_names": list(tunable_registry.keys()),
        },
    )

    return tunable_registry


def get_default_benchmark_config() -> BenchmarkConfig:
    """
    Return the default benchmarking configuration.

    Returns:
        BenchmarkConfig used by training and tuning workflows.
    """

    config = BenchmarkConfig(
        cv_folds=5,
        tuning_cv_folds=5,
        randomized_search_iterations=15,
        scoring=DEFAULT_SCORING.copy(),
        primary_refit_metric=DEFAULT_PRIMARY_REFIT_METRIC,
    )

    logger.info(
        "HPP-MR: benchmark config created",
        extra={
            "cv_folds": config.cv_folds,
            "tuning_cv_folds": config.tuning_cv_folds,
            "randomized_search_iterations": config.randomized_search_iterations,
            "primary_refit_metric": config.primary_refit_metric,
        },
    )

    return config


def model_spec_to_dict(spec: ModelSpec) -> dict[str, Any]:
    """
    Convert a ModelSpec into a plain dictionary suitable for serialization.

    Important:
    The estimator object itself is converted to its class name because live
    estimator objects are not JSON-friendly.

    Args:
        spec: ModelSpec object.

    Returns:
        Dictionary representation of the model specification.
    """

    spec_dict = {
        "name": spec.name,
        "display_name": spec.display_name,
        "estimator_class": spec.estimator.__class__.__name__,
        "param_distributions": spec.param_distributions,
        "requires_scaling": spec.requires_scaling,
        "supports_coefficients": spec.supports_coefficients,
        "supports_native_feature_importance": spec.supports_native_feature_importance,
        "enabled_for_tuning": spec.enabled_for_tuning,
    }

    logger.info(
        "HPP-MR: model spec serialized",
        extra={"model_name": spec.name},
    )

    return spec_dict


def model_registry_to_dict(
    registry: dict[str, ModelSpec],
) -> dict[str, dict[str, Any]]:
    """
    Convert the full model registry into a serializable dictionary.

    Args:
        registry: Mapping of model name to ModelSpec.

    Returns:
        Nested dictionary of serialized model specs.
    """

    serialized_registry = {
        model_name: model_spec_to_dict(spec)
        for model_name, spec in registry.items()
    }

    logger.info(
        "HPP-MR: model registry serialized",
        extra={"model_count": len(serialized_registry)},
    )

    return serialized_registry


def benchmark_config_to_dict(config: BenchmarkConfig) -> dict[str, Any]:
    """
    Convert a BenchmarkConfig object into a plain dictionary.

    Args:
        config: Benchmark configuration object.

    Returns:
        Dictionary version of the benchmark configuration.
    """

    config_dict = asdict(config)

    logger.info(
        "HPP-MR: benchmark config serialized",
        extra={
            "cv_folds": config.cv_folds,
            "randomized_search_iterations": config.randomized_search_iterations,
        },
    )

    return config_dict


def get_model_names(random_state: int = DEFAULT_RANDOM_STATE) -> list[str]:
    """
    Return the ordered list of stable model names.

    Args:
        random_state: Reproducibility seed used when the registry is built.

    Returns:
        Ordered list of model names.
    """

    model_names = list(get_model_registry(random_state=random_state).keys())

    logger.info(
        "HPP-MR: model names fetched",
        extra={"model_names": model_names},
    )

    return model_names