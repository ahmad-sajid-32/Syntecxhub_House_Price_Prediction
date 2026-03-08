# Syntecxhub House Price Prediction

## Project Overview

This project is an upgraded Machine Learning internship project for **SYNTECXHUB**.

The goal is to predict house prices from structured housing features using a professional regression workflow instead of a single baseline model.

This project now does all of the following:

1. loads and validates the housing dataset
2. preprocesses and audits the data
3. creates engineered features
4. benchmarks multiple regression models
5. tunes eligible models with randomized search
6. selects the best model using cross-validated RMSE
7. evaluates the selected model on an untouched holdout test set
8. saves the trained best model and all important artifacts
9. generates explainability outputs
10. supports reusable prediction for new house inputs

---

## Project Objective

The objective of this project is to turn a basic regression task into a stronger portfolio-grade ML system by adding:

- robust dataset validation
- deterministic feature engineering
- model benchmarking
- hyperparameter tuning
- best-model selection
- explainability artifacts
- reusable inference support

---

## Dataset

The dataset used in this project is stored at:

```text
data/Housing.csv
````

### Target Column

```text
price
```

### Raw Input Features

#### Numeric Features

* `area`
* `bedrooms`
* `bathrooms`
* `stories`
* `parking`

#### Binary Categorical Features

* `mainroad`
* `guestroom`
* `basement`
* `hotwaterheating`
* `airconditioning`
* `prefarea`

#### Multi-Class Categorical Feature

* `furnishingstatus`

---

## Feature Engineering

This upgraded version adds deterministic engineered features before model benchmarking.

### Engineered Features

* `total_rooms_proxy = bedrooms + bathrooms`
* `area_per_bedroom = area / max(bedrooms, 1)`
* `bathrooms_per_bedroom = bathrooms / max(bedrooms, 1)`
* `parking_per_bedroom = parking / max(bedrooms, 1)`
* `amenity_count = mainroad + guestroom + basement + hotwaterheating + airconditioning + prefarea`

These features are designed to add stronger signal without introducing randomness.

---

## Data Preprocessing Logic

The preprocessing pipeline follows these rules:

### 1. Schema Validation

The code checks that all required columns exist before training begins.

### 2. String Normalization

Categorical text values are normalized by:

* trimming whitespace
* converting to lowercase

This prevents problems caused by inconsistent text formatting.

### 3. Numeric Conversion

The following columns are converted to numeric types:

* `price`
* `area`
* `bedrooms`
* `bathrooms`
* `stories`
* `parking`

### 4. Binary Encoding

All `yes/no` columns are converted into numbers:

* `yes -> 1`
* `no -> 0`

### 5. Furnishing Status Encoding

The `furnishingstatus` column is one-hot encoded during preprocessing.

One category is dropped to avoid redundant information in regression models.

### 6. Missing Value Validation

The code checks for missing values and stops execution if any are found.

### 7. Numeric Sanity Validation

The code checks for:

* non-positive `price`
* non-positive `area`
* negative `bedrooms`
* negative `bathrooms`
* negative `stories`
* negative `parking`

### 8. Duplicate Reporting

Duplicate rows are reported in the audit output.

They are not silently removed.

---

## Candidate Models

The upgraded project benchmarks multiple regression models:

* **Linear Regression**
* **Ridge Regression**
* **Lasso Regression**
* **Random Forest Regressor**
* **Gradient Boosting Regressor**

This makes the project stronger than a one-model baseline.

---

## Model Selection Strategy

The project uses the following workflow:

1. build pipelines for each candidate model
2. benchmark all candidates with cross-validation
3. tune eligible models with `RandomizedSearchCV`
4. compare all baseline and tuned candidates
5. select the best candidate using the lowest cross-validated validation RMSE
6. evaluate the selected model on the untouched holdout test set

### Selection Rule

Primary selection metric:

* **cross-validated RMSE**

Tie-break metric:

* **cross-validated R²**

---

## Evaluation Metrics

The project uses these metrics:

### RMSE

Root Mean Squared Error

This shows the average size of prediction error.

### R² Score

R-squared

This shows how much of the variation in house prices is explained by the model.

The project evaluates:

* cross-validated RMSE
* cross-validated R²
* holdout test RMSE
* holdout test R²

---

## Explainability

The project includes a separate explainability workflow.

### Explainability Methods

#### 1. Permutation Importance

This is computed on the holdout test set.

It shows which input features matter most by measuring how much model performance drops when a feature is shuffled.

#### 2. Linear Coefficients

If the selected model is linear, the project saves coefficient-based explanations.

#### 3. Native Tree Importances

If the selected model is tree-based, the project saves native feature importances when available.

---

## Prediction Support

The project includes an inference file that allows prediction for a new house input.

It does the following:

1. loads the saved best model
2. validates the input payload
3. applies feature engineering
4. predicts the house price
5. shows optional explanation signals if available

This makes the project reusable beyond training.

---

## Project Structure

```text
Syntecxhub_House_Price_Prediction/
│
├── data/
│   └── Housing.csv
│
├── models/
│   └── best_model.pkl
│
├── notebooks/
│
├── results/
│   ├── benchmark_config.json
│   ├── best_model_coefficients.csv
│   ├── best_model_native_feature_importance.csv
│   ├── best_model_sample_predictions.csv
│   ├── best_model_test_metrics.json
│   ├── dataset_audit.json
│   ├── explainability_coefficients.csv
│   ├── explainability_native_feature_importance.csv
│   ├── explainability_summary.json
│   ├── feature_engineering_summary.json
│   ├── model_benchmark.csv
│   ├── model_registry.json
│   ├── model_selection_summary.json
│   └── permutation_importance.csv
│
├── src/
│   ├── data_preprocessing.py
│   ├── explainability.py
│   ├── feature_engineering.py
│   ├── model_registry.py
│   ├── predict.py
│   └── train_model.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Files and Responsibilities

### `src/data_preprocessing.py`

Responsible for:

* loading the dataset
* validating schema
* normalizing categorical strings
* converting numeric columns
* encoding binary yes/no values
* validating missing values
* validating numeric sanity
* splitting the dataset
* building initial preprocessing logic

### `src/feature_engineering.py`

Responsible for:

* validating feature engineering inputs
* creating engineered numeric features
* building feature engineering summaries

### `src/model_registry.py`

Responsible for:

* defining candidate models
* defining hyperparameter search spaces
* defining benchmark configuration
* exposing registry metadata

### `src/train_model.py`

Responsible for:

* preparing the dataset
* applying feature engineering
* benchmarking all candidate models
* tuning eligible models
* selecting the best model
* evaluating the selected model on the holdout test set
* saving the best model and artifacts

### `src/explainability.py`

Responsible for:

* loading the saved best model
* rebuilding the holdout engineered feature set
* computing permutation importance
* extracting optional built-in explanation signals
* saving explainability artifacts

### `src/predict.py`

Responsible for:

* loading the saved best model
* validating one-house input
* applying feature engineering
* running inference
* returning optional local or global explanation context

---

## Installation

Create and activate a Python virtual environment first.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## How to Run Training

Run the upgraded training workflow with:

```powershell
python -m src.train_model
```

This command will:

1. load and validate `data/Housing.csv`
2. split the data into train and test sets
3. engineer additional features
4. benchmark all candidate models
5. tune eligible models
6. select the best candidate
7. evaluate it on the holdout test set
8. save the best model and all result artifacts

---

## How to Run Explainability

Run the explainability workflow with:

```powershell
python -m src.explainability
```

This command will:

1. load `models/best_model.pkl`
2. rebuild the engineered holdout test set
3. compute permutation importance
4. save explainability artifacts

---

## How to Run Prediction

### Option 1: Pass values directly through CLI

```powershell
python -m src.predict `
  --area 7420 `
  --bedrooms 4 `
  --bathrooms 2 `
  --stories 3 `
  --parking 2 `
  --mainroad yes `
  --guestroom no `
  --basement no `
  --hotwaterheating no `
  --airconditioning yes `
  --prefarea yes `
  --furnishingstatus furnished
```

### Option 2: Use a JSON input file

Create a JSON file like this:

```json
{
  "area": 7420,
  "bedrooms": 4,
  "bathrooms": 2,
  "stories": 3,
  "parking": 2,
  "mainroad": "yes",
  "guestroom": "no",
  "basement": "no",
  "hotwaterheating": "no",
  "airconditioning": "yes",
  "prefarea": "yes",
  "furnishingstatus": "furnished"
}
```

Then run:

```powershell
python -m src.predict --input-json-file input_house.json
```

---

## Output Artifacts

### Training Outputs

#### Best Model

```text
models/best_model.pkl
```

#### Benchmark Results

```text
results/model_benchmark.csv
```

#### Selected Model Summary

```text
results/model_selection_summary.json
```

#### Holdout Test Metrics

```text
results/best_model_test_metrics.json
```

#### Sample Predictions

```text
results/best_model_sample_predictions.csv
```

#### Dataset Audit

```text
results/dataset_audit.json
```

#### Feature Engineering Summary

```text
results/feature_engineering_summary.json
```

#### Model Registry Snapshot

```text
results/model_registry.json
```

#### Benchmark Config Snapshot

```text
results/benchmark_config.json
```

#### Optional Best-Model Signal Artifacts

```text
results/best_model_coefficients.csv
results/best_model_native_feature_importance.csv
```

### Explainability Outputs

#### Permutation Importance

```text
results/permutation_importance.csv
```

#### Explainability Summary

```text
results/explainability_summary.json
```

#### Optional Explainability Signal Artifacts

```text
results/explainability_coefficients.csv
results/explainability_native_feature_importance.csv
```

---

## What the Main Output Files Mean

### `model_benchmark.csv`

Contains benchmark and tuning results for all model candidates, including:

* validation RMSE
* validation R²
* train RMSE
* train R²
* fit time
* score time
* whether the row came from baseline benchmarking or tuning

### `model_selection_summary.json`

Contains the selected winning candidate, including:

* selected model name
* stage
* selected cross-validated RMSE
* selected cross-validated R²
* best hyperparameters if tuning was used

### `best_model_test_metrics.json`

Contains the final holdout test performance of the selected best model.

### `best_model_sample_predictions.csv`

Contains example predictions from the holdout test set.

### `dataset_audit.json`

Contains:

* row count
* column names
* missing-value counts
* duplicate count
* numeric sanity counts
* binary value summaries
* furnishing status values

### `feature_engineering_summary.json`

Contains summaries of the feature engineering transformation for train and test sets.

### `permutation_importance.csv`

Contains the permutation importance ranking of input features on the holdout test set.

---

## End-to-End Workflow

```text
Housing.csv
   ↓
data_preprocessing.py
   ↓
clean + validate + split
   ↓
feature_engineering.py
   ↓
engineered train/test features
   ↓
model_registry.py
   ↓
candidate models + tuning spaces
   ↓
train_model.py
   ↓
benchmark + tune + select + evaluate
   ↓
best_model.pkl + artifacts
   ↓
explainability.py
   ↓
permutation importance + optional built-in explanation signals
   ↓
predict.py
   ↓
new house price prediction
```

---

## Why This Project Is Stronger Than a Basic Baseline

This project is stronger because it does not stop at one model.

It:

* compares multiple models
* tunes hyperparameters
* uses cross-validation
* keeps a separate holdout test set
* adds engineered features
* saves reproducible artifacts
* supports explainability
* supports prediction for new inputs

That makes it much more professional than a single-script regression notebook.

---

## Notes on Interpretation

### Coefficients

If the selected model is linear, coefficients can show how features influence the prediction mathematically.

That does **not** prove real-world causation.

### Permutation Importance

Permutation importance measures how much the model depends on each feature for predictive performance.

This is useful for interpretation across different model types.

### Tree Importances

Tree-based models may expose native feature importances, but those should be read carefully and not treated as absolute truth.

---

## Reproducibility

This project is reproducible because:

* dependencies are pinned in `requirements.txt`
* train/test splitting uses a fixed random state
* model benchmarking uses fixed configuration
* feature engineering is deterministic
* artifacts are written to disk
* the selected best model is saved as a full pipeline

---

## Current Dependency Set

```text
numpy==2.4.2
pandas==3.0.1
scikit-learn==1.8.0
```

---

## Author

**Ahmad Sajid**
Machine Learning Internship Project
SYNTECXHUB
