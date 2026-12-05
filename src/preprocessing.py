"""Leakage-safe preprocessing for the MediExplain UCI heart dataset.

This module creates a binary target and fits preprocessing transforms on the
training partition only. It does not train a prediction model or alter the CSV.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data" / "heart_disease.csv"
DEFAULT_SUMMARY_PATH = ROOT / "reports" / "preprocessing_summary.txt"
TARGET_COLUMN = "num"
NUMERICAL_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Create separate numeric and categorical preprocessing pipelines."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERICAL_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _has_missing_or_nonfinite(matrix: Any) -> bool:
    values = matrix.data if hasattr(matrix, "tocsr") else np.asarray(matrix)
    return bool(np.isnan(values).any() or not np.isfinite(values).all())


def run_preprocessing(
    data_path: str | Path = DEFAULT_DATA_PATH,
    summary_path: str | Path = DEFAULT_SUMMARY_PATH,
) -> dict[str, Any]:
    """Split data, fit preprocessing on training data, validate, and summarize."""
    data_path = Path(data_path).resolve()
    summary_path = Path(summary_path).resolve()
    source_hash_before = _sha256(data_path)
    original = pd.read_csv(data_path)

    required = set(FEATURES + [TARGET_COLUMN])
    absent = sorted(required - set(original.columns))
    if absent:
        raise ValueError(f"Dataset is missing required columns: {absent}")
    if original[TARGET_COLUMN].isna().any():
        raise ValueError("The target contains missing values; stratified splitting cannot proceed safely.")
    observed_targets = set(original[TARGET_COLUMN].unique().tolist())
    allowed_targets = {0, 1, 2, 3, 4}
    if not observed_targets.issubset(allowed_targets):
        raise ValueError(f"Unexpected values in {TARGET_COLUMN}: {sorted(observed_targets - allowed_targets)}")

    # Keep the source frame unchanged; make y separately and exclude num from X.
    y = (original[TARGET_COLUMN] >= 1).astype("int64").rename("binary_target")
    X = original.loc[:, FEATURES].copy()
    if TARGET_COLUMN in X.columns or set(X.columns) != set(FEATURES):
        raise AssertionError("Target leakage check failed: X must contain only the specified feature columns.")
    if not set(y.unique()).issubset({0, 1}):
        raise AssertionError("Binary target must contain only 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    # Repeat the split independently to verify deterministic membership/order.
    X_train_again, X_test_again, y_train_again, y_test_again = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    reproducible = (
        X_train.index.equals(X_train_again.index)
        and X_test.index.equals(X_test_again.index)
        and y_train.equals(y_train_again)
        and y_test.equals(y_test_again)
    )
    if not reproducible:
        raise AssertionError("Reproducibility check failed for the fixed random seed.")

    # Crucial: fit_transform sees training rows only; test data is transform-only.
    preprocessor = build_preprocessor()
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    if _has_missing_or_nonfinite(X_train_transformed) or _has_missing_or_nonfinite(X_test_transformed):
        raise AssertionError("Transformed features contain missing or non-finite values.")
    if X_train_transformed.shape[1] != X_test_transformed.shape[1]:
        raise AssertionError("Train and test transformed feature dimensions do not match.")
    if TARGET_COLUMN in preprocessor.get_feature_names_out().tolist():
        raise AssertionError("Target leakage check failed: target appeared in transformed feature names.")

    source_hash_after = _sha256(data_path)
    if source_hash_before != source_hash_after:
        raise AssertionError("The original CSV changed during preprocessing.")

    transformed_names = preprocessor.get_feature_names_out().tolist()
    class_counts = y.value_counts().sort_index()
    lines = [
        "MediExplain - Leakage-safe preprocessing summary",
        "=" * 52,
        f"Source CSV: {data_path}",
        f"Original dataset shape: {original.shape[0]} rows x {original.shape[1]} columns",
        "Original target column: num (kept out of the input feature matrix)",
        "Binary target mapping: num == 0 -> 0 (absence); num in 1,2,3,4 -> 1 (presence)",
        "Binary class distribution (full dataset):",
    ]
    lines.extend(f"  class {int(label)}: {int(count)} ({count / len(y):.1%})" for label, count in class_counts.items())
    lines.extend([
        "",
        f"Train split: {len(X_train)} rows x {X_train.shape[1]} raw input features; target rows: {len(y_train)}",
        f"Test split:  {len(X_test)} rows x {X_test.shape[1]} raw input features; target rows: {len(y_test)}",
        f"Transformed train dimensions: {X_train_transformed.shape[0]} rows x {X_train_transformed.shape[1]} features",
        f"Transformed test dimensions:  {X_test_transformed.shape[0]} rows x {X_test_transformed.shape[1]} features",
        "",
        "Numerical features (median imputation, then StandardScaler):",
        "  " + ", ".join(NUMERICAL_FEATURES),
        "Categorical features (most-frequent imputation, then OneHotEncoder):",
        "  " + ", ".join(CATEGORICAL_FEATURES),
        "Unknown categories: ignored safely by OneHotEncoder(handle_unknown='ignore').",
        "Missing values in source: " + ", ".join(f"{k}={int(v)}" for k, v in original.isna().sum().items() if v > 0) if original.isna().any().any() else "Missing values in source: none",
        "Missing-value handling: numeric columns use the training-set median; categorical columns use the training-set most frequent value.",
        "Fit boundary: imputers, scaler, and encoder were fit only on X_train; X_test was transformed without fitting.",
        "",
        "Validation checks:",
        f"  Target excluded from raw and transformed inputs: PASS ({TARGET_COLUMN!r} absent from X and transformed feature names)",
        f"  Binary target contains only 0/1: PASS ({sorted(y.unique().tolist())})",
        "  No missing/non-finite values after train and test transformation: PASS",
        f"  Reproducible 80/20 stratified split (random_state=42): {'PASS' if reproducible else 'FAIL'}",
        "  Original CSV unchanged (SHA-256 before/after): PASS",
        "",
        "Transformed feature names:",
    ])
    lines.extend(f"  {name}" for name in transformed_names)
    lines.extend([
        "",
        "No machine learning model was trained. This script only prepares and validates the feature matrices and target split.",
    ])
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "X_train_transformed": X_train_transformed,
        "X_test_transformed": X_test_transformed,
        "summary_path": summary_path,
        "original_shape": original.shape,
    }


def main() -> None:
    result = run_preprocessing()
    print(f"Preprocessing complete. Summary: {result['summary_path']}")
    print(f"Train transformed shape: {result['X_train_transformed'].shape}")
    print(f"Test transformed shape: {result['X_test_transformed'].shape}")


if __name__ == "__main__":
    main()
