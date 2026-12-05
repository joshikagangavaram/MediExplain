"""Five-fold stratified cross-validation on MediExplain's training partition.

A fresh preprocessing-plus-classifier pipeline is cloned and fit within every
fold. The original holdout test rows are excluded from cross-validation.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import (  # noqa: E402
    DEFAULT_DATA_PATH,
    FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
)
from src.model_training import _model_specs  # noqa: E402

DEFAULT_RESULTS_PATH = ROOT / "reports" / "cross_validation_results.csv"
DEFAULT_SUMMARY_PATH = ROOT / "reports" / "cross_validation_summary.txt"
N_SPLITS = 5
RANDOM_STATE = 42
METRICS = ("accuracy", "precision", "recall", "f1_score", "roc_auc")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _existing_artifact_hashes() -> dict[Path, str]:
    """Record existing evaluation outputs and model bundles to protect them."""
    paths = [
        ROOT / "reports" / "model_comparison.csv",
        ROOT / "reports" / "model_training_summary.txt",
        *(ROOT / "models").glob("*.joblib"),
    ]
    return {path: _sha256(path) for path in paths if path.is_file()}


def _score_dict() -> dict[str, Any]:
    return {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
        "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
        "f1_score": make_scorer(f1_score, pos_label=1, zero_division=0),
        "roc_auc": "roc_auc",
    }


def run_cross_validation(
    data_path: str | Path = DEFAULT_DATA_PATH,
    results_path: str | Path = DEFAULT_RESULTS_PATH,
    summary_path: str | Path = DEFAULT_SUMMARY_PATH,
) -> dict[str, Any]:
    """Run five-fold CV on only the established training split and save results."""
    data_path = Path(data_path).resolve()
    results_path = Path(results_path).resolve()
    summary_path = Path(summary_path).resolve()
    protected_artifact_hashes = _existing_artifact_hashes()
    dataset_hash_before = _sha256(data_path)

    data = pd.read_csv(data_path)
    if TARGET_COLUMN not in data.columns or not set(FEATURES).issubset(data.columns):
        raise ValueError("Dataset does not contain the established target and feature columns.")
    if data[TARGET_COLUMN].isna().any():
        raise ValueError("Cannot create the established stratified split: target contains missing values.")
    original_target_values = set(data[TARGET_COLUMN].unique().tolist())
    if not original_target_values.issubset({0, 1, 2, 3, 4}):
        raise ValueError(f"Unexpected original target values: {sorted(original_target_values)}")

    # Match preprocessing.py's target definition and seed-42 80:20 split.
    # Split only row indices here; the 61 holdout rows are not passed to CV.
    X = data.loc[:, FEATURES].copy()
    y = (data[TARGET_COLUMN] >= 1).astype("int64").rename("binary_target")
    if TARGET_COLUMN in X.columns or "binary_target" in X.columns:
        raise AssertionError("Target leakage: a target column appears in model features.")
    if not set(y.unique()).issubset({0, 1}):
        raise AssertionError("Binary target must contain only class values 0 and 1.")

    training_indices, original_test_indices = train_test_split(
        data.index.to_numpy(),
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    X_train = X.loc[training_indices]
    y_train = y.loc[training_indices]
    training_index_set = set(training_indices.tolist())
    original_test_index_set = set(original_test_indices.tolist())
    if len(X_train) != 242 or len(original_test_indices) != 61:
        raise AssertionError(
            f"Expected the established 242/61 split, got {len(X_train)}/{len(original_test_indices)}."
        )
    if training_index_set & original_test_index_set:
        raise AssertionError("Training and original holdout row indices overlap.")

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_splits = list(cv.split(X_train, y_train))
    if len(fold_splits) != N_SPLITS:
        raise AssertionError(f"Expected exactly {N_SPLITS} folds, got {len(fold_splits)}.")

    # Verify every fold uses only training-partition indices and holds out both classes.
    fold_details: list[dict[str, Any]] = []
    all_validation_fold_indices: set[int] = set()
    for fold_number, (fit_positions, validation_positions) in enumerate(fold_splits, start=1):
        fit_indices = set(X_train.iloc[fit_positions].index.tolist())
        validation_indices = set(X_train.iloc[validation_positions].index.tolist())
        if not fit_indices.issubset(training_index_set) or not validation_indices.issubset(training_index_set):
            raise AssertionError(f"Fold {fold_number} includes a row outside the 242-row training split.")
        if fit_indices & validation_indices:
            raise AssertionError(f"Fold {fold_number} training/validation rows overlap.")
        if fit_indices & original_test_index_set or validation_indices & original_test_index_set:
            raise AssertionError(f"Fold {fold_number} includes an original test row.")
        fold_y = y_train.iloc[validation_positions]
        if set(fold_y.unique()) != {0, 1}:
            raise AssertionError(f"Fold {fold_number} validation data does not contain both classes.")
        all_validation_fold_indices.update(validation_indices)
        fold_details.append({
            "fold": fold_number,
            "train_rows": len(fit_positions),
            "validation_rows": len(validation_positions),
            "validation_class_0": int((fold_y == 0).sum()),
            "validation_class_1": int((fold_y == 1).sum()),
        })
    if all_validation_fold_indices != training_index_set:
        raise AssertionError("CV validation folds do not collectively cover the training partition exactly once.")

    model_results: list[dict[str, Any]] = []
    preprocessing_fit_checks: list[str] = []
    score_results: dict[str, dict[str, np.ndarray]] = {}
    for model_name, _file_stem, estimator, parameters in _model_specs():
        # This transformer is unfitted. cross_validate clones and fits the full
        # Pipeline independently on each fold's fit subset.
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ])
        cv_output = cross_validate(
            estimator=pipeline,
            X=X_train,
            y=y_train,
            cv=cv,
            scoring=_score_dict(),
            return_estimator=True,
            n_jobs=1,
            error_score="raise",
        )
        if len(cv_output["estimator"]) != N_SPLITS:
            raise AssertionError(f"{model_name} did not produce one fitted estimator per fold.")

        fitted_transformers = []
        fold_scores: dict[str, np.ndarray] = {}
        for fold_number, fitted_pipeline in enumerate(cv_output["estimator"], start=1):
            if not isinstance(fitted_pipeline, Pipeline) or "preprocessor" not in fitted_pipeline.named_steps:
                raise AssertionError(f"{model_name} fold {fold_number} lacks an in-fold preprocessing pipeline.")
            fitted_preprocessor = fitted_pipeline.named_steps["preprocessor"]
            check_is_fitted(fitted_preprocessor, attributes=["transformers_"])
            fitted_transformers.append(fitted_preprocessor)

            # StandardScaler sees every row in this fold's training portion for
            # the numerical columns; this confirms the fit boundary per fold.
            scaler = fitted_preprocessor.named_transformers_["numeric"].named_steps["scaler"]
            check_is_fitted(scaler, attributes=["mean_", "scale_", "n_samples_seen_"])
            samples_seen = np.asarray(scaler.n_samples_seen_)
            if not np.all(samples_seen == fold_details[fold_number - 1]["train_rows"]):
                raise AssertionError(f"{model_name} fold {fold_number} preprocessing fit count is unexpected.")
            categorical_pipeline = fitted_preprocessor.named_transformers_["categorical"]
            check_is_fitted(categorical_pipeline.named_steps["imputer"], attributes=["statistics_"])
            check_is_fitted(categorical_pipeline.named_steps["onehot"], attributes=["categories_"])

            fitted_classifier = fitted_pipeline.named_steps["classifier"]
            if list(fitted_classifier.classes_) != [0, 1]:
                raise AssertionError(f"{model_name} fold {fold_number} class order is not [0, 1].")

        if len({id(transformer) for transformer in fitted_transformers}) != N_SPLITS:
            raise AssertionError(f"{model_name} folds did not receive separate fitted preprocessors.")
        preprocessing_fit_checks.append(model_name)

        row: dict[str, Any] = {
            "model": model_name,
            "folds": N_SPLITS,
            "positive_class": 1,
            "hyperparameters": json.dumps(parameters, sort_keys=True),
        }
        score_results[model_name] = {}
        for metric in METRICS:
            values = np.asarray(cv_output[f"test_{metric}"], dtype=float)
            if values.shape != (N_SPLITS,) or not np.isfinite(values).all():
                raise AssertionError(f"{model_name} is missing valid {metric} results for all five folds.")
            score_results[model_name][metric] = values
            for fold_number, value in enumerate(values, start=1):
                row[f"{metric}_fold_{fold_number}"] = float(value)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))
        model_results.append(row)

    if len(model_results) != 3:
        raise AssertionError(f"Expected results for all three baseline models, got {len(model_results)}.")
    if set(preprocessing_fit_checks) != {"Logistic Regression", "Decision Tree", "Random Forest"}:
        raise AssertionError("Fold-specific preprocessing validation did not pass for all models.")
    if any(not all(metric in score_results[name] for metric in METRICS) for name in score_results):
        raise AssertionError("One or more models are missing a required cross-validation metric.")

    results = pd.DataFrame(model_results)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False, float_format="%.6f")

    display_rows = []
    for row in model_results:
        display_rows.append(
            f"{row['model']:<22} " + "  ".join(
                f"{metric}: {row[metric + '_mean']:.3f} +/- {row[metric + '_std']:.3f}"
                for metric in METRICS
            )
        )
    fold_lines = [
        f"  Fold {item['fold']}: fit={item['train_rows']} rows, validation={item['validation_rows']} rows "
        f"(class 0={item['validation_class_0']}, class 1={item['validation_class_1']})"
        for item in fold_details
    ]
    lines = [
        "MediExplain - Stage 7.1: 5-fold Stratified Cross-Validation",
        "=" * 63,
        f"Dataset: {data_path.relative_to(ROOT).as_posix() if data_path.is_relative_to(ROOT) else data_path.name}",
        f"Original dataset shape: {data.shape[0]} rows x {data.shape[1]} columns",
        "Target definition reused unchanged: num == 0 -> 0; original num values 1-4 -> 1.",
        f"Features reused unchanged: {len(FEATURES)} input columns; target excluded: {TARGET_COLUMN}.",
        "",
        "Methodology:",
        "  Recreated the existing stratified 80:20 split with random_state=42.",
        f"  Cross-validation used only the training partition ({len(X_train)} rows).",
        f"  The original {len(original_test_indices)}-record test partition was not passed to cross-validation and remains reserved for final evaluation.",
        "  StratifiedKFold used n_splits=5, shuffle=True, random_state=42.",
        "  Each model was evaluated with a Scikit-learn Pipeline containing a fresh build_preprocessor() and that baseline classifier.",
        "  cross_validate cloned and fit the complete pipeline separately on each fold's training rows. Imputers, scaler, and encoder therefore learned only from that fold's training portion.",
        "  Positive class for precision, recall, and F1 is 1. ROC-AUC uses model scores.",
        "  The same baseline model definitions and fixed hyperparameters from src/model_training.py were reused; no hyperparameter tuning was performed.",
        "",
        "Fold sizes and class counts:",
        *fold_lines,
        "",
        "Results (mean +/- sample standard deviation across five folds):",
        *display_rows,
        "",
        "Interpretation: the mean is the average metric across the five validation folds. The standard deviation describes how much the fold scores vary around that average; a larger value suggests less stable performance across these partitions. It is not a confidence interval.",
        "",
        "Validation scope: these results are an internal cross-validation estimate on the training portion of this one dataset. They are not external validation, prospective validation, or clinical validation. The original held-out test set has not been evaluated or changed by this stage.",
        "",
        "Validation checks:",
        f"  Exactly five StratifiedKFold splits: PASS ({N_SPLITS}; shuffle=True; random_state=42).",
        "  All three models have all five requested metrics in all five folds: PASS.",
        f"  Original test records excluded from every CV fit and validation fold: PASS ({len(original_test_indices)} rows reserved).",
        "  New preprocessing pipeline fit independently inside each fold: PASS (separate fitted preprocessor and fold-sized scaler fit count for every model).",
        "  Existing model comparison CSV, model-training summary, and saved .joblib bundles unchanged: PASS.",
        "  Dataset unchanged: PASS.",
        "",
        f"Results CSV: {results_path.relative_to(ROOT).as_posix() if results_path.is_relative_to(ROOT) else results_path}",
        f"Summary: {summary_path.relative_to(ROOT).as_posix() if summary_path.is_relative_to(ROOT) else summary_path}",
    ]
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Protect the dataset and all existing evaluation/model artifacts.
    if _sha256(data_path) != dataset_hash_before:
        raise AssertionError("Dataset changed during cross-validation.")
    changed_artifacts = [
        str(path.relative_to(ROOT)) for path, digest in protected_artifact_hashes.items()
        if not path.exists() or _sha256(path) != digest
    ]
    if changed_artifacts:
        raise AssertionError(f"Existing model comparison results or saved models changed: {changed_artifacts}")

    return {
        "results": results,
        "fold_details": fold_details,
        "training_rows": len(X_train),
        "original_test_rows": len(original_test_indices),
        "results_path": results_path,
        "summary_path": summary_path,
        "preprocessing_fit_checks": preprocessing_fit_checks,
    }


def main() -> None:
    result = run_cross_validation()
    print(f"Cross-validation used {result['training_rows']} training rows; reserved test rows: {result['original_test_rows']}.")
    print(f"Results: {result['results_path']}")
    print(f"Summary: {result['summary_path']}")
    columns = ["model"] + [column for metric in METRICS for column in (f"{metric}_mean", f"{metric}_std")]
    print(result["results"][columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
