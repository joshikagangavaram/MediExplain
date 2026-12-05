"""Train baseline classifiers using MediExplain's leakage-safe preprocessing."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import (  # noqa: E402
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_PATH,
    FEATURES,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
    run_preprocessing,
)

DEFAULT_COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"
DEFAULT_SUMMARY_PATH = ROOT / "reports" / "model_training_summary.txt"
DEFAULT_MODELS_DIR = ROOT / "models"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_specs() -> list[tuple[str, str, Any, dict[str, Any]]]:
    """Return documented, fixed baseline models (no hyperparameter search)."""
    return [
        (
            "Logistic Regression",
            "logistic_regression",
            LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42),
            {"max_iter": 1000, "solver": "lbfgs", "random_state": 42},
        ),
        (
            "Decision Tree",
            "decision_tree_classifier",
            DecisionTreeClassifier(
                criterion="gini", max_depth=None, min_samples_split=2,
                min_samples_leaf=1, random_state=42,
            ),
            {"criterion": "gini", "max_depth": None, "min_samples_split": 2,
             "min_samples_leaf": 1, "random_state": 42},
        ),
        (
            "Random Forest",
            "random_forest_classifier",
            RandomForestClassifier(
                n_estimators=200, criterion="gini", max_depth=None,
                min_samples_split=2, min_samples_leaf=1, random_state=42,
                n_jobs=-1,
            ),
            {"n_estimators": 200, "criterion": "gini", "max_depth": None,
             "min_samples_split": 2, "min_samples_leaf": 1,
             "random_state": 42, "n_jobs": -1},
        ),
    ]


def _measure(model: Any, X_test: Any, y_test: pd.Series) -> dict[str, Any]:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    positive_index = list(model.classes_).index(1)
    positive_scores = probabilities[:, positive_index]
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in matrix.ravel())
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, positive_scores)),
        "confusion_matrix": matrix.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def run_training(
    data_path: str | Path = DEFAULT_DATA_PATH,
    comparison_path: str | Path = DEFAULT_COMPARISON_PATH,
    summary_path: str | Path = DEFAULT_SUMMARY_PATH,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
) -> dict[str, Any]:
    """Train, compare, save, and verify baseline model bundles."""
    data_path = Path(data_path).resolve()
    comparison_path = Path(comparison_path).resolve()
    summary_path = Path(summary_path).resolve()
    models_dir = Path(models_dir).resolve()
    data_hash_before = _sha256(data_path)

    # The existing preprocessing implementation writes its own summary. Put that
    # incidental report in a temporary directory so this stage preserves the
    # previously generated preprocessing_summary.txt byte-for-byte.
    with tempfile.TemporaryDirectory(prefix="mediexplain_preprocessing_") as temp_dir:
        split = run_preprocessing(
            data_path=data_path,
            summary_path=Path(temp_dir) / "preprocessing_summary.txt",
        )

    X_train = split["X_train"]
    X_test = split["X_test"]
    y_train = split["y_train"]
    y_test = split["y_test"]
    preprocessor = split["preprocessor"]
    X_train_transformed = split["X_train_transformed"]
    X_test_transformed = split["X_test_transformed"]

    # Explicitly guard against accidentally adding either target to the features.
    if TARGET_COLUMN in FEATURES or "binary_target" in FEATURES:
        raise AssertionError("Target leakage: a target column is listed as an input feature.")
    if list(X_train.columns) != FEATURES or list(X_test.columns) != FEATURES:
        raise AssertionError("Unexpected input columns; expected the established preprocessing feature list.")
    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise AssertionError("Feature and target split sizes do not match.")

    models_dir.mkdir(parents=True, exist_ok=True)
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict[str, Any]] = []
    saved_models: dict[str, Path] = {}
    loaded_predictions: dict[str, np.ndarray] = {}
    loaded_positive_scores: dict[str, np.ndarray] = {}
    model_specs = _model_specs()

    for display_name, file_stem, estimator, parameters in model_specs:
        # Estimators see transformed training rows only. The held-out test rows
        # are used solely after fitting for evaluation.
        estimator.fit(X_train_transformed, y_train)
        metrics = _measure(estimator, X_test_transformed, y_test)
        bundle = {
            "preprocessor": preprocessor,
            "model": estimator,
            "model_name": display_name,
            "raw_feature_columns": FEATURES.copy(),
            "numerical_features": NUMERICAL_FEATURES.copy(),
            "categorical_features": CATEGORICAL_FEATURES.copy(),
            "target_mapping": {0: 0, 1: 1, 2: 1, 3: 1, 4: 1},
            "random_state": 42,
        }
        artifact_path = models_dir / f"{file_stem}.joblib"
        joblib.dump(bundle, artifact_path)
        saved_models[display_name] = artifact_path

        # Reload from disk and confirm that the stored raw-input bundle
        # reproduces the same held-out predictions without fitting anything.
        loaded = joblib.load(artifact_path)
        if TARGET_COLUMN in loaded["raw_feature_columns"] or "binary_target" in loaded["raw_feature_columns"]:
            raise AssertionError(f"Saved {display_name} bundle contains a target input.")
        test_transformed_from_bundle = loaded["preprocessor"].transform(X_test)
        predictions_from_bundle = loaded["model"].predict(test_transformed_from_bundle)
        probabilities_from_bundle = loaded["model"].predict_proba(test_transformed_from_bundle)
        positive_index = list(loaded["model"].classes_).index(1)
        expected_predictions = estimator.predict(X_test_transformed)
        if not np.array_equal(predictions_from_bundle, expected_predictions):
            raise AssertionError(f"Loaded {display_name} bundle did not reproduce its predictions.")
        loaded_predictions[display_name] = predictions_from_bundle
        loaded_positive_scores[display_name] = probabilities_from_bundle[:, positive_index]

        metric_rows.append({
            "model": display_name,
            **{key: metrics[key] for key in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]},
            "tn": metrics["tn"], "fp": metrics["fp"],
            "fn": metrics["fn"], "tp": metrics["tp"],
            "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
            "hyperparameters": json.dumps(parameters, sort_keys=True),
            "saved_model": str(artifact_path.relative_to(ROOT)) if artifact_path.is_relative_to(ROOT) else str(artifact_path),
        })

    results = pd.DataFrame(metric_rows)
    # Recall is the primary comparison criterion for this risk-focused demo;
    # F1 and ROC-AUC break ties. Accuracy is shown but is not the selector.
    ranked = results.sort_values(
        by=["recall", "f1_score", "roc_auc"], ascending=False, kind="stable"
    )
    best = ranked.iloc[0]
    results["selection_rank"] = results["model"].map(
        {name: rank for rank, name in enumerate(ranked["model"].tolist(), start=1)}
    )
    results.to_csv(comparison_path, index=False, float_format="%.6f")

    # Independent metric verification from the reloaded model bundles.
    for _, row in results.iterrows():
        y_hat = loaded_predictions[row["model"]]
        check = {
            "accuracy": accuracy_score(y_test, y_hat),
            "precision": precision_score(y_test, y_hat, pos_label=1, zero_division=0),
            "recall": recall_score(y_test, y_hat, pos_label=1, zero_division=0),
            "f1_score": f1_score(y_test, y_hat, pos_label=1, zero_division=0),
        }
        for metric_name, observed in check.items():
            if not np.isclose(float(row[metric_name]), observed, atol=1e-6):
                raise AssertionError(f"Metric verification failed for {row['model']} {metric_name}.")
        recomputed_auc = roc_auc_score(y_test, loaded_positive_scores[row["model"]])
        if not np.isclose(float(row["roc_auc"]), recomputed_auc, atol=1e-6):
            raise AssertionError(f"ROC-AUC verification failed for {row['model']}.")
        recomputed_cm = confusion_matrix(y_test, y_hat, labels=[0, 1]).tolist()
        if json.loads(row["confusion_matrix"]) != recomputed_cm:
            raise AssertionError(f"Confusion matrix verification failed for {row['model']}.")

    data_hash_after = _sha256(data_path)
    if data_hash_before != data_hash_after:
        raise AssertionError("Source dataset changed during model training.")

    train_counts = y_train.value_counts().sort_index()
    test_counts = y_test.value_counts().sort_index()
    table = results[["model", "accuracy", "precision", "recall", "f1_score", "roc_auc", "tn", "fp", "fn", "tp"]].copy()
    lines = [
        "MediExplain - Stage 5: Model Training and Comparison",
        "=" * 57,
        f"Dataset: {data_path}",
        f"Original source shape: {split['original_shape'][0]} rows x {split['original_shape'][1]} columns",
        "Target: binary target derived from num (0 -> absence; values 1-4 -> presence).",
        "Target columns were excluded from model inputs.",
        f"Raw feature columns: {len(FEATURES)}; transformed feature columns: {X_train_transformed.shape[1]}",
        f"Training data: {len(X_train)} rows; test data: {len(X_test)} rows.",
        "Training class counts: " + ", ".join(f"{int(k)}={int(v)}" for k, v in train_counts.items()),
        "Test class counts: " + ", ".join(f"{int(k)}={int(v)}" for k, v in test_counts.items()),
        "",
        "Baseline model settings (fixed in advance; no tuning performed):",
        "  Logistic Regression: max_iter=1000, solver=lbfgs, random_state=42.",
        "  Decision Tree: criterion=gini, max_depth=None, min_samples_split=2, min_samples_leaf=1, random_state=42.",
        "  Random Forest: n_estimators=200, criterion=gini, max_depth=None, min_samples_split=2, min_samples_leaf=1, random_state=42, n_jobs=-1.",
        "",
        "Comparison table (positive class = 1):",
        table.to_string(index=False, formatters={c: (lambda x: f"{x:.3f}") for c in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]}),
        "",
        "Confusion matrix convention: [[TN, FP], [FN, TP]] (rows=true class; columns=predicted class).",
    ]
    for _, row in results.iterrows():
        lines.append(f"  {row['model']}: [[{int(row['tn'])}, {int(row['fp'])}], [{int(row['fn'])}, {int(row['tp'])}]]")
    lines.extend([
        "",
        "Metric guide:",
        "  Accuracy: fraction of all test examples classified correctly.",
        "  Precision: of cases predicted positive, fraction that were truly positive.",
        "  Recall: of true positive cases, fraction the model found; low recall means more missed positive cases.",
        "  F1-score: harmonic balance of precision and recall.",
        "  ROC-AUC: how well positive scores rank positive cases above negative cases across thresholds; 0.5 is roughly chance ranking and 1.0 is perfect ranking.",
        "",
        "Selection rule: highest recall first, with F1-score and ROC-AUC as tie-breakers. Accuracy alone was not used to choose a model.",
        f"Best baseline under that rule: {best['model']} (recall={best['recall']:.3f}, F1={best['f1_score']:.3f}, ROC-AUC={best['roc_auc']:.3f}, accuracy={best['accuracy']:.3f}).",
        "This is a small holdout comparison for a research prototype, not clinical validation or a diagnostic tool.",
        "",
        "Leakage and validation checks:",
        "  Preprocessing reused from src/preprocessing.py; fitted only on the training split: PASS.",
        "  Models fitted only on transformed training data; test data used only for evaluation: PASS.",
        "  Original num and binary target excluded from all model inputs: PASS.",
        "  Test set not used for hyperparameter tuning: PASS (fixed baseline settings).",
        "  All three models trained and calculated metrics: PASS.",
        "  Saved model bundles loaded and reproduced held-out predictions: PASS.",
        "  Accuracy, precision, recall, F1, ROC-AUC, and confusion matrices independently checked: PASS.",
        "  Original CSV SHA-256 unchanged: PASS.",
        "",
        f"Comparison CSV: {comparison_path}",
        "Saved model bundles (each includes its fitted training-only preprocessor):",
    ])
    lines.extend(f"  {name}: {path}" for name, path in saved_models.items())
    lines.append("")
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "results": results,
        "best_model": str(best["model"]),
        "train_shape": X_train_transformed.shape,
        "test_shape": X_test_transformed.shape,
        "saved_models": saved_models,
        "comparison_path": comparison_path,
        "summary_path": summary_path,
    }


def main() -> None:
    result = run_training()
    print(f"Comparison saved: {result['comparison_path']}")
    print(f"Summary saved: {result['summary_path']}")
    print(f"Transformed train/test shapes: {result['train_shape']} / {result['test_shape']}")
    print(result["results"][["model", "accuracy", "precision", "recall", "f1_score", "roc_auc", "tn", "fp", "fn", "tp"]].to_string(index=False))
    print(f"Best model by recall, then F1 and ROC-AUC: {result['best_model']}")


if __name__ == "__main__":
    main()
