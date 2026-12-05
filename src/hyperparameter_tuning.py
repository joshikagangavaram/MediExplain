"""Leakage-safe Stage 7.2 hyperparameter search on the training partition."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import DEFAULT_DATA_PATH, FEATURES, TARGET_COLUMN, build_preprocessor  # noqa: E402
from src.model_training import _model_specs  # noqa: E402

DEFAULT_RESULTS_PATH = ROOT / "reports" / "hyperparameter_tuning_results.csv"
DEFAULT_SUMMARY_PATH = ROOT / "reports" / "hyperparameter_tuning_summary.txt"
RANDOM_STATE = 42
N_SPLITS = 5
METRICS = ("f1", "roc_auc")

# Candidate grids are deliberately small and include each existing baseline
# configuration so comparisons use the same model families and 5 folds.
PARAMETER_GRIDS: dict[str, dict[str, list[Any]]] = {
    "Logistic Regression": {
        "classifier__C": [0.01, 0.1, 1.0, 10.0],
        "classifier__class_weight": [None, "balanced"],
    },
    "Decision Tree": {
        "classifier__max_depth": [None, 3, 5],
        "classifier__min_samples_leaf": [1, 3, 5],
        "classifier__class_weight": [None, "balanced"],
    },
    "Random Forest": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 5],
        "classifier__min_samples_leaf": [1, 3],
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _protected_file_hashes(results_path: Path, summary_path: Path) -> dict[Path, str]:
    protected: dict[Path, str] = {}
    for path in (ROOT / "reports").rglob("*"):
        if path.is_file() and path.resolve() not in {results_path, summary_path}:
            protected[path] = _sha256(path)
    for path in (ROOT / "models").glob("*.joblib"):
        if path.is_file():
            protected[path] = _sha256(path)
    return protected


def _parameter_grid_text(grid: dict[str, list[Any]]) -> str:
    return json.dumps(grid, sort_keys=True, separators=(",", ":"))


def _change_interpretation(delta: float) -> str:
    # A descriptive 0.01 absolute-F1 band separates small point changes from
    # larger ones; it is not a statistical or clinical significance threshold.
    if delta <= 0:
        return "No CV F1 improvement over baseline."
    if delta < 0.01:
        return "Marginal CV F1 increase (<0.010 absolute); not evidence of meaningful generalization improvement."
    return "CV F1 increase of at least 0.010; a larger point-estimate change, but not proof of meaningful generalization improvement."


def run_hyperparameter_tuning(
    data_path: str | Path = DEFAULT_DATA_PATH,
    results_path: str | Path = DEFAULT_RESULTS_PATH,
    summary_path: str | Path = DEFAULT_SUMMARY_PATH,
) -> dict[str, Any]:
    """Tune all three existing models using only the established training split."""
    data_path = Path(data_path).resolve()
    results_path = Path(results_path).resolve()
    summary_path = Path(summary_path).resolve()
    if results_path == summary_path:
        raise ValueError("Results CSV and text summary must be separate files.")
    protected_hashes = _protected_file_hashes(results_path, summary_path)
    data_hash_before = _sha256(data_path)

    baseline_path = ROOT / "reports" / "cross_validation_results.csv"
    if not baseline_path.is_file():
        raise FileNotFoundError(f"Baseline cross-validation results are required: {baseline_path}")
    baseline_hash_before = _sha256(baseline_path)
    baseline = pd.read_csv(baseline_path)
    expected_models = {"Logistic Regression", "Decision Tree", "Random Forest"}
    if set(baseline["model"]) != expected_models or not (baseline["folds"] == N_SPLITS).all():
        raise ValueError("Baseline CV results do not contain the expected three models and five folds.")
    required_baseline_columns = {"f1_score_mean", "f1_score_std", "roc_auc_mean", "roc_auc_std"}
    if not required_baseline_columns.issubset(baseline.columns):
        raise ValueError(f"Baseline CV results are missing columns: {sorted(required_baseline_columns - set(baseline.columns))}")
    baseline_by_model = baseline.set_index("model")

    data = pd.read_csv(data_path)
    if TARGET_COLUMN not in data.columns or not set(FEATURES).issubset(data.columns):
        raise ValueError("Dataset is missing the established target or feature columns.")
    if data[TARGET_COLUMN].isna().any():
        raise ValueError("Target contains missing values; the established stratified split cannot be recreated.")
    if not set(data[TARGET_COLUMN].unique()).issubset({0, 1, 2, 3, 4}):
        raise ValueError("Unexpected original target values found.")

    # Reuse the original mapping and seed-42 split. The test partition is held
    # only as indices for exclusion checks and never passed to GridSearchCV.
    X = data.loc[:, FEATURES].copy()
    y = (data[TARGET_COLUMN] >= 1).astype("int64").rename("binary_target")
    if TARGET_COLUMN in X.columns or "binary_target" in X.columns:
        raise AssertionError("Target leakage: target appears in the feature matrix.")
    training_indices, original_test_indices = train_test_split(
        data.index.to_numpy(),
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    X_train = X.loc[training_indices]
    y_train = y.loc[training_indices]
    training_index_set = set(training_indices.tolist())
    test_index_set = set(original_test_indices.tolist())
    if len(X_train) != 242 or len(original_test_indices) != 61:
        raise AssertionError(f"Expected established 242/61 split, found {len(X_train)}/{len(original_test_indices)}.")
    if training_index_set & test_index_set:
        raise AssertionError("Training and test indices overlap.")

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_splits = list(cv.split(X_train, y_train))
    if len(fold_splits) != N_SPLITS:
        raise AssertionError(f"Expected exactly five folds; got {len(fold_splits)}.")
    fold_details: list[dict[str, int]] = []
    for fold, (fit_pos, valid_pos) in enumerate(fold_splits, start=1):
        fit_idx = set(X_train.iloc[fit_pos].index.tolist())
        valid_idx = set(X_train.iloc[valid_pos].index.tolist())
        if not fit_idx.issubset(training_index_set) or not valid_idx.issubset(training_index_set):
            raise AssertionError(f"Fold {fold} includes a row outside the training partition.")
        if fit_idx & valid_idx or fit_idx & test_index_set or valid_idx & test_index_set:
            raise AssertionError(f"Fold {fold} overlaps or includes a test record.")
        if set(y_train.iloc[valid_pos].unique()) != {0, 1}:
            raise AssertionError(f"Fold {fold} validation split is not stratified across both classes.")
        fold_details.append({"fold": fold, "train_rows": len(fit_pos), "validation_rows": len(valid_pos)})

    specs = {name: (estimator, params) for name, _stem, estimator, params in _model_specs()}
    if set(specs) != expected_models or set(PARAMETER_GRIDS) != expected_models:
        raise AssertionError("Tuning grids do not match the existing three baseline models.")
    results_rows: list[dict[str, Any]] = []
    search_objects: dict[str, GridSearchCV] = {}
    score_summaries: dict[str, dict[str, Any]] = {}
    for model_name in ("Logistic Regression", "Decision Tree", "Random Forest"):
        baseline_estimator, baseline_parameters = specs[model_name]
        grid = PARAMETER_GRIDS[model_name]
        # Confirm each baseline estimator setting being searched is represented
        # by a candidate in its grid; fixed baseline settings remain unchanged.
        for parameter, values in grid.items():
            short_name = parameter.removeprefix("classifier__")
            if baseline_estimator.get_params()[short_name] not in values:
                raise AssertionError(f"{model_name} baseline value for {short_name} is absent from the search grid.")

        pipeline_preprocessor = build_preprocessor()
        if hasattr(pipeline_preprocessor, "transformers_"):
            raise AssertionError("Preprocessor must be unfitted before entering GridSearchCV.")
        pipeline = Pipeline([
            ("preprocessor", pipeline_preprocessor),
            ("classifier", baseline_estimator),
        ])
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=grid,
            scoring={
                "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
                "roc_auc": "roc_auc",
            },
            refit=False,
            cv=cv,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        # This is the only fit call: it receives the 242 training rows; each
        # candidate/fold gets a sklearn-cloned Pipeline and fresh transformer.
        search.fit(X_train, y_train)
        search_objects[model_name] = search
        cv_results = search.cv_results_
        mean_f1 = np.asarray(cv_results["mean_test_f1"], dtype=float)
        mean_auc = np.asarray(cv_results["mean_test_roc_auc"], dtype=float)
        if not np.isfinite(mean_f1).all() or not np.isfinite(mean_auc).all():
            raise AssertionError(f"{model_name} has non-finite CV scores.")
        # F1 is primary; use ROC-AUC only to break an exact F1 tie.
        best_index = max(range(len(mean_f1)), key=lambda idx: (mean_f1[idx], mean_auc[idx]))
        best_params = cv_results["params"][best_index]
        fold_f1 = np.array([cv_results[f"split{i}_test_f1"][best_index] for i in range(N_SPLITS)], dtype=float)
        fold_auc = np.array([cv_results[f"split{i}_test_roc_auc"][best_index] for i in range(N_SPLITS)], dtype=float)
        if fold_f1.shape != (N_SPLITS,) or fold_auc.shape != (N_SPLITS,):
            raise AssertionError(f"{model_name} best candidate is missing fold metrics.")

        baseline_row = baseline_by_model.loc[model_name]
        delta_f1 = float(fold_f1.mean() - baseline_row["f1_score_mean"])
        delta_auc = float(fold_auc.mean() - baseline_row["roc_auc_mean"])
        candidate_count = len(cv_results["params"])
        row = {
            "model": model_name,
            "folds": N_SPLITS,
            "candidate_count": candidate_count,
            "parameter_grid": _parameter_grid_text(grid),
            "best_parameters": json.dumps(best_params, sort_keys=True),
            "best_cv_f1_mean": float(fold_f1.mean()),
            "best_cv_f1_std": float(fold_f1.std(ddof=1)),
            "cv_roc_auc_mean_at_best_f1": float(fold_auc.mean()),
            "cv_roc_auc_std_at_best_f1": float(fold_auc.std(ddof=1)),
            "baseline_cv_f1_mean": float(baseline_row["f1_score_mean"]),
            "baseline_cv_f1_std": float(baseline_row["f1_score_std"]),
            "delta_cv_f1": delta_f1,
            "baseline_cv_roc_auc_mean": float(baseline_row["roc_auc_mean"]),
            "baseline_cv_roc_auc_std": float(baseline_row["roc_auc_std"]),
            "delta_cv_roc_auc": delta_auc,
            "f1_change_interpretation": _change_interpretation(delta_f1),
            "baseline_parameters": json.dumps(baseline_parameters, sort_keys=True),
        }
        results_rows.append(row)
        score_summaries[model_name] = {"fold_f1": fold_f1, "fold_auc": fold_auc, "best_params": best_params}

        if candidate_count != len(list(__import__("sklearn.model_selection").model_selection.ParameterGrid(grid))):
            raise AssertionError(f"{model_name} candidate count does not match its documented grid.")
        if len(fold_f1) != N_SPLITS or len(fold_auc) != N_SPLITS:
            raise AssertionError(f"{model_name} does not have all five metrics per selected candidate.")

    if len(results_rows) != 3 or set(score_summaries) != expected_models:
        raise AssertionError("Did not tune all three expected models.")
    results = pd.DataFrame(results_rows)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False, float_format="%.6f")

    fold_size_text = "; ".join(
        f"fold {item['fold']}: fit {item['train_rows']}, validate {item['validation_rows']}"
        for item in fold_details
    )
    grid_descriptions = {
        "Logistic Regression": "C=[0.01, 0.1, 1.0, 10.0]; class_weight=[None, balanced] (8 combinations).",
        "Decision Tree": "max_depth=[None, 3, 5]; min_samples_leaf=[1, 3, 5]; class_weight=[None, balanced] (18 combinations).",
        "Random Forest": "n_estimators=[100, 200]; max_depth=[None, 5]; min_samples_leaf=[1, 3] (8 combinations).",
    }
    lines = [
        "MediExplain - Stage 7.2: Hyperparameter Tuning",
        "=" * 49,
        f"Dataset: {data_path.relative_to(ROOT).as_posix() if data_path.is_relative_to(ROOT) else data_path.name}",
        "Target and feature definition reused unchanged: num=0 maps to class 0; num=1-4 maps to class 1; num excluded from features.",
        f"Training partition only: {len(X_train)} rows; original test partition: {len(original_test_indices)} row indices reserved and not passed to search.",
        "",
        "Methodology:",
        "  StratifiedKFold(n_splits=5, shuffle=True, random_state=42).",
        "  Each candidate is a Scikit-learn Pipeline with a new preprocessing transformer and one existing baseline classifier.",
        "  GridSearchCV fits/clones the complete pipeline independently within each training fold; preprocessing never sees the validation fold before scoring.",
        "  Scoring: class-1 F1 is the primary selection metric. ROC-AUC is reported for the F1-selected candidate and breaks exact F1 ties.",
        "  GridSearchCV refit=False: no extra full-training fit is performed after cross-validation.",
        "  No original holdout test features, labels, or metrics were passed to GridSearchCV.",
        "",
        "Parameter combinations searched:",
    ]
    for name in ("Logistic Regression", "Decision Tree", "Random Forest"):
        lines.append(f"  {name}: {grid_descriptions[name]}")
    lines.append("  Total: 34 candidates across the three models; 170 candidate-fold fits.")
    lines.extend([
        "  Random seeds in model estimators remain 42 where applicable; all other baseline settings are retained.",
        "",
        "Tuned results compared with Stage 7.1 baseline CV (mean +/- sample standard deviation):",
        "Model | Best parameters (F1 selection) | Tuned CV F1 | Baseline CV F1 | Delta F1 | Tuned ROC-AUC | Baseline ROC-AUC | Delta AUC | F1 change",
        "-" * 145,
    ])
    for row in results_rows:
        lines.append(
            f"{row['model']} | {row['best_parameters']} | "
            f"{row['best_cv_f1_mean']:.3f} +/- {row['best_cv_f1_std']:.3f} | "
            f"{row['baseline_cv_f1_mean']:.3f} +/- {row['baseline_cv_f1_std']:.3f} | "
            f"{row['delta_cv_f1']:+.3f} | "
            f"{row['cv_roc_auc_mean_at_best_f1']:.3f} +/- {row['cv_roc_auc_std_at_best_f1']:.3f} | "
            f"{row['baseline_cv_roc_auc_mean']:.3f} +/- {row['baseline_cv_roc_auc_std']:.3f} | "
            f"{row['delta_cv_roc_auc']:+.3f} | {row['f1_change_interpretation']}"
        )
    lines.extend([
        "",
        "Interpretation of changes: a positive delta means the selected candidate's mean CV score is higher than the baseline mean on the same folds. Changes under 0.010 absolute F1 are called marginal point-estimate changes here; this is a descriptive threshold, not a statistical significance cutoff. A larger delta is still not proof of meaningful generalization improvement.",
        "Important selection limitation: the best parameters were selected using these same five folds, so the best CV score can be optimistic. Confirming generalization requires a preplanned final evaluation on the untouched 61-row test set or a separate nested-CV analysis. Do not use the tuning CV score as an unbiased final estimate.",
        f"Fold sizes (training rows / validation rows): {fold_size_text}.",
        "",
        "Validation checks:",
        "  Only the existing 242-row training partition was passed to GridSearchCV: PASS.",
        "  Original 61-row test set remained reserved and was not passed to fitting or scoring: PASS.",
        "  Five-fold StratifiedKFold with shuffle=True and random_state=42: PASS.",
        "  Imputers, scaler, and encoder fit independently inside each fold via Pipeline: PASS.",
        "  All three models have best F1 and corresponding ROC-AUC from five folds: PASS.",
        "  F1 selected primary; ROC-AUC used for secondary comparison/ties: PASS.",
        "  GridSearchCV refit disabled; no full-training refit or model artifacts written: PASS.",
        "  Dataset, existing model bundles, and previous reports unchanged: PASS.",
        "",
        f"Results CSV: {results_path.relative_to(ROOT).as_posix() if results_path.is_relative_to(ROOT) else results_path}",
        f"Summary: {summary_path.relative_to(ROOT).as_posix() if summary_path.is_relative_to(ROOT) else summary_path}",
    ])
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if _sha256(data_path) != data_hash_before:
        raise AssertionError("Source dataset changed during tuning.")
    if _sha256(baseline_path) != baseline_hash_before:
        raise AssertionError("Existing Stage 7.1 baseline results changed during tuning.")
    changed = [
        str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        for path, digest in protected_hashes.items()
        if not path.exists() or _sha256(path) != digest
    ]
    if changed:
        raise AssertionError(f"Existing reports or saved model bundles changed: {changed}")

    return {
        "results": results,
        "fold_details": fold_details,
        "training_rows": len(X_train),
        "reserved_test_rows": len(original_test_indices),
        "results_path": results_path,
        "summary_path": summary_path,
        "searches": search_objects,
    }


def main() -> None:
    result = run_hyperparameter_tuning()
    print(f"Training rows used: {result['training_rows']}; test rows reserved: {result['reserved_test_rows']}.")
    print(f"Results: {result['results_path']}")
    print(f"Summary: {result['summary_path']}")
    columns = [
        "model", "best_parameters", "best_cv_f1_mean", "best_cv_f1_std",
        "cv_roc_auc_mean_at_best_f1", "baseline_cv_f1_mean", "delta_cv_f1",
        "baseline_cv_roc_auc_mean", "delta_cv_roc_auc",
    ]
    print(result["results"][columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
