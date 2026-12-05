"""Stage 7.5: nested-CV selection and one-time holdout evaluation.

All candidate selection uses only the established 242-row training partition.
The original 61-row holdout is opened for prediction only after nested CV and
the final training-only parameter search are complete.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.metrics import make_scorer
from sklearn.model_selection import (GridSearchCV, ParameterGrid, StratifiedKFold,
                                    train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import DEFAULT_DATA_PATH, FEATURES, TARGET_COLUMN, build_preprocessor  # noqa: E402
from src.model_training import _model_specs  # noqa: E402
from src.hyperparameter_tuning import PARAMETER_GRIDS  # noqa: E402

N_SPLITS = 5
RANDOM_STATE = 42
METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")
MODEL_ORDER = ("Logistic Regression", "Decision Tree", "Random Forest")
NESTED_PATH = ROOT / "reports" / "nested_cv_results.csv"
TEST_PATH = ROOT / "reports" / "final_test_evaluation.csv"
SUMMARY_PATH = ROOT / "reports" / "final_research_summary.txt"
FIGURE_DIR = ROOT / "reports" / "figures"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metric_values(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    """Calculate all holdout metrics from one positive-class probability call."""
    y_pred = (probabilities >= 0.5).astype(int)
    values = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
    }
    return values, confusion_matrix(y_true, y_pred, labels=[0, 1])


def make_pipeline(estimator: Any) -> Pipeline:
    return Pipeline([("preprocessor", build_preprocessor()), ("classifier", clone(estimator))])


def _grid_search(estimator: Any, grid: dict[str, list[Any]], X: pd.DataFrame,
                 y: pd.Series, cv: StratifiedKFold) -> GridSearchCV:
    search = GridSearchCV(
        make_pipeline(estimator), grid,
        scoring={"f1": make_scorer(f1_score, pos_label=1, zero_division=0), "roc_auc": "roc_auc"},
        refit=False, cv=cv, n_jobs=1, return_train_score=False, error_score="raise",
    )
    if hasattr(search.estimator.named_steps["preprocessor"], "transformers_"):
        raise AssertionError("A fold pipeline must start with an unfitted preprocessor.")
    return search


def run_final_evaluation(data_path: str | Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    data_path = Path(data_path).resolve()
    output_paths = [NESTED_PATH, TEST_PATH, SUMMARY_PATH,
                    FIGURE_DIR / "nested_cv_model_performance.png",
                    FIGURE_DIR / "final_test_confusion_matrix.png",
                    FIGURE_DIR / "final_test_baseline_comparison.png"]
    existing_outputs = [path for path in output_paths if path.exists()]
    existing_final_bundles = list((ROOT / "models").glob("final_research_*.joblib"))
    if existing_outputs or existing_final_bundles:
        found = [p.relative_to(ROOT).as_posix() for p in existing_outputs + existing_final_bundles]
        raise FileExistsError(
            "Refusing to overwrite Stage 7.5 outputs or final bundles: " + ", ".join(found)
        )
    final_model_path: Path | None = None
    data_hash_before = sha256(data_path)
    prior_report_paths = [p for p in (ROOT / "reports").rglob("*")
                          if p.is_file() and p.resolve() not in {x.resolve() for x in output_paths}]
    prior_report_hashes = {p: sha256(p) for p in prior_report_paths}
    prior_model_paths = list((ROOT / "models").glob("*.joblib"))
    prior_model_hashes = {p: sha256(p) for p in prior_model_paths}

    baseline_path = ROOT / "reports" / "model_comparison.csv"
    baseline_cv_path = ROOT / "reports" / "cross_validation_results.csv"
    tuning_path = ROOT / "reports" / "hyperparameter_tuning_results.csv"
    baseline_test = pd.read_csv(baseline_path).set_index("model")
    baseline_cv = pd.read_csv(baseline_cv_path).set_index("model")
    prior_tuning = pd.read_csv(tuning_path).set_index("model")

    data = pd.read_csv(data_path)
    if TARGET_COLUMN not in data or not set(FEATURES).issubset(data.columns):
        raise ValueError("Dataset does not contain the established target/features.")
    if data[TARGET_COLUMN].isna().any() or not set(data[TARGET_COLUMN].unique()).issubset({0, 1, 2, 3, 4}):
        raise ValueError("Original target is missing or has unexpected values.")
    y_all = (data[TARGET_COLUMN] >= 1).astype("int64").rename("binary_target")
    X_all = data.loc[:, FEATURES].copy()
    if TARGET_COLUMN in X_all or "binary_target" in X_all:
        raise AssertionError("Target leakage detected in input features.")

    # Same deterministic row membership as the earlier split; holdout remains indices only.
    train_indices, test_indices = train_test_split(
        data.index.to_numpy(), test_size=0.20, stratify=y_all, random_state=RANDOM_STATE
    )
    if len(train_indices) != 242 or len(test_indices) != 61 or set(train_indices) & set(test_indices):
        raise AssertionError("The expected disjoint 242/61 split was not recreated.")
    train_index_set, test_index_set = set(train_indices.tolist()), set(test_indices.tolist())
    X_train, y_train = X_all.loc[train_indices], y_all.loc[train_indices]
    if set(X_train.columns) != set(FEATURES):
        raise AssertionError("Unexpected model feature set.")

    specs = {name: (estimator, params) for name, _stem, estimator, params in _model_specs()}
    if set(specs) != set(MODEL_ORDER) or set(PARAMETER_GRIDS) != set(MODEL_ORDER):
        raise AssertionError("Existing model families or Stage 7.2 grids changed.")
    outer = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    outer_splits = list(outer.split(X_train, y_train))
    repeated_splits = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                                           random_state=RANDOM_STATE).split(X_train, y_train))
    if len(outer_splits) != 5 or any(not np.array_equal(a, b) for pair, repeat in zip(outer_splits, repeated_splits) for a, b in zip(pair, repeat)):
        raise AssertionError("Five-fold outer split reproducibility check failed.")

    nested_rows: list[dict[str, Any]] = []
    for model_name in MODEL_ORDER:
        base_estimator, _baseline_parameters = specs[model_name]
        grid = PARAMETER_GRIDS[model_name]
        expected_candidates = len(list(ParameterGrid(grid)))
        for fold, (fit_pos, valid_pos) in enumerate(outer_splits, start=1):
            X_fit, y_fit = X_train.iloc[fit_pos], y_train.iloc[fit_pos]
            X_valid, y_valid = X_train.iloc[valid_pos], y_train.iloc[valid_pos]
            fit_ids, valid_ids = set(X_fit.index), set(X_valid.index)
            if not fit_ids.issubset(train_index_set) or not valid_ids.issubset(train_index_set):
                raise AssertionError("Nested CV included a record outside the training partition.")
            if fit_ids & valid_ids or (fit_ids | valid_ids) & test_index_set:
                raise AssertionError("Fold overlap or test record contamination detected.")
            inner = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
            inner_splits = list(inner.split(X_fit, y_fit))
            if len(inner_splits) != N_SPLITS:
                raise AssertionError("Inner CV did not create exactly five folds.")
            for inner_fit, inner_valid in inner_splits:
                inner_fit_ids = set(X_fit.iloc[inner_fit].index)
                inner_valid_ids = set(X_fit.iloc[inner_valid].index)
                if inner_fit_ids & inner_valid_ids or not (inner_fit_ids | inner_valid_ids).issubset(fit_ids):
                    raise AssertionError("Inner split escaped its outer training fold.")
                if inner_valid_ids & valid_ids or inner_fit_ids & valid_ids:
                    raise AssertionError("Outer validation rows entered inner CV.")

            search = _grid_search(base_estimator, grid, X_fit, y_fit, inner)
            search.fit(X_fit, y_fit)
            cv_result = search.cv_results_
            if len(cv_result["params"]) != expected_candidates:
                raise AssertionError(f"{model_name} candidate grid size mismatch.")
            f1s = np.asarray(cv_result["mean_test_f1"], dtype=float)
            aucs = np.asarray(cv_result["mean_test_roc_auc"], dtype=float)
            best_idx = max(range(len(f1s)), key=lambda i: (f1s[i], aucs[i]))
            best_params = cv_result["params"][best_idx]

            fitted = make_pipeline(base_estimator)
            fitted.set_params(**best_params)
            fitted.fit(X_fit, y_fit)
            check_is_fitted(fitted.named_steps["preprocessor"])
            check_is_fitted(fitted.named_steps["classifier"])
            scaler = fitted.named_steps["preprocessor"].named_transformers_["numeric"].named_steps["scaler"]
            if int(scaler.n_samples_seen_) != len(X_fit):
                raise AssertionError("Outer preprocessor was not fitted on this fold's training rows only.")
            class_one_col = int(np.flatnonzero(fitted.named_steps["classifier"].classes_ == 1)[0])
            proba = fitted.predict_proba(X_valid)[:, class_one_col]
            metrics, cm = metric_values(y_valid.to_numpy(), proba)
            nested_rows.append({
                "model": model_name, "outer_fold": fold,
                **{f"{metric}": metrics[metric] for metric in METRICS},
                "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
                "outer_train_rows": len(X_fit), "outer_validation_rows": len(X_valid),
                "inner_folds": N_SPLITS, "inner_random_state": RANDOM_STATE,
                "inner_best_f1_mean": float(f1s[best_idx]),
                "inner_best_roc_auc_mean": float(aucs[best_idx]),
                "best_parameters": json.dumps(best_params, sort_keys=True),
                "preprocessing_fit_rows": int(scaler.n_samples_seen_),
                "test_records_used": 0,
            })

    nested = pd.DataFrame(nested_rows)
    if len(nested) != 15 or not (nested.groupby("model").size() == N_SPLITS).all():
        raise AssertionError("Expected five outer-fold results for each of three models.")
    if not set(METRICS).issubset(nested.columns) or nested[list(METRICS)].isna().any().any():
        raise AssertionError("Each model must have all five finite outer metrics.")
    nested.to_csv(NESTED_PATH, index=False, float_format="%.8f")

    aggregate: dict[str, dict[str, tuple[float, float]]] = {}
    for name in MODEL_ORDER:
        subset = nested.loc[nested.model == name]
        aggregate[name] = {metric: (float(subset[metric].mean()), float(subset[metric].std(ddof=1)))
                           for metric in METRICS}
    # Research objective: F1 first, then ROC-AUC, then recall. Accuracy is not
    # used as the primary selection criterion.
    selected_name = max(MODEL_ORDER, key=lambda n: (
        aggregate[n]["f1"][0], aggregate[n]["roc_auc"][0], aggregate[n]["recall"][0]
    ))
    selected_estimator = specs[selected_name][0]

    # Final hyperparameter selection still uses training records only.
    final_inner = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    final_search = _grid_search(selected_estimator, PARAMETER_GRIDS[selected_name],
                                X_train, y_train, final_inner)
    final_search.fit(X_train, y_train)
    final_f1 = np.asarray(final_search.cv_results_["mean_test_f1"], dtype=float)
    final_auc = np.asarray(final_search.cv_results_["mean_test_roc_auc"], dtype=float)
    final_best_idx = max(range(len(final_f1)), key=lambda i: (final_f1[i], final_auc[i]))
    final_params = final_search.cv_results_["params"][final_best_idx]
    final_pipeline = make_pipeline(selected_estimator)
    final_pipeline.set_params(**final_params)
    final_pipeline.fit(X_train, y_train)
    check_is_fitted(final_pipeline.named_steps["preprocessor"])
    final_scaler = final_pipeline.named_steps["preprocessor"].named_transformers_["numeric"].named_steps["scaler"]
    if int(final_scaler.n_samples_seen_) != 242:
        raise AssertionError("Final preprocessing was not fitted on all 242 training records.")

    # First and only use of holdout feature values/labels: one probability call.
    X_test = X_all.loc[test_indices]
    y_test = y_all.loc[test_indices]
    if len(X_test) != 61 or len(y_test) != 61 or set(X_test.index) & train_index_set:
        raise AssertionError("The final holdout does not match the reserved 61 rows.")
    class_one_col = int(np.flatnonzero(final_pipeline.named_steps["classifier"].classes_ == 1)[0])
    test_probabilities = final_pipeline.predict_proba(X_test)[:, class_one_col]
    final_metrics, final_cm = metric_values(y_test.to_numpy(), test_probabilities)
    final_row: dict[str, Any] = {
        "evaluation": "Final nested-CV-selected model", "model": selected_name,
        "source": "Single evaluation after training-only nested CV and final training-only parameter search",
        "test_rows": len(y_test), "parameters": json.dumps(final_params, sort_keys=True),
        **final_metrics, "tn": int(final_cm[0, 0]), "fp": int(final_cm[0, 1]),
        "fn": int(final_cm[1, 0]), "tp": int(final_cm[1, 1]),
    }
    lr_baseline = baseline_test.loc["Logistic Regression"]
    baseline_row: dict[str, Any] = {
        "evaluation": "Original baseline holdout result", "model": "Logistic Regression",
        "source": "Previously recorded reports/model_comparison.csv; not recomputed",
        "test_rows": 61, "parameters": "Original baseline configuration",
        "accuracy": float(lr_baseline["accuracy"]), "precision": float(lr_baseline["precision"]),
        "recall": float(lr_baseline["recall"]), "f1": float(lr_baseline["f1_score"]),
        "roc_auc": float(lr_baseline["roc_auc"]), "tn": int(lr_baseline["tn"]),
        "fp": int(lr_baseline["fp"]), "fn": int(lr_baseline["fn"]), "tp": int(lr_baseline["tp"]),
    }
    comparison = pd.DataFrame([baseline_row, final_row])
    for metric in METRICS:
        comparison[f"delta_vs_baseline_{metric}"] = np.nan
    for metric in METRICS:
        comparison.loc[comparison.evaluation == "Final nested-CV-selected model",
                       f"delta_vs_baseline_{metric}"] = final_metrics[metric] - float(lr_baseline[metric if metric != "f1" else "f1_score"])
    comparison.to_csv(TEST_PATH, index=False, float_format="%.8f")

    final_model_path = ROOT / "models" / f"final_research_{selected_name.lower().replace(' ', '_')}.joblib"
    if final_model_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing final model bundle: {final_model_path.name}")
    bundle = {
        "pipeline": final_pipeline, "model_name": selected_name,
        "best_parameters": final_params, "raw_feature_columns": FEATURES,
        "original_target_column": TARGET_COLUMN,
        "target_mapping": {"0": 0, "1,2,3,4": 1},
        "training_rows": 242, "split_random_state": RANDOM_STATE,
        "selection": "Nested 5x5 stratified CV on training partition; mean outer F1, then ROC-AUC, then recall.",
    }
    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, final_model_path)
    loaded_bundle = joblib.load(final_model_path)
    if loaded_bundle["model_name"] != selected_name:
        raise AssertionError("Saved final model bundle failed to load correctly.")
    check_is_fitted(loaded_bundle["pipeline"].named_steps["classifier"])

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    means = [aggregate[n]["f1"][0] for n in MODEL_ORDER]
    errors = [aggregate[n]["f1"][1] for n in MODEL_ORDER]
    ax.bar(MODEL_ORDER, means, yerr=errors, capsize=5, color=["#4c78a8", "#f58518", "#54a24b"])
    ax.set_ylim(0, 1); ax.set_ylabel("Outer-fold F1 (mean ± SD)")
    ax.set_title("Nested cross-validation: training-only model comparison")
    fig.tight_layout(); fig.savefig(output_paths[3], dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(final_cm, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Predicted 0", "Predicted 1"],
           yticklabels=["Actual 0", "Actual 1"], title=f"Final holdout confusion matrix\n{selected_name}")
    for (i, j), value in np.ndenumerate(final_cm):
        ax.text(j, i, str(value), ha="center", va="center", color="black")
    fig.tight_layout(); fig.savefig(output_paths[4], dpi=160); plt.close(fig)
    metric_labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(metric_keys)); width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width/2, [baseline_row["f1" if k == "f1" else k] for k in metric_keys], width, label="Original LR baseline")
    ax.bar(x + width/2, [final_metrics[k] for k in metric_keys], width, label=f"Final {selected_name}")
    ax.set_xticks(x, metric_labels); ax.set_ylim(0, 1); ax.set_ylabel("Score")
    ax.set_title("Previously recorded baseline vs final holdout result"); ax.legend()
    fig.tight_layout(); fig.savefig(output_paths[5], dpi=160); plt.close(fig)

    def fmt(name: str, metric: str) -> str:
        mean, std = aggregate[name][metric]
        return f"{mean:.3f} ± {std:.3f}"

    summary: list[str] = [
        "MediExplain - Stage 7.5: Final Research Evaluation",
        "=" * 56,
        "Scope: exploratory research evaluation of a small historical UCI Cleveland heart disease dataset.",
        "Target mapping unchanged: original num=0 -> class 0; num=1,2,3,4 -> class 1. Original num was not an input.",
        "",
        "METHOD AND TEST-SEPARATION CHECKS",
        f"Dataset: {data_path.relative_to(ROOT).as_posix()}; {len(data)} rows x {len(data.columns)} columns.",
        "Recreated original 80:20 stratified split with random_state=42: 242 training records and 61 reserved test records.",
        "Nested CV: outer StratifiedKFold(5, shuffle=True, random_state=42); inner StratifiedKFold(5, shuffle=True, random_state=42).",
        "For every outer fold and candidate, the complete preprocessing+model Pipeline was passed to GridSearchCV. Each inner fit got a cloned, fresh pipeline; outer validation records were used only for that outer-fold score.",
        "Only the 242 training records entered nested CV or parameter selection. The original 61 test records were held as indices and not selected into feature/target frames until all training-only selection and final fitting finished.",
        "Nested CV primary metric: class-1 F1. Inner ROC-AUC breaks exact F1 ties. Final model family chosen by mean outer F1, then mean outer ROC-AUC, then mean outer recall.",
        "Each outer result comes from a model refitted on that outer fold's training rows after inner selection. Final parameter search uses all 242 training rows with the same Stage 7.2 grid, then the selected pipeline is fit once on those 242 rows.",
        "Final holdout was evaluated once through one predict_proba call after all choices. The baseline values below are read from the earlier report and were not recomputed.",
        "",
        "NESTED CROSS-VALIDATION RESULTS (training partition only)",
        "Metric values are mean ± sample standard deviation across five outer folds. SD describes fold-to-fold variation; it is not a confidence interval.",
        "Model                  Accuracy       Precision      Recall         F1             ROC-AUC",
    ]
    for name in MODEL_ORDER:
        summary.append(f"{name:<22} {fmt(name,'accuracy'):<14} {fmt(name,'precision'):<14} {fmt(name,'recall'):<14} {fmt(name,'f1'):<14} {fmt(name,'roc_auc')}")
    summary += ["", "Parameter grids (same Stage 7.2 candidates):"]
    for name in MODEL_ORDER:
        summary.append(f"  {name}: {json.dumps(PARAMETER_GRIDS[name], sort_keys=True)} ({len(list(ParameterGrid(PARAMETER_GRIDS[name])))} combinations)")
    summary += [
        "",
        f"Training-only model-family selection: {selected_name}.",
        "Selection rule was fixed from the research objective: maximize mean outer-fold F1 to balance positive-case recall and precision; use ROC-AUC, then recall, only as tie-breakers. Accuracy alone did not decide selection.",
        f"Final training-only search chose parameters: {json.dumps(final_params, sort_keys=True)}; its five-fold mean F1={final_f1[final_best_idx]:.4f}, ROC-AUC={final_auc[final_best_idx]:.4f} (selection estimates, not final test scores).",
        "",
        "FINAL HOLDOUT EVALUATION (61 original test records; evaluated once)",
        f"Selected model: {selected_name}; threshold=0.50; confusion matrix [[TN, FP], [FN, TP]] = {final_cm.tolist()}.",
        f"Accuracy={final_metrics['accuracy']:.4f}; Precision={final_metrics['precision']:.4f}; Recall={final_metrics['recall']:.4f}; F1={final_metrics['f1']:.4f}; ROC-AUC={final_metrics['roc_auc']:.4f}.",
        f"Original baseline Logistic Regression (previously recorded): Accuracy={baseline_row['accuracy']:.4f}; Precision={baseline_row['precision']:.4f}; Recall={baseline_row['recall']:.4f}; F1={baseline_row['f1']:.4f}; ROC-AUC={baseline_row['roc_auc']:.4f}; confusion=[[{baseline_row['tn']},{baseline_row['fp']}],[{baseline_row['fn']},{baseline_row['tp']}]].",
        "Baseline comparison is descriptive: it compares this one final holdout run with the stored original baseline result on the same split. It is not an independent test of model superiority.",
        "",
        "WHY NESTED CV AND THE FINAL TEST ARE DIFFERENT",
        "Nested CV uses only training records. Its inner folds choose parameters and outer folds estimate how that selection process performs on unseen portions of the training partition. The final 61-row holdout is separate and is used once only after model-family and parameter choices are complete. Nested CV is an internal validation estimate; the holdout is one final estimate on this particular split. Neither provides external or clinical validation.",
        "",
        "CONSOLIDATED FINDINGS FROM EARLIER STAGES",
        "EDA: 303 rows x 14 columns; original num counts 0=164, 1=55, 2=36, 3=35, 4=13 (binary 0=164, 1=139). Missing values: ca=4, thal=2; no exact duplicate rows. Cholesterol spans 126-564 mg/dl, with high values flagged for review, not assumed to be errors.",
        "Preprocessing: 13 inputs, 28 transformed features; numeric age, trestbps, chol, thalach, oldpeak use median imputation and scaling; sex, cp, fbs, restecg, exang, slope, ca, thal use most-frequent imputation and one-hot encoding. Original num is excluded.",
        "Baseline holdout comparison: Logistic Regression accuracy .885, precision .839, recall .929, F1 .881, ROC-AUC .966; Decision Tree .738/.676/.821/.742/.744; Random Forest .852/.806/.893/.847/.943. Logistic Regression was selected originally using recall first, with F1 and ROC-AUC tie-breakers.",
        "Baseline five-fold CV means (accuracy/precision/recall/F1/ROC-AUC): Logistic Regression .847/.877/.783/.825/.902; Decision Tree .698/.678/.684/.677/.697; Random Forest .814/.813/.774/.790/.893. These earlier scores are estimates from the prior non-nested CV procedure.",
        "Stage 7.2 tuning: selected inner-CV F1/AUC were Logistic Regression .8365/.9025 (class_weight balanced), Decision Tree .7591/.8416 (depth 3, leaf 5, balanced), Random Forest .7948/.8972 (100 trees, no depth cap, leaf 1). Nested CV provides a less selection-biased estimate than selecting and scoring on the same CV layer.",
        "Explainability: prior SHAP summary ranked major-vessel code 0, asymptomatic chest-pain indicator, and reversible thal indicator highly; LIME showed local example-specific supporting/opposing features. Explanations reflect fitted model behavior, not causes.",
        "Explainability stability: repeated training-only CV mean pairwise Spearman rank correlation .991 (SD .002), mean top-five overlap 4.2/5 (Jaccard .733); top three were stable in those repetitions. Stability does not establish explanation correctness.",
        "Fairness exploration: UCI encoding is female=0, male=1. Training OOF female group n=77 (18 positive/59 negative): accuracy .909, precision .923, recall .667, FPR .017, F1 .774, positive prediction rate .169. Male n=165 (93 positive/72 negative): .818, .862, .806, .167, .833, .527. Absolute gaps (female vs male): accuracy .091, precision .061, recall .140, FPR .150, F1 .059, positive prediction rate .358. Female positive support was small, so estimates are unstable. These metrics alone do not label a model fair/unfair.",
        "",
        "LIMITATIONS AND INTERPRETATION",
        "This is a small, historical Cleveland dataset with limited features and sample size. Validation consists of internal folds and one holdout test set only; no external cohort or clinical validation was performed.",
        "Subgroup fairness results are exploratory because group/class counts are small. SHAP and LIME describe model behavior, not medical causation. Correlation and feature attribution do not show cause. Original target values 1-4 are treated as presence only, not as increasing severity.",
        "The scores are not clinical performance claims. This prototype is not a clinically validated diagnostic system and must not be used for diagnosis or treatment decisions.",
        "",
        "VALIDATION",
        "  242/61 original stratified split and random_state=42: PASS.",
        "  All nested outer and inner splits restricted to the 242 training records; holdout indices excluded: PASS.",
        "  Fresh Pipeline preprocessing in every search fit; fold scaler fit-row counts checked: PASS.",
        "  Five outer folds x three model families; five required metrics for every fold: PASS.",
        "  Final parameter selection and pipeline fit used training records only: PASS.",
        "  Final test prediction/evaluation executed once: PASS (single predict_proba call).",
        f"  Saved separate final model and loaded it successfully: PASS ({final_model_path.relative_to(ROOT).as_posix()}).",
        f"  Source dataset unchanged (SHA-256): {'PASS' if sha256(data_path) == data_hash_before else 'FAIL'}.",
        f"  Existing reports unchanged ({len(prior_report_hashes)} files): {'PASS' if all(sha256(p)==h for p,h in prior_report_hashes.items()) else 'FAIL'}.",
        f"  Existing model bundles unchanged ({len(prior_model_hashes)} files): {'PASS' if all(sha256(p)==h for p,h in prior_model_hashes.items()) else 'FAIL'}.",
        "  Repeated fixed-seed outer split membership: PASS; model and splitter seeds fixed at 42.",
        "",
        "Files: reports/nested_cv_results.csv; reports/final_test_evaluation.csv; reports/final_research_summary.txt; reports/figures/nested_cv_model_performance.png; reports/figures/final_test_confusion_matrix.png; reports/figures/final_test_baseline_comparison.png.",
    ]
    if sha256(data_path) != data_hash_before:
        raise AssertionError("Source dataset changed.")
    if any(sha256(p) != h for p, h in prior_report_hashes.items()):
        raise AssertionError("An earlier report or figure changed.")
    if any(sha256(p) != h for p, h in prior_model_hashes.items()):
        raise AssertionError("An existing model bundle changed.")
    SUMMARY_PATH.write_text("\n".join(summary) + "\n", encoding="utf-8")
    return {"selected_model": selected_name, "nested": nested, "aggregate": aggregate,
            "final_metrics": final_metrics, "confusion_matrix": final_cm,
            "final_model_path": final_model_path, "summary_path": SUMMARY_PATH}


def main() -> None:
    result = run_final_evaluation()
    print(f"Selected model: {result['selected_model']}")
    print("Nested CV (mean ± SD):")
    for model in MODEL_ORDER:
        print(model, {m: tuple(round(x, 4) for x in result['aggregate'][model][m]) for m in METRICS})
    print("Final holdout:", result["final_metrics"])
    print("Confusion matrix:", result["confusion_matrix"].tolist())
    print("Saved model:", result["final_model_path"])
    print("Summary:", result["summary_path"])


if __name__ == "__main__":
    main()
