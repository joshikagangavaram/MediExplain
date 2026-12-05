"""Out-of-fold sex subgroup metrics for MediExplain's baseline Logistic Regression."""
from __future__ import annotations

import hashlib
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import DEFAULT_DATA_PATH, FEATURES, TARGET_COLUMN, build_preprocessor  # noqa: E402

DATA_PATH = DEFAULT_DATA_PATH
MODEL_PATH = ROOT / "models" / "logistic_regression.joblib"
RESULTS_PATH = ROOT / "reports" / "fairness_analysis_results.csv"
SUMMARY_PATH = ROOT / "reports" / "fairness_analysis_summary.txt"
FIGURES_DIR = ROOT / "reports" / "figures"
FIGURE_NAMES = ["fairness_subgroup_metrics.png", "fairness_confusion_matrices.png"]
RANDOM_STATE = 42
N_SPLITS = 5
SMALL_SUPPORT_WARNING = 30
SEX_GROUPS = {0: "Female", 1: "Male"}
METRIC_COLUMNS = [
    "accuracy", "precision", "recall_tpr", "false_positive_rate",
    "f1_score", "positive_prediction_rate",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _protected_hashes() -> dict[Path, str]:
    allowed = {RESULTS_PATH.resolve(), SUMMARY_PATH.resolve()}
    allowed.update((FIGURES_DIR / name).resolve() for name in FIGURE_NAMES)
    protected: dict[Path, str] = {}
    for path in (ROOT / "reports").rglob("*"):
        if path.is_file() and path.resolve() not in allowed:
            protected[path] = _sha256(path)
    for path in (ROOT / "models").glob("*.joblib"):
        if path.is_file():
            protected[path] = _sha256(path)
    return protected


def _oof_predict(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    template: Any,
    training_index_set: set[int],
    original_test_index_set: set[int],
) -> dict[str, Any]:
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(splitter.split(X_train, y_train))
    if len(splits) != N_SPLITS:
        raise AssertionError(f"Expected exactly {N_SPLITS} folds.")

    predictions = np.full(len(X_train), -1, dtype=int)
    fold_counts = np.zeros(len(X_train), dtype=int)
    records: list[dict[str, int]] = []
    preprocessors: list[Any] = []
    for fold_number, (fit_positions, validation_positions) in enumerate(splits, start=1):
        fit_indices = set(X_train.iloc[fit_positions].index.tolist())
        validation_indices = set(X_train.iloc[validation_positions].index.tolist())
        if not fit_indices.issubset(training_index_set) or not validation_indices.issubset(training_index_set):
            raise AssertionError(f"Fold {fold_number} contains a row outside the training partition.")
        if fit_indices & validation_indices:
            raise AssertionError(f"Fold {fold_number} fit and validation rows overlap.")
        if fit_indices & original_test_index_set or validation_indices & original_test_index_set:
            raise AssertionError(f"Fold {fold_number} includes an original holdout test record.")

        X_fit = X_train.iloc[fit_positions]
        y_fit = y_train.iloc[fit_positions]
        X_valid = X_train.iloc[validation_positions]
        preprocessor = build_preprocessor()
        if hasattr(preprocessor, "transformers_"):
            raise AssertionError("A fold preprocessor was unexpectedly fitted before this fold.")
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", clone(template)),
        ])
        pipeline.fit(X_fit, y_fit)
        preprocessor = pipeline.named_steps["preprocessor"]
        check_is_fitted(preprocessor, attributes=["transformers_"])
        scaler = preprocessor.named_transformers_["numeric"].named_steps["scaler"]
        check_is_fitted(scaler, attributes=["mean_", "scale_", "n_samples_seen_"])
        if not np.all(np.asarray(scaler.n_samples_seen_) == len(X_fit)):
            raise AssertionError(f"Fold {fold_number} preprocessing fit count does not match its training rows.")
        cat_pipeline = preprocessor.named_transformers_["categorical"]
        check_is_fitted(cat_pipeline.named_steps["imputer"], attributes=["statistics_"])
        check_is_fitted(cat_pipeline.named_steps["onehot"], attributes=["categories_"])
        preprocessors.append(preprocessor)

        classifier = pipeline.named_steps["classifier"]
        if list(classifier.classes_) != [0, 1]:
            raise AssertionError(f"Fold {fold_number} model class order is not [0, 1].")
        predictions[validation_positions] = pipeline.predict(X_valid)
        fold_counts[validation_positions] += 1
        records.append({"fold": fold_number, "fit_rows": len(fit_positions), "validation_rows": len(validation_positions)})

    if len({id(preprocessor) for preprocessor in preprocessors}) != N_SPLITS:
        raise AssertionError("Each fold must use an independent fitted preprocessor.")
    if not np.all(fold_counts == 1) or np.any(predictions < 0):
        raise AssertionError("OOF predictions must cover each training row exactly once.")
    return {"predictions": predictions, "folds": records, "preprocessor_count": len(preprocessors), "fold_counts": fold_counts}


def _group_metrics(y_true: np.ndarray, y_pred: np.ndarray, sex_codes: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for code, label in SEX_GROUPS.items():
        mask = sex_codes == code
        truth = y_true[mask]
        predicted = y_pred[mask]
        if len(truth) == 0:
            raise AssertionError(f"No OOF rows available for documented group {label}.")
        matrix = confusion_matrix(truth, predicted, labels=[0, 1])
        tn, fp, fn, tp = (int(v) for v in matrix.ravel())
        actual_positive = int((truth == 1).sum())
        actual_negative = int((truth == 0).sum())
        predicted_positive = int((predicted == 1).sum())
        rows.append({
            "group_code": code,
            "group": label,
            "n_records": int(len(truth)),
            "actual_positive": actual_positive,
            "actual_negative": actual_negative,
            "predicted_positive": predicted_positive,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": float(accuracy_score(truth, predicted)),
            "precision": float(precision_score(truth, predicted, pos_label=1, zero_division=0)),
            "recall_tpr": float(recall_score(truth, predicted, pos_label=1, zero_division=0)),
            "false_positive_rate": float(fp / actual_negative) if actual_negative else float("nan"),
            "f1_score": float(f1_score(truth, predicted, pos_label=1, zero_division=0)),
            "positive_prediction_rate": float(predicted_positive / len(truth)),
        })
    return rows


def run_fairness_analysis(
    data_path: str | Path = DATA_PATH,
    model_path: str | Path = MODEL_PATH,
    results_path: str | Path = RESULTS_PATH,
    summary_path: str | Path = SUMMARY_PATH,
) -> dict[str, Any]:
    data_path = Path(data_path).resolve()
    model_path = Path(model_path).resolve()
    results_path = Path(results_path).resolve()
    summary_path = Path(summary_path).resolve()
    protected_hashes = _protected_hashes()
    data_hash_before = _sha256(data_path)
    model_hash_before = _sha256(model_path)

    bundle = joblib.load(model_path)
    expected_bundle_keys = {"model", "model_name", "raw_feature_columns"}
    if not isinstance(bundle, dict) or not expected_bundle_keys.issubset(bundle):
        raise TypeError("Saved Logistic Regression bundle structure is unexpected.")
    template = bundle["model"]
    if bundle["model_name"] != "Logistic Regression" or template.__class__.__name__ != "LogisticRegression":
        raise TypeError("Fairness analysis requires the saved baseline Logistic Regression configuration.")
    if list(template.classes_) != [0, 1] or list(bundle["raw_feature_columns"]) != FEATURES:
        raise AssertionError("Saved model class order or feature list differs from the established setup.")

    data = pd.read_csv(data_path)
    if TARGET_COLUMN not in data or "sex" not in data or not set(FEATURES).issubset(data.columns):
        raise ValueError("The CSV is missing expected feature or target columns.")
    if data["sex"].isna().any() or not set(data["sex"].unique()).issubset(set(SEX_GROUPS)):
        raise ValueError(f"Unexpected/missing sex codes: {sorted(data['sex'].dropna().unique().tolist())}")
    if data[TARGET_COLUMN].isna().any() or not set(data[TARGET_COLUMN].unique()).issubset({0, 1, 2, 3, 4}):
        raise ValueError("Original target values are missing or outside the expected 0-4 range.")

    target = (data[TARGET_COLUMN] >= 1).astype("int64").rename("binary_target")
    # Recreate the existing row split. Only training features, labels, and sex
    # are selected below; test rows are retained as IDs for exclusion checks.
    training_indices, original_test_indices = train_test_split(
        data.index.to_numpy(), test_size=0.20, stratify=target, random_state=RANDOM_STATE
    )
    training_index_set = set(training_indices.tolist())
    test_index_set = set(original_test_indices.tolist())
    if len(training_indices) != 242 or len(original_test_indices) != 61 or training_index_set & test_index_set:
        raise AssertionError("Could not recreate the existing disjoint 242/61 split.")
    X_train = data.loc[training_indices, FEATURES].copy()
    y_train = target.loc[training_indices]
    sex_train = data.loc[training_indices, "sex"].to_numpy(dtype=int)
    if "sex" not in X_train.columns or TARGET_COLUMN in X_train.columns or "binary_target" in X_train.columns:
        raise AssertionError("Expected sex as a feature and no target columns in model inputs.")

    # Independent rerun validates repeatability of splits, fold fitting and OOF predictions.
    first_run = _oof_predict(X_train, y_train, template, training_index_set, test_index_set)
    second_run = _oof_predict(X_train, y_train, template, training_index_set, test_index_set)
    if not np.array_equal(first_run["predictions"], second_run["predictions"]):
        raise AssertionError("OOF predictions did not reproduce on an independent run.")
    if first_run["folds"] != second_run["folds"]:
        raise AssertionError("Fold sizes/order did not reproduce.")

    group_rows = _group_metrics(y_train.to_numpy(), first_run["predictions"], sex_train)
    if set(row["group_code"] for row in group_rows) != set(SEX_GROUPS):
        raise AssertionError("Metrics were not produced for both documented sex groups.")
    group_by_code = {int(row["group_code"]): row for row in group_rows}
    difference_row: dict[str, Any] = {
        "group_code": np.nan,
        "group": "Absolute difference (Female vs Male)",
        "n_records": np.nan,
        "actual_positive": np.nan,
        "actual_negative": np.nan,
        "predicted_positive": np.nan,
        "tn": np.nan, "fp": np.nan, "fn": np.nan, "tp": np.nan,
    }
    for metric in METRIC_COLUMNS:
        difference_row[metric] = abs(group_by_code[0][metric] - group_by_code[1][metric])
    result_rows = group_rows + [difference_row]
    results = pd.DataFrame(result_rows)

    # Small denominators make rates especially sensitive to a few OOF records.
    warnings: list[str] = []
    for row in group_rows:
        label = row["group"]
        if row["n_records"] < SMALL_SUPPORT_WARNING:
            warnings.append(f"{label}: group size {row['n_records']} is below {SMALL_SUPPORT_WARNING}.")
        if row["actual_positive"] < SMALL_SUPPORT_WARNING:
            warnings.append(f"{label}: recall/TPR has only {row['actual_positive']} actual positive records (<{SMALL_SUPPORT_WARNING}).")
        if row["actual_negative"] < SMALL_SUPPORT_WARNING:
            warnings.append(f"{label}: false-positive rate has only {row['actual_negative']} actual negative records (<{SMALL_SUPPORT_WARNING}).")
        if row["predicted_positive"] < SMALL_SUPPORT_WARNING:
            warnings.append(f"{label}: precision has only {row['predicted_positive']} predicted positive records (<{SMALL_SUPPORT_WARNING}).")

    results_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False, float_format="%.6f")

    metric_labels = ["Accuracy", "Precision", "Recall / TPR", "False positive rate", "F1-score", "Positive prediction rate"]
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(METRIC_COLUMNS))
    width = 0.36
    for offset, row in zip([-width / 2, width / 2], group_rows):
        vals = [row[key] for key in METRIC_COLUMNS]
        ax.bar(x + offset, vals, width, label=f"{row['group']} (n={row['n_records']})")
    ax.set_xticks(x, metric_labels, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Out-of-fold metric")
    ax.set_title("Training-partition OOF metrics by documented sex group")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    metrics_plot = FIGURES_DIR / FIGURE_NAMES[0]
    fig.savefig(metrics_plot, dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, row in zip(axes, group_rows):
        matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        im = ax.imshow(matrix, cmap="Blues", vmin=0)
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["Actual 0", "Actual 1"])
        ax.set_title(f"{row['group']} (n={row['n_records']})")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, str(value), ha="center", va="center", color="black")
    fig.colorbar(im, ax=axes.ravel().tolist(), label="OOF record count", shrink=0.85)
    fig.suptitle("Out-of-fold confusion matrices")
    fig.subplots_adjust(top=0.82, wspace=0.35)
    confusion_plot = FIGURES_DIR / FIGURE_NAMES[1]
    fig.savefig(confusion_plot, dpi=160, bbox_inches="tight")
    plt.close(fig)

    def fmt(value: Any) -> str:
        return "NA" if pd.isna(value) else f"{value:.3f}"

    group_lines: list[str] = []
    for row in group_rows:
        group_lines.extend([
            f"  {row['group']} (sex={row['group_code']}): n={row['n_records']}; actual positive={row['actual_positive']}; actual negative={row['actual_negative']}; predicted positive={row['predicted_positive']}.",
            f"    Accuracy={row['accuracy']:.3f}; precision={row['precision']:.3f}; recall/TPR={row['recall_tpr']:.3f}; FPR={row['false_positive_rate']:.3f}; F1={row['f1_score']:.3f}; positive prediction rate={row['positive_prediction_rate']:.3f}.",
            f"    Confusion matrix [[TN, FP], [FN, TP]] = [[{row['tn']}, {row['fp']}], [{row['fn']}, {row['tp']}]].",
        ])
    diff_lines = [f"  Absolute {metric.replace('_', ' ')} difference: {difference_row[metric]:.3f}." for metric in METRIC_COLUMNS]
    lines = [
        "MediExplain - Stage 7.4: Fairness and Subgroup Performance Analysis",
        "=" * 68,
        f"Dataset: {data_path.relative_to(ROOT).as_posix() if data_path.is_relative_to(ROOT) else data_path.name}",
        "Sex code verification: UCI Heart Disease dataset documentation specifies sex=0 as female and sex=1 as male (see UCI variable information: https://archive.ics.uci.edu/dataset/45/heart+disease).",
        "The dataset's sex variable is included as a model feature, matching the existing baseline preprocessing; subgrouping below uses the raw documented codes.",
        f"Original dataset shape: {len(data)} rows x {data.shape[1]} columns.",
        "Target definition unchanged: num=0 maps to class 0; num=1-4 maps to class 1.",
        "",
        "Methodology:",
        f"  Recreated the existing 80:20 stratified split with random_state={RANDOM_STATE}; only the 242-row training partition was selected for OOF analysis.",
        f"  Used StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={RANDOM_STATE}). Each training record received exactly one out-of-fold prediction.",
        "  A fresh Pipeline(build_preprocessor(), cloned saved baseline Logistic Regression) was fitted on each fold's fit rows. Each fold's validation rows were only predicted, never used to fit its imputer, scaler, encoder, or classifier.",
        "  The saved bundle supplied the existing baseline Logistic Regression configuration only; it was not fitted, overwritten, or used to generate these OOF predictions.",
        "  The original 61-row test partition was retained as row IDs for exclusion checks only; its features, labels, predictions, and metrics were not used in this analysis.",
        "  Metrics use class 1 as positive. FPR=FP/(FP+TN); positive prediction rate=predicted positives/group records.",
        "",
        "Out-of-fold subgroup results:",
        *group_lines,
        "",
        "Absolute differences between documented groups:",
        *diff_lines,
        "These differences describe this training-partition OOF sample; they are not pass/fail fairness thresholds.",
        "",
        f"Small-support warnings (descriptive threshold: fewer than {SMALL_SUPPORT_WARNING} records in the relevant denominator; not a fairness rule):",
        *(warnings if warnings else ["  No subgroup or metric denominator fell below the warning threshold; estimates can still be uncertain."]),
        "",
        "Interpretation and limitations:",
        "  Fairness cannot be declared from these metrics alone. It depends on context, the chosen fairness definition, data quality, measurement choices, and intended use.",
        "  Subgroup rates may be unstable when the number of positive, negative, or predicted-positive cases is small. No confidence intervals or significance tests are estimated here.",
        "  The model uses sex as an input feature; this is a descriptive analysis of its behavior, not a causal analysis or an explanation of biological differences.",
        "  These are internal OOF estimates on one small dataset, not external or clinical validation. The system is not clinically validated and is not a diagnostic tool.",
        "",
        "Validation checks:",
        "  Only 242-row training-partition OOF predictions used for subgroup metrics: PASS.",
        "  Five stratified folds; every training record predicted once out of fold: PASS.",
        "  No fold validation record used to fit its preprocessing or classifier: PASS (pipeline and scaler fit-row counts checked).",
        "  Original 61-row test partition excluded from model fitting and subgroup metrics: PASS.",
        "  OOF predictions reproduced by a second run with the same splits and seed: PASS.",
        "  Dataset, original split reports, saved model bundles, prior SHAP/LIME reports and prior results unchanged: PASS.",
        "",
        f"Results CSV: {results_path.relative_to(ROOT).as_posix() if results_path.is_relative_to(ROOT) else results_path}",
        f"Metric visualization: {metrics_plot.relative_to(ROOT).as_posix()}",
        f"Confusion matrix visualization: {confusion_plot.relative_to(ROOT).as_posix()}",
    ]
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if _sha256(data_path) != data_hash_before:
        raise AssertionError("Dataset changed during subgroup analysis.")
    if _sha256(model_path) != model_hash_before:
        raise AssertionError("Saved model bundle changed during subgroup analysis.")
    changed = [
        str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        for path, digest in protected_hashes.items()
        if not path.exists() or _sha256(path) != digest
    ]
    if changed:
        raise AssertionError(f"Existing reports or model bundles changed: {changed}")

    return {
        "groups": group_rows,
        "absolute_differences": {metric: difference_row[metric] for metric in METRIC_COLUMNS},
        "warnings": warnings,
        "folds": first_run["folds"],
        "results_path": results_path,
        "summary_path": summary_path,
    }


def main() -> None:
    result = run_fairness_analysis()
    print(f"Results: {result['results_path']}")
    print(f"Summary: {result['summary_path']}")
    for row in result["groups"]:
        print(
            f"{row['group']} (n={row['n_records']}, positives={row['actual_positive']}, negatives={row['actual_negative']}): "
            f"accuracy={row['accuracy']:.3f}, precision={row['precision']:.3f}, recall/TPR={row['recall_tpr']:.3f}, "
            f"FPR={row['false_positive_rate']:.3f}, F1={row['f1_score']:.3f}, positive rate={row['positive_prediction_rate']:.3f}, "
            f"TN/FP/FN/TP={row['tn']}/{row['fp']}/{row['fn']}/{row['tp']}"
        )
    print("Absolute differences:", {key: round(value, 3) for key, value in result["absolute_differences"].items()})
    print("Warnings:", result["warnings"] or "none")


if __name__ == "__main__":
    main()
