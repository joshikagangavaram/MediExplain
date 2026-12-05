"""Generate SHAP and LIME explanations from the saved MediExplain model.

The fitted Logistic Regression bundle and preprocessing transformer are loaded
as-is. No estimator or preprocessing step is fitted or tuned in this module.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "heart_disease.csv"
MODEL_PATH = ROOT / "models" / "logistic_regression.joblib"
SUMMARY_PATH = ROOT / "reports" / "explainability_summary.txt"
FIGURES_DIR = ROOT / "reports" / "figures"
RANDOM_STATE = 42

CATEGORY_LABELS = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic"},
    "fbs": {0: "At most 120 mg/dl", 1: "Above 120 mg/dl"},
    "restecg": {0: "Normal", 1: "ST-T abnormality", 2: "Probable/definite LV hypertrophy"},
    "exang": {0: "No exercise-induced angina", 1: "Exercise-induced angina"},
    "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "ca": {0: "0 vessels", 1: "1 vessel", 2: "2 vessels", 3: "3 vessels"},
    "thal": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
}
FEATURE_LABELS = {
    "age": "Age (years)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Cholesterol (mg/dl)",
    "thalach": "Maximum heart rate",
    "oldpeak": "ST depression (oldpeak)",
    "sex": "Sex",
    "cp": "Chest pain type",
    "fbs": "Fasting blood sugar",
    "restecg": "Resting ECG result",
    "exang": "Exercise-induced angina",
    "slope": "Peak exercise ST slope",
    "ca": "Major vessels on fluoroscopy",
    "thal": "Thal test result",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _existing_report_hashes() -> dict[Path, str]:
    """Track earlier report files, excluding this stage's own output paths."""
    reports = ROOT / "reports"
    tracked: dict[Path, str] = {}
    for path in reports.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(reports)
        if relative == Path("explainability_summary.txt") or relative.parts[0] == "figures":
            continue
        tracked[path] = _sha256(path)
    return tracked


def _category_label(feature: str, value: Any) -> str:
    try:
        code = int(float(value))
    except (TypeError, ValueError):
        return str(value)
    return CATEGORY_LABELS.get(feature, {}).get(code, f"Code {code}")


def _readable_transformed_name(name: str) -> str:
    """Turn fitted ColumnTransformer output names into readable labels."""
    if name.startswith("numeric__"):
        feature = name.removeprefix("numeric__")
        return FEATURE_LABELS.get(feature, feature)
    if name.startswith("categorical__"):
        encoded = name.removeprefix("categorical__")
        for feature in CATEGORY_LABELS:
            prefix = feature + "_"
            if encoded.startswith(prefix):
                raw_value = encoded[len(prefix):]
                return f"{FEATURE_LABELS[feature]}: {_category_label(feature, raw_value)}"
    return name.replace("__", ": ").replace("_", " ")


def _impute_raw_with_fitted_values(
    frame: pd.DataFrame, preprocessor: Any, numerical: list[str], categorical: list[str]
) -> pd.DataFrame:
    """Fill raw LIME inputs using the already-fitted pipeline statistics."""
    result = frame.copy()
    numeric_imputer = preprocessor.named_transformers_["numeric"].named_steps["imputer"]
    categorical_imputer = preprocessor.named_transformers_["categorical"].named_steps["imputer"]
    for index, feature in enumerate(numerical):
        result[feature] = result[feature].fillna(numeric_imputer.statistics_[index])
    for index, feature in enumerate(categorical):
        result[feature] = result[feature].fillna(categorical_imputer.statistics_[index])
    return result


def run_explainability() -> dict[str, Any]:
    """Explain the saved primary model and write plots plus a text report."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Saved Logistic Regression bundle not found: {MODEL_PATH}")
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    prior_report_hashes = _existing_report_hashes()
    dataset_hash_before = _sha256(DATA_PATH)
    model_hash_before = _sha256(MODEL_PATH)

    # Inspect and validate bundle structure before using its members.
    bundle = joblib.load(MODEL_PATH)
    expected_keys = {
        "preprocessor", "model", "model_name", "raw_feature_columns",
        "numerical_features", "categorical_features", "target_mapping", "random_state",
    }
    if not isinstance(bundle, dict) or not expected_keys.issubset(bundle):
        raise TypeError("The Logistic Regression artifact does not have the expected saved-bundle structure.")
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    feature_columns = list(bundle["raw_feature_columns"])
    numerical_features = list(bundle["numerical_features"])
    categorical_features = list(bundle["categorical_features"])
    if bundle["model_name"] != "Logistic Regression" or model.__class__.__name__ != "LogisticRegression":
        raise TypeError("The selected artifact is not the saved Logistic Regression model.")
    if list(model.classes_) != [0, 1]:
        raise ValueError(f"Expected class order [0, 1], found {list(model.classes_)}")
    if "num" in feature_columns or "binary_target" in feature_columns:
        raise AssertionError("A target column appears in the model's saved input feature list.")
    if set(feature_columns) != set(numerical_features + categorical_features):
        raise AssertionError("Bundle feature lists do not agree with its raw model input columns.")

    data = pd.read_csv(DATA_PATH)
    if "num" not in data.columns or not set(feature_columns).issubset(data.columns):
        raise ValueError("The dataset does not contain the target and feature columns stored in the bundle.")
    X = data.loc[:, feature_columns].copy()
    y = (data["num"] >= 1).astype("int64")

    # Recreate the established holdout membership solely to identify test rows.
    # This does not refit or change the saved preprocessing pipeline.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    transformed_test = preprocessor.transform(X_test)
    transformed_train = preprocessor.transform(X_train)
    if transformed_test.shape[1] != len(preprocessor.get_feature_names_out()):
        raise AssertionError("Transformed test width does not match the fitted transformer's feature names.")
    if model.n_features_in_ != transformed_test.shape[1]:
        raise AssertionError("Saved model input width does not match the fitted preprocessing output.")

    # Load the artifact a second time and compare the exact held-out predictions.
    reloaded_bundle = joblib.load(MODEL_PATH)
    predictions = model.predict(transformed_test)
    reloaded_predictions = reloaded_bundle["model"].predict(
        reloaded_bundle["preprocessor"].transform(X_test)
    )
    if not np.array_equal(predictions, reloaded_predictions):
        raise AssertionError("Reloaded saved bundle does not reproduce the same test predictions.")
    probabilities = model.predict_proba(transformed_test)
    if probabilities.shape != (len(X_test), 2) or not np.isfinite(probabilities).all():
        raise AssertionError("Model probability output has an unexpected shape or non-finite values.")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-10):
        raise AssertionError("Model class probabilities do not sum to one.")

    # SHAP LinearExplainer explains the binary Logistic Regression margin.
    # With class order [0,1], that margin is the log-odds for positive class 1.
    transformed_names = list(preprocessor.get_feature_names_out())
    readable_names = [_readable_transformed_name(name) for name in transformed_names]
    background = shap.sample(transformed_train, min(100, len(transformed_train)), random_state=RANDOM_STATE)
    shap_explainer = shap.LinearExplainer(
        model,
        shap.maskers.Independent(background),
    )
    shap_output = shap_explainer(transformed_test)
    shap_values = np.asarray(shap_output.values)
    shap_base_values = np.asarray(shap_output.base_values)
    positive_index = list(model.classes_).index(1)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, positive_index]
    if shap_base_values.ndim == 2:
        shap_base_values = shap_base_values[:, positive_index]
    if shap_values.shape != (len(X_test), len(transformed_names)):
        raise AssertionError(f"Unexpected SHAP shape for positive class: {shap_values.shape}")
    class1_margin = model.decision_function(transformed_test)
    additivity_residual = np.abs(shap_base_values + shap_values.sum(axis=1) - class1_margin)
    max_additivity_error = float(additivity_residual.max())
    if not np.allclose(shap_base_values + shap_values.sum(axis=1), class1_margin, rtol=1e-6, atol=1e-6):
        raise AssertionError("SHAP values do not add up to the class-1 Logistic Regression margin.")
    positive_shap = shap.Explanation(
        values=shap_values,
        base_values=shap_base_values,
        data=np.asarray(transformed_test),
        feature_names=readable_names,
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Global mean absolute SHAP importance (one-hot dimensions are reported
    # separately, matching the fitted transformed feature names).
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    importance_order = np.argsort(mean_abs_shap)[::-1]
    top_global = [
        (readable_names[i], float(mean_abs_shap[i]))
        for i in importance_order[: min(15, len(importance_order))]
    ]
    plot_order = importance_order[: min(20, len(importance_order))][::-1]
    fig, ax = plt.subplots(figsize=(10, max(6, 0.38 * len(plot_order))))
    ax.barh([readable_names[i] for i in plot_order], mean_abs_shap[plot_order], color="#4c78a8")
    ax.set_xlabel("Mean absolute SHAP value (class-1 log-odds scale)")
    ax.set_title("Global SHAP feature importance")
    fig.tight_layout()
    global_plot = FIGURES_DIR / "shap_global_feature_importance.png"
    fig.savefig(global_plot, dpi=160, bbox_inches="tight")
    plt.close(fig)

    shap.plots.beeswarm(positive_shap, max_display=min(20, len(readable_names)), show=False)
    beeswarm_plot = FIGURES_DIR / "shap_summary_beeswarm.png"
    plt.gcf().savefig(beeswarm_plot, dpi=160, bbox_inches="tight")
    plt.close(plt.gcf())

    # Select deterministic examples from the exact reconstructed test split.
    test_predictions = pd.Series(predictions, index=X_test.index)
    test_actual = y_test
    selection_masks = {
        "correct_positive": (test_actual == 1) & (test_predictions == 1),
        "correct_negative": (test_actual == 0) & (test_predictions == 0),
        "incorrect": test_actual != test_predictions,
    }
    examples: list[dict[str, Any]] = []
    for kind, mask in selection_masks.items():
        candidates = list(X_test.index[mask])
        if not candidates:
            if kind == "incorrect":
                continue
            raise RuntimeError(f"No {kind.replace('_', ' ')} test prediction is available to explain.")
        complete = [idx for idx in candidates if X_test.loc[idx].notna().all()]
        row_index = complete[0] if complete else candidates[0]
        row = X_test.loc[[row_index]].copy()
        lime_row = _impute_raw_with_fitted_values(row, preprocessor, numerical_features, categorical_features)
        transformed_row = preprocessor.transform(row)
        lime_transformed_row = preprocessor.transform(lime_row)
        if not np.allclose(transformed_row.toarray() if hasattr(transformed_row, "toarray") else transformed_row,
                           lime_transformed_row.toarray() if hasattr(lime_transformed_row, "toarray") else lime_transformed_row):
            raise AssertionError("LIME's fitted-statistic missing-value preparation changed the model input.")
        position = X_test.index.get_loc(row_index)
        examples.append({
            "kind": kind,
            "row_index": int(row_index),
            "position": int(position),
            "actual": int(test_actual.loc[row_index]),
            "predicted": int(test_predictions.loc[row_index]),
            "probability_class_1": float(probabilities[position, positive_index]),
            "raw_row": lime_row,
        })

    # SHAP local waterfall plots and sign summaries for these test examples.
    local_shap_lines: list[str] = []
    for example in examples:
        pos = example["position"]
        title = example["kind"].replace("_", " ").title()
        local_exp = shap.Explanation(
            values=shap_values[pos],
            base_values=float(shap_base_values[pos]),
            data=np.asarray(transformed_test[pos]),
            feature_names=readable_names,
        )
        shap.plots.waterfall(local_exp, max_display=min(15, len(readable_names)), show=False)
        local_plot = FIGURES_DIR / f"shap_local_{example['kind']}_row_{example['row_index']}.png"
        plt.gcf().suptitle(f"SHAP local explanation: {title}", y=1.02)
        plt.gcf().savefig(local_plot, dpi=160, bbox_inches="tight")
        plt.close(plt.gcf())

        row_values = shap_values[pos]
        top_positive = np.argsort(row_values)[::-1][:3]
        top_negative = np.argsort(row_values)[:3]
        local_shap_lines.extend([
            f"  {title} (CSV data index {example['row_index']}, actual={example['actual']}, predicted={example['predicted']}, P(class 1)={example['probability_class_1']:.3f}):",
            "    Largest pushes toward class 1: " + "; ".join(f"{readable_names[i]} ({row_values[i]:+.3f})" for i in top_positive),
            "    Largest pushes toward class 0: " + "; ".join(f"{readable_names[i]} ({row_values[i]:+.3f})" for i in top_negative),
            f"    Plot: {local_plot.relative_to(ROOT)}",
        ])

    # LIME explains raw, named features. Its callback uses the saved fitted
    # preprocessor and model; returned columns are explicitly ordered [0, 1].
    class_order = [0, 1]
    model_class_positions = [list(model.classes_).index(label) for label in class_order]

    def predict_proba_raw(rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=float)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        raw_frame = pd.DataFrame(rows, columns=feature_columns)
        transformed = preprocessor.transform(raw_frame)
        predicted_probabilities = model.predict_proba(transformed)[:, model_class_positions]
        if not np.isfinite(predicted_probabilities).all():
            raise AssertionError("LIME prediction callback returned non-finite probabilities.")
        if np.any(predicted_probabilities < 0) or np.any(predicted_probabilities > 1):
            raise AssertionError("LIME prediction callback returned probabilities outside [0,1].")
        if not np.allclose(predicted_probabilities.sum(axis=1), 1.0, atol=1e-10):
            raise AssertionError("LIME prediction callback probabilities do not sum to one.")
        return predicted_probabilities

    X_lime_train = _impute_raw_with_fitted_values(X_train, preprocessor, numerical_features, categorical_features)
    categorical_indices = [feature_columns.index(feature) for feature in categorical_features]
    lime_categorical_names: dict[int, list[str]] = {}
    for feature in categorical_features:
        max_code = max(CATEGORY_LABELS[feature])
        labels = [f"Unused code {i}" for i in range(max_code + 1)]
        for code, label in CATEGORY_LABELS[feature].items():
            labels[code] = label
        lime_categorical_names[feature_columns.index(feature)] = labels
    lime_feature_names = [FEATURE_LABELS.get(feature, feature) for feature in feature_columns]
    lime_explainer = LimeTabularExplainer(
        training_data=X_lime_train.to_numpy(dtype=float),
        mode="classification",
        training_labels=y_train.to_numpy(),
        feature_names=lime_feature_names,
        categorical_features=categorical_indices,
        categorical_names=lime_categorical_names,
        class_names=["Class 0 (num=0)", "Class 1 (num=1-4)"],
        discretize_continuous=True,
        random_state=RANDOM_STATE,
    )
    # Also smoke-check the public callback, including explicit [0,1] ordering.
    callback_probabilities = predict_proba_raw(X_lime_train.iloc[:5].to_numpy(dtype=float))
    if callback_probabilities.shape != (5, 2) or not np.allclose(callback_probabilities.sum(axis=1), 1.0, atol=1e-10):
        raise AssertionError("LIME probability ordering/normalization check failed.")

    local_lime_lines: list[str] = []
    lime_probability_checks = 0
    for example in examples:
        row_array = example["raw_row"].to_numpy(dtype=float)[0]
        class_label = example["predicted"]
        explanation = lime_explainer.explain_instance(
            row_array,
            predict_proba_raw,
            labels=(class_label,),
            num_features=len(feature_columns),
            num_samples=3000,
        )
        lime_probs = np.asarray(explanation.predict_proba, dtype=float)
        if lime_probs.shape != (2,) or not np.isfinite(lime_probs).all():
            raise AssertionError("LIME explanation returned an invalid probability vector.")
        if np.any(lime_probs < 0) or np.any(lime_probs > 1) or not np.isclose(lime_probs.sum(), 1.0, atol=1e-8):
            raise AssertionError("LIME explanation probabilities are not valid or do not sum to one.")
        lime_probability_checks += 1
        if not np.isclose(lime_probs[1], example["probability_class_1"], atol=1e-8):
            raise AssertionError("LIME prediction callback does not reproduce class-1 probability for its instance.")

        lime_plot = FIGURES_DIR / f"lime_{example['kind']}_row_{example['row_index']}.png"
        lime_fig = explanation.as_pyplot_figure(label=class_label)
        lime_fig.axes[0].set_title(
            f"LIME: {example['kind'].replace('_', ' ')}; explaining class {class_label}"
        )
        lime_fig.tight_layout()
        lime_fig.savefig(lime_plot, dpi=160, bbox_inches="tight")
        plt.close(lime_fig)

        contributions = explanation.as_list(label=class_label)
        supporting = [(name, weight) for name, weight in contributions if weight > 0]
        opposing = [(name, weight) for name, weight in contributions if weight < 0]
        supporting.sort(key=lambda pair: pair[1], reverse=True)
        opposing.sort(key=lambda pair: pair[1])
        support_text = "; ".join(f"{name} ({weight:+.3f})" for name, weight in supporting[:3]) or "none among displayed features"
        oppose_text = "; ".join(f"{name} ({weight:+.3f})" for name, weight in opposing[:3]) or "none among displayed features"
        local_lime_lines.extend([
            f"  {example['kind'].replace('_', ' ').title()} (CSV data index {example['row_index']}, actual={example['actual']}, predicted={class_label}, P(class 1)={example['probability_class_1']:.3f}):",
            f"    LIME contributions supporting predicted class {class_label}: {support_text}",
            f"    LIME contributions opposing predicted class {class_label}: {oppose_text}",
            f"    LIME local surrogate R-squared: {explanation.score:.3f}; plot: {lime_plot.relative_to(ROOT)}",
        ])

    data_hash_after = _sha256(DATA_PATH)
    model_hash_after = _sha256(MODEL_PATH)
    if dataset_hash_before != data_hash_after:
        raise AssertionError("Source dataset changed during explainability generation.")
    if model_hash_before != model_hash_after:
        raise AssertionError("Saved model bundle changed during explainability generation.")
    changed_prior_reports = [
        path for path, digest in prior_report_hashes.items()
        if not path.exists() or _sha256(path) != digest
    ]
    if changed_prior_reports:
        raise AssertionError(f"Earlier report files were modified: {changed_prior_reports}")

    top_global_lines = [f"  {name}: {value:.4f}" for name, value in top_global]
    lines = [
        "MediExplain - Stage 6: Explainable AI summary",
        "=" * 47,
        f"Primary saved model: {bundle['model_name']} ({MODEL_PATH.relative_to(ROOT)})",
        "The saved bundle was loaded and inspected; it contains a fitted ColumnTransformer, a fitted LogisticRegression model, raw feature lists, target mapping, and random seed.",
        f"Model class order: {list(model.classes_)}; positive class explained: 1.",
        "No model was retrained, no preprocessing was fitted again, and no model tuning was performed.",
        f"Recreated holdout split for explanations: {len(X_train)} training rows and {len(X_test)} test rows (stratified, random_state=42).",
        f"The saved fitted transformer returned {transformed_test.shape[1]} features; SHAP uses its transformed feature names and LIME uses readable raw-feature names.",
        "",
        "SHAP global importance (mean absolute contribution, class-1 log-odds scale):",
        *top_global_lines,
        "SHAP summary beeswarm: each dot is one held-out example; color indicates a low-to-high transformed feature value, and horizontal position shows contribution direction and size.",
        "SHAP sign: positive values raise the model's class-1 log-odds; negative values lower them (toward class 0). These are contributions to the model score, not probability-point changes.",
        "For one-hot categorical fields, SHAP reports each transformed category indicator separately using names from the fitted transformer.",
        "",
        "SHAP local examples:",
        *local_shap_lines,
        "",
        "LIME local examples:",
        "For each row, LIME shows a local surrogate explanation for the model's predicted class. A positive LIME weight supports that selected class; a negative weight opposes it.",
        *local_lime_lines,
        "",
        "SHAP and LIME: SHAP assigns additive feature contributions relative to a background dataset and, here, explains the Logistic Regression class-1 log-odds. LIME perturbs interpretable raw features around one row and fits a simple local surrogate; it can vary with neighborhood settings and is an approximation.",
        "SHAP background: 100 rows (or all available rows if fewer) from the reconstructed training split, sampled with random_state=42. Interventional feature perturbation treats transformed inputs independently; one-hot features and correlated measurements can make the individual attributions sensitive to this assumption.",
        "Limitations: only 61 held-out examples are available; LIME explanations are local approximations, while SHAP values depend on the selected background and feature-dependence assumption. A contribution describes how this saved model uses its inputs, not medical causation, a person's health status, or a diagnosis.",
        "",
        "Validation checks:",
        "  Saved Logistic Regression bundle loaded and structure validated: PASS.",
        "  Re-loading the saved bundle reproduced all held-out predictions: PASS.",
        "  Existing fitted preprocessing reused without refitting: PASS.",
        "  SHAP values add to the class-1 decision margin (positive-class check): PASS",
        f"    maximum additivity difference: {max_additivity_error:.3g}",
        f"  LIME callback returns probabilities ordered [class 0, class 1], within [0,1], summing to 1: PASS (checked {lime_probability_checks} local examples plus a 5-row callback sample).",
        "  Explanations use the saved model; no .fit call, retraining, or tuning performed: PASS.",
        "  No target columns included in model inputs: PASS.",
        "  Source dataset SHA-256 unchanged: PASS.",
        f"  Earlier EDA/model/preprocessing reports unchanged: PASS ({len(prior_report_hashes)} files checked).",
        "",
        f"Summary file: {SUMMARY_PATH.relative_to(ROOT)}",
        "Generated plots:",
        f"  {global_plot.relative_to(ROOT)}",
        f"  {beeswarm_plot.relative_to(ROOT)}",
    ]
    lines.extend(f"  {path.relative_to(ROOT)}" for path in sorted(FIGURES_DIR.glob("*.png")) if path not in {global_plot, beeswarm_plot})
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "summary_path": SUMMARY_PATH,
        "figure_paths": sorted(FIGURES_DIR.glob("*.png")),
        "examples": examples,
        "global_importance": top_global,
        "max_shap_additivity_error": max_additivity_error,
        "test_shape": transformed_test.shape,
    }


def main() -> None:
    result = run_explainability()
    print(f"Summary: {result['summary_path']}")
    print(f"Generated plots ({len(result['figure_paths'])}):")
    for path in result["figure_paths"]:
        print(f"  {path.relative_to(ROOT)}")
    print("Top SHAP features:")
    for name, importance in result["global_importance"][:10]:
        print(f"  {name}: {importance:.4f}")
    print(f"Maximum SHAP additivity difference: {result['max_shap_additivity_error']:.3g}")


if __name__ == "__main__":
    main()
