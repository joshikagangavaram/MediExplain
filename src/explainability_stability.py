"""Measure SHAP importance stability for the saved Logistic Regression setup.

Uses five repeats of stratified five-fold CV on the existing training partition.
Every fold gets a fresh preprocessing pipeline and a clone of the saved model
configuration. The original holdout test rows are excluded throughout.
"""
from __future__ import annotations

import hashlib
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import DEFAULT_DATA_PATH, FEATURES, TARGET_COLUMN, build_preprocessor  # noqa: E402
from src.explainability import _readable_transformed_name  # noqa: E402

MODEL_PATH = ROOT / "models" / "logistic_regression.joblib"
RESULTS_PATH = ROOT / "reports" / "explainability_stability_results.csv"
SUMMARY_PATH = ROOT / "reports" / "explainability_stability_summary.txt"
FIGURES_DIR = ROOT / "reports" / "figures"
FIGURE_NAMES = [
    "shap_stability_importance_variation.png",
    "shap_stability_rank_correlation.png",
    "shap_stability_top5_frequency.png",
    "shap_stability_top5_overlap.png",
]
N_SPLITS = 5
N_REPEATS = 5
RANDOM_STATE = 42
POSITIVE_CLASS = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _protected_hashes() -> dict[Path, str]:
    """Capture existing reports/models, excluding only this stage's outputs."""
    new_paths = {RESULTS_PATH.resolve(), SUMMARY_PATH.resolve()}
    new_paths.update((FIGURES_DIR / filename).resolve() for filename in FIGURE_NAMES)
    protected: dict[Path, str] = {}
    for path in (ROOT / "reports").rglob("*"):
        if path.is_file() and path.resolve() not in new_paths:
            protected[path] = _sha256(path)
    for path in (ROOT / "models").glob("*.joblib"):
        if path.is_file():
            protected[path] = _sha256(path)
    return protected


def _calculate_repeat_importances(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_template: Any,
) -> dict[str, Any]:
    """Return five OOF SHAP-importance vectors, one for each CV repetition."""
    splitter = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
    )
    splits = list(splitter.split(X_train, y_train))
    if len(splits) != N_SPLITS * N_REPEATS:
        raise AssertionError(f"Expected {N_SPLITS * N_REPEATS} CV fits, found {len(splits)}.")

    repeat_sums: list[dict[str, float]] = [dict() for _ in range(N_REPEATS)]
    repeat_sample_counts = np.zeros(N_REPEATS, dtype=int)
    coverage = np.zeros((N_REPEATS, len(X_train)), dtype=np.int8)
    fold_records: list[dict[str, int]] = []
    fitted_preprocessors: list[Any] = []
    max_additivity_error = 0.0
    feature_order: list[str] = []

    for split_number, (fit_positions, validation_positions) in enumerate(splits):
        repeat_number = split_number // N_SPLITS
        fold_number = split_number % N_SPLITS
        X_fit = X_train.iloc[fit_positions]
        y_fit = y_train.iloc[fit_positions]
        X_validation = X_train.iloc[validation_positions]
        y_validation = y_train.iloc[validation_positions]
        if not set(y_fit.unique()).issubset({0, 1}) or set(y_validation.unique()) != {0, 1}:
            raise AssertionError("A fold is missing an expected binary class.")

        preprocessor = build_preprocessor()
        if hasattr(preprocessor, "transformers_"):
            raise AssertionError("A fold preprocessor was already fitted before model fitting.")
        fold_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", clone(model_template)),
        ])
        fold_pipeline.fit(X_fit, y_fit)
        fitted_preprocessor = fold_pipeline.named_steps["preprocessor"]
        classifier = fold_pipeline.named_steps["classifier"]
        check_is_fitted(fitted_preprocessor, attributes=["transformers_"])
        check_is_fitted(classifier)
        if list(classifier.classes_) != [0, 1]:
            raise AssertionError(f"Unexpected model class order in repeat {repeat_number + 1}, fold {fold_number + 1}.")

        numeric_pipeline = fitted_preprocessor.named_transformers_["numeric"]
        scaler = numeric_pipeline.named_steps["scaler"]
        check_is_fitted(scaler, attributes=["mean_", "scale_", "n_samples_seen_"])
        samples_seen = np.asarray(scaler.n_samples_seen_)
        if not np.all(samples_seen == len(X_fit)):
            raise AssertionError("Preprocessor scaler fit count does not match this fold's training subset.")
        cat_pipeline = fitted_preprocessor.named_transformers_["categorical"]
        check_is_fitted(cat_pipeline.named_steps["imputer"], attributes=["statistics_"])
        encoder = cat_pipeline.named_steps["onehot"]
        check_is_fitted(encoder, attributes=["categories_"])
        fitted_preprocessors.append(fitted_preprocessor)

        # The fold's transformed training subset is its only SHAP background;
        # the fold's validation examples are OOF explanations from training data.
        X_fit_transformed = fitted_preprocessor.transform(X_fit)
        X_validation_transformed = fitted_preprocessor.transform(X_validation)
        feature_names = [
            _readable_transformed_name(str(name))
            for name in fitted_preprocessor.get_feature_names_out()
        ]
        for name in feature_names:
            if name not in feature_order:
                feature_order.append(name)

        masker = shap.maskers.Independent(
            X_fit_transformed,
            max_samples=X_fit_transformed.shape[0],
        )
        explainer = shap.LinearExplainer(classifier, masker)
        explanation = explainer(X_validation_transformed)
        values = np.asarray(explanation.values)
        base_values = np.asarray(explanation.base_values)
        class_index = list(classifier.classes_).index(POSITIVE_CLASS)
        if values.ndim == 3:
            values = values[:, :, class_index]
        if base_values.ndim == 2:
            base_values = base_values[:, class_index]
        if values.shape != (len(X_validation), len(feature_names)):
            raise AssertionError(f"Unexpected positive-class SHAP dimensions: {values.shape}.")

        # For this binary Logistic Regression, the decision function is the
        # class-1 log-odds. Additivity verifies the positive class is explained.
        positive_margin = classifier.decision_function(X_validation_transformed)
        residual = np.abs(base_values + values.sum(axis=1) - positive_margin)
        fold_error = float(residual.max())
        max_additivity_error = max(max_additivity_error, fold_error)
        if not np.allclose(base_values + values.sum(axis=1), positive_margin, rtol=1e-6, atol=1e-6):
            raise AssertionError("SHAP values failed the class-1 log-odds additivity check.")

        absolute_sum = np.abs(values).sum(axis=0)
        repeat_sum = repeat_sums[repeat_number]
        for name, value in zip(feature_names, absolute_sum):
            repeat_sum[name] = repeat_sum.get(name, 0.0) + float(value)
        repeat_sample_counts[repeat_number] += len(X_validation)
        coverage[repeat_number, validation_positions] += 1
        fold_records.append({
            "repeat": repeat_number + 1,
            "fold": fold_number + 1,
            "fit_rows": len(X_fit),
            "validation_rows": len(X_validation),
        })

    if len({id(item) for item in fitted_preprocessors}) != N_SPLITS * N_REPEATS:
        raise AssertionError("Folds did not use separate fitted preprocessing pipelines.")
    if not np.all(coverage == 1):
        raise AssertionError("Each training record must be explained once in validation within each repetition.")
    if not np.all(repeat_sample_counts == len(X_train)):
        raise AssertionError("A repeated CV run did not explain every training record exactly once.")

    importance_matrix = np.zeros((N_REPEATS, len(feature_order)), dtype=float)
    for repeat_number, totals in enumerate(repeat_sums):
        for feature_number, feature in enumerate(feature_order):
            importance_matrix[repeat_number, feature_number] = totals.get(feature, 0.0) / repeat_sample_counts[repeat_number]
    if not np.isfinite(importance_matrix).all():
        raise AssertionError("SHAP importance matrix contains non-finite values.")

    return {
        "feature_names": feature_order,
        "importance_matrix": importance_matrix,
        "fold_records": fold_records,
        "max_additivity_error": max_additivity_error,
        "fitted_preprocessor_count": len(fitted_preprocessors),
    }


def run_stability_analysis(
    data_path: str | Path = DEFAULT_DATA_PATH,
    model_path: str | Path = MODEL_PATH,
    results_path: str | Path = RESULTS_PATH,
    summary_path: str | Path = SUMMARY_PATH,
) -> dict[str, Any]:
    """Run reproducible, training-only repeated-CV SHAP stability analysis."""
    data_path = Path(data_path).resolve()
    model_path = Path(model_path).resolve()
    results_path = Path(results_path).resolve()
    summary_path = Path(summary_path).resolve()
    protected_hashes = _protected_hashes()
    data_hash_before = _sha256(data_path)
    model_hash_before = _sha256(model_path)

    bundle = joblib.load(model_path)
    required_keys = {"model", "model_name", "raw_feature_columns", "numerical_features", "categorical_features"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
        raise TypeError("Saved Logistic Regression bundle does not have the expected structure.")
    if bundle["model_name"] != "Logistic Regression" or bundle["model"].__class__.__name__ != "LogisticRegression":
        raise TypeError("Stability analysis requires the existing Logistic Regression bundle.")
    model_template = bundle["model"]
    if list(model_template.classes_) != [0, 1]:
        raise AssertionError("Saved bundle class order must be [0, 1].")
    if list(bundle["raw_feature_columns"]) != FEATURES:
        raise AssertionError("Saved model feature list differs from the established preprocessing feature list.")
    if TARGET_COLUMN in FEATURES or "binary_target" in FEATURES:
        raise AssertionError("Target leakage: a target column is present in the input features.")

    data = pd.read_csv(data_path)
    if TARGET_COLUMN not in data.columns or not set(FEATURES).issubset(data.columns):
        raise ValueError("Dataset is missing the established target or feature columns.")
    if data[TARGET_COLUMN].isna().any() or not set(data[TARGET_COLUMN].unique()).issubset({0, 1, 2, 3, 4}):
        raise ValueError("Original target values are missing or outside the expected 0-4 range.")
    target = (data[TARGET_COLUMN] >= 1).astype("int64").rename("binary_target")
    if not set(target.unique()).issubset({0, 1}):
        raise AssertionError("Binary target must contain only 0 and 1.")

    # Recreate only the original training indices. The original 61 test row IDs
    # are retained solely for exclusion assertions; their features/labels are
    # never selected, transformed, used as SHAP background, or explained.
    training_indices, original_test_indices = train_test_split(
        data.index.to_numpy(),
        test_size=0.20,
        stratify=target,
        random_state=RANDOM_STATE,
    )
    training_index_set = set(training_indices.tolist())
    test_index_set = set(original_test_indices.tolist())
    if len(training_indices) != 242 or len(original_test_indices) != 61 or training_index_set & test_index_set:
        raise AssertionError("Could not reproduce the existing disjoint 242/61 split.")
    X_train = data.loc[training_indices, FEATURES].copy()
    y_train = target.loc[training_indices]
    if len(X_train) != 242 or not set(y_train.unique()).issubset({0, 1}):
        raise AssertionError("Unexpected training partition or target values.")

    # Reproduce once, independently, to verify both the repeated split sequence
    # and the final importance matrix are deterministic under the stated seeds.
    splitter_a = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    splitter_b = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    splits_a = list(splitter_a.split(X_train, y_train))
    splits_b = list(splitter_b.split(X_train, y_train))
    if len(splits_a) != N_SPLITS * N_REPEATS or any(
        not np.array_equal(a[0], b[0]) or not np.array_equal(a[1], b[1])
        for a, b in zip(splits_a, splits_b)
    ):
        raise AssertionError("Repeated stratified split sequence is not reproducible.")

    first_run = _calculate_repeat_importances(X_train, y_train, model_template)
    second_run = _calculate_repeat_importances(X_train, y_train, model_template)
    if first_run["feature_names"] != second_run["feature_names"] or not np.allclose(
        first_run["importance_matrix"], second_run["importance_matrix"], rtol=1e-10, atol=1e-12
    ):
        raise AssertionError("Repeated SHAP importance results did not reproduce exactly within tolerance.")
    feature_names = first_run["feature_names"]
    importance_matrix = first_run["importance_matrix"]
    max_additivity_error = max(first_run["max_additivity_error"], second_run["max_additivity_error"])

    # Rank features independently within each repetition. Features absent from a
    # fold's fitted encoder are zero for that fold; no one-hot columns are merged.
    ranks = np.vstack([
        pd.Series(row).rank(ascending=False, method="average").to_numpy()
        for row in importance_matrix
    ])
    top5_indices: list[list[int]] = []
    for row in importance_matrix:
        top5_indices.append(sorted(range(len(feature_names)), key=lambda i: (-row[i], feature_names[i]))[:5])

    spearman_matrix = np.eye(N_REPEATS, dtype=float)
    pair_records: list[dict[str, Any]] = []
    top5_sets = [{feature_names[i] for i in ids} for ids in top5_indices]
    for left, right in combinations(range(N_REPEATS), 2):
        rho = float(spearmanr(ranks[left], ranks[right]).statistic)
        if not np.isfinite(rho):
            raise AssertionError("Spearman rank correlation is not finite.")
        overlap = len(top5_sets[left] & top5_sets[right])
        union = len(top5_sets[left] | top5_sets[right])
        jaccard = overlap / union if union else 1.0
        spearman_matrix[left, right] = spearman_matrix[right, left] = rho
        pair_records.append({
            "repetition_a": left + 1,
            "repetition_b": right + 1,
            "spearman_rho": rho,
            "top5_overlap_count": overlap,
            "top5_overlap_fraction": overlap / 5.0,
            "top5_jaccard": jaccard,
        })

    pair_rhos = np.array([record["spearman_rho"] for record in pair_records], dtype=float)
    overlap_counts = np.array([record["top5_overlap_count"] for record in pair_records], dtype=float)
    overlap_fractions = np.array([record["top5_overlap_fraction"] for record in pair_records], dtype=float)
    jaccards = np.array([record["top5_jaccard"] for record in pair_records], dtype=float)
    mean_importance = importance_matrix.mean(axis=0)
    std_importance = importance_matrix.std(axis=0, ddof=1)
    mean_rank = ranks.mean(axis=0)
    top5_counts = np.array([sum(i in current for current in top5_indices) for i in range(len(feature_names))])

    results_rows: list[dict[str, Any]] = []
    for index, feature in enumerate(feature_names):
        row: dict[str, Any] = {
            "feature": feature,
            "mean_abs_shap_across_repetitions": float(mean_importance[index]),
            "std_abs_shap_across_repetitions": float(std_importance[index]),
            "min_abs_shap_across_repetitions": float(importance_matrix[:, index].min()),
            "max_abs_shap_across_repetitions": float(importance_matrix[:, index].max()),
            "mean_importance_rank": float(mean_rank[index]),
            "top5_repetition_count": int(top5_counts[index]),
            "top5_repetition_frequency": float(top5_counts[index] / N_REPEATS),
            "mean_pairwise_spearman": float(pair_rhos.mean()),
            "std_pairwise_spearman": float(pair_rhos.std(ddof=1)),
            "mean_top5_overlap_count": float(overlap_counts.mean()),
            "mean_top5_overlap_fraction": float(overlap_fractions.mean()),
            "mean_top5_jaccard": float(jaccards.mean()),
        }
        for repetition in range(N_REPEATS):
            row[f"mean_abs_shap_repeat_{repetition + 1}"] = float(importance_matrix[repetition, index])
            row[f"rank_repeat_{repetition + 1}"] = float(ranks[repetition, index])
            row[f"top5_repeat_{repetition + 1}"] = bool(index in top5_indices[repetition])
        results_rows.append(row)
    results = pd.DataFrame(results_rows)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False, float_format="%.8f")

    # Plot mean importance and the spread across repetitions for the 15 most
    # important transformed features. One-hot columns remain separate.
    importance_order = sorted(range(len(feature_names)), key=lambda i: (-mean_importance[i], feature_names[i]))[:min(15, len(feature_names))]
    plotting_order = importance_order[::-1]
    fig_height = max(6, 0.36 * len(plotting_order))
    fig, ax = plt.subplots(figsize=(11, fig_height))
    ax.barh(
        [feature_names[i] for i in plotting_order],
        mean_importance[plotting_order],
        xerr=std_importance[plotting_order],
        capsize=3,
        color="#4c78a8",
    )
    ax.set_xlabel("Mean absolute SHAP value (class-1 log-odds scale)")
    ax.set_title("SHAP importance across repeated training samples")
    fig.tight_layout()
    variation_path = FIGURES_DIR / FIGURE_NAMES[0]
    fig.savefig(variation_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(spearman_matrix, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(N_REPEATS), [f"Rep {i}" for i in range(1, N_REPEATS + 1)])
    ax.set_yticks(range(N_REPEATS), [f"Rep {i}" for i in range(1, N_REPEATS + 1)])
    for row_idx in range(N_REPEATS):
        for col_idx in range(N_REPEATS):
            ax.text(col_idx, row_idx, f"{spearman_matrix[row_idx, col_idx]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title("Spearman correlation of SHAP importance rankings")
    fig.colorbar(image, ax=ax, label="Spearman rho")
    fig.tight_layout()
    correlation_path = FIGURES_DIR / FIGURE_NAMES[1]
    fig.savefig(correlation_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    frequencies = top5_counts / N_REPEATS
    frequency_order = sorted(range(len(feature_names)), key=lambda i: (-top5_counts[i], -mean_importance[i], feature_names[i]))[:min(20, len(feature_names))]
    frequency_order = frequency_order[::-1]
    fig, ax = plt.subplots(figsize=(10, max(5, 0.32 * len(frequency_order))))
    ax.barh([feature_names[i] for i in frequency_order], frequencies[frequency_order], color="#59a14f")
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 6), [f"{x:.0%}" for x in np.linspace(0, 1, 6)])
    ax.set_xlabel("Share of repetitions in top five")
    ax.set_title("Top-five feature frequency across repetitions")
    fig.tight_layout()
    top5_frequency_path = FIGURES_DIR / FIGURE_NAMES[2]
    fig.savefig(top5_frequency_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    overlap_matrix = np.eye(N_REPEATS, dtype=float)
    for pair in pair_records:
        a = pair["repetition_a"] - 1
        b = pair["repetition_b"] - 1
        overlap_matrix[a, b] = overlap_matrix[b, a] = pair["top5_jaccard"]
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(overlap_matrix, vmin=0, vmax=1, cmap="YlGnBu")
    ax.set_xticks(range(N_REPEATS), [f"Rep {i}" for i in range(1, N_REPEATS + 1)])
    ax.set_yticks(range(N_REPEATS), [f"Rep {i}" for i in range(1, N_REPEATS + 1)])
    for row_idx in range(N_REPEATS):
        for col_idx in range(N_REPEATS):
            ax.text(col_idx, row_idx, f"{overlap_matrix[row_idx, col_idx]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title("Top-five feature overlap (Jaccard index)")
    fig.colorbar(image, ax=ax, label="Intersection / union")
    fig.tight_layout()
    overlap_path = FIGURES_DIR / FIGURE_NAMES[3]
    fig.savefig(overlap_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    global_order = sorted(range(len(feature_names)), key=lambda i: (-mean_importance[i], feature_names[i]))
    top_global = global_order[:min(10, len(global_order))]
    repetition_top5_lines = [
        f"  Repetition {repetition + 1}: " + "; ".join(feature_names[i] for i in top5_indices[repetition])
        for repetition in range(N_REPEATS)
    ]
    pair_lines = [
        f"  Repetition {p['repetition_a']} vs {p['repetition_b']}: Spearman rho={p['spearman_rho']:.3f}; "
        f"top-5 overlap={p['top5_overlap_count']}/5 ({p['top5_jaccard']:.3f} Jaccard)"
        for p in pair_records
    ]
    importance_lines = [
        f"  {feature_names[i]}: mean={mean_importance[i]:.5f}, SD={std_importance[i]:.5f}, "
        f"mean rank={mean_rank[i]:.2f}, top-five in {top5_counts[i]}/{N_REPEATS} repetitions"
        for i in top_global
    ]

    lines = [
        "MediExplain - Stage 7.3: SHAP Explainability Stability Analysis",
        "=" * 65,
        f"Dataset: {data_path.relative_to(ROOT).as_posix() if data_path.is_relative_to(ROOT) else data_path.name}",
        "Primary model configuration: existing saved Logistic Regression bundle (baseline parameters cloned for analysis fits).",
        "The saved model bundle and its fitted preprocessor were loaded for inspection only; neither was modified or used as a fold-fitted transformer.",
        f"Saved model parameters reused: {model_template.get_params()}.",
        "",
        "Method:",
        f"  Recreated the existing stratified 80:20 split (random_state={RANDOM_STATE}); only its 242-row training partition entered the analysis.",
        f"  Applied RepeatedStratifiedKFold with {N_SPLITS} folds x {N_REPEATS} repetitions (25 fold-specific model fits), shuffle/randomization controlled by random_state={RANDOM_STATE}.",
        "  For every fold, cloned the saved Logistic Regression estimator configuration and built a new Pipeline with build_preprocessor(). The numerical imputer/scaler and categorical imputer/encoder were fitted only on that fold's fit rows.",
        "  SHAP importance was calculated for class 1 on each fold's held-out rows within the 242-row training partition. Across each repetition, the five out-of-fold sets cover all 242 training rows exactly once.",
        "  Each fold's own transformed fit subset was used as the SHAP independent background; no original 61-row test feature, label, or model output was used in any fit or SHAP calculation.",
        "  Mean absolute SHAP values are on the Logistic Regression class-1 log-odds scale. Fold-level values were accumulated across the five held-out folds to create one feature-importance ranking per repetition.",
        "",
        "One-hot feature handling:",
        "  Transformed categorical indicator columns are reported individually, using the same readable labels as Stage 6; related dummy columns are not grouped. If a category is absent from a fold's training data, its encoded column is absent for that fold and contributes zero to that fold's aggregate. This keeps the comparison aligned by feature name without fitting a global encoder.",
        "",
        "Mean absolute SHAP importance across five repetitions (top features):",
        *importance_lines,
        "",
        f"Pairwise Spearman rank correlation: mean={pair_rhos.mean():.3f}, SD={pair_rhos.std(ddof=1):.3f}, min={pair_rhos.min():.3f}, max={pair_rhos.max():.3f} across {len(pair_records)} repetition pairs.",
        "Pairwise ranking correlations:",
        *pair_lines,
        "",
        f"Top-five overlap: mean intersection={overlap_counts.mean():.2f}/5; mean Jaccard={jaccards.mean():.3f} across all repetition pairs.",
        "Top-five features by repetition:",
        *repetition_top5_lines,
        "",
        "Importance variation is summarized per transformed feature in the results CSV as mean, sample standard deviation, minimum, maximum, and repetition-specific values. The error-bar plot shows mean +/- one sample SD.",
        "",
        "Limitations:",
        "  Stability does not prove that an explanation is correct or that the model is appropriate.",
        "  SHAP importance depends on the fitted model and the data/background used to explain it.",
        "  Correlated or related encoded features may share or redistribute attribution; one-hot indicators here are reported separately.",
        "  These values describe model behavior, not medical causation, diagnosis, or advice.",
        "  This repeated-CV analysis is internal to one small dataset, not external or clinical validation.",
        "",
        "Validation checks:",
        "  Original 61-row test partition excluded from model fitting and SHAP calculations: PASS (indices checked for separation; only training rows selected).",
        f"  Each fold used its own preprocessing pipeline fitted on {N_SPLITS * N_REPEATS} fold-specific training subsets: PASS.",
        f"  All {N_SPLITS} folds in each of {N_REPEATS} repetitions cover each training record once as an out-of-fold explanation: PASS.",
        f"  SHAP values explain positive class 1 (additive class-1 margin check; maximum residual {max_additivity_error:.3g}): PASS.",
        "  Repeated split sequence reproduced with the same random_state=42: PASS.",
        "  Full importance matrix reproduced by an independent second analysis run (atol=1e-12): PASS.",
        "  Original dataset, saved model bundles, and all previous reports/figures unchanged: PASS.",
        "",
        f"Results CSV: {RESULTS_PATH.relative_to(ROOT).as_posix()}",
        "Visualizations:",
        *[f"  {(FIGURES_DIR / filename).relative_to(ROOT).as_posix()}" for filename in FIGURE_NAMES],
    ]
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if _sha256(data_path) != data_hash_before:
        raise AssertionError("Original dataset changed during stability analysis.")
    if _sha256(model_path) != model_hash_before:
        raise AssertionError("Saved Logistic Regression bundle changed during stability analysis.")
    changed = [
        str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        for path, digest in protected_hashes.items()
        if not path.exists() or _sha256(path) != digest
    ]
    if changed:
        raise AssertionError(f"Existing reports or model artifacts changed: {changed}")

    return {
        "results": results,
        "feature_count": len(feature_names),
        "repeat_count": N_REPEATS,
        "fold_count": N_SPLITS,
        "mean_spearman": float(pair_rhos.mean()),
        "std_spearman": float(pair_rhos.std(ddof=1)),
        "mean_top5_overlap": float(overlap_counts.mean()),
        "mean_top5_jaccard": float(jaccards.mean()),
        "top_features": [(feature_names[i], float(mean_importance[i]), float(std_importance[i]), int(top5_counts[i])) for i in top_global],
        "max_additivity_error": max_additivity_error,
    }


def main() -> None:
    result = run_stability_analysis()
    print(f"Results: {RESULTS_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Training-only repetitions: {result['repeat_count']} x {result['fold_count']} folds")
    print(f"Features analyzed individually: {result['feature_count']}")
    print(f"Mean pairwise Spearman rho: {result['mean_spearman']:.3f} +/- {result['std_spearman']:.3f}")
    print(f"Mean top-five overlap: {result['mean_top5_overlap']:.2f}/5; Jaccard={result['mean_top5_jaccard']:.3f}")
    print("Top mean-importance features:")
    for feature, mean_value, std_value, count in result["top_features"][:10]:
        print(f"  {feature}: mean={mean_value:.5f}, SD={std_value:.5f}, in top 5={count}/{N_REPEATS}")
    print(f"Maximum class-1 SHAP additivity residual: {result['max_additivity_error']:.3g}")


if __name__ == "__main__":
    main()
