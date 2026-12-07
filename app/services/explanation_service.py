"""Reusable local SHAP and LIME explanations for the final saved pipeline."""
from __future__ import annotations

from threading import RLock
from typing import Any

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from app.core.config import (
    CATEGORY_MAPPINGS,
    DATASET_PATH,
    FEATURE_LABELS,
)
from app.schemas import (
    LimeContribution,
    LimeExplanation,
    ShapContribution,
    ShapExplanation,
)
from src.preprocessing import CATEGORICAL_FEATURES, NUMERICAL_FEATURES


RANDOM_STATE = 42
BACKGROUND_SIZE = 100
LIME_NUM_SAMPLES = 2000


class ExplanationInitializationError(RuntimeError):
    """Raised when local explanation tools cannot be prepared."""


class ExplanationService:
    """Builds reusable explainers around the already-fitted final pipeline."""

    def __init__(self, model_service: Any) -> None:
        self.model_service = model_service
        self._lock = RLock()
        try:
            pipeline = model_service.pipeline
            if not isinstance(pipeline, Pipeline):
                raise TypeError("the shared model is not an sklearn Pipeline")
            self.preprocessor = pipeline.named_steps["preprocessor"]
            self.classifier = pipeline.named_steps["classifier"]
            if not isinstance(self.classifier, LogisticRegression):
                raise TypeError("the final bundle classifier is not LogisticRegression")
            check_is_fitted(self.classifier)
            if list(self.classifier.classes_) != [0, 1]:
                raise ValueError("the final classifier must have class order [0, 1]")

            data = pd.read_csv(DATASET_PATH)
            if "num" not in data.columns:
                raise ValueError("the project dataset is missing its original num target")
            y_all = (data["num"] >= 1).astype("int64")
            train_indices, _test_indices = train_test_split(
                data.index.to_numpy(),
                test_size=0.20,
                stratify=y_all,
                random_state=RANDOM_STATE,
            )
            X_train = data.loc[train_indices, model_service.raw_feature_columns].copy()
            y_train = y_all.loc[train_indices]
            if len(X_train) != 242:
                raise ValueError(f"expected the established 242 training rows, found {len(X_train)}")

            transformed_train = self.preprocessor.transform(X_train)
            feature_names = list(self.preprocessor.get_feature_names_out())
            if transformed_train.shape[1] != len(feature_names):
                raise ValueError("fitted transform output and transformed feature names disagree")
            import shap

            background = shap.sample(
                transformed_train,
                min(BACKGROUND_SIZE, transformed_train.shape[0]),
                random_state=RANDOM_STATE,
            )
            self.shap_explainer = shap.LinearExplainer(
                self.classifier,
                shap.maskers.Independent(background),
            )
            self.transformed_feature_names = feature_names

            X_lime_train = self._impute_raw(X_train)
            categorical_indices = [
                model_service.raw_feature_columns.index(feature)
                for feature in CATEGORICAL_FEATURES
            ]
            categorical_names: dict[int, list[str]] = {}
            for feature in CATEGORICAL_FEATURES:
                labels = CATEGORY_MAPPINGS[feature]
                max_code = max(int(value) for value in labels)
                names = [f"Unused code {index}" for index in range(max_code + 1)]
                for code, label in labels.items():
                    names[int(code)] = label
                categorical_names[
                    model_service.raw_feature_columns.index(feature)
                ] = names

            self.lime_explainer = LimeTabularExplainer(
                training_data=X_lime_train.to_numpy(dtype=float),
                mode="classification",
                training_labels=y_train.to_numpy(),
                feature_names=[
                    FEATURE_LABELS.get(feature, feature)
                    for feature in model_service.raw_feature_columns
                ],
                categorical_features=categorical_indices,
                categorical_names=categorical_names,
                class_names=["Class 0 (num=0)", "Class 1 (num=1-4)"],
                discretize_continuous=True,
                random_state=RANDOM_STATE,
            )
            self._lime_training_row = X_lime_train
        except Exception as exc:
            raise ExplanationInitializationError(
                f"Could not initialize explainers for the final saved model: {exc}"
            ) from exc

    def _impute_raw(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply only the saved imputers' fitted statistics to raw explainer data."""
        result = frame.copy()
        numeric_imputer = (
            self.preprocessor.named_transformers_["numeric"].named_steps["imputer"]
        )
        categorical_imputer = (
            self.preprocessor.named_transformers_["categorical"].named_steps["imputer"]
        )
        for index, feature in enumerate(NUMERICAL_FEATURES):
            result[feature] = result[feature].fillna(numeric_imputer.statistics_[index])
        for index, feature in enumerate(CATEGORICAL_FEATURES):
            result[feature] = result[feature].fillna(
                categorical_imputer.statistics_[index]
            )
        return result

    def _predict_proba_raw(self, rows: np.ndarray) -> np.ndarray:
        """LIME callback using the shared fitted pipeline, ordered [0, 1]."""
        values = np.asarray(rows, dtype=float)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] != len(self.model_service.raw_feature_columns):
            raise ValueError("LIME supplied rows with an unexpected raw-feature shape")
        raw_frame = pd.DataFrame(
            values,
            columns=self.model_service.raw_feature_columns,
        )
        probabilities = np.asarray(self.model_service.pipeline.predict_proba(raw_frame))
        classes = list(self.model_service.pipeline.classes_)
        class_positions = [classes.index(0), classes.index(1)]
        probabilities = probabilities[:, class_positions]
        if (
            probabilities.shape != (len(raw_frame), 2)
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or np.any(probabilities > 1)
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-8)
        ):
            raise RuntimeError("LIME prediction callback returned invalid probabilities")
        return probabilities

    def _shap_name(self, transformed_name: str) -> tuple[str, str, str]:
        """Map a transformed feature to its source column and readable label."""
        if transformed_name.startswith("numeric__"):
            source = transformed_name.removeprefix("numeric__")
            return source, transformed_name, FEATURE_LABELS.get(source, source)
        if transformed_name.startswith("categorical__"):
            encoded = transformed_name.removeprefix("categorical__")
            for source in CATEGORICAL_FEATURES:
                prefix = source + "_"
                if encoded.startswith(prefix):
                    raw_code = encoded[len(prefix):]
                    try:
                        code = str(int(float(raw_code)))
                    except (TypeError, ValueError):
                        code = raw_code
                    label = CATEGORY_MAPPINGS.get(source, {}).get(
                        code, f"Code {raw_code}"
                    )
                    return (
                        source,
                        transformed_name,
                        f"{FEATURE_LABELS.get(source, source)}: {label}",
                    )
        return transformed_name, transformed_name, transformed_name

    def explain_shap(self, record: dict[str, Any]) -> ShapExplanation:
        """Explain one record's class-1 decision margin and verify additivity."""
        raw_frame = self.model_service._frame(record)
        transformed = self.preprocessor.transform(raw_frame)
        with self._lock:
            output = self.shap_explainer(transformed)
        values = np.asarray(output.values, dtype=float)
        if values.ndim == 3:
            values = values[:, :, list(self.classifier.classes_).index(1)]
        if values.shape != (1, len(self.transformed_feature_names)):
            raise RuntimeError(f"Unexpected SHAP output shape: {values.shape}")

        bases = np.asarray(output.base_values, dtype=float)
        if bases.ndim == 0:
            base_value = float(bases)
        elif bases.ndim == 1 and bases.size == 1:
            base_value = float(bases[0])
        elif bases.ndim == 1 and bases.size == 2:
            base_value = float(bases[list(self.classifier.classes_).index(1)])
        elif bases.ndim == 2 and bases.shape[0] == 1:
            base_value = float(bases[0, list(self.classifier.classes_).index(1)])
        else:
            raise RuntimeError(f"Unexpected SHAP base-value shape: {bases.shape}")

        contributions = values[0]
        model_output = float(np.asarray(self.classifier.decision_function(transformed)).reshape(-1)[0])
        reconstructed = base_value + float(contributions.sum())
        additivity_error = abs(reconstructed - model_output)
        if not np.isfinite([base_value, model_output, additivity_error]).all():
            raise RuntimeError("SHAP returned non-finite base or output values")
        if not np.all(np.isfinite(contributions)):
            raise RuntimeError("SHAP returned non-finite feature contributions")
        if not np.isclose(reconstructed, model_output, rtol=1e-6, atol=1e-6):
            raise RuntimeError(
                "SHAP additivity check failed for the final classifier's class-1 margin"
            )

        mapped = [
            ShapContribution(
                input_feature=self._shap_name(name)[0],
                transformed_feature=name,
                feature_name=self._shap_name(name)[2],
                value=float(value),
            )
            for name, value in zip(self.transformed_feature_names, contributions)
        ]
        mapped.sort(key=lambda item: abs(item.value), reverse=True)
        return ShapExplanation(
            output_scale="class_1_log_odds",
            base_value=base_value,
            model_output=model_output,
            additivity_error=additivity_error,
            contributions=mapped,
            direction=(
                "Positive values push this model's class-1 log-odds upward; "
                "negative values push them downward toward class 0."
            ),
        )

    def _lime_feature(self, condition: str) -> tuple[str, str]:
        """Return canonical and readable names for a LIME condition."""
        for feature, label in sorted(
            FEATURE_LABELS.items(), key=lambda item: len(item[1]), reverse=True
        ):
            if label in condition:
                return feature, label
        return condition, condition

    def explain_lime(self, record: dict[str, Any]) -> LimeExplanation:
        """Explain the raw-feature neighborhood with a local surrogate."""
        raw_frame = self.model_service._frame(record)
        lime_frame = self._impute_raw(raw_frame)
        lime_row = lime_frame.to_numpy(dtype=float)[0]
        model_probabilities = self._predict_proba_raw(lime_row)
        direct_probabilities = self.model_service.predict_proba(record)
        if not np.allclose(
            model_probabilities[0],
            [direct_probabilities[0], direct_probabilities[1]],
            atol=1e-8,
        ):
            raise RuntimeError("LIME callback does not reproduce the loaded model probability")

        with self._lock:
            # Reset the explainer RNG so repeated records have reproducible neighborhoods.
            self.lime_explainer.random_state = np.random.RandomState(RANDOM_STATE)
            explanation = self.lime_explainer.explain_instance(
                lime_row,
                self._predict_proba_raw,
                labels=(1,),
                num_features=len(self.model_service.raw_feature_columns),
                num_samples=LIME_NUM_SAMPLES,
            )

        lime_probabilities = np.asarray(explanation.predict_proba, dtype=float)
        if (
            lime_probabilities.shape != (2,)
            or not np.isfinite(lime_probabilities).all()
            or np.any(lime_probabilities < 0)
            or np.any(lime_probabilities > 1)
            or not np.isclose(lime_probabilities.sum(), 1.0, atol=1e-8)
        ):
            raise RuntimeError("LIME returned an invalid model probability pair")
        local_prediction_values = np.asarray(explanation.local_pred, dtype=float).reshape(-1)
        if local_prediction_values.size == 0 or not np.isfinite(local_prediction_values).all():
            raise RuntimeError("LIME returned an invalid local surrogate prediction")
        local_prediction = float(local_prediction_values[0])
        score = float(explanation.score)
        if not np.isfinite(score):
            raise RuntimeError("LIME returned a non-finite local score")

        contributions = []
        for condition, weight in explanation.as_list(label=1):
            source_feature, readable_name = self._lime_feature(condition)
            contributions.append(
                LimeContribution(
                    input_feature=source_feature,
                    feature_name=readable_name,
                    condition=condition,
                    weight=float(weight),
                )
            )
        contributions.sort(key=lambda item: abs(item.weight), reverse=True)
        return LimeExplanation(
            explained_class=1,
            local_prediction=local_prediction,
            local_model_score=score,
            class_0_model_probability=float(lime_probabilities[0]),
            class_1_model_probability=float(lime_probabilities[1]),
            samples_used=LIME_NUM_SAMPLES,
            contributions=contributions,
            weight_meaning=(
                "Positive weights support class 1 in LIME's local surrogate; "
                "negative weights oppose class 1. These are approximate local weights."
            ),
            local_prediction_note=(
                "This is LIME's local surrogate output for class 1. It is reported "
                "separately from the fitted model's class-1 probability and may differ."
            ),
        )
