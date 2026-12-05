"""Load and query the final saved MediExplain model pipeline."""
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from app.core.config import EXPECTED_FEATURES, FINAL_MODEL_BUNDLE_PATH


class ModelLoadError(RuntimeError):
    """Raised when the final saved model bundle is unavailable or invalid."""


class ModelService:
    """Loads the final model once and serves predictions without fitting."""

    def __init__(self, model_path: Path = FINAL_MODEL_BUNDLE_PATH) -> None:
        self.model_path = Path(model_path)
        try:
            bundle = joblib.load(self.model_path)
            if not isinstance(bundle, dict):
                raise TypeError("bundle must be a dictionary")
            pipeline = bundle.get("pipeline")
            if not isinstance(pipeline, Pipeline):
                raise TypeError("bundle does not contain an sklearn Pipeline under 'pipeline'")
            raw_columns = bundle.get("raw_feature_columns")
            if not isinstance(raw_columns, (list, tuple)):
                raise TypeError("bundle is missing its raw_feature_columns list")
            columns = list(raw_columns)
            if len(columns) != 13 or len(set(columns)) != 13:
                raise ValueError("bundle must define exactly 13 unique raw feature columns")
            if set(columns) != set(EXPECTED_FEATURES):
                raise ValueError("bundle raw feature columns do not match the API feature schema")
            if not callable(getattr(pipeline, "predict", None)):
                raise TypeError("saved pipeline does not provide predict()")
            if not callable(getattr(pipeline, "predict_proba", None)):
                raise TypeError("saved pipeline does not provide predict_proba()")
            classes = list(pipeline.classes_)
            if set(classes) != {0, 1}:
                raise ValueError(f"expected binary classes 0 and 1; found {classes!r}")
            self.pipeline = pipeline
            self.raw_feature_columns = columns
            self.model_name = str(bundle.get("model_name", "Logistic Regression"))
            self.model_identifier = self.model_path.name
        except Exception as exc:
            raise ModelLoadError(
                f"Could not load final model bundle at '{self.model_path}': {exc}"
            ) from exc

    def _frame(self, record: dict[str, Any]) -> pd.DataFrame:
        """Build a one-row frame in the exact persisted feature order."""
        row = {
            column: (np.nan if record[column] is None else record[column])
            for column in self.raw_feature_columns
        }
        return pd.DataFrame([row], columns=self.raw_feature_columns)

    def predict(self, record: dict[str, Any]) -> int:
        """Return the predicted binary class for one validated raw record."""
        result = np.asarray(self.pipeline.predict(self._frame(record)))
        if result.shape != (1,) or result[0] not in (0, 1):
            raise RuntimeError("The saved model returned an invalid class prediction.")
        return int(result[0])

    def predict_proba(self, record: dict[str, Any]) -> dict[int, float]:
        """Return finite class probabilities keyed by class label."""
        raw = np.asarray(self.pipeline.predict_proba(self._frame(record)), dtype=float)
        if raw.shape != (1, 2):
            raise RuntimeError("The saved model returned probabilities with an invalid shape.")
        classes = [int(value) for value in self.pipeline.classes_]
        values = raw[0]
        if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
            raise RuntimeError("The saved model returned non-finite or out-of-range probabilities.")
        if not np.isclose(values.sum(), 1.0, atol=1e-8):
            raise RuntimeError("The saved model probabilities do not sum to one.")
        return {label: float(value) for label, value in zip(classes, values)}
