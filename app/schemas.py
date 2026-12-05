"""Structured request and response models for MediExplain API."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
Probability = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


class StrictRequestModel(BaseModel):
    """Base request that rejects coercion and unknown fields."""

    model_config = ConfigDict(extra="forbid", strict=True)


class HealthResponse(BaseModel):
    """API status and model readiness."""

    status: Literal["ok", "degraded"]
    service: str
    version: str
    model_loaded: bool


class MetadataResponse(BaseModel):
    """Model input and dataset reference metadata."""

    model_identifier: str
    expected_features: list[str]
    category_mappings: dict[str, dict[str, str]]
    observed_dataset_ranges: dict[str, list[float]]
    allowed_missing_fields: list[str]
    class_meaning: dict[str, str]
    disclaimer: str


class PredictionRequest(StrictRequestModel):
    """One raw record with exactly the model's 13 input features."""

    age: Annotated[int, Field(description="Age in years.")]
    sex: Literal[0, 1]
    cp: Literal[1, 2, 3, 4]
    trestbps: Annotated[int, Field(description="Resting blood pressure, mm Hg.")]
    chol: Annotated[int, Field(description="Serum cholesterol, mg/dl.")]
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: Annotated[int, Field(description="Maximum heart rate.")]
    exang: Literal[0, 1]
    oldpeak: FiniteFloat
    slope: Literal[1, 2, 3]
    ca: Literal[0, 1, 2, 3] | None
    thal: Literal[3, 6, 7] | None


class PredictionResponse(BaseModel):
    """Prediction and model probabilities, with the target meaning stated."""

    predicted_class: Literal[0, 1]
    class_0_probability: Probability
    class_1_probability: Probability
    model_identifier: str
    class_meaning: str


class ExplanationRequest(PredictionRequest):
    """Strict raw-feature record plus the requested explanation method."""

    method: Literal["shap", "lime", "both"]


class ShapContribution(BaseModel):
    """One transformed-feature SHAP contribution mapped to its raw input."""

    input_feature: str
    transformed_feature: str
    feature_name: str
    value: FiniteFloat


class ShapExplanation(BaseModel):
    """Local class-1 SHAP decomposition on the classifier log-odds scale."""

    output_scale: Literal["class_1_log_odds"]
    base_value: FiniteFloat
    model_output: FiniteFloat
    additivity_error: FiniteFloat
    contributions: list[ShapContribution]
    direction: str


class LimeContribution(BaseModel):
    """A raw-feature condition and its signed local-surrogate weight."""

    input_feature: str
    feature_name: str
    condition: str
    weight: FiniteFloat


class LimeExplanation(BaseModel):
    """Local LIME surrogate output and separate fitted-model probabilities."""

    explained_class: Literal[1]
    local_prediction: FiniteFloat
    local_model_score: FiniteFloat
    class_0_model_probability: Probability
    class_1_model_probability: Probability
    samples_used: int
    contributions: list[LimeContribution]
    weight_meaning: str
    local_prediction_note: str


class ExplanationResponse(BaseModel):
    """Prediction and requested model-specific local explanations."""

    prediction: PredictionResponse
    requested_method: Literal["shap", "lime", "both"]
    shap: ShapExplanation | None
    lime: LimeExplanation | None
    disclaimer: str
