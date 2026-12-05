"""HTTP routes for health, metadata, prediction, and local explanations."""
from fastapi import APIRouter, HTTPException, Request, status

from app.core.config import (
    ALLOWED_MISSING_FIELDS,
    CATEGORY_MAPPINGS,
    EXPECTED_FEATURES,
    OBSERVED_DATASET_RANGES,
)
from app.schemas import (
    ExplanationRequest,
    ExplanationResponse,
    HealthResponse,
    MetadataResponse,
    PredictionRequest,
    PredictionResponse,
)
from app.services.explanation_service import ExplanationService
from app.services.model_service import ModelService

router = APIRouter()


def _model_service(request: Request) -> ModelService:
    service = getattr(request.app.state, "model_service", None)
    if service is None:
        detail = getattr(
            request.app.state,
            "model_load_error",
            "Final model is unavailable.",
        )
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)
    return service


def _explanation_service(request: Request) -> ExplanationService:
    service = getattr(request.app.state, "explanation_service", None)
    if service is None:
        detail = getattr(
            request.app.state,
            "explanation_load_error",
            "Explanation service is unavailable.",
        )
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)
    return service


def _prediction_response(service: ModelService, record: dict) -> PredictionResponse:
    try:
        predicted_class = service.predict(record)
        probabilities = service.predict_proba(record)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed using the loaded final model: {exc}",
        ) from exc
    return PredictionResponse(
        predicted_class=predicted_class,
        class_0_probability=probabilities[0],
        class_1_probability=probabilities[1],
        model_identifier=service.model_identifier,
        class_meaning=(
            "Class 1 means the dataset-derived positive class (original num 1–4); "
            "it is not a diagnosis."
        ),
    )


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Report API status and whether the final model loaded."""
    loaded = getattr(request.app.state, "model_service", None) is not None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        service="MediExplain API",
        version=request.app.version,
        model_loaded=loaded,
    )


@router.get("/metadata", response_model=MetadataResponse)
def metadata(request: Request) -> MetadataResponse:
    """Return feature encodings and observed dataset ranges."""
    service = getattr(request.app.state, "model_service", None)
    identifier = (
        service.model_identifier
        if service is not None
        else "final_research_logistic_regression.joblib"
    )
    return MetadataResponse(
        model_identifier=identifier,
        expected_features=list(EXPECTED_FEATURES),
        category_mappings=CATEGORY_MAPPINGS,
        observed_dataset_ranges=OBSERVED_DATASET_RANGES,
        allowed_missing_fields=list(ALLOWED_MISSING_FIELDS),
        class_meaning={
            "0": "Dataset-derived class for original num=0.",
            "1": "Dataset-derived positive class for original num values 1–4; not a diagnosis.",
        },
        disclaimer=(
            "Research prototype using a small historical dataset. Observed dataset "
            "ranges are descriptive only, not clinical reference ranges. This API "
            "does not provide diagnosis or treatment recommendations."
        ),
    )


@router.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    """Predict one record with the final saved fitted pipeline."""
    return _prediction_response(_model_service(request), payload.model_dump())


@router.post("/explain", response_model=ExplanationResponse)
def explain(payload: ExplanationRequest, request: Request) -> ExplanationResponse:
    """Return the model prediction and requested local model explanations."""
    record = payload.model_dump(exclude={"method"})
    model_service = _model_service(request)
    prediction_response = _prediction_response(model_service, record)
    explanation_service = _explanation_service(request)
    shap_result = None
    lime_result = None
    try:
        if payload.method in ("shap", "both"):
            shap_result = explanation_service.explain_shap(record)
        if payload.method in ("lime", "both"):
            lime_result = explanation_service.explain_lime(record)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"{payload.method.upper()} explanation failed for the loaded final model: {exc}",
        ) from exc
    return ExplanationResponse(
        prediction=prediction_response,
        requested_method=payload.method,
        shap=shap_result,
        lime=lime_result,
        disclaimer=(
            "These are explanations of this specific saved model's behavior. They are "
            "local approximations or feature attributions, not causal or medical explanations."
        ),
    )
