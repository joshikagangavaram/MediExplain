"""FastAPI application entry point and model/explainer lifecycle."""
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import MEDIEXPLAIN_CORS_ORIGINS
from app.services.explanation_service import (
    ExplanationInitializationError,
    ExplanationService,
)
from app.services.model_service import ModelLoadError, ModelService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load the final model and prepare reusable explainers once per startup."""
    application.state.model_service = None
    application.state.explanation_service = None
    application.state.model_load_error = None
    application.state.explanation_load_error = None
    try:
        model_service = ModelService()
        application.state.model_service = model_service
        try:
            application.state.explanation_service = ExplanationService(model_service)
        except ExplanationInitializationError as exc:
            application.state.explanation_load_error = str(exc)
            logger.exception("MediExplain explanation tools failed to initialize")
    except ModelLoadError as exc:
        application.state.model_load_error = str(exc)
        application.state.explanation_load_error = (
            "Explanation service is unavailable because the final model did not load."
        )
        logger.exception("MediExplain final model failed to load")
    try:
        yield
    finally:
        application.state.explanation_service = None
        application.state.model_service = None


app = FastAPI(
    title="MediExplain API",
    description=(
        "A research prototype API for predictions and model-specific explanations "
        "from a saved heart-disease classification model. It is not a diagnostic system."
    ),
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(MEDIEXPLAIN_CORS_ORIGINS),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Accept", "Content-Type"],
)


@app.exception_handler(RequestValidationError)
async def request_validation_error(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return JSON-safe validation details without echoing invalid values."""
    safe_errors = [
        {
            "loc": list(error.get("loc", ())),
            "msg": error.get("msg", "Invalid input"),
            "type": error.get("type", "value_error"),
        }
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": safe_errors})


app.include_router(router)
