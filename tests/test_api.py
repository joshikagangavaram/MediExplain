"""Integration tests for MediExplain's real FastAPI application."""
from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

import app.main as app_module
from app.api.routes import router
from app.core.config import (
    CATEGORY_MAPPINGS,
    EXPECTED_FEATURES,
    FINAL_MODEL_BUNDLE_PATH,
)
from app.main import app
from app.services.model_service import ModelLoadError


SAMPLE_RECORD = {
    "age": 55,
    "sex": 1,
    "cp": 4,
    "trestbps": 130,
    "chol": 250,
    "fbs": 0,
    "restecg": 1,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 1.2,
    "slope": 2,
    "ca": 0,
    "thal": 3,
}


@pytest.fixture(scope="module")
def client():
    """Run the real application lifespan once for this integration-test module."""
    with TestClient(app) as test_client:
        assert app.state.model_service is not None
        assert app.state.explanation_service is not None
        yield test_client
    # Lifespan shutdown releases the loaded services from application state.
    assert app.state.model_service is None
    assert app.state.explanation_service is None


def _probabilities_are_valid(class_0: float, class_1: float) -> bool:
    return (
        math.isfinite(class_0)
        and math.isfinite(class_1)
        and 0.0 <= class_0 <= 1.0
        and 0.0 <= class_1 <= 1.0
        and math.isclose(class_0 + class_1, 1.0, abs_tol=1e-8)
    )


def _isolated_app() -> FastAPI:
    """Create an app instance that exercises the production lifespan and router."""
    test_app = FastAPI(version="0.1.0", lifespan=app_module.lifespan)
    test_app.include_router(router)
    return test_app


def test_health_reports_model_loaded_after_startup(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_prediction_preflight_allows_local_frontend_origin(client: TestClient) -> None:
    response = client.options(
        "/predict",
        headers={
            "Origin": "http://127.0.0.1:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"
    assert "POST" in response.headers["access-control-allow-methods"]


def test_metadata_describes_the_final_model_and_inputs(client: TestClient) -> None:
    response = client.get("/metadata")

    assert response.status_code == 200
    metadata = response.json()
    assert metadata["model_identifier"] == "final_research_logistic_regression.joblib"
    assert metadata["expected_features"] == list(EXPECTED_FEATURES)
    assert len(metadata["expected_features"]) == 13
    assert metadata["category_mappings"] == CATEGORY_MAPPINGS
    assert "num values 1" in metadata["class_meaning"]["1"]
    assert "Research prototype" in metadata["disclaimer"]


def test_predict_valid_synthetic_record(client: TestClient) -> None:
    response = client.post("/predict", json=SAMPLE_RECORD)

    assert response.status_code == 200
    result = response.json()
    assert result["predicted_class"] in (0, 1)
    assert result["model_identifier"] == "final_research_logistic_regression.joblib"
    assert _probabilities_are_valid(
        result["class_0_probability"], result["class_1_probability"]
    )


@pytest.mark.parametrize(
    ("case", "payload"),
    [
        ("missing", {key: value for key, value in SAMPLE_RECORD.items() if key != "age"}),
        ("extra target", {**SAMPLE_RECORD, "num": 0}),
        ("invalid category", {**SAMPLE_RECORD, "sex": 2}),
    ],
)
def test_predict_rejects_invalid_records(
    client: TestClient, case: str, payload: dict
) -> None:
    response = client.post("/predict", json=payload)

    assert response.status_code == 422, case


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_predict_rejects_non_finite_numeric_values(
    client: TestClient, value: str
) -> None:
    body = json.dumps({**SAMPLE_RECORD, "oldpeak": value}).replace(
        f'"{value}"', value
    )
    response = client.post(
        "/predict",
        content=body,
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422


def test_predict_accepts_nullable_imputed_features(client: TestClient) -> None:
    response = client.post(
        "/predict",
        json={**SAMPLE_RECORD, "ca": None, "thal": None},
    )

    assert response.status_code == 200
    result = response.json()
    assert _probabilities_are_valid(
        result["class_0_probability"], result["class_1_probability"]
    )


def test_predict_does_not_treat_dataset_ranges_as_input_limits(
    client: TestClient,
) -> None:
    response = client.post(
        "/predict",
        json={**SAMPLE_RECORD, "age": 90, "chol": 700, "oldpeak": 7.0},
    )

    assert response.status_code == 200


@pytest.mark.parametrize(
    ("method", "expect_shap", "expect_lime"),
    [
        ("shap", True, False),
        ("lime", False, True),
        ("both", True, True),
    ],
)
def test_explain_requested_methods_and_prediction_parity(
    client: TestClient, method: str, expect_shap: bool, expect_lime: bool
) -> None:
    prediction_response = client.post("/predict", json=SAMPLE_RECORD)
    explanation_response = client.post(
        "/explain",
        json={**SAMPLE_RECORD, "method": method},
    )

    assert prediction_response.status_code == 200
    assert explanation_response.status_code == 200
    prediction = prediction_response.json()
    result = explanation_response.json()
    assert result["prediction"] == prediction
    assert result["requested_method"] == method
    assert (result["shap"] is not None) is expect_shap
    assert (result["lime"] is not None) is expect_lime


def test_shap_contributions_are_finite_and_additive(client: TestClient) -> None:
    response = client.post("/explain", json={**SAMPLE_RECORD, "method": "shap"})

    assert response.status_code == 200
    explanation = response.json()["shap"]
    assert explanation["output_scale"] == "class_1_log_odds"
    assert explanation["additivity_error"] <= 1e-6
    assert explanation["contributions"]
    assert all(math.isfinite(item["value"]) for item in explanation["contributions"])
    assert all(item["input_feature"] in EXPECTED_FEATURES for item in explanation["contributions"])
    # One-hot dimensions remain identified as transformed columns and mapped to inputs.
    assert all(item["transformed_feature"] for item in explanation["contributions"])


def test_lime_probabilities_and_separate_surrogate_output(client: TestClient) -> None:
    response = client.post("/explain", json={**SAMPLE_RECORD, "method": "lime"})

    assert response.status_code == 200
    explanation = response.json()["lime"]
    assert _probabilities_are_valid(
        explanation["class_0_model_probability"],
        explanation["class_1_model_probability"],
    )
    assert math.isfinite(explanation["local_prediction"])
    assert explanation["local_prediction_note"]
    assert explanation["contributions"]
    assert all(math.isfinite(item["weight"]) for item in explanation["contributions"])
    assert all(item["input_feature"] in EXPECTED_FEATURES for item in explanation["contributions"])


def test_explain_rejects_invalid_method_and_feature(client: TestClient) -> None:
    invalid_method = client.post(
        "/explain", json={**SAMPLE_RECORD, "method": "tree"}
    )
    invalid_category = client.post(
        "/explain", json={**SAMPLE_RECORD, "method": "both", "cp": 0}
    )
    extra_target = client.post(
        "/explain", json={**SAMPLE_RECORD, "method": "lime", "num": 1}
    )

    assert invalid_method.status_code == 422
    assert invalid_category.status_code == 422
    assert extra_target.status_code == 422


def test_model_loads_once_and_is_not_refit_or_reloaded_per_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_calls: list[Path] = []
    original_load = joblib.load

    def tracked_load(file: str | Path, *args, **kwargs):
        load_calls.append(Path(file).resolve())
        return original_load(file, *args, **kwargs)

    def fail_fit(*_args, **_kwargs):
        raise AssertionError("A saved model or preprocessor was refit during API use")

    monkeypatch.setattr(joblib, "load", tracked_load)
    monkeypatch.setattr(LogisticRegression, "fit", fail_fit)
    monkeypatch.setattr(ColumnTransformer, "fit", fail_fit)
    monkeypatch.setattr(ColumnTransformer, "fit_transform", fail_fit)

    with TestClient(_isolated_app()) as test_client:
        assert test_client.post("/predict", json=SAMPLE_RECORD).status_code == 200
        assert test_client.post(
            "/explain", json={**SAMPLE_RECORD, "method": "shap"}
        ).status_code == 200
        assert test_client.post(
            "/explain", json={**SAMPLE_RECORD, "method": "lime"}
        ).status_code == 200
        assert test_client.post(
            "/explain", json={**SAMPLE_RECORD, "method": "both"}
        ).status_code == 200

    assert load_calls == [FINAL_MODEL_BUNDLE_PATH.resolve()]


def test_prediction_survives_explanation_initialization_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_explanations(_model_service):
        raise app_module.ExplanationInitializationError("synthetic explainer failure")

    monkeypatch.setattr(app_module, "ExplanationService", fail_explanations)
    with TestClient(_isolated_app()) as test_client:
        assert test_client.get("/health").json()["model_loaded"] is True
        assert test_client.post("/predict", json=SAMPLE_RECORD).status_code == 200
        explanation = test_client.post(
            "/explain", json={**SAMPLE_RECORD, "method": "both"}
        )
        assert explanation.status_code == 503
        assert "synthetic explainer failure" in explanation.json()["detail"]


def test_model_loading_failure_is_reported_clearly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_model_load():
        raise ModelLoadError("synthetic final bundle load failure")

    monkeypatch.setattr(app_module, "ModelService", fail_model_load)
    with TestClient(_isolated_app()) as test_client:
        health = test_client.get("/health")
        prediction = test_client.post("/predict", json=SAMPLE_RECORD)

        assert health.status_code == 200
        assert health.json()["model_loaded"] is False
        assert health.json()["status"] == "degraded"
        assert prediction.status_code == 503
        assert "synthetic final bundle load failure" in prediction.json()["detail"]
