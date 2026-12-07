"""Portable paths and shared dataset metadata for the API."""
from pathlib import Path
import os

MEDIEXPLAIN_CORS_ORIGINS = tuple(
    origin.strip()
    for origin in os.getenv(
        "MEDIEXPLAIN_CORS_ORIGINS",
        "http://127.0.0.1:5173,http://localhost:5173",
    ).split(",")
    if origin.strip()
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FINAL_MODEL_BUNDLE_PATH = (
    PROJECT_ROOT / "models" / "final_research_logistic_regression.joblib"
)
DATASET_PATH = PROJECT_ROOT / "data" / "heart_disease.csv"

EXPECTED_FEATURES = (
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
)

CATEGORY_MAPPINGS = {
    "sex": {"0": "Female", "1": "Male"},
    "cp": {
        "1": "Typical angina",
        "2": "Atypical angina",
        "3": "Non-anginal pain",
        "4": "Asymptomatic",
    },
    "fbs": {"0": "At most 120 mg/dl", "1": "Above 120 mg/dl"},
    "restecg": {
        "0": "Normal",
        "1": "ST-T abnormality",
        "2": "Probable/definite LV hypertrophy",
    },
    "exang": {
        "0": "No exercise-induced angina",
        "1": "Exercise-induced angina",
    },
    "slope": {"1": "Upsloping", "2": "Flat", "3": "Downsloping"},
    "ca": {"0": "0 vessels", "1": "1 vessel", "2": "2 vessels", "3": "3 vessels"},
    "thal": {"3": "Normal", "6": "Fixed defect", "7": "Reversible defect"},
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

OBSERVED_DATASET_RANGES = {
    "age": [29, 77],
    "trestbps": [94, 200],
    "chol": [126, 564],
    "thalach": [71, 202],
    "oldpeak": [0.0, 6.2],
}

ALLOWED_MISSING_FIELDS = ("ca", "thal")
