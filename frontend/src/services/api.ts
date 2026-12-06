export interface ApiHealth {
  status: "ok" | "degraded";
  service: string;
  version: string;
  model_loaded: boolean;
}

export interface ModelMetadata {
  model_identifier: string;
  expected_features: string[];
  category_mappings: Record<string, Record<string, string>>;
  observed_dataset_ranges: Record<string, number[]>;
  allowed_missing_fields: string[];
  class_meaning: Record<string, string>;
  disclaimer: string;
}

export interface PredictionPayload {
  age: number;
  sex: 0 | 1;
  cp: 1 | 2 | 3 | 4;
  trestbps: number;
  chol: number;
  fbs: 0 | 1;
  restecg: 0 | 1 | 2;
  thalach: number;
  exang: 0 | 1;
  oldpeak: number;
  slope: 1 | 2 | 3;
  ca: 0 | 1 | 2 | 3 | null;
  thal: 3 | 6 | 7 | null;
}

export interface PredictionResponse {
  predicted_class: 0 | 1;
  class_0_probability: number;
  class_1_probability: number;
  model_identifier: string;
  class_meaning: string;
}

export type ExplanationMethod = "shap" | "lime" | "both";

export interface ShapContribution {
  input_feature: string;
  transformed_feature: string;
  feature_name: string;
  value: number;
}

export interface ShapExplanation {
  output_scale: "class_1_log_odds";
  base_value: number;
  model_output: number;
  additivity_error: number;
  contributions: ShapContribution[];
  direction: string;
}

export interface LimeContribution {
  input_feature: string;
  feature_name: string;
  condition: string;
  weight: number;
}

export interface LimeExplanation {
  explained_class: 1;
  local_prediction: number;
  local_model_score: number;
  class_0_model_probability: number;
  class_1_model_probability: number;
  samples_used: number;
  contributions: LimeContribution[];
  weight_meaning: string;
  local_prediction_note: string;
}

export interface ExplanationResponse {
  prediction: PredictionResponse;
  requested_method: ExplanationMethod;
  shap: ShapExplanation | null;
  lime: LimeExplanation | null;
  disclaimer: string;
}

const apiBaseUrl = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${apiBaseUrl}${path}`, {
      ...init,
      headers: { Accept: "application/json", ...init?.headers },
    });
  } catch {
    throw new Error("Cannot reach the MediExplain API. Check that it is running and the API URL is correct.");
  }

  if (!response.ok) {
    let message = `The API returned an error (HTTP ${response.status}).`;
    try {
      const body: { detail?: unknown } = await response.json();
      if (typeof body.detail === "string") message = body.detail;
      else if (Array.isArray(body.detail)) {
        const messages = body.detail
          .map((item: { msg?: unknown }) => typeof item?.msg === "string" ? item.msg : "")
          .filter(Boolean);
        if (messages.length) message = messages.join(" ");
      }
    } catch {
      // Keep the status message when an error response is not JSON.
    }
    throw new Error(message);
  }

  return response.json() as Promise<T>;
}

export function getApiHealth(): Promise<ApiHealth> {
  return requestJson<ApiHealth>("/health");
}

export function getModelMetadata(): Promise<ModelMetadata> {
  return requestJson<ModelMetadata>("/metadata");
}

export function requestPrediction(payload: PredictionPayload): Promise<PredictionResponse> {
  return requestJson<PredictionResponse>("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function requestExplanation(
  payload: PredictionPayload & { method: ExplanationMethod },
): Promise<ExplanationResponse> {
  return requestJson<ExplanationResponse>("/explain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
