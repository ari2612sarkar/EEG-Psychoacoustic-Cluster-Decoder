// Thin typed wrapper around the FastAPI backend (same origin in production, proxied by Vite in dev).

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const j = await res.json();
      if (j?.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  get: <T,>(path: string) => request<T>(path),
  post: <T,>(path: string, body?: unknown) =>
    request<T>(path, {
      method: "POST",
      headers: body instanceof FormData ? undefined : { "Content-Type": "application/json" },
      body: body instanceof FormData ? body : body === undefined ? undefined : JSON.stringify(body),
    }),
  del: <T,>(path: string) => request<T>(path, { method: "DELETE" }),
};

// ---------------------------------------------------------------- response types (subset used by the UI)

export interface AuditCheck {
  id: string;
  ok: boolean;
  severity?: "error" | "warning" | "info";
  title: string;
  detail: string;
}

export interface Headline {
  best_A?: { model: string; accuracy: number };
  best_B?: { model: string; accuracy: number };
  blind_nested?: number;
  threshold_p05?: number;
  threshold_bonferroni?: number;
  permutation?: { name: string; observed: number; p: number; n_perm: number };
  active_model?: { model_id: string; model_name: string; feature_set_label: string; loso?: { accuracy: number; macro_f1: number }; lco?: { accuracy: number; macro_f1: number } };
}

export interface Overview {
  overview: {
    n_subjects: number;
    n_trials: number;
    n_channels: number;
    n_bands: number;
    n_clips: number;
    channels: string[];
    bands: string[];
    subjects: number[];
    clips: Record<string, number[]>;
    class_counts: Record<string, number>;
    sheets: Record<string, { rows: number; columns: number }>;
  };
  audit: AuditCheck[];
  headline: Headline;
  variance_median: { subject: number; cluster_raw: number; cluster_subject_z: number };
  noise_level: number;
  friedman: Record<string, { n_features: number; n_p05: number; n_q05: number; expected_by_chance: number }>;
  ratings_friedman: { chi2: number; p: number; kendall_w: number };
  silhouette: Record<string, number>;
  artefacts: { outlier_rows_pct: number; trials_with_outlier_pct: number };
}

export interface ModelOption {
  key: string;
  name: string;
  family: string;
  description: string;
  grid: Record<string, string[]>;
  available: boolean;
}

export interface Evaluation {
  accuracy: number;
  macro_f1: number;
  balanced_assignment_accuracy: number;
  n: number;
  n_correct: number;
  binomial_p: number;
  confusion_matrix: number[][];
  per_subject_accuracy: Record<string, number>;
  per_class_recall: Record<string, number>;
  chosen_params: Record<string, number>;
}

export interface ModelCard {
  model_id: string;
  model_key: string;
  model_name: string;
  feature_set: string;
  feature_set_label: string;
  n_features: number;
  final_params: Record<string, unknown>;
  evaluation: Record<string, Evaluation>;
  created_at: string;
  train_seconds: number;
  active?: boolean;
}

export interface Job {
  id: string;
  kind: string;
  params: Record<string, unknown>;
  status: "queued" | "running" | "done" | "failed";
  progress: number;
  message: string;
  log: string[];
  result: ModelCard | null;
  error: string | null;
}

export interface Prediction {
  trial_id: string;
  subject: string | null;
  clip: number | null;
  true: number | null;
  pred: number;
  confidence: number;
  proba: Record<string, number>;
  correct: boolean | null;
  training_trial: string | null;
}

export interface PredictResponse {
  model_id: string;
  model_name: string;
  feature_set: string;
  layout: string;
  n_trials: number;
  warnings: string[];
  predictions: Prediction[];
  scored: { n: number; accuracy: number; confusion_matrix: number[][]; chance: number } | null;
  honest_loso_accuracy: number | null;
}

export interface TrialRow {
  trial_id: string;
  subject: number;
  clip: number;
  cluster: number;
  rating: number;
  order: number;
  oof_pred: number | null;
  oof_proba: number[] | null;
}

export interface TrialProfile {
  trial_id: string;
  subject: number;
  clip: number;
  cluster: number;
  rating: number;
  order: number;
  channels: string[];
  bands: string[];
  absolute: number[][];
  relative: number[][];
  total: number[];
  oof: { pred: number; proba: number[]; model_id: string } | null;
}
