export type Mode = "baseline" | "public-only" | "tee" | "tnb";

export type Metrics = {
  prompt_n?: number | null;
  generated_n?: number | null;
  total_ms?: number | null;
  throughput_tps?: number | null;
};

export type TrustState = {
  rknpu_measurement: string;
  ta_secret_restore: string;
  protected_inference: string;
  protected_ffn_blocks: number;
  activation_group_blocks: number;
};

export type InferResponse = {
  mode: Mode;
  status: string;
  output: string;
  raw_output?: string;
  metrics: Metrics;
  trust?: TrustState | null;
  evidence: string[];
  logs: string[];
  error_type?: string | null;
  error_summary?: string | null;
};

export type CompareResult = {
  mode: Mode | string;
  status: string;
  semantic_status: string;
  n_predict: number;
  output: string;
  raw_output?: string;
  metrics: Metrics;
  evidence: string[];
  trust?: TrustState | null;
};

export type CompareResponse = {
  prompt: string;
  playback: boolean;
  public_only: CompareResult;
  protected: CompareResult;
};

export type StatusResponse = {
  tee_session: string;
  policy_binding: string;
  rknpu_measurement: string;
  ta_secret_restore: string;
  protected_inference: string;
  protected_ffn_blocks: number;
  activation_group_blocks: number;
  source: string;
};

export type AttackName = "malicious-ca" | "policy-tamper" | "unmeasured-rknpu";

export type AttackSummary = {
  status: string;
  passed: number;
  total: number;
  message: string;
};

export type AttackResult = {
  name: string;
  title: string;
  status: string;
  verdict: string;
  summary: string;
  stages: string[];
  evidence: string[];
  raw_log_path: string;
  raw_log: string[];
};

export type AttackReport = {
  timestamp: string;
  summary: AttackSummary;
  results: AttackResult[];
  fallback: boolean;
  stdout?: string;
  stderr?: string;
};

export type CompareStreamEvent =
  | { type: "phase_start"; phase: "public-only" | "tee" }
  | { type: "chunk"; phase: "public-only" | "tee"; text: string }
  | {
      type: "phase_done";
      phase: "public-only" | "tee";
      semantic_status: string;
      metrics: Metrics;
      evidence: string[];
    }
  | { type: "done"; status: string };

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || `${window.location.protocol}//${window.location.hostname}:8000`;

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    ...init,
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `HTTP ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export function getStatus(): Promise<StatusResponse> {
  return requestJson<StatusResponse>("/api/status");
}

export function stopInference(): Promise<{ stopped: boolean }> {
  return requestJson<{ stopped: boolean }>("/api/stop", { method: "POST" });
}

export function runAttack(name: AttackName | "recommended" | "all"): Promise<AttackReport> {
  return requestJson<AttackReport>(`/api/attack/${name}`, { method: "POST" });
}

export function getLatestAttackReport(): Promise<AttackReport> {
  return requestJson<AttackReport>("/api/attack/latest");
}

export type InferStreamEvent =
  | { type: "start"; mode: Mode }
  | { type: "chunk"; text: string }
  | { type: "done"; result: InferResponse }
  | { type: "session_error"; message: string };

export function streamInfer(
  mode: Mode,
  prompt: string,
  nPredict: number | undefined,
  onEvent: (event: InferStreamEvent) => void,
  onError: (error: Error) => void,
): () => void {
  const params = new URLSearchParams({ mode, prompt });
  if (nPredict) {
    params.set("n_predict", String(nPredict));
  }
  const source = new EventSource(`${API_BASE_URL}/api/infer/stream?${params.toString()}`);

  source.addEventListener("start", (event) => {
    onEvent({ type: "start", ...JSON.parse((event as MessageEvent).data) });
  });
  source.addEventListener("chunk", (event) => {
    onEvent({ type: "chunk", ...JSON.parse((event as MessageEvent).data) });
  });
  source.addEventListener("done", (event) => {
    const data = JSON.parse((event as MessageEvent).data);
    onEvent({ type: "done", result: data });
    source.close();
  });
  source.onerror = () => {
    source.close();
    onError(new Error("SSE stream failed"));
  };

  return () => source.close();
}

export function getSessionStatus(): Promise<{ active: boolean; mode: "tee" }> {
  return requestJson<{ active: boolean; mode: "tee" }>("/api/session/status");
}

export function startSession(): Promise<{ active: boolean; mode: "tee" }> {
  return requestJson<{ active: boolean; mode: "tee" }>("/api/session/start", { method: "POST" });
}

export function stopSession(): Promise<{ stopped: boolean }> {
  return requestJson<{ stopped: boolean }>("/api/session/stop", { method: "POST" });
}

export function streamSessionChat(
  prompt: string,
  nPredict: number | undefined,
  onEvent: (event: InferStreamEvent) => void,
  onError: (error: Error) => void,
): () => void {
  const params = new URLSearchParams({ prompt });
  if (nPredict) {
    params.set("n_predict", String(nPredict));
  }
  const source = new EventSource(`${API_BASE_URL}/api/session/chat/stream?${params.toString()}`);

  source.addEventListener("start", (event) => {
    onEvent({ type: "start", ...JSON.parse((event as MessageEvent).data) });
  });
  source.addEventListener("chunk", (event) => {
    onEvent({ type: "chunk", ...JSON.parse((event as MessageEvent).data) });
  });
  source.addEventListener("done", (event) => {
    const data = JSON.parse((event as MessageEvent).data);
    onEvent({ type: "done", result: data });
    source.close();
  });
  source.addEventListener("session_error", (event) => {
    const data = JSON.parse((event as MessageEvent).data);
    source.close();
    onError(new Error(data.message || "Session stream failed"));
  });
  source.onerror = () => {
    source.close();
    onError(new Error("SSE session stream failed"));
  };

  return () => source.close();
}

export function infer(mode: Mode, prompt: string, nPredict?: number): Promise<InferResponse> {
  return requestJson<InferResponse>("/api/infer", {
    method: "POST",
    body: JSON.stringify({ mode, prompt, n_predict: nPredict }),
  });
}

export function compare(prompt: string, nPredict?: number): Promise<CompareResponse> {
  return requestJson<CompareResponse>("/api/compare", {
    method: "POST",
    body: JSON.stringify({ prompt, n_predict: nPredict }),
  });
}

export function streamCompare(
  prompt: string,
  nPredict: number | undefined,
  onEvent: (event: CompareStreamEvent) => void,
  onError: (error: Error) => void,
): () => void {
  const params = new URLSearchParams({ prompt });
  if (nPredict) {
    params.set("n_predict", String(nPredict));
  }
  const source = new EventSource(`${API_BASE_URL}/api/compare/stream?${params.toString()}`);

  source.addEventListener("phase_start", (event) => {
    onEvent({ type: "phase_start", ...JSON.parse((event as MessageEvent).data) });
  });
  source.addEventListener("chunk", (event) => {
    onEvent({ type: "chunk", ...JSON.parse((event as MessageEvent).data) });
  });
  source.addEventListener("phase_done", (event) => {
    onEvent({ type: "phase_done", ...JSON.parse((event as MessageEvent).data) });
  });
  source.addEventListener("done", (event) => {
    onEvent({ type: "done", ...JSON.parse((event as MessageEvent).data) });
    source.close();
  });
  source.onerror = () => {
    source.close();
    onError(new Error("SSE compare stream failed"));
  };

  return () => source.close();
}
