from typing import Literal

from pydantic import BaseModel, Field


InferenceMode = Literal["baseline", "public-only", "tee", "tnb"]


class InferRequest(BaseModel):
    mode: InferenceMode = "tee"
    prompt: str = Field(..., min_length=1, max_length=8192)
    n_predict: int | None = Field(default=None, ge=1, le=512)


class CompareRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8192)
    n_predict: int | None = Field(default=None, ge=1, le=512)


class Metrics(BaseModel):
    prompt_n: int | None = None
    generated_n: int | None = None
    total_ms: float | None = None
    throughput_tps: float | None = None


class TrustState(BaseModel):
    rknpu_measurement: str = "Configured"
    ta_secret_restore: str = "Configured"
    protected_inference: str = "Configured"
    protected_ffn_blocks: int = 0
    activation_group_blocks: int = 0


class InferResponse(BaseModel):
    mode: InferenceMode
    status: str
    output: str
    raw_output: str = ""
    metrics: Metrics
    trust: TrustState | None = None
    evidence: list[str] = []
    logs: list[str] = []
    error_type: str | None = None
    error_summary: str | None = None


class CompareResult(BaseModel):
    mode: str
    status: str
    semantic_status: str
    n_predict: int
    output: str
    raw_output: str = ""
    metrics: Metrics
    evidence: list[str] = []
    trust: TrustState | None = None


class CompareResponse(BaseModel):
    prompt: str
    playback: bool = False
    public_only: CompareResult
    protected: CompareResult


AttackName = Literal["malicious-ca", "policy-tamper", "unmeasured-rknpu"]


class AttackSummary(BaseModel):
    status: str = "ready"
    passed: int = 0
    total: int = 0
    message: str = ""


class AttackResult(BaseModel):
    name: str
    title: str
    status: str
    verdict: str = ""
    summary: str = ""
    stages: list[str] = []
    evidence: list[str] = []
    raw_log_path: str = ""
    raw_log: list[str] = []


class AttackReport(BaseModel):
    timestamp: str = ""
    summary: AttackSummary = AttackSummary()
    results: list[AttackResult] = []
    fallback: bool = False
    stdout: str = ""
    stderr: str = ""
