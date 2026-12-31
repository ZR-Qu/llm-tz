from __future__ import annotations

import asyncio
import json
import re
import subprocess
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from config import load_config
from log_parser import extract_output, parse_evidence, parse_metrics, parse_trust, tail_lines
from runner import CommandRunner
from schemas import AttackName, AttackReport, AttackResult, AttackSummary, CompareRequest, CompareResponse, CompareResult, InferRequest, InferResponse, InferenceMode, Metrics, TrustState
from server_runner import TeeServerRunner


config = load_config()
runner = CommandRunner(config)
tee_server = TeeServerRunner(config)
recent_logs: list[str] = []
last_trust_source = "configured"

app = FastAPI(title="LLM-TZ Demo Backend")
inference_lock = asyncio.Lock()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "llm-tz-demo-backend"}


@app.get("/api/status")
def status() -> dict[str, object]:
    return {
        "tee_session": "Active",
        "policy_binding": "Verified",
        "rknpu_measurement": "Configured",
        "ta_secret_restore": "Enabled",
        "protected_inference": "On",
        "protected_ffn_blocks": config.model.protected_ffn_blocks,
        "activation_group_blocks": config.model.activation_group_blocks,
        "source": last_trust_source,
    }


@app.post("/api/stop")
def stop_current() -> dict[str, object]:
    return {"stopped": runner.stop_current()}


@app.get("/api/session/status")
def session_status() -> dict[str, object]:
    return {"active": tee_server.active(), "mode": "tee"}


@app.post("/api/session/start")
async def session_start() -> dict[str, object]:
    if inference_lock.locked():
        if not tee_server.active():
            raise HTTPException(status_code=423, detail="Inference engine is busy. Please wait for the current task to complete.")
        await asyncio.to_thread(tee_server.stop)
        tee_server.reset_chat()
        if not await _wait_inference_idle(5.0):
            raise HTTPException(status_code=423, detail="Previous continuous session is still stopping. Please retry in a moment.")
    try:
        tee_server.reset_chat()
        await asyncio.to_thread(tee_server.start, config.infer_seconds)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"active": True, "mode": "tee"}


@app.post("/api/session/stop")
def session_stop() -> dict[str, object]:
    stopped = tee_server.stop()
    tee_server.reset_chat()
    return {"stopped": stopped}


@app.post("/api/session/reset")
def session_reset() -> dict[str, object]:
    tee_server.reset_chat()
    return {"reset": True}


@app.post("/api/infer", response_model=InferResponse)
async def infer(request: InferRequest) -> InferResponse:
    if inference_lock.locked():
        raise HTTPException(status_code=423, detail="Inference engine is busy. Please wait for the current task to complete.")
    async with inference_lock:
        n_predict = request.n_predict or config.infer_default_n_predict
        result = await asyncio.to_thread(runner.run, request.mode, request.prompt, n_predict, config.infer_seconds)
    _remember_logs(result.combined)
    if result.returncode != 0:
        error_type, error_summary = _classify_error(result.combined)
        return InferResponse(
            mode=request.mode,
            status="error",
            output="",
            metrics=Metrics(),
            evidence=[],
            logs=tail_lines(result.combined, config.max_log_lines),
            error_type=error_type,
            error_summary=error_summary,
        )
    trust = None
    evidence = parse_evidence(result.combined)
    if _is_protected_mode(request.mode):
        trust = parse_trust(
            result.combined,
            config.model.protected_ffn_blocks,
            config.model.activation_group_blocks,
        )
        _mark_verified()
    return InferResponse(
        mode=request.mode,
        status="success",
        output=extract_output(result.combined),
        raw_output=_visible_text(result.combined),
        metrics=parse_metrics(result.combined),
        trust=trust,
        evidence=evidence,
        logs=tail_lines(result.combined, config.max_log_lines),
    )


@app.get("/api/infer/stream")
async def infer_stream(mode: InferenceMode, prompt: str, n_predict: int | None = None) -> StreamingResponse:
    if inference_lock.locked():
        raise HTTPException(status_code=423, detail="Inference engine is busy. Please wait for the current task to complete.")
    count = n_predict or config.infer_default_n_predict

    async def events():
        async with inference_lock:
            try:
                combined = []
                yield _sse("start", {"mode": mode})
                for chunk in runner.stream(mode, prompt, count, config.infer_seconds):
                    combined.append(chunk)
                    visible = _visible_chunk(chunk)
                    if visible:
                        yield _sse("chunk", {"text": visible})
                    await asyncio.sleep(0)
                text = "".join(combined)
                trust = None
                if _is_protected_mode(mode):
                    trust = parse_trust(text, config.model.protected_ffn_blocks, config.model.activation_group_blocks)
                    _mark_verified()
                result = InferResponse(
                    mode=mode,
                    status="success",
                    output=extract_output(text),
                    raw_output=_visible_text(text),
                    metrics=parse_metrics(text),
                    trust=trust,
                    evidence=parse_evidence(text),
                    logs=tail_lines(text, config.max_log_lines),
                )
                _remember_logs(text)
                yield _sse("done", result.model_dump())
            finally:
                runner.stop_current()

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/api/session/chat/stream")
async def session_chat_stream(prompt: str, n_predict: int | None = None) -> StreamingResponse:
    if inference_lock.locked():
        raise HTTPException(status_code=423, detail="Inference engine is busy. Please wait for the current task to complete.")
    count = n_predict or config.infer_default_n_predict

    async def events():
        async with inference_lock:
            completed = False
            try:
                yield _sse("start", {"mode": "tee"})
                chunks: list[str] = []
                queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
                loop = asyncio.get_running_loop()

                def worker() -> None:
                    try:
                        for item in tee_server.stream(prompt, count, config.infer_seconds):
                            loop.call_soon_threadsafe(queue.put_nowait, ("chunk", item))
                    except Exception as exc:
                        loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))
                    finally:
                        loop.call_soon_threadsafe(queue.put_nowait, ("done", ""))

                threading.Thread(target=worker, daemon=True).start()

                while True:
                    event, chunk = await queue.get()
                    if event == "done":
                        break
                    if event == "error":
                        raise RuntimeError(chunk)
                    chunks.append(chunk)
                    yield _sse("chunk", {"text": chunk})
                text = "".join(chunks)
                trust = TrustState(
                    rknpu_measurement="Active",
                    ta_secret_restore="Enabled",
                    protected_inference="On",
                    protected_ffn_blocks=config.model.protected_ffn_blocks,
                    activation_group_blocks=config.model.activation_group_blocks,
                )
                _mark_verified()
                response = InferResponse(
                    mode="tee",
                    status="success",
                    output=text,
                    raw_output=text,
                    metrics=Metrics(),
                    trust=trust,
                    evidence=[],
                    logs=[],
                )
                _remember_logs(text)
                yield _sse("done", response.model_dump())
                completed = True
            except Exception as exc:
                yield _sse("session_error", {"message": str(exc)})
            finally:
                if not completed:
                    await asyncio.to_thread(tee_server.stop)

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/api/compare", response_model=CompareResponse)
async def compare(request: CompareRequest) -> CompareResponse:
    if inference_lock.locked():
        raise HTTPException(status_code=423, detail="Inference engine is busy. Please wait for the current task to complete.")
    async with inference_lock:
        public_n = config.public_only_compare_n_predict
        protected_n = min(
            request.n_predict or config.protected_default_n_predict,
            config.protected_max_n_predict,
        )
        public = await asyncio.to_thread(runner.run, "public-only", request.prompt, public_n, config.compare_seconds)
        protected = await asyncio.to_thread(runner.run, "tee", request.prompt, protected_n, config.compare_seconds)
    _remember_logs(public.combined + "\n" + protected.combined)
    if public.returncode != 0 or protected.returncode != 0:
        combined = public.combined + "\n" + protected.combined
        error_type, error_summary = _classify_error(combined)
        raise HTTPException(
            status_code=500,
            detail={
                "error_type": error_type,
                "error_summary": error_summary,
                "logs": tail_lines(combined, config.max_log_lines),
            },
        )
    _mark_verified()
    return CompareResponse(
        prompt=request.prompt,
        playback=True,
        public_only=_compare_result("public-only", "degraded", public_n, public.combined),
        protected=_compare_result("tee", "restored", protected_n, protected.combined),
    )


@app.get("/api/compare/stream")
async def compare_stream(prompt: str, n_predict: int | None = None) -> StreamingResponse:
    if inference_lock.locked():
        raise HTTPException(status_code=423, detail="Inference engine is busy")
    protected_n = min(n_predict or config.protected_default_n_predict, config.protected_max_n_predict)

    async def events():
        async with inference_lock:
            try:
                combined = []
                for mode, semantic, count in (
                    ("public-only", "degraded", config.public_only_compare_n_predict),
                    ("tee", "restored", protected_n),
                ):
                    yield _sse("phase_start", {"phase": mode})
                    phase_text = []
                    for line in runner.stream(mode, prompt, count, config.compare_seconds):
                        combined.append(line)
                        phase_text.append(line)
                        yield _sse("chunk", {"phase": mode, "text": line})
                        await asyncio.sleep(0)
                    metrics = parse_metrics("".join(phase_text))
                    yield _sse(
                        "phase_done",
                        {
                            "phase": mode,
                            "semantic_status": semantic,
                            "metrics": metrics.model_dump(),
                            "evidence": parse_evidence("".join(phase_text)),
                        },
                    )
                _remember_logs("".join(combined))
                _mark_verified()
                yield _sse("done", {"status": "success"})
            finally:
                runner.stop_current()

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/api/logs/recent")
def logs_recent() -> dict[str, object]:
    return {"logs": recent_logs[-config.max_log_lines :], "truncated": len(recent_logs) > config.max_log_lines}


@app.post("/api/attack/recommended", response_model=AttackReport)
async def run_attack_recommended() -> AttackReport:
    return await _run_attack("recommended")


@app.post("/api/attack/all", response_model=AttackReport)
async def run_attack_all() -> AttackReport:
    return await _run_attack("all")


@app.get("/api/attack/latest", response_model=AttackReport)
def attack_latest() -> AttackReport:
    report = _load_attack_report()
    if report is None:
        raise HTTPException(status_code=404, detail="No attack report is available.")
    report.fallback = True
    return report


@app.post("/api/attack/{name}", response_model=AttackReport)
async def run_attack(name: AttackName) -> AttackReport:
    return await _run_attack(name)


def _compare_result(mode: str, semantic: str, n_predict: int, text: str) -> CompareResult:
    trust = None
    evidence = parse_evidence(text)
    if _is_protected_mode(mode):
        trust = parse_trust(text, config.model.protected_ffn_blocks, config.model.activation_group_blocks)
    return CompareResult(
        mode=mode,
        status="success",
        semantic_status=semantic,
        n_predict=n_predict,
        output=extract_output(text),
        raw_output=_visible_text(text),
        metrics=parse_metrics(text),
        evidence=evidence,
        trust=trust,
    )


def _is_protected_mode(mode: str) -> bool:
    return mode in {"tee", "tnb"}


async def _run_attack(name: str) -> AttackReport:
    if inference_lock.locked():
        raise HTTPException(status_code=423, detail="Inference engine is busy. Please wait for the current task to complete.")
    async with inference_lock:
        proc = await asyncio.to_thread(_run_attack_process, name)
    report = _load_attack_report()
    if proc.returncode == 0 and report is not None:
        report.stdout = proc.stdout
        report.stderr = proc.stderr
        return report
    if report is not None:
        report.fallback = True
        report.stdout = proc.stdout
        report.stderr = proc.stderr
        return report
    raise HTTPException(
        status_code=500,
        detail={
            "error_summary": "攻击验证脚本运行失败，且没有可用的 latest fallback。",
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        },
    )


def _run_attack_process(name: str) -> subprocess.CompletedProcess[str]:
    script = Path(config.project_root) / "AttackValidation" / "llm_tz_attack_demo.sh"
    return subprocess.run(
        [str(script), name, "--policy-id", config.model.policy_id],
        cwd=config.project_root,
        text=True,
        capture_output=True,
        timeout=config.attack_seconds,
        check=False,
    )


def _load_attack_report() -> AttackReport | None:
    path = Path(config.project_root) / "AttackValidation" / "reports" / "latest.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    results = []
    for item in raw.get("results", []):
        raw_log = []
        raw_log_path = item.get("raw_log_path") or ""
        if raw_log_path:
            log_path = Path(config.project_root) / raw_log_path
            if log_path.exists():
                raw_log = tail_lines(log_path.read_text(encoding="utf-8", errors="ignore"), config.max_log_lines)
        results.append(
            AttackResult(
                name=item.get("name", ""),
                title=item.get("title", ""),
                status=item.get("status", "ready"),
                verdict=item.get("verdict", ""),
                summary=item.get("summary", ""),
                stages=item.get("stages", []),
                evidence=item.get("evidence", []),
                raw_log_path=raw_log_path,
                raw_log=raw_log,
            )
        )
    summary = raw.get("summary") or {}
    return AttackReport(
        timestamp=raw.get("timestamp", ""),
        summary=AttackSummary(
            status=summary.get("status", "ready"),
            passed=int(summary.get("passed", 0)),
            total=int(summary.get("total", 0)),
            message=summary.get("message", ""),
        ),
        results=results,
    )


def _remember_logs(text: str) -> None:
    global recent_logs
    recent_logs = tail_lines(text, config.max_log_lines)


def _mark_verified() -> None:
    global last_trust_source
    last_trust_source = "last_successful_protected_run"


async def _wait_inference_idle(timeout: float) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout
    while inference_lock.locked() and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.1)
    return not inference_lock.locked()


def _sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _visible_chunk(line: str) -> str:
    return _visible_text(line)


def _visible_text(text: str) -> str:
    text = _strip_runtime_noise(text)
    chunks = []
    for raw in text.splitlines(keepends=True):
        stripped = raw.strip()
        if not stripped or stripped.startswith(("LLM_TZ_", "LLM-TZ: TNB timings", "LLM-TZ: TNB core timings", "[ Prompt:", "build      :", "model      :", "modalities :", "available commands:", "Loading model", "Exiting", "llama_memory_breakdown_print:")):
            continue
        if stripped.startswith(">") or stripped.startswith("/"):
            continue
        if set(stripped) <= {"▄", "█", "▀", " ", "╗", "╝", "╚", "═", "|", "-", "+"}:
            continue
        chunks.append(raw)
    return "".join(chunks)


PROFILE_RE = re.compile(r"LLM_TZ_PROFILE[^\r\n]*(?:\r?\n)?")


def _strip_runtime_noise(text: str) -> str:
    return PROFILE_RE.sub("", text)


def _classify_error(text: str) -> tuple[str, str]:
    lower = text.lower()
    if "failed to allocate handle" in lower:
        return ("rknpu_allocation_failed", "RKNPU 内存句柄分配失败，可能存在并发推理进程或 NPU 资源未释放。建议：等待当前推理结束，或重启后端/清理残留 llama 进程后重试。")
    if "bad address" in lower:
        return ("rknpu_bad_address", "RKNPU 返回 Bad address，驱动或内存状态异常。建议：重启设备后重试。")
    if "compute error" in lower:
        return ("compute_error", "模型推理发生 compute error，可能是模型/权重/策略不匹配导致。")
    if "ggml_assert" in lower or "ggml_abort" in lower:
        return ("ggml_assert", "GGML/RKNPU 张量分配失败，当前运行环境可能没有准备好。")
    if "permission denied" in lower:
        return ("permission_denied", "权限不足，TEE 路径需要预先完成 sudo 认证和设备权限配置。")
    return ("unknown_error", "LLM-TZ 运行失败，请查看详细日志。")


def _failure_message(text: str) -> str:
    _, msg = _classify_error(text)
    return msg
