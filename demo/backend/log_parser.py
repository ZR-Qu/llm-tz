from __future__ import annotations

import re

from schemas import Metrics, TrustState


BENCH_RE = re.compile(r"LLM_TZ_BENCH\s+([^\n\r]*)")
KEY_RE = re.compile(
    r"(label|prompt_n|generated_n|ttft_ms|generation_ms|total_ms|throughput_tps)="
    r"(.*?)(?=(?:label|prompt_n|generated_n|ttft_ms|generation_ms|total_ms|throughput_tps)=|[\t\r\n ]|$)"
)


def tail_lines(text: str, limit: int) -> list[str]:
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-limit:]


def parse_metrics(text: str) -> Metrics:
    matches = list(BENCH_RE.finditer(text))
    if not matches:
        return Metrics()
    row: dict[str, str] = {}
    for key, value in KEY_RE.findall(matches[-1].group(1).strip()):
        row[key] = value
    return Metrics(
        prompt_n=_int_or_none(row.get("prompt_n")),
        generated_n=_int_or_none(row.get("generated_n")),
        total_ms=_float_or_none(row.get("total_ms")),
        throughput_tps=_float_or_none(row.get("throughput_tps")),
    )


def extract_output(stdout: str) -> str:
    lines = []
    skip_prefixes = (
        "LLM_TZ_BENCH",
        "LLM-TZ:",
        "[ Prompt:",
        "build      :",
        "model      :",
        "modalities :",
        "available commands:",
        "Loading model",
        "Exiting",
        "llama_memory_breakdown_print:",
    )
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line or line.startswith(skip_prefixes):
            continue
        if line.startswith(">") or line.startswith("/"):
            continue
        if set(line) <= {"▄", "█", "▀", " ", "╗", "╝", "╚", "═"}:
            continue
        lines.append(raw)
    return "\n".join(lines).strip()


def parse_evidence(text: str) -> list[str]:
    evidence = []
    patterns = [
        "RKNPU protected session active",
        "TA secret restore gate",
        "enabled protected-linear",
        "enabled activation group",
        "protection active",
        "TNB direct registered-weight path active",
        "TNB cached slot-select",
        "TNB protected-linear",
        "TNB host I/O fused",
    ]
    for line in text.splitlines():
        if any(pattern in line for pattern in patterns):
            evidence.append(line.strip())
    return evidence[-8:]


def parse_trust(text: str, protected_ffn_blocks: int, activation_group_blocks: int) -> TrustState:
    session = "Active" if "RKNPU protected session active" in text else "Configured"
    restore = "Enabled" if "TA secret restore gate" in text else "Configured"
    protected = "On" if "protection active" in text else "Configured"
    return TrustState(
        rknpu_measurement=session,
        ta_secret_restore=restore,
        protected_inference=protected,
        protected_ffn_blocks=protected_ffn_blocks,
        activation_group_blocks=activation_group_blocks,
    )


def _int_or_none(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _float_or_none(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None
