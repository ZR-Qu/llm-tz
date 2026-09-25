from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterator
from typing import Any

from config import AppConfig


@dataclass
class ServerResult:
    text: str
    logs: str = ""


class TeeServerRunner:
    def __init__(self, config: AppConfig):
        self.config = config
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._messages: list[dict[str, str]] = []
        self._log_path = Path(f"/tmp/llmtz-demo-llama-server-{os.getuid()}.log")

    def complete(self, prompt: str, n_predict: int, timeout: int) -> ServerResult:
        self._ensure_started(timeout)
        self._messages.append({"role": "user", "content": prompt})
        payload = {
            "messages": self._messages,
            "max_tokens": n_predict,
            "temperature": 0.7,
            "stream": False,
        }
        data = self._post_json("/v1/chat/completions", payload, timeout)
        text = _extract_chat_text(data)
        if text:
            self._messages.append({"role": "assistant", "content": text})
        return ServerResult(text=text, logs="LLM-TZ server mode: tee llama-server active")

    def stream(self, prompt: str, n_predict: int, timeout: int) -> Iterator[str]:
        self._ensure_started(timeout)
        self._messages.append({"role": "user", "content": prompt})
        payload = {
            "messages": self._messages,
            "max_tokens": n_predict,
            "temperature": 0.7,
            "stream": True,
        }
        chunks: list[str] = []
        for chunk in self._post_stream("/v1/chat/completions", payload, timeout):
            chunks.append(chunk)
            yield chunk
        text = "".join(chunks).strip()
        if text:
            self._messages.append({"role": "assistant", "content": text})

    def start(self, timeout: int) -> None:
        self._ensure_started(timeout)

    def reset_chat(self) -> None:
        self._messages.clear()

    def active(self) -> bool:
        return self._is_ready()

    def evidence(self) -> list[str]:
        if not self._log_path.exists():
            return []
        lines = self._log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        evidence = [
            line.strip()
            for line in lines
            if line.startswith("LLM-TZ:")
            and (
                "RKNPU protected session" in line
                or "enabled protected-linear" in line
                or "enabled activation group" in line
                or "protection active" in line
            )
        ]
        return evidence[-8:]

    def stop(self) -> bool:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is None or proc.poll() is not None:
            return self._stop_external()
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return self._stop_external()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                return self._stop_external()
            proc.wait(timeout=5)
        return True

    def _stop_external(self) -> bool:
        if not self._is_ready():
            return False
        proc = subprocess.run(
            ["sudo", "-n", "/usr/local/bin/llm-tz-server-stop"],
            cwd=self.config.project_root,
            text=True,
            capture_output=True,
            check=False,
        )
        return proc.returncode == 0

    def _ensure_started(self, timeout: int) -> None:
        if self._is_ready():
            return
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            self._proc = self._start_process()
        self._wait_until_ready(timeout)

    def _start_process(self) -> subprocess.Popen:
        cmd = [
            "sudo",
            "-n",
            "/usr/local/bin/llm-tz-server-run",
        ]
        log = open(self._log_path, "ab", buffering=0)
        return subprocess.Popen(
            cmd,
            cwd=self.config.project_root,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            close_fds=True,
            start_new_session=True,
        )

    def _wait_until_ready(self, timeout: int) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                proc = self._proc
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
            if self._is_ready():
                return
            else:
                time.sleep(0.2)
        raise TimeoutError("timed out waiting for llama-server")

    def _is_ready(self) -> bool:
        try:
            with socket.create_connection(
                (self.config.tee_server_host, self.config.tee_server_port),
                timeout=1,
            ):
                pass
            req = urllib.request.Request(
                f"http://{self.config.tee_server_host}:{self.config.tee_server_port}/health",
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=1) as resp:
                return 200 <= resp.status < 300
        except (OSError, urllib.error.URLError):
            return False

    def _post_json(self, path: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://{self.config.tee_server_host}:{self.config.tee_server_port}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server HTTP {exc.code}: {detail}") from exc

    def _post_stream(self, path: str, payload: dict[str, Any], timeout: int) -> Iterator[str]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://{self.config.tee_server_host}:{self.config.tee_server_port}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                in_reasoning = False
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    if line.startswith("data:"):
                        line = line[5:].strip()
                    if line == "[DONE]":
                        break
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    reasoning, content = _extract_stream_parts(data)
                    if reasoning:
                        if not in_reasoning:
                            in_reasoning = True
                            yield "<think>\n"
                        yield reasoning
                    if content:
                        if in_reasoning:
                            in_reasoning = False
                            yield "\n</think>\n"
                        yield content
                if in_reasoning:
                    yield "\n</think>\n"
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server HTTP {exc.code}: {detail}") from exc


def _read_runner_conf() -> dict[str, str]:
    path = Path("/etc/llm-tz/runner.conf")
    result: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        result[key] = value.strip().strip("'\"")
    for key in ("TEEC_LIBRARY_PATH", "POLICY_DIR"):
        if key not in result:
            raise RuntimeError(f"missing {key} in {path}")
    return result


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_policy_path(policy_path: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return policy_path.parent / path


def _extract_completion_text(data: dict[str, Any]) -> str:
    content = data.get("content")
    if isinstance(content, str):
        return content.strip()
    text = data.get("text")
    return text.strip() if isinstance(text, str) else ""


def _extract_chat_text(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return _extract_completion_text(data)
    message = choices[0].get("message") or {}
    reasoning = message.get("reasoning_content")
    content = message.get("content")
    parts = []
    if isinstance(reasoning, str) and reasoning.strip():
        parts.append("<think>\n" + reasoning.strip() + "\n</think>")
    if isinstance(content, str) and content.strip():
        parts.append(content.strip())
    return "\n".join(parts)


def _extract_stream_parts(data: dict[str, Any]) -> tuple[str, str]:
    choices = data.get("choices") or []
    if choices:
        delta = choices[0].get("delta") or {}
        reasoning = delta.get("reasoning_content")
        content = delta.get("content")
        return (
            reasoning if isinstance(reasoning, str) else "",
            content if isinstance(content, str) else "",
        )
    content = data.get("content")
    return "", content if isinstance(content, str) else ""
