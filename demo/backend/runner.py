from __future__ import annotations

import fcntl
import os
import resource
import select
import signal
import subprocess
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from queue import Queue, Empty

from config import AppConfig


@dataclass
class RunResult:
    stdout: str
    stderr: str
    returncode: int

    @property
    def combined(self) -> str:
        return self.stdout + "\n" + self.stderr


class CommandRunner:
    def __init__(self, config: AppConfig):
        self._ensure_nofile_limit()
        self.config = config
        self._proc_lock = threading.Lock()
        self._current_proc: subprocess.Popen | None = None

    @staticmethod
    def _ensure_nofile_limit() -> None:
        required = 65536
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = required if hard == resource.RLIM_INFINITY else min(required, hard)
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        if target < required:
            raise RuntimeError(
                f"open-file hard limit is too low: {hard}, required: {required}"
            )

    def build_command(self, mode: str, prompt: str, n_predict: int) -> list[str]:
        continuous = [
            "--single-turn",
            "--no-display-prompt",
            "--no-perf",
            "--skip-chat-parsing",
            "--simple-io",
            "--log-disable",
        ]
        if mode == "baseline":
            return [
                *self.config.llama_cli,
                "-m",
                self.config.model.baseline_model,
                "-p", prompt,
                *continuous,
            ]
        if mode == "public-only":
            return [
                *self.config.llm_tz_run,
                "--mode", "public-only",
                "--policy-id", self.config.model.policy_id,
                "--prompt", prompt,
                "-n", str(n_predict),
                "--",
                *continuous,
            ]
        if mode == "tee":
            return [
                *self.config.llm_tz_run,
                "--mode", "tee",
                "--policy-id", self.config.model.policy_id,
                "--prompt", prompt,
                "--",
                *continuous,
            ]
        if mode == "tnb":
            return [
                *self.config.llm_tz_run,
                "--mode", "tee",
                "--tnb",
                "--policy-id", self.config.model.policy_id,
                "--prompt", prompt,
                "--",
                *continuous,
            ]
        raise ValueError(f"unsupported mode: {mode}")

    def _build_env(self, mode: str) -> dict[str, str]:
        env = os.environ.copy()
        for key in (
            "LLM_TZ_PROFILE",
            "LLM_TZ_PROFILE_SCHED",
            "LLM_TZ_PROFILE_SCHED_SPLITS",
        ):
            env.pop(key, None)
        env["LLM_TZ_BENCH"] = "1"
        env["LLM_TZ_BENCH_LABEL"] = mode
        return env

    def run(self, mode: str, prompt: str, n_predict: int, timeout: int) -> RunResult:
        env = self._build_env(mode)
        proc = subprocess.run(
            self.build_command(mode, prompt, n_predict),
            cwd=self.config.project_root,
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        return RunResult(proc.stdout, proc.stderr, proc.returncode)

    def stream(self, mode: str, prompt: str, n_predict: int, timeout: int) -> Iterator[str]:
        env = self._build_env(mode)
        idle_timeout = self.config.public_only_idle_seconds if mode == "public-only" else timeout
        proc = subprocess.Popen(
            self.build_command(mode, prompt, n_predict),
            cwd=self.config.project_root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            close_fds=True,
            bufsize=0,
            start_new_session=True,
        )
        with self._proc_lock:
            self._current_proc = proc
        fd = proc.stdout.fileno()
        fl = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, fl | os.O_NONBLOCK)
        q: Queue = Queue()
        stop_event = threading.Event()

        def reader():
            try:
                while not stop_event.is_set():
                    ready, _, _ = select.select([fd], [], [], 0.1)
                    if ready:
                        try:
                            data = os.read(fd, 4096)
                        except OSError:
                            break
                        if not data:
                            break
                        q.put(data.decode(errors="ignore"))
            finally:
                q.put(None)  # sentinel

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        try:
            started_at = time.monotonic()
            last_data = 0.0
            while True:
                try:
                    chunk = q.get(timeout=0.1)
                except Empty:
                    if proc.poll() is not None:
                        break
                    if not last_data and time.monotonic() - started_at > timeout:
                        stop_event.set()
                        self._terminate_proc(proc)
                        yield f"\n[推理超时：{timeout} 秒无数据输出，进程已中止]\n"
                        break
                    if last_data and time.monotonic() - last_data > idle_timeout:
                        stop_event.set()
                        self._terminate_proc(proc)
                        if mode == "public-only":
                            yield "\n[未恢复受保护变换，Public-only 输出退化并停止]\n"
                        else:
                            yield f"\n[推理超时：{idle_timeout} 秒无数据输出，进程已中止]\n"
                        break
                    continue
                if chunk is None:
                    break
                yield chunk
                last_data = time.monotonic()
            t.join(timeout=5)
        finally:
            print(f"LLM-TZ-DEBUG: stream finally, proc.poll={proc.poll()}", flush=True)
            stop_event.set()
            if proc.poll() is None:
                print(f"LLM-TZ-DEBUG: killing pgid={proc.pid}", flush=True)
                self._terminate_proc(proc)
                print(f"LLM-TZ-DEBUG: killed", flush=True)
            with self._proc_lock:
                if self._current_proc is proc:
                    self._current_proc = None

    def stop_current(self) -> bool:
        with self._proc_lock:
            proc = self._current_proc
        if proc is None or proc.poll() is not None:
            return False
        self._terminate_proc(proc)
        return True

    def _terminate_proc(self, proc: subprocess.Popen) -> None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except PermissionError:
            subprocess.run(
                ['sudo', '-n', 'kill', '-TERM', f'-{proc.pid}'],
                capture_output=True, check=False,
            )
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=1)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except PermissionError:
            subprocess.run(
                ['sudo', '-n', 'kill', '-9', f'-{proc.pid}'],
                capture_output=True, check=False,
            )
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
