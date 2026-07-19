from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


CONFIG_PATH = Path(__file__).with_name("config.yaml")


@dataclass(frozen=True)
class ModelConfig:
    key: str
    display_name: str
    baseline_model: str
    policy_id: str
    protected_ffn_blocks: int
    activation_group_blocks: int


@dataclass(frozen=True)
class AppConfig:
    project_root: str
    llama_cli: list[str]
    llama_server: list[str]
    llm_tz_run: list[str]
    model: ModelConfig
    tee_server_enabled: bool
    tee_server_host: str
    tee_server_port: int
    tee_server_ctx_size: int
    infer_seconds: int
    compare_seconds: int
    attack_seconds: int
    default_mode: str
    infer_default_n_predict: int
    public_only_compare_n_predict: int
    protected_default_n_predict: int
    protected_max_n_predict: int
    public_only_idle_seconds: int
    max_log_lines: int


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"invalid config: {path}")
    return data


def load_config(path: Path = CONFIG_PATH) -> AppConfig:
    data = _read_yaml(path)
    models = data.get("models") or {}
    default_model = models.get("default")
    if not default_model or default_model not in models:
        raise ValueError("models.default must name a configured model")
    raw_model = models[default_model]
    model = ModelConfig(
        key=default_model,
        display_name=raw_model["display_name"],
        baseline_model=raw_model["baseline_model"],
        policy_id=raw_model["policy_id"],
        protected_ffn_blocks=int(raw_model.get("protected_ffn_blocks", 0)),
        activation_group_blocks=int(raw_model.get("activation_group_blocks", 0)),
    )
    commands = data.get("commands") or {}
    timeouts = data.get("timeouts") or {}
    demo = data.get("demo") or {}
    return AppConfig(
        project_root=data["project_root"],
        llama_cli=shlex.split(commands["llama_cli"]),
        llama_server=shlex.split(commands.get("llama_server", "")),
        llm_tz_run=shlex.split(commands["llm_tz_run"]),
        model=model,
        tee_server_enabled=bool((data.get("server") or {}).get("tee_enabled", False)),
        tee_server_host=str((data.get("server") or {}).get("host", "127.0.0.1")),
        tee_server_port=int((data.get("server") or {}).get("port", 18088)),
        tee_server_ctx_size=int((data.get("server") or {}).get("ctx_size", 2048)),
        infer_seconds=int(timeouts.get("infer_seconds", 300)),
        compare_seconds=int(timeouts.get("compare_seconds", 600)),
        attack_seconds=int(timeouts.get("attack_seconds", 120)),
        default_mode=str(demo.get("default_mode", "tee")),
        infer_default_n_predict=int(demo.get("infer_default_n_predict", 128)),
        public_only_compare_n_predict=int(demo.get("public_only_compare_n_predict", 48)),
        protected_default_n_predict=int(demo.get("protected_default_n_predict", 128)),
        protected_max_n_predict=int(demo.get("protected_max_n_predict", 512)),
        public_only_idle_seconds=int(demo.get("public_only_idle_seconds", 8)),
        max_log_lines=int(demo.get("max_log_lines", 100)),
    )
