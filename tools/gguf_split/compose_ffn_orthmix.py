#!/usr/bin/env python3
"""Compose an existing protected-linear package with group_orthogonal_mix.

The source package is read-only.  A new package is published atomically only
after the orthmix stage and the combined version-3 Meta/Policy have passed
their local identity checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


REPO_ROOT = Path(__file__).resolve().parents[2]
ORTHMIX_TOOL = REPO_ROOT / "tools" / "gguf_split" / "obfuscate_group_orthogonal_mix.py"
BLOCKS = (0, 13, 27)
GROUP_SIZE = 32


class ComposeError(ValueError):
    pass


def public_model_name(value: str) -> str:
    if Path(value).name != value or "/" in value or "\\" in value or not value.endswith(".gguf"):
        raise argparse.ArgumentTypeError("--public-model-name must be a filename ending in .gguf")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def policy_binding(policy_id: str) -> str:
    if not policy_id or policy_id.strip() != policy_id:
        raise ComposeError("--policy-id must be a non-empty canonical identifier")
    return hashlib.sha256(b"llm-tz-policy-id-v1\0" + policy_id.encode()).hexdigest()


def load_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ComposeError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ComposeError(f"JSON root must be an object: {path}")
    return value


def require_sha256(value: object, field: str) -> str:
    text = str(value)
    if len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
        raise ComposeError(f"{field} must be a lowercase SHA-256")
    return text


def resolve_ref(root: Path, value: object, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ComposeError(f"missing {field}")
    path = (root / value).resolve()
    if root not in path.parents and path != root:
        raise ComposeError(f"{field} escapes the package root")
    return path


def load_ffn_package(package: Path) -> tuple[Path, Path, dict[str, object], dict[str, object], dict[str, object]]:
    policy_path = package / "policy.json"
    runtime_path = package / "runtime_public.meta.json"
    policy = load_json(policy_path)
    runtime = load_json(runtime_path)
    model = resolve_ref(package, policy.get("model"), "model")
    secret_dir = resolve_ref(package, policy.get("secret_dir"), "secret_dir")
    manifest = secret_dir / "manifest.json"

    if not model.is_file() or not secret_dir.is_dir() or not manifest.is_file():
        raise ComposeError("FFN package must contain model, secret_dir, and manifest.json")
    require_sha256(policy.get("public_model_sha256"), "public_model_sha256")
    if not isinstance(policy.get("protected_linear"), dict) or \
            policy["protected_linear"].get("enabled") is not True:
        raise ComposeError("source package does not enable protected_linear")
    blocks = runtime.get("protected_linear_blocks")
    if runtime.get("version") != 2 or not isinstance(blocks, list) or not blocks:
        raise ComposeError("source Runtime Meta must be a non-empty v2 FFN package")
    if runtime.get("activation_group_permutations", []) != []:
        raise ComposeError("source FFN package must not carry legacy group permutations")
    return model, secret_dir, policy, runtime, load_json(manifest)


def orthmix_profile(orthmix_runtime: dict[str, object]) -> tuple[int, int, int]:
    entries = orthmix_runtime.get("activation_group_orthogonal_mixes")
    if not isinstance(entries, list) or [item.get("block_index") for item in entries if isinstance(item, dict)] != list(BLOCKS):
        raise ComposeError("orthmix stage did not produce blocks 0,13,27")
    if len(entries) != len(BLOCKS) or any(not isinstance(item, dict) for item in entries):
        raise ComposeError("invalid orthmix stage entries")
    channels = entries[0].get("channels")
    group_size = entries[0].get("group_size")
    n_groups = entries[0].get("n_groups")
    if (not isinstance(channels, int) or not 0 < channels <= 4096 or channels % GROUP_SIZE or group_size != GROUP_SIZE or
            n_groups != channels // group_size):
        raise ComposeError("unsupported orthmix channel profile")
    if any((entry.get("channels"), entry.get("group_size"), entry.get("n_groups")) !=
           (channels, group_size, n_groups) for entry in entries):
        raise ComposeError("orthmix stage entries use inconsistent channel profiles")
    return channels, group_size, n_groups


def make_runtime(ffn_runtime: dict[str, object], orthmix_runtime: dict[str, object], *,
                 model_hash: str, binding: str, policy_id: str,
                 binding_source: str, ffn_manifest: dict[str, object]) -> dict[str, object]:
    runtime = dict(ffn_runtime)
    ffn_blocks = runtime.get("protected_linear_blocks")
    if not isinstance(ffn_blocks, list) or not ffn_blocks:
        raise ComposeError("missing FFN blocks while composing Runtime Meta")
    orthmix = orthmix_runtime.get("activation_group_orthogonal_mixes")
    orthmix_profile(orthmix_runtime)
    block_indices = [item.get("block_index") for item in ffn_blocks if isinstance(item, dict)]
    if len(block_indices) != len(ffn_blocks):
        raise ComposeError("invalid FFN block descriptor")
    runtime.update({
        "version": 3,
        "mode": "ffn_and_group_orthogonal_mix",
        "scheme": "ffn_and_group_orthogonal_mix",
        "policy_components": ["protected_linear", "activation_group_orthogonal_mix"],
        "protected_linear": {"enabled": True, "blocks": block_indices},
        "factor_multiplexing": {"enabled": ffn_manifest.get("mask_mode") == "loro-fm"},
        "activation_group_permutations": [],
        "activation_group_orthogonal_mixes": orthmix,
        "public_model_sha256": model_hash,
        "policy_binding": binding,
        "policy_binding_source": binding_source,
        "policy_id": policy_id,
    })
    return runtime


def make_policy(*, policy_id: str, binding: str, binding_source: str, model_name: str,
                model_hash: str, runtime_hash: str, ffn_manifest_hash: str,
                orthmix_manifest_hash: str, ffn_policy: dict[str, object],
                orthmix_channels: int = 2048, orthmix_group_size: int = GROUP_SIZE,
                orthmix_n_groups: int = 64) -> dict[str, object]:
    protected_linear = dict(ffn_policy["protected_linear"])
    protected_linear["enabled"] = True
    return {
        "version": 1,
        "policy_id": policy_id,
        "policy_binding": binding,
        "policy_binding_source": binding_source,
        "model": model_name,
        "runtime_meta": "runtime_public.meta.json",
        "secret_dir": "secrets_private",
        "secret_dir_usage": "provision-only",
        "runtime_requires_secret_dir": False,
        "public_model_sha256": model_hash,
        "runtime_meta_sha256": runtime_hash,
        "secret_manifest": "secrets_private/manifest.json",
        "secret_manifest_sha256": ffn_manifest_hash,
        "orthmix_manifest": "orthmix_manifest.json",
        "orthmix_manifest_sha256": orthmix_manifest_hash,
        "protected_linear": protected_linear,
        "activation_group_permutation": {"enabled": False, "scheme": "disabled", "blocks": []},
        "activation_group_orthogonal_mix": {
            "enabled": True,
            "scheme": "group_orthogonal_mix",
            "blocks": list(BLOCKS),
            "location": "attn_output_before_wo",
            "channels": orthmix_channels,
            "group_size": orthmix_group_size,
            "n_groups": orthmix_n_groups,
            "permutation_semantics": "perm[dst]=src",
        },
        "ta": {"uuid": "8aaaf200-2450-4d0e-8f0b-2b55566d1101", "command_version": 1},
        "runner_auth": {"scheme": "hmac-sha256", "key_id": 1, "credential": "device-local"},
    }


def make_orthmix_manifest(stage_manifest: dict[str, object], *, model_name: str,
                          model_hash: str, runtime_hash: str, policy_id: str,
                          binding: str, binding_source: str) -> dict[str, object]:
    manifest = dict(stage_manifest)
    manifest.update({
        "output_model": model_name,
        "output_model_sha256": model_hash,
        "runtime_meta": "runtime_public.meta.json",
        "runtime_meta_sha256": runtime_hash,
        "policy_binding_source": binding_source,
        "policy_id": policy_id,
        "policy_binding": binding,
    })
    return manifest


def write_json(path: Path, value: dict[str, object]) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def atomic_publish(output_dir: Path, build) -> None:
    if output_dir.exists():
        raise ComposeError(f"output path already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.stage-", dir=output_dir.parent))
    try:
        build(staging)
        os.replace(staging, output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def build(args: argparse.Namespace, staging: Path) -> None:
    model, secret_dir, ffn_policy, ffn_runtime, ffn_manifest = load_ffn_package(args.ffn_package)
    orthmix_stage = staging / ".orthmix-stage"
    orthmix_cmd = [
        sys.executable, str(ORTHMIX_TOOL), str(model), "--output-dir", str(orthmix_stage),
        "--blocks", "0,13,27", "--mode", "group_orthogonal_mix",
        "--expected-input-sha256", ffn_policy["public_model_sha256"],
        "--policy-id", args.policy_id,
        "--policy-binding-source", args.policy_binding_source,
    ]
    if args.seed is not None:
        orthmix_cmd.extend(["--seed", str(args.seed)])
    subprocess.run(orthmix_cmd, check=True)

    stage_runtime = load_json(orthmix_stage / "runtime_public.meta.json")
    orthmix_channels, orthmix_group_size, orthmix_n_groups = orthmix_profile(stage_runtime)
    output_model = staging / args.public_model_name
    output_secret_dir = staging / "secrets_private"
    shutil.copyfile(orthmix_stage / "public_group_orthogonal_mix.gguf", output_model)
    shutil.copytree(secret_dir, output_secret_dir)
    for block in BLOCKS:
        secret = f"group_orthogonal_mix_blk_{block:03d}.bin"
        shutil.copyfile(orthmix_stage / "secrets_private" / secret, output_secret_dir / secret)

    model_hash = sha256_file(output_model)
    binding = policy_binding(args.policy_id)
    manifest_path = output_secret_dir / "manifest.json"
    runtime = make_runtime(ffn_runtime, stage_runtime, model_hash=model_hash, binding=binding,
                           policy_id=args.policy_id, binding_source=args.policy_binding_source,
                           ffn_manifest=ffn_manifest)
    runtime_path = staging / "runtime_public.meta.json"
    write_json(runtime_path, runtime)
    orthmix_manifest = make_orthmix_manifest(
        load_json(orthmix_stage / "manifest.json"), model_name=output_model.name,
        model_hash=model_hash, runtime_hash=sha256_file(runtime_path),
        policy_id=args.policy_id, binding=binding,
        binding_source=args.policy_binding_source)
    write_json(staging / "orthmix_manifest.json", orthmix_manifest)
    policy = make_policy(policy_id=args.policy_id, binding=binding,
                         binding_source=args.policy_binding_source,
                         model_name=output_model.name, model_hash=model_hash,
                         runtime_hash=sha256_file(runtime_path),
                         ffn_manifest_hash=sha256_file(manifest_path),
                         orthmix_manifest_hash=sha256_file(staging / "orthmix_manifest.json"),
                         ffn_policy=ffn_policy,
                         orthmix_channels=orthmix_channels,
                         orthmix_group_size=orthmix_group_size,
                         orthmix_n_groups=orthmix_n_groups)
    write_json(staging / "policy.json", policy)

    if (runtime["public_model_sha256"] != sha256_file(output_model) or
            policy["runtime_meta_sha256"] != sha256_file(runtime_path) or
            orthmix_manifest["runtime_meta_sha256"] != sha256_file(runtime_path) or
            policy["policy_binding"] != policy_binding(args.policy_id)):
        raise ComposeError("combined package identity validation failed")
    shutil.rmtree(orthmix_stage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ffn_package", type=Path, help="existing read-only protected-linear package")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="new package directory, published atomically")
    parser.add_argument("--public-model-name", type=public_model_name,
                        default="public_ffn_orthmix.gguf",
                        help="public GGUF filename inside the output package")
    parser.add_argument("--policy-id", required=True)
    parser.add_argument("--policy-binding-source", default="policy.json:policy_id")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    args.ffn_package = args.ffn_package.resolve()
    args.output_dir = args.output_dir.resolve()
    if not args.ffn_package.is_dir() or not args.policy_binding_source.strip():
        raise SystemExit("invalid --ffn-package or --policy-binding-source")
    try:
        atomic_publish(args.output_dir, lambda staging: build(args, staging))
    except (ComposeError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"FFN + orthmix composition failed: {exc}") from exc


if __name__ == "__main__":
    main()
