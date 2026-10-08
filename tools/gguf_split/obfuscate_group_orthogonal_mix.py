#!/usr/bin/env python3
"""Create a Q8_0 group_orthogonal_mix GGUF and v2 secret Bundles.

This is a new experimental tool.  It does not alter the stable byte-permutation
tool or any runtime component.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
sys.path.insert(0, str(REPO_ROOT / "group_orthogonal_mix_validation"))

from gguf import GGMLQuantizationType
from gguf.gguf_reader import GGUFReader
from group_orthogonal_mix import (
    BundleError,
    BundleV2,
    decode_bundle,
    encode_bundle,
    generate_parameters,
    relative_error,
)
from obfuscate_protected_linear import q8_0_dequant, q8_0_quant


TARGET_BLOCKS = (0, 13, 27)
GROUP_SIZE = 32
CHANNELS = 2048
SUPPORTED_WO_PROFILES = {
    (2048, 2048): (2048, 2048),
    (4096, 2560): (2560, 4096),
}
MODE = "group_orthogonal_mix"


class Stage2Error(ValueError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_expected_input_hash(path: Path, expected: str) -> str:
    """Reject accidental use of an already protected GGUF as the source."""
    if (len(expected) != 64 or expected != expected.lower()
            or any(char not in "0123456789abcdef" for char in expected)):
        raise Stage2Error("--expected-input-sha256 must be a 64-character lowercase SHA-256")
    actual = sha256_file(path)
    if actual != expected:
        raise Stage2Error(
            "input GGUF hash does not match --expected-input-sha256; "
            "refusing a non-original or unintended input"
        )
    return actual


def read_tensor_bytes(path: Path, tensor) -> bytes:
    with path.open("rb") as handle:
        handle.seek(tensor.data_offset)
        data = handle.read(tensor.n_bytes)
    if len(data) != tensor.n_bytes:
        raise Stage2Error(f"short read for {tensor.name}")
    return data


def write_tensor_bytes(path: Path, tensor, data: bytes) -> None:
    if len(data) != tensor.n_bytes:
        raise Stage2Error(f"replacement size mismatch for {tensor.name}")
    with path.open("r+b") as handle:
        handle.seek(tensor.data_offset)
        handle.write(data)


def parse_blocks(text: str) -> tuple[int, ...]:
    if not text:
        raise Stage2Error("--blocks must be explicitly provided")
    try:
        blocks = tuple(int(part.strip()) for part in text.split(","))
    except ValueError as exc:
        raise Stage2Error("--blocks must be comma-separated integers") from exc
    if len(set(blocks)) != len(blocks):
        raise Stage2Error("duplicate block")
    if set(blocks) != set(TARGET_BLOCKS) or len(blocks) != len(TARGET_BLOCKS):
        raise Stage2Error("stage 2 accepts exactly blocks 0,13,27")
    return TARGET_BLOCKS


def derive_policy_binding(policy_id: str) -> bytes:
    if not policy_id or policy_id.strip() != policy_id:
        raise Stage2Error("--policy-id must be a non-empty canonical identifier")
    return hashlib.sha256(b"llm-tz-policy-id-v1\0" + policy_id.encode("utf-8")).digest()


def orthmix_profile(shape: tuple[int, int]) -> tuple[int, int]:
    profile = SUPPORTED_WO_PROFILES.get(shape)
    if profile is None:
        raise Stage2Error(
            f"unsupported logical W_O shape {list(shape)}; expected one of "
            f"{[list(value) for value in SUPPORTED_WO_PROFILES]}"
        )
    return profile


def find_target_tensors(reader: GGUFReader, blocks: tuple[int, ...]) -> dict[int, object]:
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    found = {}
    for block in blocks:
        name = f"blk.{block}.attn_output.weight"
        tensor = tensors.get(name)
        if tensor is None:
            raise Stage2Error(f"missing target tensor: {name}")
        orthmix_profile(tuple(int(value) for value in tensor.shape))
        if tensor.tensor_type != GGMLQuantizationType.Q8_0:
            raise Stage2Error(f"{name}: expected Q8_0, got {tensor.tensor_type}")
        found[block] = tensor
    return found


def tensor_inventory(path: Path) -> dict[str, dict[str, object]]:
    reader = GGUFReader(str(path))
    inventory = {}
    for tensor in reader.tensors:
        inventory[tensor.name] = {
            "shape": [int(value) for value in tensor.shape],
            "type": str(tensor.tensor_type),
            "bytes": int(tensor.n_bytes),
            "sha256": hashlib.sha256(read_tensor_bytes(path, tensor)).hexdigest(),
        }
    return inventory


def transform_columns(weight: np.ndarray, permutation: np.ndarray,
                      rotations: np.ndarray, group_size: int) -> np.ndarray:
    if weight.ndim != 2 or weight.shape[1] != len(permutation) * group_size:
        raise Stage2Error("logical W_O input-channel dimension mismatch")
    transformed = np.empty_like(weight)
    for dst, src in enumerate(permutation):
        src_slice = slice(int(src) * group_size, (int(src) + 1) * group_size)
        dst_slice = slice(dst * group_size, (dst + 1) * group_size)
        transformed[:, dst_slice] = weight[:, src_slice] @ rotations[dst]
    return transformed


def transform_activations(x: np.ndarray, permutation: np.ndarray,
                          rotations: np.ndarray, group_size: int) -> np.ndarray:
    transformed = np.empty_like(x)
    for dst, src in enumerate(permutation):
        src_slice = slice(int(src) * group_size, (int(src) + 1) * group_size)
        dst_slice = slice(dst * group_size, (dst + 1) * group_size)
        transformed[:, dst_slice] = x[:, src_slice] @ rotations[dst]
    return transformed


def numeric_metrics(original: np.ndarray, target: np.ndarray, written: np.ndarray,
                    permutation: np.ndarray, rotations: np.ndarray, block: int,
                    channels: int) -> dict[str, object]:
    weight_error = relative_error(written, target)
    if weight_error > 0.02:
        raise Stage2Error(f"block {block}: Q8_0 weight NRMSE {weight_error:.6f} exceeds 0.02")
    result: dict[str, object] = {"weight_nrmse": weight_error, "authorized": {}}
    rng = np.random.default_rng(20260731 + block)
    for tokens in (1, 5):
        x = rng.standard_normal((tokens, channels)).astype(np.float32)
        baseline = x @ original.T
        protected = transform_activations(x, permutation, rotations, GROUP_SIZE) @ written.T
        error = relative_error(protected, baseline)
        if not np.isfinite(protected).all() or error > 0.02:
            raise Stage2Error(f"block {block}: {tokens}-token authorized error {error:.6f}")
        result["authorized"][str(tokens)] = {
            "relative_l2": error,
            "nrmse": error,
            "max_abs": float(np.max(np.abs(protected - baseline))),
        }
    return result


def atomic_publish(output_dir: Path, build) -> None:
    if output_dir.exists():
        raise Stage2Error(f"output path already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.stage-", dir=output_dir.parent))
    try:
        build(staging)
        os.replace(staging, output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def write_policy(path: Path, *, policy_id: str, policy_binding: bytes,
                 model_name: str, model_hash: str, runtime_meta_name: str,
                 runtime_meta_hash: str, manifest_name: str, manifest_hash: str,
                 policy_binding_source: str, channels: int = CHANNELS) -> None:
    """Write the existing Session-Gate policy shape for this new deployment."""
    policy = {
        "version": 1,
        "policy_id": policy_id,
        "policy_binding": policy_binding.hex(),
        "policy_binding_source": policy_binding_source,
        "model": model_name,
        "runtime_meta": runtime_meta_name,
        "secret_dir": "secrets_private",
        "secret_dir_usage": "provision-only",
        "runtime_requires_secret_dir": False,
        "public_model_sha256": model_hash,
        "runtime_meta_sha256": runtime_meta_hash,
        "secret_manifest": manifest_name,
        "secret_manifest_sha256": manifest_hash,
        "protected_linear": {
            "enabled": False,
            "scheme": "disabled",
            "blocks": [],
            "block_indices": [],
        },
        "activation_group_permutation": {
            "enabled": False,
            "scheme": "disabled",
            "blocks": [],
        },
        "activation_group_orthogonal_mix": {
            "enabled": True,
            "scheme": MODE,
            "blocks": list(TARGET_BLOCKS),
            "location": "attn_output_before_wo",
            "channels": channels,
            "group_size": GROUP_SIZE,
            "n_groups": channels // GROUP_SIZE,
            "permutation_semantics": "perm[dst]=src",
        },
        "ta": {
            "uuid": "8aaaf200-2450-4d0e-8f0b-2b55566d1101",
            "command_version": 1,
        },
        "runner_auth": {
            "scheme": "hmac-sha256",
            "key_id": 1,
            "credential": "device-local",
        },
    }
    path.write_text(json.dumps(policy, indent=2) + "\n")


def build_output(args, staging: Path) -> None:
    staged_model = staging / "public_group_orthogonal_mix.gguf"
    staged_secret_dir = staging / "secrets_private"
    staged_secret_dir.mkdir()
    shutil.copyfile(args.model, staged_model)

    input_hash = require_expected_input_hash(args.model, args.expected_input_sha256)
    input_reader = GGUFReader(str(args.model))
    input_targets = find_target_tensors(input_reader, args.blocks)
    input_shape = tuple(int(value) for value in next(iter(input_targets.values())).shape)
    weight_rows, channels = orthmix_profile(input_shape)
    if any(tuple(int(value) for value in tensor.shape) != input_shape
           for tensor in input_targets.values()):
        raise Stage2Error("target W_O shapes differ across orthmix blocks")
    originals: dict[int, np.ndarray] = {}
    targets: dict[int, np.ndarray] = {}
    parameters: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    root_entropy = (hashlib.sha256(str(args.seed).encode()).digest()
                    if args.seed is not None else os.urandom(32))

    for block, tensor in input_targets.items():
        original = q8_0_dequant(read_tensor_bytes(args.model, tensor), weight_rows, channels)
        seed = int.from_bytes(hashlib.sha256(root_entropy + tensor.name.encode()).digest()[:8], "little")
        permutation, rotations = generate_parameters(channels // GROUP_SIZE, GROUP_SIZE, seed)
        target = transform_columns(original, permutation, rotations, GROUP_SIZE)
        write_tensor_bytes(staged_model, tensor, q8_0_quant(target))
        originals[block] = original
        targets[block] = target
        parameters[block] = (permutation, rotations)

    output_reader = GGUFReader(str(staged_model))
    output_targets = find_target_tensors(output_reader, args.blocks)
    input_inventory = tensor_inventory(args.model)
    output_inventory = tensor_inventory(staged_model)
    if set(input_inventory) != set(output_inventory):
        raise Stage2Error("tensor names changed during writeback")
    unchanged = []
    for name, source in input_inventory.items():
        output = output_inventory[name]
        if source["shape"] != output["shape"] or source["type"] != output["type"] or source["bytes"] != output["bytes"]:
            raise Stage2Error(f"tensor structure changed: {name}")
        if name in {tensor.name for tensor in input_targets.values()}:
            if source["sha256"] == output["sha256"]:
                raise Stage2Error(f"target tensor was not changed: {name}")
        elif source["sha256"] != output["sha256"]:
            raise Stage2Error(f"unexpected tensor modification: {name}")
        else:
            unchanged.append(name)

    output_hash = sha256_file(staged_model)
    policy_binding = derive_policy_binding(args.policy_id)
    block_metrics = {}
    bundle_entries = []
    for block, tensor in output_targets.items():
        permutation, rotations = parameters[block]
        written = q8_0_dequant(read_tensor_bytes(staged_model, tensor), weight_rows, channels)
        block_metrics[str(block)] = numeric_metrics(
            originals[block], targets[block], written, permutation, rotations, block, channels
        )
        bundle = BundleV2(
            block_index=block,
            channels=channels,
            group_size=GROUP_SIZE,
            n_groups=channels // GROUP_SIZE,
            model_hash=bytes.fromhex(output_hash),
            policy_binding=policy_binding,
            permutation=permutation,
            rotations=rotations,
        )
        encoded = encode_bundle(bundle)
        decoded = decode_bundle(
            encoded, expected_block=block, expected_model_hash=bytes.fromhex(output_hash),
            expected_policy_binding=policy_binding,
        )
        if not (np.array_equal(decoded.permutation, permutation) and np.array_equal(decoded.rotations, rotations)):
            raise Stage2Error(f"bundle round-trip mismatch for block {block}")
        secret_name = f"group_orthogonal_mix_blk_{block:03d}.bin"
        (staged_secret_dir / secret_name).write_bytes(encoded)
        bundle_entries.append({
            "block_index": block,
            "secret": f"secrets_private/{secret_name}",
            "channels": channels,
            "group_size": GROUP_SIZE,
            "n_groups": channels // GROUP_SIZE,
            "bundle_sha256": hashlib.sha256(encoded).hexdigest(),
            "bundle_bytes": len(encoded),
        })

    runtime_entries = [
        {
            "block_index": entry["block_index"],
            "location": "attn_output_before_wo",
            "weight_tensor": f"blk.{entry['block_index']}.attn_output.weight",
            "axis": "logical_input_channel_group",
            "channels": channels,
            "group_size": GROUP_SIZE,
            "n_groups": channels // GROUP_SIZE,
            "mode": MODE,
            "permutation_semantics": "perm[dst]=src",
            "weight_transform": "W[:,dst]=W[:,src] @ R[dst]",
            "runtime_transform": "X[dst]=X[src] @ R[dst]",
            "secret_bundle_sha256": entry["bundle_sha256"],
        }
        for entry in bundle_entries
    ]
    runtime_meta = {
        "version": 2,
        "mode": MODE,
        "scheme": "group_orthogonal_mix_only",
        "deployment_status": "requires_v2_ta_runtime_support",
        "protected_linear": {"enabled": False, "blocks": []},
        "factor_multiplexing": {"enabled": False},
        "protected_linear_blocks": [],
        "activation_group_permutations": [],
        "activation_group_orthogonal_mixes": runtime_entries,
        "public_model_sha256": output_hash,
        "policy_binding": policy_binding.hex(),
        "policy_binding_source": args.policy_binding_source,
        "policy_id": args.policy_id,
    }
    runtime_path = staging / "runtime_public.meta.json"
    runtime_path.write_text(json.dumps(runtime_meta, indent=2) + "\n")
    manifest = {
        "stage": 2,
        "mode": MODE,
        "input_model": str(args.model.resolve()),
        "input_model_sha256": input_hash,
        "output_model": staged_model.name,
        "output_model_sha256": output_hash,
        "runtime_meta": runtime_path.name,
        "runtime_meta_sha256": sha256_file(runtime_path),
        "policy_binding_source": args.policy_binding_source,
        "policy_id": args.policy_id,
        "policy_binding": policy_binding.hex(),
        "bundles": bundle_entries,
        "verification": {
            "unchanged_tensor_count": len(unchanged),
            "changed_tensors": [tensor.name for tensor in input_targets.values()],
            "blocks": block_metrics,
        },
    }
    manifest_path = staging / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    policy_path = staging / "policy.json"
    write_policy(
        policy_path,
        policy_id=args.policy_id,
        policy_binding=policy_binding,
        model_name=staged_model.name,
        model_hash=output_hash,
        runtime_meta_name=runtime_path.name,
        runtime_meta_hash=sha256_file(runtime_path),
        manifest_name=manifest_path.name,
        manifest_hash=sha256_file(manifest_path),
        policy_binding_source=args.policy_binding_source, channels=channels,
    )
    policy = json.loads(policy_path.read_text())
    if (policy["policy_id"] != args.policy_id
            or policy["policy_binding"] != policy_binding.hex()
            or policy["public_model_sha256"] != output_hash
            or policy["runtime_meta_sha256"] != sha256_file(runtime_path)):
        raise Stage2Error("generated policy binding mismatch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="input Q8_0 GGUF (never modified)")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="new, non-existing directory published atomically after validation")
    parser.add_argument("--blocks", required=True, help="must explicitly be 0,13,27")
    parser.add_argument("--mode", required=True, choices=(MODE,))
    parser.add_argument("--expected-input-sha256", required=True,
                        help="SHA-256 of the original, unprotected input GGUF")
    parser.add_argument("--policy-id", required=True,
                        help="existing authenticated llm_tz_policy_binding.policy_id")
    parser.add_argument("--policy-binding-source", required=True,
                        help="recorded source, e.g. policy.json:policy_id")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    args.blocks = parse_blocks(args.blocks)
    args.model = args.model.resolve()
    if not args.model.is_file():
        raise SystemExit(f"input model does not exist: {args.model}")
    if args.output_dir.resolve() == args.model:
        raise SystemExit("output path must not equal input model")
    if not args.policy_binding_source.strip():
        raise SystemExit("--policy-binding-source must be non-empty")
    try:
        atomic_publish(args.output_dir.resolve(), lambda staging: build_output(args, staging))
    except (BundleError, Stage2Error, OSError, ValueError) as exc:
        raise SystemExit(f"stage 2 failed: {exc}") from exc


if __name__ == "__main__":
    main()
