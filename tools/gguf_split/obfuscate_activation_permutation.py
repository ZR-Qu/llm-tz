#!/usr/bin/env python3
import argparse
import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

from gguf import GGMLQuantizationType  # noqa: E402
from gguf.gguf_reader import GGUFReader  # noqa: E402


Q8_0_BLOCK_SIZE = 34
Q8_0_QK = 32
ACT_GROUP_PERM_MAGIC = 0x31504741
ACT_GROUP_PERM_VERSION = 1
ACT_GROUP_PERM_SEED_SIZE = 32
LOCATION_ATTN_OUT_BEFORE_WO = 1
MODE_RANDOM = 1


def parse_blocks(text):
    blocks = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo = int(lo_s)
            hi = int(hi_s)
            if hi < lo:
                raise ValueError(f"bad block range: {part}")
            blocks.extend(range(lo, hi + 1))
        else:
            blocks.append(int(part))

    out = []
    seen = set()
    for block in blocks:
        if block < 0:
            raise ValueError(f"block must be non-negative: {block}")
        if block not in seen:
            seen.add(block)
            out.append(block)
    if not out:
        raise ValueError("empty block list")
    return out


def find_tensor(reader, tensor_name):
    for tensor in reader.tensors:
        if tensor.name == tensor_name:
            return tensor
    raise SystemExit(f"tensor not found: {tensor_name}")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_tensor_bytes(model_path, tensor):
    with model_path.open("rb") as f:
        f.seek(tensor.data_offset)
        data = f.read(tensor.n_bytes)
    if len(data) != tensor.n_bytes:
        raise SystemExit(f"short read for tensor {tensor.name}")
    return data


def write_tensor_bytes(model_path, tensor, data):
    if len(data) != tensor.n_bytes:
        raise SystemExit(f"replacement size mismatch for {tensor.name}: got {len(data)}, expected {tensor.n_bytes}")
    with model_path.open("r+b") as f:
        f.seek(tensor.data_offset)
        f.write(data)


def build_perm(n_groups, seed):
    rng = np.random.default_rng(seed)
    perm = np.arange(n_groups, dtype=np.uint16)
    while True:
        rng.shuffle(perm)
        if np.any(perm != np.arange(n_groups, dtype=np.uint16)):
            break
    inv_perm = np.empty_like(perm)
    for old_group, new_group in enumerate(perm.tolist()):
        inv_perm[new_group] = old_group
    return perm, inv_perm


def q8_0_group_permute(raw, rows, n_groups, inv_perm):
    row_size = n_groups * Q8_0_BLOCK_SIZE
    if len(raw) != rows * row_size:
        raise SystemExit(f"bad Q8_0 byte size: got {len(raw)}, expected {rows * row_size}")

    out = bytearray(len(raw))
    for row in range(rows):
        row_base = row * row_size
        for new_group in range(n_groups):
            old_group = int(inv_perm[new_group])
            src = row_base + old_group * Q8_0_BLOCK_SIZE
            dst = row_base + new_group * Q8_0_BLOCK_SIZE
            out[dst:dst + Q8_0_BLOCK_SIZE] = raw[src:src + Q8_0_BLOCK_SIZE]
    return bytes(out)


def write_secret(path, block, channels, group_size, max_tokens, seed_bytes, perm, inv_perm):
    n_groups = channels // group_size
    header = struct.pack(
        "<10I32s",
        ACT_GROUP_PERM_MAGIC,
        ACT_GROUP_PERM_VERSION,
        block,
        LOCATION_ATTN_OUT_BEFORE_WO,
        channels,
        group_size,
        n_groups,
        max_tokens,
        MODE_RANDOM,
        ACT_GROUP_PERM_SEED_SIZE,
        seed_bytes,
    )
    data = header + perm.astype("<u2").tobytes() + inv_perm.astype("<u2").tobytes()
    path.write_bytes(data)
    return len(data)


def main():
    parser = argparse.ArgumentParser(description="Create an artifact-bound activation group permutation GGUF and TEE secret bundle.")
    parser.add_argument("model", type=Path, help="input Q8_0 GGUF")
    parser.add_argument("--public-model", type=Path, required=True, help="output public activation-permuted GGUF")
    parser.add_argument("--secret-dir", type=Path, required=True, help="output secret bundle directory")
    parser.add_argument("--runtime-meta", type=Path, required=True, help="output runtime_public.meta.json")
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--blocks", help="explicit block list, e.g. 0,14,27 or 0-3")
    parser.add_argument("--channels", type=int, default=2048)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--max-runtime-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260601)
    args = parser.parse_args()

    if args.channels != 2048 or args.group_size != Q8_0_QK or args.max_runtime_tokens != 64:
        raise SystemExit("v2.6 supports channels=2048 group_size=32 max_runtime_tokens=64 only")
    if args.channels % args.group_size != 0:
        raise SystemExit("channels must be divisible by group-size")

    args.public_model.parent.mkdir(parents=True, exist_ok=True)
    args.secret_dir.mkdir(parents=True, exist_ok=True)
    args.runtime_meta.parent.mkdir(parents=True, exist_ok=True)

    reader = GGUFReader(args.model)
    if args.blocks:
        try:
            block_indices = parse_blocks(args.blocks)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    else:
        if args.block < 0:
            raise SystemExit("--block must be non-negative")
        block_indices = [args.block]
    if any(block >= 32 for block in block_indices):
        raise SystemExit("v2.6 runtime supports block indices < 32")

    shutil.copyfile(args.model, args.public_model)

    entries = []
    for block in block_indices:
        tensor_name = f"blk.{block}.attn_output.weight"
        tensor = find_tensor(reader, tensor_name)
        if tensor.tensor_type != GGMLQuantizationType.Q8_0:
            raise SystemExit(f"{tensor.name}: only Q8_0 is supported, got {tensor.tensor_type.name}")
        if len(tensor.shape) != 2:
            raise SystemExit(f"{tensor.name}: expected 2D tensor, got shape={tensor.shape.tolist()}")

        cols = int(tensor.shape[0])
        rows = int(tensor.shape[1])
        if cols != args.channels:
            raise SystemExit(f"{tensor.name}: expected input channels={args.channels}, got {cols}")
        n_groups = cols // args.group_size
        if n_groups != 64:
            raise SystemExit(f"{tensor.name}: expected 64 Q8_0 groups, got {n_groups}")

        seed_material = hashlib.sha256(f"{args.seed}|{tensor_name}|group-perm".encode("utf-8")).digest()
        perm, inv_perm = build_perm(n_groups, int.from_bytes(seed_material[:8], "little", signed=False))

        raw = read_tensor_bytes(args.model, tensor)
        public_raw = q8_0_group_permute(raw, rows, n_groups, inv_perm)
        write_tensor_bytes(args.public_model, tensor, public_raw)

        secret_name = f"act_group_perm_blk_{block:03d}_attn_out.bin"
        secret_path = args.secret_dir / secret_name
        data_size = write_secret(secret_path, block, args.channels, args.group_size,
                                 args.max_runtime_tokens, seed_material, perm, inv_perm)
        secret_sha = sha256_file(secret_path)

        entries.append({
            "block_index": block,
            "location": "attn_output_before_wo",
            "weight_tensor": tensor_name,
            "axis": "channel_group",
            "channels": args.channels,
            "group_size": args.group_size,
            "n_groups": n_groups,
            "max_runtime_tokens": args.max_runtime_tokens,
            "mode": "random",
            "weight_transform": "input_group_inverse_permutation",
            "runtime_transform": "tee_forward_group_permutation",
            "secret": secret_name,
            "data_size_bytes": data_size,
            "secret_bin_sha256": secret_sha,
        })
        print(f"processed block {block}: {tensor_name} rows={rows} channels={cols} groups={n_groups}", flush=True)

    manifest = {
        "version": 2,
        "scheme": "artifact_bound_activation_group_permutation",
        "block_indices": block_indices,
        "activation_group_permutations": entries,
    }
    runtime_meta = {
        "version": 2,
        "scheme": "artifact_bound_activation_group_permutation",
        "rank": 0,
        "protected_linear_blocks": [],
        "block_indices": block_indices,
        "activation_group_permutations": entries,
    }

    manifest_path = args.secret_dir / "act_group_perm_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    args.runtime_meta.write_text(json.dumps(runtime_meta, indent=2) + "\n", encoding="utf-8")

    print(f"public model: {args.public_model}", flush=True)
    print(f"secret dir: {args.secret_dir}", flush=True)
    print(f"runtime meta: {args.runtime_meta}", flush=True)
    print(f"manifest: {manifest_path}", flush=True)
    print(f"blocks: {','.join(str(x) for x in block_indices)}", flush=True)


if __name__ == "__main__":
    main()
