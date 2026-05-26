#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

from gguf import GGMLQuantizationType  # noqa: E402
from gguf.gguf_reader import GGUFReader  # noqa: E402


Q8_0_BLOCK_SIZE = 34
Q8_0_QK = 32
EPS = 1e-8


def ffn_tensor_names(block_index):
    return [
        f"blk.{block_index}.ffn_gate.weight",
        f"blk.{block_index}.ffn_up.weight",
        f"blk.{block_index}.ffn_down.weight",
    ]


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


def tensor_seed(base_seed, tensor_name):
    data = f"{base_seed}|{tensor_name}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little", signed=False)


def read_tensor_bytes(model_path, tensor):
    with model_path.open("rb") as f:
        f.seek(tensor.data_offset)
        data = f.read(tensor.n_bytes)
    if len(data) != tensor.n_bytes:
        raise SystemExit(f"short read for tensor {tensor.name}")
    return data


def q8_0_dequant(data, rows, cols):
    if cols % Q8_0_QK != 0:
        raise SystemExit(f"Q8_0 cols must be divisible by {Q8_0_QK}, got {cols}")
    row_size = (cols // Q8_0_QK) * Q8_0_BLOCK_SIZE
    if len(data) != rows * row_size:
        raise SystemExit(f"bad Q8_0 byte size: got {len(data)}, expected {rows * row_size}")

    out = np.empty((rows, cols), dtype=np.float32)
    off = 0
    for r in range(rows):
        row_out = out[r]
        for b in range(cols // Q8_0_QK):
            d = np.frombuffer(data, dtype="<f2", count=1, offset=off)[0].astype(np.float32)
            qs = np.frombuffer(data, dtype=np.int8, count=Q8_0_QK, offset=off + 2).astype(np.float32)
            row_out[b * Q8_0_QK:(b + 1) * Q8_0_QK] = d * qs
            off += Q8_0_BLOCK_SIZE
    return out


def q8_0_quant(values):
    rows, cols = values.shape
    if cols % Q8_0_QK != 0:
        raise SystemExit(f"Q8_0 cols must be divisible by {Q8_0_QK}, got {cols}")

    blocks = []
    for r in range(rows):
        row = values[r].astype(np.float32, copy=False)
        for b in range(cols // Q8_0_QK):
            vals = row[b * Q8_0_QK:(b + 1) * Q8_0_QK]
            amax = float(np.max(np.abs(vals)))
            if amax == 0.0:
                d = np.float16(0.0)
                qs = np.zeros(Q8_0_QK, dtype=np.int8)
            else:
                d_f32 = amax / 127.0
                qs = np.rint(vals / d_f32).clip(-127, 127).astype(np.int8)
                d = np.float16(d_f32)
            blocks.append(d.tobytes())
            blocks.append(qs.tobytes())
    return b"".join(blocks)


def write_tensor_bytes(model_path, tensor, data):
    if len(data) != tensor.n_bytes:
        raise SystemExit(f"replacement size mismatch for {tensor.name}: got {len(data)}, expected {tensor.n_bytes}")
    with model_path.open("r+b") as f:
        f.seek(tensor.data_offset)
        f.write(data)


def append_array(f, arr):
    arr = np.asarray(arr, dtype="<f4", order="C")
    off = f.tell()
    data = arr.tobytes(order="C")
    f.write(data)
    return off, len(data)


def build_lowrank_delta(w_storage, rank, scale, rng):
    rows, cols = w_storage.shape
    k = cols
    n = rows
    a0 = rng.standard_normal((k, rank), dtype=np.float32)
    b0 = rng.standard_normal((rank, n), dtype=np.float32)
    d0_kn = (a0 @ b0) / math.sqrt(rank)
    w_std = float(np.std(w_storage, dtype=np.float64))
    d0_std = float(np.std(d0_kn, dtype=np.float64))
    beta = scale * w_std / (d0_std + EPS)
    a_corr = a0 * (beta / math.sqrt(rank))
    b_corr = b0
    delta_storage = (a_corr @ b_corr).T.astype(np.float32)
    return a_corr.astype(np.float32), b_corr.astype(np.float32), delta_storage, w_std, d0_std, beta


def main():
    parser = argparse.ArgumentParser(description="Create a low-rank-obfuscated FFN public GGUF and TEE secret bundle.")
    parser.add_argument("model", type=Path, help="input Q8_0 GGUF")
    parser.add_argument("--public-model", type=Path, required=True, help="output public_ffn_obfuscated.gguf")
    parser.add_argument("--secret-dir", type=Path, required=True, help="output secret bundle directory")
    parser.add_argument("--runtime-meta", type=Path, required=True, help="output runtime_public.meta.json")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--scale", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260526)
    parser.add_argument("--first-block", type=int, default=0)
    parser.add_argument("--n-blocks", type=int, default=1)
    args = parser.parse_args()

    if args.rank <= 0:
        raise SystemExit("--rank must be positive")
    if args.scale <= 0.0:
        raise SystemExit("--scale must be positive")
    if args.first_block < 0 or args.n_blocks <= 0:
        raise SystemExit("--first-block must be >= 0 and --n-blocks must be positive")

    args.public_model.parent.mkdir(parents=True, exist_ok=True)
    args.secret_dir.mkdir(parents=True, exist_ok=True)
    args.runtime_meta.parent.mkdir(parents=True, exist_ok=True)

    reader = GGUFReader(args.model)
    block_tensors = []
    for block_index in range(args.first_block, args.first_block + args.n_blocks):
        tensors = [find_tensor(reader, name) for name in ffn_tensor_names(block_index)]
        for tensor in tensors:
            if tensor.tensor_type != GGMLQuantizationType.Q8_0:
                raise SystemExit(f"{tensor.name}: only Q8_0 is supported, got {tensor.tensor_type.name}")
            if len(tensor.shape) != 2:
                raise SystemExit(f"{tensor.name}: expected 2D tensor, got shape={tensor.shape.tolist()}")
        block_tensors.append((block_index, tensors))

    shutil.copyfile(args.model, args.public_model)

    manifest_blocks = []
    runtime_blocks = []

    for block_index, tensors in block_tensors:
        secret_entries = []
        runtime_tensors = []
        diagnostics = []
        secret_name = f"blk_{block_index:03d}.bin"
        secret_path = args.secret_dir / secret_name

        with secret_path.open("wb") as secret_f:
            for tensor in tensors:
                cols = int(tensor.shape[0])
                rows = int(tensor.shape[1])
                row_size = (cols // Q8_0_QK) * Q8_0_BLOCK_SIZE
                if tensor.n_bytes != rows * row_size:
                    raise SystemExit(f"{tensor.name}: unexpected Q8_0 size")

                raw = read_tensor_bytes(args.model, tensor)
                w0 = q8_0_dequant(raw, rows, cols)
                rng = np.random.default_rng(tensor_seed(args.seed, tensor.name))
                a_corr, b_corr, delta, w_std, d0_std, beta = build_lowrank_delta(w0, args.rank, args.scale, rng)
                public = w0 + delta
                public_q8 = q8_0_quant(public)
                write_tensor_bytes(args.public_model, tensor, public_q8)

                wp = q8_0_dequant(public_q8, rows, cols)
                eq = wp - public
                delta_std = float(np.std(delta, dtype=np.float64))
                eq_std = float(np.std(eq, dtype=np.float64))

                a_off, a_bytes = append_array(secret_f, a_corr)
                b_off, b_bytes = append_array(secret_f, b_corr)
                secret_entries.append({
                    "tensor_name": tensor.name,
                    "cols": cols,
                    "rows": rows,
                    "k": cols,
                    "n": rows,
                    "rank": args.rank,
                    "a_offset": a_off,
                    "a_bytes": a_bytes,
                    "b_offset": b_off,
                    "b_bytes": b_bytes,
                })
                runtime_tensors.append({
                    "tensor_name": tensor.name,
                    "cols": cols,
                    "rows": rows,
                    "k": cols,
                    "n": rows,
                })
                diagnostics.append({
                    "tensor_name": tensor.name,
                    "requested_delta_ratio": args.scale,
                    "actual_delta_ratio": delta_std / (w_std + EPS),
                    "quant_residual_ratio": eq_std / (w_std + EPS),
                    "residual_to_delta_ratio": eq_std / (delta_std + EPS),
                    "w_std": w_std,
                    "d0_std": d0_std,
                    "beta": beta,
                })

        block_meta = {
            "block_index": block_index,
            "rank": args.rank,
            "dtype": "fp32",
            "ffn_swiglu_node": f"ffn_swiglu-{block_index}",
            "tensors": secret_entries,
            "secret_file": secret_name,
            "secret_bin_sha256": sha256_file(secret_path),
            "diagnostics": diagnostics,
        }
        manifest_blocks.append(block_meta)
        runtime_blocks.append({
            "block_index": block_index,
            "rank": args.rank,
            "dtype": "fp32",
            "ffn_swiglu_node": f"ffn_swiglu-{block_index}",
            "tensors": runtime_tensors,
        })

    manifest = {
        "version": 2,
        "scheme": "low_rank_ffn_offload",
        "first_block": args.first_block,
        "n_blocks": args.n_blocks,
        "rank": args.rank,
        "scale": args.scale,
        "blocks": manifest_blocks,
    }
    runtime_meta = {
        "version": 2,
        "scheme": "low_rank_ffn_offload",
        "first_block": args.first_block,
        "n_blocks": args.n_blocks,
        "rank": args.rank,
        "dtype": "fp32",
        "blocks": runtime_blocks,
    }

    manifest_path = args.secret_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    args.runtime_meta.write_text(json.dumps(runtime_meta, indent=2) + "\n", encoding="utf-8")

    print(f"public model: {args.public_model}")
    print(f"secret dir: {args.secret_dir}")
    print(f"manifest: {manifest_path}")
    print(f"runtime meta: {args.runtime_meta}")
    for block in manifest_blocks:
        print(f"block {block['block_index']}: secret={block['secret_file']}")
        for item in block["diagnostics"]:
            print(
                "  {tensor_name}: delta={actual_delta_ratio:.6f} "
                "q_residual={quant_residual_ratio:.6f} residual/delta={residual_to_delta_ratio:.6f}".format(**item)
            )


if __name__ == "__main__":
    main()
