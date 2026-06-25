#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import re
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
MAX_FFN_BLOCKS = 48
EPS = 1e-8
FACTOR_MODE_LOW_RANK = 0
FACTOR_MODE_FM = 1


def ffn_tensor_names(block_index):
    return [
        f"blk.{block_index}.ffn_gate.weight",
        f"blk.{block_index}.ffn_up.weight",
        f"blk.{block_index}.ffn_down.weight",
    ]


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


def all_ffn_blocks(reader):
    pattern = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)\.weight$")
    found = {}
    for tensor in reader.tensors:
        match = pattern.match(tensor.name)
        if not match:
            continue
        block = int(match.group(1))
        found.setdefault(block, set()).add(match.group(2))

    blocks = [block for block, names in found.items() if {"gate", "up", "down"} <= names]
    if not blocks:
        raise SystemExit("no complete FFN blocks found")
    return sorted(blocks)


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
    diagnostics = {
        "mask_mode": "std-ratio",
        "requested_delta_ratio": scale,
        "w_std": w_std,
        "d0_std": d0_std,
        "beta": beta,
    }
    return a_corr.astype(np.float32), b_corr.astype(np.float32), delta_storage, diagnostics


def build_loro_noise_delta(w_storage, rank, noise_mag, delta_limit_ratio, rng):
    rows, cols = w_storage.shape
    k = cols
    n = rows
    a_corr = rng.uniform(-noise_mag, noise_mag, size=(k, rank)).astype(np.float32)
    b_corr = rng.uniform(-noise_mag, noise_mag, size=(rank, n)).astype(np.float32)
    delta_kn = a_corr @ b_corr
    w_std = float(np.std(w_storage, dtype=np.float64))
    limit = delta_limit_ratio * w_std
    pre_max = float(np.max(np.abs(delta_kn)))
    factor_rescale = 1.0
    if pre_max > limit:
        factor_rescale = math.sqrt(limit / (pre_max + EPS))
        a_corr *= factor_rescale
        b_corr *= factor_rescale
        delta_kn = a_corr @ b_corr
    delta_storage = delta_kn.T.astype(np.float32)
    diagnostics = {
        "mask_mode": "loro-noise",
        "factor_distribution": "uniform_signed",
        "noise_mag": noise_mag,
        "delta_limit_ratio": delta_limit_ratio,
        "delta_limit_abs": limit,
        "factor_rescale": factor_rescale,
        "pre_rescale_delta_max_ratio": pre_max / (w_std + EPS),
        "post_rescale_delta_max_ratio": float(np.max(np.abs(delta_kn))) / (w_std + EPS),
        "w_std": w_std,
    }
    return a_corr, b_corr, delta_storage, diagnostics


def build_loro_fm_delta(w_storage, rank, fm_pool, fm_terms, min_delta_ratio, delta_limit_ratio, rng):
    a_pool = fm_pool["a"]
    b_pool = fm_pool["b"]
    count = a_pool.shape[0]
    w_std = float(np.std(w_storage, dtype=np.float64))
    min_std = min_delta_ratio * w_std
    pair_count = count * count
    if fm_terms > pair_count:
        raise ValueError(f"fm_terms={fm_terms} exceeds unique FM pairs={pair_count}")

    recipe_attempts = 0
    while True:
        recipe_attempts += 1
        pair_ids = rng.choice(pair_count, size=fm_terms, replace=False)
        a_indices = (pair_ids // count).astype(np.uint32)
        b_indices = (pair_ids % count).astype(np.uint32)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=fm_terms)
        alphas = (signs / math.sqrt(fm_terms)).astype(np.float32)

        delta_kn = np.zeros((w_storage.shape[1], w_storage.shape[0]), dtype=np.float32)
        for term in range(fm_terms):
            delta_kn += alphas[term] * (a_pool[int(a_indices[term])] @ b_pool[int(b_indices[term])])
        pre_std = float(np.std(delta_kn, dtype=np.float64))
        if pre_std > EPS or recipe_attempts >= 16:
            break

    limit = delta_limit_ratio * w_std
    pre_max = float(np.max(np.abs(delta_kn)))
    alpha_min_rescale = 1.0
    alpha_limit_rescale = 1.0
    if min_delta_ratio > 0.0 and pre_std < min_std:
        alpha_min_rescale = min_std / (pre_std + EPS)
        alphas *= alpha_min_rescale
        delta_kn *= alpha_min_rescale
    pre_limit_max = float(np.max(np.abs(delta_kn)))
    if pre_limit_max > limit:
        alpha_limit_rescale = limit / (pre_limit_max + EPS)
        alphas *= alpha_limit_rescale
        delta_kn *= alpha_limit_rescale

    delta_storage = delta_kn.T.astype(np.float32)
    diagnostics = {
        "mask_mode": "loro-fm",
        "factor_distribution": "uniform_signed",
        "noise_mag": fm_pool["noise_mag"],
        "min_delta_ratio": min_delta_ratio,
        "delta_limit_ratio": delta_limit_ratio,
        "delta_limit_abs": limit,
        "alpha_distribution": "signed_fixed_inv_sqrt_terms",
        "alpha_min_rescale": alpha_min_rescale,
        "alpha_limit_rescale": alpha_limit_rescale,
        "alpha_rescale": alpha_min_rescale * alpha_limit_rescale,
        "recipe_attempts": recipe_attempts,
        "pre_rescale_delta_std_ratio": pre_std / (w_std + EPS),
        "pre_rescale_delta_max_ratio": pre_max / (w_std + EPS),
        "pre_limit_delta_max_ratio": pre_limit_max / (w_std + EPS),
        "post_rescale_delta_max_ratio": float(np.max(np.abs(delta_kn))) / (w_std + EPS),
        "w_std": w_std,
    }
    recipe = {
        "factor_mode": FACTOR_MODE_FM,
        "fm_shape_class": fm_pool["shape_class"],
        "fm_terms": fm_terms,
        "fm_a_indices": [int(x) for x in a_indices.tolist()],
        "fm_b_indices": [int(x) for x in b_indices.tolist()],
        "fm_alphas": [float(x) for x in alphas.tolist()],
    }
    return delta_storage, recipe, diagnostics


def main():
    parser = argparse.ArgumentParser(description="Create a low-rank-obfuscated protected-linear public GGUF and TEE secret bundle.")
    parser.add_argument("model", type=Path, help="input Q8_0 GGUF")
    parser.add_argument("--public-model", type=Path, required=True, help="output public protected-linear GGUF")
    parser.add_argument("--secret-dir", type=Path, required=True, help="output secret bundle directory")
    parser.add_argument("--runtime-meta", type=Path, required=True, help="output runtime_public.meta.json")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--scale", type=float, default=0.05)
    parser.add_argument("--mask-mode", choices=("std-ratio", "loro-noise", "loro-fm"), default="std-ratio")
    parser.add_argument("--noise-mag", type=float, default=0.01)
    parser.add_argument("--min-delta-ratio", type=float, default=0.02)
    parser.add_argument("--delta-limit-ratio", type=float, default=0.25)
    parser.add_argument("--cornerstone-count", type=int, default=4)
    parser.add_argument("--fm-terms", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260526)
    parser.add_argument("--first-block", type=int, default=0)
    parser.add_argument("--n-blocks", type=int, default=1)
    parser.add_argument("--blocks", help="explicit block list, e.g. 0,4,8 or 0-3,8")
    parser.add_argument("--all-ffn", action="store_true", help="protect every complete FFN block in the model")
    args = parser.parse_args()

    if args.rank <= 0:
        raise SystemExit("--rank must be positive")
    if args.scale <= 0.0:
        raise SystemExit("--scale must be positive")
    if args.noise_mag <= 0.0:
        raise SystemExit("--noise-mag must be positive")
    if args.min_delta_ratio < 0.0:
        raise SystemExit("--min-delta-ratio must be >= 0")
    if args.delta_limit_ratio <= 0.0:
        raise SystemExit("--delta-limit-ratio must be positive")
    if args.cornerstone_count <= 0:
        raise SystemExit("--cornerstone-count must be positive")
    if args.fm_terms <= 0 or args.fm_terms > 4:
        raise SystemExit("--fm-terms must be in [1, 4]")
    if args.fm_terms > args.cornerstone_count * args.cornerstone_count:
        raise SystemExit("--fm-terms must not exceed cornerstone_count^2")
    if args.first_block < 0 or args.n_blocks <= 0:
        raise SystemExit("--first-block must be >= 0 and --n-blocks must be positive")
    if args.blocks and args.all_ffn:
        raise SystemExit("--blocks and --all-ffn are mutually exclusive")

    args.public_model.parent.mkdir(parents=True, exist_ok=True)
    args.secret_dir.mkdir(parents=True, exist_ok=True)
    args.runtime_meta.parent.mkdir(parents=True, exist_ok=True)

    reader = GGUFReader(args.model)
    if args.all_ffn:
        block_indices = all_ffn_blocks(reader)
        selection = "all_ffn"
    elif args.blocks:
        try:
            block_indices = parse_blocks(args.blocks)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        selection = "explicit"
    else:
        block_indices = list(range(args.first_block, args.first_block + args.n_blocks))
        selection = "range"
    if len(block_indices) > MAX_FFN_BLOCKS:
        raise SystemExit(f"too many FFN blocks: {len(block_indices)} > {MAX_FFN_BLOCKS}")
    for block_index in block_indices:
        if block_index >= MAX_FFN_BLOCKS:
            raise SystemExit(f"block index exceeds runtime limit {MAX_FFN_BLOCKS - 1}: {block_index}")

    block_tensors = []
    for block_index in block_indices:
        tensors = [find_tensor(reader, name) for name in ffn_tensor_names(block_index)]
        for tensor in tensors:
            if tensor.tensor_type != GGMLQuantizationType.Q8_0:
                raise SystemExit(f"{tensor.name}: only Q8_0 is supported, got {tensor.tensor_type.name}")
            if len(tensor.shape) != 2:
                raise SystemExit(f"{tensor.name}: expected 2D tensor, got shape={tensor.shape.tolist()}")
        block_tensors.append((block_index, tensors))

    shutil.copyfile(args.model, args.public_model)

    fm_pools = {}
    fm_shapes = []
    fm_factor_file = None
    if args.mask_mode == "loro-fm":
        shape_order = []
        for _, tensors in block_tensors:
            for tensor in tensors:
                key = (int(tensor.shape[0]), int(tensor.shape[1]))
                if key not in shape_order:
                    shape_order.append(key)
        if len(shape_order) > 4:
            raise SystemExit(f"too many FM shape classes: {len(shape_order)} > 4")
        for shape_class, (k, n) in enumerate(shape_order):
            rng = np.random.default_rng(tensor_seed(args.seed, f"fm-shape:{k}x{n}"))
            a_pool = rng.uniform(
                -args.noise_mag, args.noise_mag,
                size=(args.cornerstone_count, k, args.rank),
            ).astype(np.float32)
            b_pool = rng.uniform(
                -args.noise_mag, args.noise_mag,
                size=(args.cornerstone_count, args.rank, n),
            ).astype(np.float32)
            fm_pools[(k, n)] = {
                "shape_class": shape_class,
                "k": k,
                "n": n,
                "rank": args.rank,
                "count": args.cornerstone_count,
                "a": a_pool,
                "b": b_pool,
                "noise_mag": args.noise_mag,
            }

        fm_factor_file = "fm_factors.bin"
        fm_factor_path = args.secret_dir / fm_factor_file
        with fm_factor_path.open("wb") as fm_f:
            for key in shape_order:
                pool = fm_pools[key]
                a_off, a_bytes = append_array(fm_f, pool["a"])
                b_off, b_bytes = append_array(fm_f, pool["b"])
                pool["a_offset"] = a_off
                pool["a_bytes"] = a_bytes
                pool["b_offset"] = b_off
                pool["b_bytes"] = b_bytes
                fm_shapes.append({
                    "shape_class_index": pool["shape_class"],
                    "k": pool["k"],
                    "n": pool["n"],
                    "rank": pool["rank"],
                    "count": pool["count"],
                    "a_offset": a_off,
                    "a_bytes": a_bytes,
                    "b_offset": b_off,
                    "b_bytes": b_bytes,
                })

    manifest_blocks = []
    runtime_blocks = []

    for block_pos, (block_index, tensors) in enumerate(block_tensors, start=1):
        print(f"processing block {block_index} ({block_pos}/{len(block_tensors)})", flush=True)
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
                if args.mask_mode == "std-ratio":
                    a_corr, b_corr, delta, diag = build_lowrank_delta(w0, args.rank, args.scale, rng)
                    secret_entry_extra = {
                        "factor_mode": FACTOR_MODE_LOW_RANK,
                    }
                elif args.mask_mode == "loro-noise":
                    a_corr, b_corr, delta, diag = build_loro_noise_delta(
                        w0, args.rank, args.noise_mag, args.delta_limit_ratio, rng
                    )
                    secret_entry_extra = {
                        "factor_mode": FACTOR_MODE_LOW_RANK,
                    }
                else:
                    delta, recipe, diag = build_loro_fm_delta(
                        w0,
                        args.rank,
                        fm_pools[(cols, rows)],
                        args.fm_terms,
                        args.min_delta_ratio,
                        args.delta_limit_ratio,
                        rng,
                    )
                    a_corr = None
                    b_corr = None
                    secret_entry_extra = recipe
                public = w0 + delta
                public_q8 = q8_0_quant(public)
                write_tensor_bytes(args.public_model, tensor, public_q8)

                wp = q8_0_dequant(public_q8, rows, cols)
                eq = wp - public
                delta_std = float(np.std(delta, dtype=np.float64))
                eq_std = float(np.std(eq, dtype=np.float64))
                w_std = diag["w_std"]

                secret_entry = {
                    "tensor_name": tensor.name,
                    "cols": cols,
                    "rows": rows,
                    "k": cols,
                    "n": rows,
                    "rank": args.rank,
                }
                if args.mask_mode == "loro-fm":
                    secret_entry.update(secret_entry_extra)
                else:
                    a_off, a_bytes = append_array(secret_f, a_corr)
                    b_off, b_bytes = append_array(secret_f, b_corr)
                    secret_entry.update({
                        "a_offset": a_off,
                        "a_bytes": a_bytes,
                        "b_offset": b_off,
                        "b_bytes": b_bytes,
                    })
                    secret_entry.update(secret_entry_extra)
                secret_entries.append(secret_entry)
                runtime_tensors.append({
                    "tensor_name": tensor.name,
                    "cols": cols,
                    "rows": rows,
                    "k": cols,
                    "n": rows,
                })
                diag.update({
                    "tensor_name": tensor.name,
                    "actual_delta_ratio": delta_std / (w_std + EPS),
                    "quant_residual_ratio": eq_std / (w_std + EPS),
                    "residual_to_delta_ratio": eq_std / (delta_std + EPS),
                })
                diagnostics.append(diag)

        block_meta = {
            "block_index": block_index,
            "rank": args.rank,
            "dtype": "fp32",
            "swiglu_node": f"ffn_swiglu-{block_index}",
            "protected_tensors": secret_entries,
            "secret_file": secret_name,
            "secret_bin_sha256": sha256_file(secret_path),
            "diagnostics": diagnostics,
        }
        manifest_blocks.append(block_meta)
        runtime_blocks.append({
            "block_index": block_index,
            "rank": args.rank,
            "dtype": "fp32",
            "swiglu_node": f"ffn_swiglu-{block_index}",
            "protected_tensors": runtime_tensors,
        })

    manifest = {
        "version": 2,
        "scheme": "factor_multiplexed_protected_linear_offload" if args.mask_mode == "loro-fm" else "low_rank_protected_linear_offload",
        "selection": selection,
        "first_block": block_indices[0],
        "n_protected_linear_blocks": len(block_indices),
        "block_indices": block_indices,
        "rank": args.rank,
        "mask_mode": args.mask_mode,
        "scale": args.scale,
        "noise_mag": args.noise_mag,
        "min_delta_ratio": args.min_delta_ratio,
        "delta_limit_ratio": args.delta_limit_ratio,
        "protected_linear_blocks": manifest_blocks,
    }
    if args.mask_mode == "loro-fm":
        fm_factor_path = args.secret_dir / fm_factor_file
        manifest.update({
            "fm_factor_file": fm_factor_file,
            "fm_factor_bin_sha256": sha256_file(fm_factor_path),
            "cornerstone_count": args.cornerstone_count,
            "fm_terms": args.fm_terms,
            "fm_shapes": fm_shapes,
        })
    runtime_meta = {
        "version": 2,
        "scheme": "factor_multiplexed_protected_linear_offload" if args.mask_mode == "loro-fm" else "low_rank_protected_linear_offload",
        "selection": selection,
        "first_block": block_indices[0],
        "n_protected_linear_blocks": len(block_indices),
        "block_indices": block_indices,
        "rank": args.rank,
        "dtype": "fp32",
        "protected_linear_blocks": runtime_blocks,
    }

    manifest_path = args.secret_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    args.runtime_meta.write_text(json.dumps(runtime_meta, indent=2) + "\n", encoding="utf-8")

    print(f"public model: {args.public_model}", flush=True)
    print(f"secret dir: {args.secret_dir}", flush=True)
    print(f"manifest: {manifest_path}", flush=True)
    print(f"runtime meta: {args.runtime_meta}", flush=True)
    for block in manifest_blocks:
        print(f"block {block['block_index']}: secret={block['secret_file']}", flush=True)
        for item in block["diagnostics"]:
            print(
                "  {tensor_name}: delta={actual_delta_ratio:.6f} "
                "q_residual={quant_residual_ratio:.6f} residual/delta={residual_to_delta_ratio:.6f}".format(**item),
                flush=True,
            )


if __name__ == "__main__":
    main()
