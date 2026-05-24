#!/usr/bin/env python3
import argparse
import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

from gguf import GGMLQuantizationType  # noqa: E402
from gguf.gguf_reader import GGUFReader  # noqa: E402


DEFAULT_TENSOR = "blk.0.ffn_down.weight"
DEFAULT_STORAGE_OBJECT_ID = "llm_tz_protected_layer_0"
PLACEHOLDER_CHUNK_SIZE = 1024 * 1024
Q8_0_BLOCK_SIZE = 34
DEFAULT_DUMMY_MODE = "valid-q8-zero"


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


def make_valid_q8_0_zero(size_bytes):
    if size_bytes % Q8_0_BLOCK_SIZE != 0:
        raise SystemExit(f"Q8_0 tensor size {size_bytes} is not aligned to {Q8_0_BLOCK_SIZE}-byte blocks")

    scale_fp16_one = struct.pack("<H", 0x3C00)
    qs_zero = b"\x00" * 32
    block = scale_fp16_one + qs_zero
    return block * (size_bytes // Q8_0_BLOCK_SIZE)


def write_placeholder(dst_path, offset, size, dummy_mode):
    with dst_path.open("r+b") as dst:
        dst.seek(offset)
        if dummy_mode == "zero-bytes":
            zeros = b"\x00" * min(PLACEHOLDER_CHUNK_SIZE, size)
            remaining = size
            while remaining:
                n = min(len(zeros), remaining)
                dst.write(zeros[:n])
                remaining -= n
            return
        if dummy_mode == "valid-q8-zero":
            dummy = make_valid_q8_0_zero(size)
            dst.write(dummy)
            return
        raise SystemExit(f"unsupported dummy mode: {dummy_mode}")


def main():
    parser = argparse.ArgumentParser(
        description="Split one GGUF tensor into a public GGUF with a dummy tensor placeholder and a protected weight bin."
    )
    parser.add_argument("model", type=Path, help="input model.gguf")
    parser.add_argument("--tensor", default=DEFAULT_TENSOR, help="tensor name to protect")
    parser.add_argument("--public-model", type=Path, required=True, help="output public_model.gguf")
    parser.add_argument("--protected-bin", type=Path, required=True, help="output protected_layer.bin")
    parser.add_argument("--meta", type=Path, required=True, help="output protected_layer.meta.json")
    parser.add_argument("--storage-object-id", default=DEFAULT_STORAGE_OBJECT_ID)
    parser.add_argument("--dummy-mode",
                        choices=["zero-bytes", "valid-q8-zero"],
                        default=DEFAULT_DUMMY_MODE,
                        help="placeholder bytes to write into the public GGUF for the protected tensor")
    args = parser.parse_args()

    reader = GGUFReader(args.model)
    tensor = find_tensor(reader, args.tensor)

    if tensor.tensor_type != GGMLQuantizationType.Q8_0:
        raise SystemExit(f"only Q8_0 is supported for the first prototype, got {tensor.tensor_type.name}")
    if len(tensor.shape) != 2:
        raise SystemExit(f"only 2D tensors are supported, got shape={tensor.shape.tolist()}")

    cols = int(tensor.shape[0])
    rows = int(tensor.shape[1])
    if cols % 32 != 0:
        raise SystemExit(f"Q8_0 cols must be divisible by 32, got cols={cols}")

    row_size_bytes = tensor.n_bytes // rows
    expected_row_size = (cols // 32) * 34
    if row_size_bytes != expected_row_size:
        raise SystemExit(f"unexpected Q8_0 row size: got {row_size_bytes}, expected {expected_row_size}")

    args.public_model.parent.mkdir(parents=True, exist_ok=True)
    args.protected_bin.parent.mkdir(parents=True, exist_ok=True)
    args.meta.parent.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(args.model, args.public_model)

    with args.model.open("rb") as src, args.protected_bin.open("wb") as dst:
        src.seek(tensor.data_offset)
        remaining = tensor.n_bytes
        while remaining:
            chunk = src.read(min(1024 * 1024, remaining))
            if not chunk:
                raise SystemExit("unexpected EOF while reading tensor data")
            dst.write(chunk)
            remaining -= len(chunk)

    write_placeholder(args.public_model, tensor.data_offset, tensor.n_bytes, args.dummy_mode)

    meta = {
        "version": 1,
        "tensor_name": tensor.name,
        "ggml_type": tensor.tensor_type.name,
        "dummy_mode": args.dummy_mode,
        "shape": [cols, rows],
        "rows": rows,
        "cols": cols,
        "row_size_bytes": row_size_bytes,
        "data_size_bytes": int(tensor.n_bytes),
        "storage_object_id": args.storage_object_id,
        "data_sha256": sha256_file(args.protected_bin),
    }
    args.meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"protected tensor: {tensor.name}")
    print(f"shape: [{cols}, {rows}] Q8_0")
    print(f"tensor data offset: {tensor.data_offset}")
    print(f"protected bytes: {tensor.n_bytes}")
    print(f"dummy mode: {args.dummy_mode}")
    print(f"public model: {args.public_model}")
    print(f"protected bin: {args.protected_bin}")
    print(f"meta: {args.meta}")


if __name__ == "__main__":
    main()
