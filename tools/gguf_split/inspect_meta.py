#!/usr/bin/env python3
import argparse
import hashlib
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

from gguf.gguf_reader import GGUFReader  # noqa: E402


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def find_tensor(reader, tensor_name):
    for tensor in reader.tensors:
        if tensor.name == tensor_name:
            return tensor
    raise SystemExit(f"tensor not found: {tensor_name}")


def check_public_placeholder(public_model, meta):
    reader = GGUFReader(public_model)
    tensor = find_tensor(reader, meta["tensor_name"])
    dummy_mode = meta.get("dummy_mode", "valid-q8-zero")
    chunk_size = 1024 * 1024
    if dummy_mode == "valid-q8-zero":
        chunk_size = (chunk_size // 34) * 34
    with public_model.open("rb") as f:
        f.seek(tensor.data_offset)
        remaining = tensor.n_bytes
        while remaining:
            chunk = f.read(min(chunk_size, remaining))
            if not chunk:
                raise SystemExit("unexpected EOF while validating public placeholder")
            if dummy_mode == "zero-bytes":
                if any(chunk):
                    raise SystemExit("public model protected tensor is not fully zeroed")
            elif dummy_mode == "valid-q8-zero":
                if len(chunk) % 34 != 0:
                    raise SystemExit("public model protected tensor is not Q8_0 block-aligned")
                for block_off in range(0, len(chunk), 34):
                    if chunk[block_off:block_off + 2] != b"\x00\x3c":
                        raise SystemExit("public model protected tensor placeholder has unexpected Q8_0 scale bytes")
                    if any(chunk[block_off + 2:block_off + 34]):
                        raise SystemExit("public model protected tensor placeholder has non-zero q8 payload bytes")
            else:
                raise SystemExit(f"unsupported dummy_mode in meta: {dummy_mode}")
            remaining -= len(chunk)


def main():
    parser = argparse.ArgumentParser(description="Inspect protected_layer.meta.json and validate protected_layer.bin.")
    parser.add_argument("meta", type=Path)
    parser.add_argument("protected_bin", type=Path)
    parser.add_argument("--public-model", type=Path, help="optional public_model.gguf placeholder check")
    args = parser.parse_args()

    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    required = [
        "version",
        "tensor_name",
        "ggml_type",
        "dummy_mode",
        "shape",
        "rows",
        "cols",
        "row_size_bytes",
        "data_size_bytes",
        "storage_object_id",
        "data_sha256",
    ]
    for key in required:
        if key not in meta:
            raise SystemExit(f"missing meta field: {key}")

    size = args.protected_bin.stat().st_size
    if size != int(meta["data_size_bytes"]):
        raise SystemExit(f"bin size mismatch: got {size}, expected {meta['data_size_bytes']}")

    digest = sha256_file(args.protected_bin)
    if digest != meta["data_sha256"]:
        raise SystemExit(f"sha256 mismatch: got {digest}, expected {meta['data_sha256']}")

    if meta["ggml_type"] != "Q8_0":
        raise SystemExit(f"unsupported ggml_type: {meta['ggml_type']}")
    if int(meta["row_size_bytes"]) != (int(meta["cols"]) // 32) * 34:
        raise SystemExit("row_size_bytes does not match Q8_0 layout")
    if int(meta["data_size_bytes"]) != int(meta["rows"]) * int(meta["row_size_bytes"]):
        raise SystemExit("data_size_bytes does not match rows * row_size_bytes")

    if args.public_model:
        check_public_placeholder(args.public_model, meta)

    print("meta ok")
    print(f"tensor: {meta['tensor_name']}")
    print(f"shape: {meta['shape']} rows={meta['rows']} cols={meta['cols']}")
    print(f"bytes: {meta['data_size_bytes']}")
    print(f"sha256: {meta['data_sha256']}")


if __name__ == "__main__":
    main()
