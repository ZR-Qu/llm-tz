#!/usr/bin/env python3
import argparse
import hashlib
import json
import secrets
import struct
from pathlib import Path

MAGIC = 0x31504341
BLOB_VERSION = 1
MODE_RANDOM = 1
LOCATION_ATTN_OUT_BEFORE_WO = 1
SEED_SIZE = 32


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def random_bytes(seed: bytes, block: int, location_id: int, channels: int):
    counter = 0
    while True:
        h = hashlib.sha256()
        h.update(seed)
        h.update(struct.pack("<IIII", block, location_id, channels, counter))
        yield from h.digest()
        counter += 1


def rand_u32(stream) -> int:
    value = 0
    for shift in range(0, 32, 8):
        value |= next(stream) << shift
    return value


def rand_below(stream, bound: int) -> int:
    if bound <= 0:
        raise ValueError("bad bound")
    limit = (1 << 32) - ((1 << 32) % bound)
    while True:
        value = rand_u32(stream)
        if value < limit:
            return value % bound


def make_perm(seed: bytes, block: int, location_id: int, channels: int):
    values = list(range(channels))
    stream = random_bytes(seed, block, location_id, channels)
    for i in range(channels - 1, 0, -1):
        j = rand_below(stream, i + 1)
        values[i], values[j] = values[j], values[i]
    inv = [0] * channels
    for i, v in enumerate(values):
        inv[v] = i
    return values, inv


def blob_bytes(seed: bytes, block: int, location_id: int, channels: int, max_runtime_tokens: int) -> bytes:
    perm, inv = make_perm(seed, block, location_id, channels)
    out = bytearray()
    out += struct.pack(
        "<IIIIIIII",
        MAGIC,
        BLOB_VERSION,
        block,
        location_id,
        channels,
        max_runtime_tokens,
        MODE_RANDOM,
        SEED_SIZE,
    )
    out += seed
    for value in perm:
        out += struct.pack("<H", value)
    for value in inv:
        out += struct.pack("<H", value)
    return bytes(out)


def main():
    parser = argparse.ArgumentParser(description="Generate a v2.5 activation channel permutation bundle.")
    parser.add_argument("--secret-dir", type=Path, required=True)
    parser.add_argument("--runtime-meta", type=Path, required=True)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--location", choices=["attn_output_before_wo"], default="attn_output_before_wo")
    parser.add_argument("--channels", type=int, default=2048)
    parser.add_argument("--max-runtime-tokens", type=int, default=64)
    parser.add_argument("--mode", choices=["random"], default="random")
    parser.add_argument("--seed-hex", default=None, help="optional 32-byte seed as 64 hex chars")
    args = parser.parse_args()

    if args.block != 0:
        raise SystemExit("v2.5 supports block 0 only")
    if args.channels != 2048:
        raise SystemExit("v2.5 supports channels=2048 only")
    if args.max_runtime_tokens != 64:
        raise SystemExit("v2.5 supports max_runtime_tokens=64 only")

    location_id = LOCATION_ATTN_OUT_BEFORE_WO
    if args.seed_hex is None:
        seed = secrets.token_bytes(SEED_SIZE)
    else:
        try:
            seed = bytes.fromhex(args.seed_hex)
        except ValueError as exc:
            raise SystemExit(f"bad --seed-hex: {exc}") from exc
        if len(seed) != SEED_SIZE:
            raise SystemExit("--seed-hex must encode 32 bytes")

    args.secret_dir.mkdir(parents=True, exist_ok=True)
    args.runtime_meta.parent.mkdir(parents=True, exist_ok=True)

    secret_name = f"act_perm_blk_{args.block:03d}_attn_out.bin"
    secret_path = args.secret_dir / secret_name
    secret_path.write_bytes(blob_bytes(seed, args.block, location_id, args.channels, args.max_runtime_tokens))

    digest = sha256_file(secret_path)
    data_size = secret_path.stat().st_size

    runtime_meta = {
        "version": 2,
        "rank": 0,
        "protected_linear_blocks": [],
        "activation_permutations": [
            {
                "block_index": args.block,
                "location": args.location,
                "axis": "channel",
                "channels": args.channels,
                "max_runtime_tokens": args.max_runtime_tokens,
                "mode": args.mode,
                "secret": secret_name,
            }
        ],
    }
    args.runtime_meta.write_text(json.dumps(runtime_meta, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "version": 1,
        "permutations": [
            {
                "block_index": args.block,
                "location": args.location,
                "location_id": location_id,
                "channels": args.channels,
                "max_runtime_tokens": args.max_runtime_tokens,
                "mode": args.mode,
                "seed_hex": seed.hex(),
                "secret": secret_name,
                "data_size_bytes": data_size,
                "secret_bin_sha256": digest,
            }
        ],
    }
    manifest_path = args.secret_dir / "act_perm_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"runtime meta: {args.runtime_meta}")
    print(f"manifest: {manifest_path}")
    print(f"secret: {secret_path} ({data_size} bytes)")


if __name__ == "__main__":
    main()
