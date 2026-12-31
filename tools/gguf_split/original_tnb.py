#!/usr/bin/env python3
"""Package original Q8_0 FFN metadata for a TNB performance comparison.

The GGUF is referenced without copying or changing it. No correction factors
are generated. Provision the package before running it with --mode tee-tnb.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
from gguf import GGUFReader, GGMLQuantizationType


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy-id", required=True)
    args = parser.parse_args()
    model = args.model.resolve()
    tensors = {}
    for tensor in GGUFReader(model).tensors:
        match = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)\.weight", tensor.name)
        if match:
            if tensor.tensor_type != GGMLQuantizationType.Q8_0 or len(tensor.shape) != 2:
                raise ValueError(f"expected two-dimensional Q8_0: {tensor.name}")
            tensors.setdefault(int(match[1]), {})[match[2]] = {
                "tensor_name": tensor.name, "k": int(tensor.shape[0]),
                "n": int(tensor.shape[1]), "rank": 0, "factor_mode": 2,
            }
    if not tensors or max(tensors) >= 48:
        raise ValueError("expected 1..48 FFN blocks")
    blocks = [dict(block_index=i, rank=0, swiglu_node=f"ffn_swiglu-{i}",
                   protected_tensors=[tensors[i][name] for name in ("gate", "up", "down")])
              for i in sorted(tensors)]
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = args.output / "metadata"
    metadata.mkdir()
    manifest = metadata / "manifest.json"
    runtime = args.output / "runtime_public.meta.json"
    write(manifest, dict(version=2, scheme="original_tnb", rank=0,
                         protected_linear_blocks=blocks))
    write(runtime, dict(version=2, scheme="original_tnb", rank=0,
                        protected_linear_blocks=blocks))
    write(args.output / "policy.json", {
        "version": 1, "policy_id": args.policy_id, "model": str(model),
        "runtime_meta": runtime.name, "secret_dir": "metadata",
        "secret_manifest": "metadata/manifest.json",
        "public_model_sha256": sha(model), "runtime_meta_sha256": sha(runtime),
        "secret_manifest_sha256": sha(manifest),
        "protected_linear": {"enabled": True, "scheme": "original_tnb", "rank": 0,
                             "block_indices": sorted(tensors)},
        "activation_group_permutation": {"enabled": False, "scheme": "disabled", "blocks": []},
        "ta": {"uuid": "8aaaf200-2450-4d0e-8f0b-2b55566d1101", "command_version": 1},
        "runner_auth": {"scheme": "hmac-sha256", "key_id": 1, "credential": "device-local"},
    })
    print(args.output / "policy.json")


if __name__ == "__main__":
    main()
