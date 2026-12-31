#!/usr/bin/env python3
import argparse
import hashlib
import json
import secrets
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
PROTECTED_LINEAR_TOOL = Path(__file__).resolve().with_name("obfuscate_protected_linear.py")
ACTIVATION_PERM_TOOL = Path(__file__).resolve().with_name("obfuscate_activation_permutation.py")
LLM_TZ_TA_UUID = "8aaaf200-2450-4d0e-8f0b-2b55566d1101"
LLM_TZ_POLICY_COMMAND_VERSION = 1


def read_gguf_attn_output_channels(model_path):
    """Return the activation channels before Wo by reading blk.0.attn_output.weight shape[0]."""
    try:
        from gguf.gguf_reader import GGUFReader
        reader = GGUFReader(model_path)
        for tensor in reader.tensors:
            if tensor.name == "blk.0.attn_output.weight":
                channels = int(tensor.shape[0])
                print(f"auto-detected activation channels from blk.0.attn_output.weight shape[0]: {channels}", flush=True)
                return channels
        raise SystemExit(f"tensor blk.0.attn_output.weight not found in: {model_path}")
    except ImportError:
        raise SystemExit("cannot auto-detect --channels: gguf-py not available; pass --channels explicitly")


def run_step(argv):
    subprocess.run([str(x) for x in argv], check=True)


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def policy_path_ref(path, policy_dir):
    try:
        return str(path.resolve().relative_to(policy_dir.resolve()))
    except ValueError:
        return str(path)


def merge_runtime_meta(pl_meta_path, act_meta_path, out_path):
    pl_meta = read_json(pl_meta_path)
    act_meta = (
        read_json(act_meta_path)
        if act_meta_path.exists()
        else {"version": 2, "scheme": "disabled", "activation_group_permutations": []}
    )

    if pl_meta.get("version") != 2 or act_meta.get("version") != 2:
        raise SystemExit("only runtime meta version 2 is supported")
    protected_linear_blocks = pl_meta.get("protected_linear_blocks", [])
    activation_group_perms = act_meta.get("activation_group_permutations", [])
    if not protected_linear_blocks:
        raise SystemExit("protected_linear runtime meta has no protected_linear_blocks")
    policy_components = ["protected_linear"]
    if activation_group_perms:
        policy_components.append("activation_group_permutation")

    merged = {
        "version": 2,
        "scheme": "unified_protection_policy" if activation_group_perms else pl_meta.get("scheme"),
        "policy_components": policy_components,
        "rank": pl_meta["rank"],
        "dtype": pl_meta.get("dtype", "fp32"),
        "protected_linear_scheme": pl_meta.get("scheme"),
        "protected_linear_selection": pl_meta.get("selection"),
        "n_protected_linear_blocks": len(protected_linear_blocks),
        "protected_linear_block_indices": [item["block_index"] for item in protected_linear_blocks],
        "protected_linear_blocks": protected_linear_blocks,
        "activation_group_permutation_scheme": act_meta.get("scheme"),
        "activation_group_permutation_block_indices": [item["block_index"] for item in activation_group_perms],
        "activation_group_permutations": activation_group_perms,
    }
    write_json(out_path, merged)
    return merged, pl_meta, act_meta


def write_policy_json(args, policy_path, merged_meta, pl_meta, act_meta):
    manifest_path = args.secret_dir / "manifest.json"
    act_manifest_path = args.secret_dir / "act_group_perm_manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"missing protected_linear manifest: {manifest_path}")
    has_act_perm = bool(merged_meta.get("activation_group_permutations"))
    if has_act_perm and not act_manifest_path.exists():
        raise SystemExit(f"missing activation group manifest: {act_manifest_path}")

    policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy_dir = policy_path.parent
    protected_linear_indices = merged_meta.get("protected_linear_block_indices", [])
    activation_group_perms = merged_meta.get("activation_group_permutations", [])

    policy = {
        "version": 1,
        "policy_id": args.policy_id,
        "model": policy_path_ref(args.public_model, policy_dir),
        "runtime_meta": policy_path_ref(args.runtime_meta, policy_dir),
        "secret_dir": policy_path_ref(args.secret_dir, policy_dir),
        "secret_dir_usage": "provision-only",
        "runtime_requires_secret_dir": False,
        "public_model_sha256": sha256_file(args.public_model),
        "runtime_meta_sha256": sha256_file(args.runtime_meta),
        "secret_manifest": policy_path_ref(manifest_path, policy_dir),
        "secret_manifest_sha256": sha256_file(manifest_path),
        "protected_linear": {
            "enabled": bool(protected_linear_indices),
            "scheme": pl_meta.get("scheme") or merged_meta.get("protected_linear_scheme"),
            "mask_mode": args.mask_mode,
            "rank": merged_meta.get("rank", args.rank),
            "blocks": ("all-ffn" if not args.ffn_blocks else args.ffn_blocks) if protected_linear_indices else [],
            "block_indices": protected_linear_indices,
        },
        "activation_group_permutation": {
            "enabled": has_act_perm,
            "scheme": act_meta.get("scheme") if has_act_perm else "disabled",
            "blocks": merged_meta.get("activation_group_permutation_block_indices", []),
            "location": "attn_output_before_wo",
            "channels": activation_group_perms[0].get("channels", 2048) if activation_group_perms else 2048,
            "group_size": activation_group_perms[0].get("group_size", 32) if activation_group_perms else 32,
            "max_runtime_tokens": activation_group_perms[0].get("max_runtime_tokens", 64) if activation_group_perms else 64,
        },
        "ta": {
            "uuid": LLM_TZ_TA_UUID,
            "command_version": LLM_TZ_POLICY_COMMAND_VERSION,
        },
        "runner_auth": {
            "scheme": "hmac-sha256",
            "key_id": 1,
            "credential": "device-local",
        },
    }
    if has_act_perm:
        policy.update({
            "act_group_perm_manifest": policy_path_ref(act_manifest_path, policy_dir),
            "act_group_perm_manifest_sha256": sha256_file(act_manifest_path),
        })
    write_json(policy_path, policy)


def main():
    parser = argparse.ArgumentParser(
        description="Create a unified LLM-TZ protection policy GGUF: all-FFN protected_linear plus activation group permutation."
    )
    parser.add_argument("model", type=Path, nargs="?", help="input Q8_0 GGUF; not needed with --policy-only")
    parser.add_argument("--public-model", type=Path, required=True, help="output unified public GGUF")
    parser.add_argument("--secret-dir", type=Path, required=True, help="output shared secret bundle directory")
    parser.add_argument("--runtime-meta", type=Path, required=True, help="output merged runtime_public.meta.json")
    parser.add_argument("--policy", type=Path, help="output policy.json; defaults to public model directory")
    parser.add_argument("--policy-id", default="llm-tz-v2.8-policy-001")
    parser.add_argument("--policy-only", action="store_true", help="write policy.json for existing artifacts without regenerating GGUF")
    parser.add_argument("--act-blocks", default="0,14,27", help="activation group permutation blocks")
    parser.add_argument("--ffn-blocks", help="optional FFN block list; defaults to --all-ffn")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--mask-mode", choices=("std-ratio", "loro-noise", "loro-fm"), default="loro-fm")
    parser.add_argument("--scale", type=float, default=0.05,
                        help="target delta_std / weight_std ratio for std-ratio and loro-fm")
    parser.add_argument("--noise-mag", type=float, default=0.04)
    parser.add_argument("--min-delta-ratio", type=float, default=0.02)
    parser.add_argument("--delta-limit-ratio", type=float, default=0.25)
    parser.add_argument("--cornerstone-count", type=int, default=4)
    parser.add_argument("--fm-terms", type=int, default=2)
    parser.add_argument("--channels", type=int, default=0, help="activation embedding channels; auto-detected from model if 0 (default)")
    parser.add_argument("--group-size", type=int, default=32, help="activation group permutation group size")
    parser.add_argument("--protected-linear-seed", type=int)
    parser.add_argument("--activation-seed", type=int, default=20260601)
    parser.add_argument("--keep-intermediate", action="store_true", help="keep the intermediate protected-linear GGUF")
    args = parser.parse_args()

    args.public_model.parent.mkdir(parents=True, exist_ok=True)
    args.secret_dir.mkdir(parents=True, exist_ok=True)
    args.runtime_meta.parent.mkdir(parents=True, exist_ok=True)
    policy_path = args.policy if args.policy else args.public_model.with_name("policy.json")

    if args.policy_only:
        merged_meta = read_json(args.runtime_meta)
        pl_meta = {"scheme": merged_meta.get("protected_linear_scheme")}
        act_meta = {"scheme": merged_meta.get("activation_group_permutation_scheme") or merged_meta.get("scheme")}
        write_policy_json(args, policy_path, merged_meta, pl_meta, act_meta)
        print(f"policy: {policy_path}", flush=True)
        return

    if args.model is None:
        raise SystemExit("model is required unless --policy-only is used")
    if args.protected_linear_seed is None:
        args.protected_linear_seed = secrets.randbits(64)

    skip_act = not args.act_blocks.strip()
    channels = None
    if not skip_act:
        channels = args.channels if args.channels != 0 else read_gguf_attn_output_channels(args.model)
        print(f"activation channels: {channels} (group_size={args.group_size})", flush=True)

    stem = args.public_model.stem
    tmp_model = args.public_model.with_name(f".{stem}.protected_linear.tmp.gguf")
    pl_meta_path = args.runtime_meta.with_name(f".{args.runtime_meta.stem}.protected_linear.tmp.json")
    act_meta_path = args.runtime_meta.with_name(f".{args.runtime_meta.stem}.activation_group.tmp.json")

    pl_cmd = [
        sys.executable,
        PROTECTED_LINEAR_TOOL,
        args.model,
        "--public-model", tmp_model,
        "--secret-dir", args.secret_dir,
        "--runtime-meta", pl_meta_path,
        "--rank", args.rank,
        "--mask-mode", args.mask_mode,
        "--scale", args.scale,
        "--noise-mag", args.noise_mag,
        "--min-delta-ratio", args.min_delta_ratio,
        "--delta-limit-ratio", args.delta_limit_ratio,
        "--cornerstone-count", args.cornerstone_count,
        "--fm-terms", args.fm_terms,
        "--seed", args.protected_linear_seed,
    ]
    if args.ffn_blocks:
        pl_cmd.extend(["--blocks", args.ffn_blocks])
    else:
        pl_cmd.append("--all-ffn")

    act_cmd = [
        sys.executable,
        ACTIVATION_PERM_TOOL,
        tmp_model,
        "--public-model", args.public_model,
        "--secret-dir", args.secret_dir,
        "--runtime-meta", act_meta_path,
        "--blocks", args.act_blocks,
        "--channels", channels,
        "--group-size", args.group_size,
        "--max-runtime-tokens", 64,
        "--seed", args.activation_seed,
    ]

    try:
        run_step(pl_cmd)
        if skip_act:
            tmp_model.replace(args.public_model)
        else:
            run_step(act_cmd)
        merged_meta, pl_meta, act_meta = merge_runtime_meta(pl_meta_path, act_meta_path, args.runtime_meta)
        write_policy_json(args, policy_path, merged_meta, pl_meta, act_meta)
    finally:
        if not args.keep_intermediate:
            tmp_model.unlink(missing_ok=True)
            pl_meta_path.unlink(missing_ok=True)
            act_meta_path.unlink(missing_ok=True)

    print(f"public model: {args.public_model}", flush=True)
    print(f"secret dir: {args.secret_dir}", flush=True)
    print(f"runtime meta: {args.runtime_meta}", flush=True)
    print(f"policy: {policy_path}", flush=True)
    print(f"protected_linear: {'all-ffn' if not args.ffn_blocks else args.ffn_blocks}", flush=True)
    print(f"activation_group_permutation: {args.act_blocks or 'disabled'}", flush=True)


if __name__ == "__main__":
    main()
