#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PROTECTED_LINEAR_TOOL = Path(__file__).resolve().with_name("obfuscate_protected_linear.py")
ACTIVATION_PERM_TOOL = Path(__file__).resolve().with_name("obfuscate_activation_permutation.py")


def run_step(argv):
    print("+ " + " ".join(str(x) for x in argv), flush=True)
    subprocess.run([str(x) for x in argv], check=True)


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def merge_runtime_meta(pl_meta_path, act_meta_path, out_path):
    pl_meta = read_json(pl_meta_path)
    act_meta = read_json(act_meta_path)

    if pl_meta.get("version") != 2 or act_meta.get("version") != 2:
        raise SystemExit("only runtime meta version 2 is supported")
    protected_linear_blocks = pl_meta.get("protected_linear_blocks", [])
    activation_group_perms = act_meta.get("activation_group_permutations", [])
    if not protected_linear_blocks:
        raise SystemExit("protected_linear runtime meta has no protected_linear_blocks")
    if not activation_group_perms:
        raise SystemExit("activation runtime meta has no activation_group_permutations")

    merged = {
        "version": 2,
        "scheme": "unified_protection_policy",
        "policy_components": [
            "protected_linear",
            "activation_group_permutation",
        ],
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


def main():
    parser = argparse.ArgumentParser(
        description="Create a unified LLM-TZ protection policy GGUF: all-FFN protected_linear plus activation group permutation."
    )
    parser.add_argument("model", type=Path, help="input Q8_0 GGUF")
    parser.add_argument("--public-model", type=Path, required=True, help="output unified public GGUF")
    parser.add_argument("--secret-dir", type=Path, required=True, help="output shared secret bundle directory")
    parser.add_argument("--runtime-meta", type=Path, required=True, help="output merged runtime_public.meta.json")
    parser.add_argument("--act-blocks", default="0,14,27", help="activation group permutation blocks")
    parser.add_argument("--ffn-blocks", help="optional FFN block list; defaults to --all-ffn")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--mask-mode", choices=("std-ratio", "loro-noise", "loro-fm"), default="loro-fm")
    parser.add_argument("--noise-mag", type=float, default=0.04)
    parser.add_argument("--min-delta-ratio", type=float, default=0.02)
    parser.add_argument("--delta-limit-ratio", type=float, default=0.25)
    parser.add_argument("--cornerstone-count", type=int, default=4)
    parser.add_argument("--fm-terms", type=int, default=2)
    parser.add_argument("--protected-linear-seed", type=int, default=20260526)
    parser.add_argument("--activation-seed", type=int, default=20260601)
    parser.add_argument("--keep-intermediate", action="store_true", help="keep the intermediate protected-linear GGUF")
    args = parser.parse_args()

    args.public_model.parent.mkdir(parents=True, exist_ok=True)
    args.secret_dir.mkdir(parents=True, exist_ok=True)
    args.runtime_meta.parent.mkdir(parents=True, exist_ok=True)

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
        "--channels", 2048,
        "--group-size", 32,
        "--max-runtime-tokens", 64,
        "--seed", args.activation_seed,
    ]

    try:
        run_step(pl_cmd)
        run_step(act_cmd)
        merge_runtime_meta(pl_meta_path, act_meta_path, args.runtime_meta)
    finally:
        if not args.keep_intermediate:
            tmp_model.unlink(missing_ok=True)
            pl_meta_path.unlink(missing_ok=True)
            act_meta_path.unlink(missing_ok=True)

    print(f"public model: {args.public_model}", flush=True)
    print(f"secret dir: {args.secret_dir}", flush=True)
    print(f"runtime meta: {args.runtime_meta}", flush=True)
    print(f"protected_linear: {'all-ffn' if not args.ffn_blocks else args.ffn_blocks}", flush=True)
    print(f"activation_group_permutation: {args.act_blocks}", flush=True)


if __name__ == "__main__":
    main()
