#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_TEXT = """The sky appears blue because air molecules scatter shorter wavelengths of sunlight more strongly than longer wavelengths. This effect is called Rayleigh scattering, and it spreads blue light across the daytime sky. At sunrise and sunset, sunlight travels through more atmosphere, so much of the blue light is scattered away and warmer colors become more visible.

大语言模型在端侧部署时需要同时考虑推理速度、模型隐私和系统稳定性。NPU适合执行矩阵乘法等线性计算，而TEE更适合保存秘密参数并执行规模较小的恢复逻辑。一个好的保护方案应该让公开模型在缺少TEE秘密时难以复现原始模型，同时在启用TEE后尽量恢复原始输出质量。

For a transformer feed-forward block, the gate and up projections produce hidden activations, the SwiGLU operation applies a nonlinear boundary, and the down projection maps the result back to the model dimension. In this experiment, the public model keeps low-rank perturbed Q8_0 weights, while the trusted side stores the small secret factors needed for correction. The scan compares which block causes the largest perplexity increase when only the public model is used.

Example expression: output = down(SiLU(gate(x)) * up(x)). The scan should be deterministic, short enough to run repeatedly, and broad enough to include English, Chinese, and symbolic text.
"""


PPL_PATTERNS = [
    re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)"),
    re.compile(r"perplexity:\s*([0-9]+(?:\.[0-9]+)?)"),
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
    return out


def set_nofile(limit):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = min(limit, hard if hard != resource.RLIM_INFINITY else limit)
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))


def ensure_eval_file(path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(DEFAULT_EVAL_TEXT, encoding="utf-8")


def run_command(argv, env, log_path, timeout=None):
    start = time.monotonic()
    proc = subprocess.run(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        timeout=timeout,
    )
    elapsed = time.monotonic() - start
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(proc.stdout, encoding="utf-8", errors="replace")
    return proc.returncode, elapsed, proc.stdout


def parse_ppl(output):
    for pattern in PPL_PATTERNS:
        match = pattern.search(output)
        if match:
            return float(match.group(1))
    return None


def make_public_model(obfuscate_script, model, public_model, secret_dir, runtime_meta, block, rank, scale, seed, log_path, env, timeout):
    if secret_dir.exists():
        shutil.rmtree(secret_dir)
    if runtime_meta.exists():
        runtime_meta.unlink()

    argv = [
        sys.executable,
        str(obfuscate_script),
        str(model),
        "--public-model",
        str(public_model),
        "--secret-dir",
        str(secret_dir),
        "--runtime-meta",
        str(runtime_meta),
        "--first-block",
        str(block),
        "--n-blocks",
        "1",
        "--rank",
        str(rank),
        "--scale",
        str(scale),
        "--seed",
        str(seed),
    ]
    return run_command(argv, env, log_path, timeout)


def run_ppl(llama_perplexity, model, eval_file, ctx_size, log_path, env, timeout, extra_args):
    argv = [
        str(llama_perplexity),
        "-m",
        str(model),
        "-f",
        str(eval_file),
        "-c",
        str(ctx_size),
    ]
    argv.extend(extra_args)
    return run_command(argv, env, log_path, timeout)


def choose_with_gap(rows, count, primary_gap, fallback_gap):
    stable_rows = [r for r in rows if r["stable"] and r["ppl_delta"] is not None]
    ranked = sorted(stable_rows, key=lambda r: r["ppl_delta"], reverse=True)

    def pick(gap):
        selected = []
        for row in ranked:
            block = row["block"]
            if all(abs(block - item["block"]) >= gap for item in selected):
                selected.append(row)
            if len(selected) >= count:
                break
        return selected

    selected = pick(primary_gap)
    gap_used = primary_gap
    if len(selected) < count:
        selected = pick(fallback_gap)
        gap_used = fallback_gap
    if len(selected) < count:
        selected_blocks = {r["block"] for r in selected}
        for row in ranked:
            if row["block"] not in selected_blocks:
                selected.append(row)
                selected_blocks.add(row["block"])
            if len(selected) >= count:
                break
        gap_used = 0
    return selected, gap_used, ranked[:count]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "block",
        "stable",
        "status",
        "ppl",
        "baseline_ppl",
        "ppl_delta",
        "ppl_rel",
        "meets_effect_threshold",
        "elapsed_ppl_s",
        "elapsed_obfuscate_s",
        "returncode_obfuscate",
        "returncode_ppl",
        "obfuscate_log",
        "ppl_log",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def main():
    parser = argparse.ArgumentParser(description="Scan protected FFN blocks with NPU public-only perplexity.")
    parser.add_argument("model", type=Path, help="original GGUF model")
    parser.add_argument("--scan-dir", type=Path, default=Path("/home/radxa/file/llm-tz-scan"))
    parser.add_argument("--eval-file", type=Path, default=None)
    parser.add_argument("--llama-perplexity", type=Path, default=REPO_ROOT / "build-llmtz/bin/llama-perplexity")
    parser.add_argument("--obfuscate-script", type=Path, default=REPO_ROOT / "tools/gguf_split/obfuscate_protected_linear.py")
    parser.add_argument("--blocks", default="0-27", help="comma/range list, for example 0-27 or 0,4,8")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--scale", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260526)
    parser.add_argument("--ctx-size", type=int, default=128)
    parser.add_argument("--nofile", type=int, default=65536)
    parser.add_argument("--timeout", type=int, default=0, help="seconds per command, 0 disables timeout")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--effect-threshold", type=float, default=0.10, help="relative PPL increase threshold")
    parser.add_argument("--primary-gap", type=int, default=4)
    parser.add_argument("--fallback-gap", type=int, default=3)
    parser.add_argument("--perplexity-extra-arg", action="append", default=[], help="extra arg passed to llama-perplexity")
    args = parser.parse_args()

    blocks = parse_blocks(args.blocks)
    timeout = args.timeout if args.timeout > 0 else None
    eval_file = args.eval_file or (args.scan_dir / "eval_short.txt")
    results_csv = args.scan_dir / "results.csv"
    summary_json = args.scan_dir / "summary.json"
    public_model = args.scan_dir / "public_current.gguf"
    runtime_meta = args.scan_dir / "runtime_current.meta.json"
    secret_dir = args.scan_dir / "tmp_secrets"
    logs_dir = args.scan_dir / "logs"

    args.scan_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    ensure_eval_file(eval_file)
    set_nofile(args.nofile)

    env = os.environ.copy()
    env.pop("LLM_TZ_META", None)

    print(f"scan dir: {args.scan_dir}")
    print(f"eval file: {eval_file}")
    print(f"blocks: {blocks}")
    print(f"rank={args.rank} scale={args.scale} seed={args.seed} ctx={args.ctx_size}")
    print("computing original PPL...")

    base_log = logs_dir / "baseline.ppl.log"
    base_rc, base_elapsed, base_out = run_ppl(
        args.llama_perplexity,
        args.model,
        eval_file,
        args.ctx_size,
        base_log,
        env,
        timeout,
        args.perplexity_extra_arg,
    )
    baseline_ppl = parse_ppl(base_out)
    if base_rc != 0 or baseline_ppl is None:
        raise SystemExit(f"failed to compute baseline PPL, rc={base_rc}, log={base_log}")

    print(f"baseline PPL: {baseline_ppl:.4f}")

    rows = []
    for block in blocks:
        print(f"block {block}: generating public model...")
        obf_log = logs_dir / f"block_{block:02d}.obfuscate.log"
        ppl_log = logs_dir / f"block_{block:02d}.ppl.log"
        row = {
            "block": block,
            "stable": False,
            "status": "pending",
            "ppl": None,
            "baseline_ppl": baseline_ppl,
            "ppl_delta": None,
            "ppl_rel": None,
            "meets_effect_threshold": False,
            "elapsed_ppl_s": None,
            "elapsed_obfuscate_s": None,
            "returncode_obfuscate": None,
            "returncode_ppl": None,
            "obfuscate_log": str(obf_log),
            "ppl_log": str(ppl_log),
        }
        try:
            obf_rc, obf_elapsed, _ = make_public_model(
                args.obfuscate_script,
                args.model,
                public_model,
                secret_dir,
                runtime_meta,
                block,
                args.rank,
                args.scale,
                args.seed,
                obf_log,
                env,
                timeout,
            )
            row["elapsed_obfuscate_s"] = round(obf_elapsed, 3)
            row["returncode_obfuscate"] = obf_rc
            if obf_rc != 0:
                row["status"] = "obfuscate_failed"
                rows.append(row)
                write_csv(results_csv, rows)
                continue

            print(f"block {block}: running public-only PPL...")
            ppl_rc, ppl_elapsed, ppl_out = run_ppl(
                args.llama_perplexity,
                public_model,
                eval_file,
                args.ctx_size,
                ppl_log,
                env,
                timeout,
                args.perplexity_extra_arg,
            )
            row["elapsed_ppl_s"] = round(ppl_elapsed, 3)
            row["returncode_ppl"] = ppl_rc
            ppl = parse_ppl(ppl_out)
            if ppl_rc != 0 or ppl is None:
                row["status"] = "ppl_failed"
                rows.append(row)
                write_csv(results_csv, rows)
                continue

            delta = ppl - baseline_ppl
            rel = delta / baseline_ppl if baseline_ppl > 0 else 0.0
            row.update({
                "stable": True,
                "status": "ok",
                "ppl": ppl,
                "ppl_delta": delta,
                "ppl_rel": rel,
                "meets_effect_threshold": rel >= args.effect_threshold,
            })
            print(f"block {block}: PPL={ppl:.4f} delta={delta:.4f} rel={rel:.2%}")
        except subprocess.TimeoutExpired:
            row["status"] = "timeout"
        except Exception as exc:
            row["status"] = f"exception: {exc}"

        rows.append(row)
        write_csv(results_csv, rows)

    selected, gap_used, top_plain = choose_with_gap(rows, args.top_k, args.primary_gap, args.fallback_gap)
    summary = {
        "model": str(args.model),
        "scan_dir": str(args.scan_dir),
        "eval_file": str(eval_file),
        "rank": args.rank,
        "scale": args.scale,
        "seed": args.seed,
        "ctx_size": args.ctx_size,
        "baseline_ppl": baseline_ppl,
        "effect_threshold": args.effect_threshold,
        "stable_count": sum(1 for r in rows if r["stable"]),
        "unstable_blocks": [r["block"] for r in rows if not r["stable"]],
        "effective_blocks": [r["block"] for r in rows if r["meets_effect_threshold"]],
        "top_plain_blocks": [r["block"] for r in top_plain],
        "selected_gap": gap_used,
        "selected_blocks": [r["block"] for r in selected],
        "results_csv": str(results_csv),
    }
    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"results: {results_csv}")
    print(f"summary: {summary_json}")
    print(f"stable blocks: {summary['stable_count']}/{len(rows)}")
    print(f"effective blocks: {summary['effective_blocks']}")
    print(f"top plain blocks: {summary['top_plain_blocks']}")
    print(f"selected blocks gap={gap_used}: {summary['selected_blocks']}")


if __name__ == "__main__":
    main()
