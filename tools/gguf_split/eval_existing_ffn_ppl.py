#!/usr/bin/env python3
import argparse
import csv
import json
import os
from pathlib import Path

from scan_ffn_sensitive_blocks import parse_ppl, run_command, run_ppl, set_nofile
from verify_ffn_candidate import (
    ensure_long_eval_file,
    result_row,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "name",
        "stable",
        "returncode",
        "ppl",
        "ppl_delta",
        "ppl_relative_delta",
        "elapsed_s",
        "model",
        "log",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def run_ppl_with_prefix(argv_prefix, llama_perplexity, model, eval_file, ctx_size, log_path, env, timeout, extra_args):
    argv = [
        *argv_prefix,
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


def main():
    parser = argparse.ArgumentParser(description="Evaluate an existing obfuscated FFN model with PPL.")
    parser.add_argument("original_model", type=Path, help="original GGUF model")
    parser.add_argument("--public-model", type=Path, default=Path("/home/radxa/file/llm-tz-current/public_current.gguf"))
    parser.add_argument("--runtime-meta", type=Path, default=Path("/home/radxa/file/llm-tz-current/runtime_public.meta.json"))
    parser.add_argument("--work-dir", type=Path, default=Path("/home/radxa/file/llm-tz-current/ppl"))
    parser.add_argument("--eval-file", type=Path, default=None)
    parser.add_argument("--ctx-size", type=int, default=128)
    parser.add_argument("--nofile", type=int, default=65536)
    parser.add_argument("--timeout", type=int, default=0, help="seconds per command, 0 disables timeout")
    parser.add_argument("--llama-perplexity", type=Path, default=REPO_ROOT / "build-llmtz/bin/llama-perplexity")
    parser.add_argument("--tee-runner-user", default=None, help="run public+TEE llama-perplexity as this user")
    parser.add_argument("--host-bin", type=Path, default=REPO_ROOT / "llm-tz/host/llm_tz_host")
    parser.add_argument("--secret-dir", type=Path, default=None)
    parser.add_argument("--provision", action="store_true", help="provision --secret-dir before public+TEE PPL")
    parser.add_argument("--skip-original", action="store_true")
    parser.add_argument("--skip-public-only", action="store_true")
    parser.add_argument("--skip-tee", action="store_true")
    parser.add_argument("--perplexity-extra-arg", action="append", default=[], help="extra arg passed to llama-perplexity")
    args = parser.parse_args()

    if args.provision and args.secret_dir is None:
        raise SystemExit("--provision requires --secret-dir")

    timeout = args.timeout if args.timeout > 0 else None
    eval_file = args.eval_file
    if eval_file is None:
        eval_file = args.work_dir / "eval_long.txt"

    args.work_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = args.work_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ensure_long_eval_file(eval_file)
    set_nofile(args.nofile)

    base_env = os.environ.copy()
    base_env.pop("LLM_TZ_POLICY", None)
    base_env.pop("LLM_TZ_META", None)
    base_env.pop("LLM_TZ_ACT_PERMUTE_BLOCK", None)
    base_env.pop("LLM_TZ_ACT_GROUP_PERMUTE_BLOCK", None)
    base_env.pop("LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS", None)
    base_env.pop("LLM_TZ_DISABLE_ACT_INVERSE", None)

    public_env = os.environ.copy()
    public_env.pop("LLM_TZ_POLICY", None)
    public_env.pop("LLM_TZ_META", None)
    public_env.pop("LLM_TZ_ACT_GROUP_PERMUTE_BLOCK", None)
    public_env.pop("LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS", None)
    if "LLM_TZ_ACT_PERMUTE_BLOCK" in public_env:
        public_env["LLM_TZ_META"] = str(args.runtime_meta)
        public_env["LLM_TZ_DISABLE_ACT_INVERSE"] = "1"
    tee_env = os.environ.copy()
    tee_env["LLM_TZ_META"] = str(args.runtime_meta)
    tee_env.pop("LLM_TZ_DISABLE_ACT_INVERSE", None)

    print(f"original model: {args.original_model}")
    print(f"public model: {args.public_model}")
    print(f"runtime meta: {args.runtime_meta}")
    print(f"work dir: {args.work_dir}")
    print(f"eval file: {eval_file}")
    print(f"ctx={args.ctx_size}")

    if args.provision:
        print("provisioning secret bundle into TEE...")
        provision_log = logs_dir / "provision.log"
        provision_rc, provision_elapsed, _ = run_command(
            [str(args.host_bin), "provision-protected-linear-bundle", str(args.secret_dir)],
            tee_env,
            provision_log,
            timeout,
        )
        if provision_rc != 0:
            raise SystemExit(f"provision failed, log={provision_log}")
        print(f"provision done in {provision_elapsed:.1f}s")

    baseline = None
    rows = []
    if not args.skip_original:
        print("computing original PPL...")
        base_log = logs_dir / "original.ppl.log"
        base_rc, base_elapsed, base_out = run_ppl(
            args.llama_perplexity,
            args.original_model,
            eval_file,
            args.ctx_size,
            base_log,
            base_env,
            timeout,
            args.perplexity_extra_arg,
        )
        baseline = parse_ppl(base_out)
        if base_rc != 0 or baseline is None:
            raise SystemExit(f"original PPL failed, log={base_log}")
        print(f"original: PPL={baseline:.4f}")
        rows.append(result_row("original", args.original_model, baseline, baseline, base_elapsed, base_rc, base_log))

    if not args.skip_public_only:
        print("computing public-only PPL...")
        public_log = logs_dir / "public_only.ppl.log"
        public_rc, public_elapsed, public_out = run_ppl(
            args.llama_perplexity,
            args.public_model,
            eval_file,
            args.ctx_size,
            public_log,
            public_env,
            timeout,
            args.perplexity_extra_arg,
        )
        public_ppl = parse_ppl(public_out)
        public_row = result_row("public_only", args.public_model, public_ppl, baseline, public_elapsed, public_rc, public_log)
        rows.append(public_row)
        if public_row["stable"]:
            if public_row["ppl_relative_delta"] is None:
                print(f"public-only: PPL={public_ppl:.4f}")
            else:
                print(f"public-only: PPL={public_ppl:.4f} rel={public_row['ppl_relative_delta']:.2%}")
        else:
            print(f"public-only failed, log={public_log}")

    if not args.skip_tee:
        print("computing public+TEE PPL...")
        tee_log = logs_dir / "public_tee.ppl.log"
        tee_runner_prefix = []
        if args.tee_runner_user:
            runner_env = [
                "HOME=/nonexistent",
                "PATH=/usr/local/bin:/usr/bin:/bin",
            ]
            for key in (
                "LD_LIBRARY_PATH",
                "LLM_TZ_POLICY",
                "LLM_TZ_META",
                "LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS",
            ):
                if key in tee_env:
                    runner_env.append(f"{key}={tee_env[key]}")
            tee_runner_prefix = [
                "sudo",
                "-u", args.tee_runner_user,
                "env", "-i",
                *runner_env,
                "bash", "-c",
                "ulimit -n 65536 || exit 1; "
                "if [ \"$(ulimit -n)\" -lt 65536 ]; then "
                "echo \"failed to set llmtz-runner open-file limit to 65536\" >&2; exit 1; "
                "fi; exec \"$@\"",
                "bash",
            ]
        tee_rc, tee_elapsed, tee_out = run_ppl_with_prefix(
            tee_runner_prefix,
            args.llama_perplexity,
            args.public_model,
            eval_file,
            args.ctx_size,
            tee_log,
            tee_env,
            timeout,
            args.perplexity_extra_arg,
        )
        tee_ppl = parse_ppl(tee_out)
        tee_row = result_row("public_tee", args.public_model, tee_ppl, baseline, tee_elapsed, tee_rc, tee_log)
        rows.append(tee_row)
        if tee_row["stable"]:
            if tee_row["ppl_relative_delta"] is None:
                print(f"public+TEE: PPL={tee_ppl:.4f}")
            else:
                print(f"public+TEE: PPL={tee_ppl:.4f} rel={tee_row['ppl_relative_delta']:.2%}")
        else:
            print(f"public+TEE failed, log={tee_log}")

    summary = {
        "original_model": str(args.original_model),
        "public_model": str(args.public_model),
        "runtime_meta": str(args.runtime_meta),
        "eval_file": str(eval_file),
        "ctx_size": args.ctx_size,
        "results": rows,
    }
    summary_path = args.work_dir / "summary.json"
    csv_path = args.work_dir / "results.csv"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_csv(csv_path, rows)
    print(f"summary: {summary_path}")
    print(f"results: {csv_path}")


if __name__ == "__main__":
    main()
