#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path

from scan_ffn_sensitive_blocks import make_public_model, parse_ppl, run_command, run_ppl, set_nofile


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LONG_EVAL_TEXT = """At the edge of a city, an engineering team deployed a small language model on an embedded board. The device needed to answer requests locally because the network connection was intermittent and the input could contain private information. Running every operation on a general-purpose processor was possible, but responses arrived too slowly for interactive use. The team therefore used an accelerator for matrix multiplication while reserving a trusted component for operations that required secrets.

A transformer block repeatedly transforms a sequence representation. Attention allows tokens to exchange information, while the feed-forward network expands each representation, applies a nonlinear gate, and maps it back to the original width. Most of the numerical cost is in large linear projections. A practical protection design therefore has to confront an inconvenient fact: moving every large projection into a trusted execution environment may protect the weights, but can discard most of the acceleration advantage.

The first prototype placed a protected tensor in trusted storage and computed its operation in the trusted world. It was useful as an integration test because the public model could no longer use the missing tensor correctly and the secure path could restore behavior. It was not an efficient design. The protected matrix was large, and evaluating it on a CPU caused prompt processing and generation to become substantially slower than normal accelerated execution.

The second prototype kept transformed linear weights in the public model and stored only compact correction factors in the trusted world. In this design the accelerator still performs the expensive public linear operation. The trusted component receives selected intermediate values, computes a low-rank correction and the nonlinear boundary operation, and returns a value that allows later accelerated computation to continue. This approach reduces trusted computation, but its protection depends on whether the transformed public model remains useful without the secret correction.

评价这样的系统不能只看一次生成输出是否看起来合理。生成过程受到采样、提示词和解码设置影响，一段正常回答可能掩盖模型概率分布已经改变，也可能让一个实际差异很小的模型表现得像是发生了明显变化。困惑度提供了一个更稳定的比较方法：在固定文本上，原始模型、公开模型和启用可信恢复后的模型都预测相同的后续token，从而能够比较公开扰动造成的质量偏差，以及可信执行是否把偏差恢复回来。

端侧系统还必须把稳定性作为约束。参数形状和量化格式保持合法，并不意味着加速器驱动能处理所有数值分布。某些扰动可能放大中间激活，改变每个量化块的scale，或者触发底层buffer和DMA路径中的边界问题。一次异步系统错误会中断整个实验，因此候选方案不仅要具有保护收益，还必须在加速器实际运行中重复保持稳定。

To keep the experiment interpretable, only one decision should change at a time. During the first scan, rank, perturbation scale, seed, quantization format, evaluation text and backend remain fixed. Each feed-forward block is perturbed independently, and the public-only perplexity is compared with the original baseline. A block is considered a promising candidate only if the public model becomes meaningfully worse while the execution completes without accelerator errors.

After a candidate block is identified, the second stage checks recovery. The same public model is evaluated once without trusted metadata and once with its matching secret factors provisioned in secure storage. If the public-only model is worse but the trusted version returns close to the original baseline, the experiment demonstrates a functional protected unit. If the trusted version also remains far from the baseline, the mechanism is not recovering correctly. If the public-only model stays close to the baseline, the perturbation is too weak to justify a protection claim.

一个可复现的实验记录应当保留输入模型的标识、block编号、rank、scale、seed、评测文本、后端设置、运行时间和完整日志。对于出现错误的实验，结果表不能只留下一个空的困惑度数值，而应该清楚标记为失败或不稳定。对于没有产生明显退化的候选，也不能因为系统路径已经打通就声称保护有效；系统闭环和保护强度是两个不同结论。

Security design often advances through such constrained experiments. A minimal prototype establishes that the trusted boundary can be invoked and that accelerated linear work can remain outside it. Measurement then reveals whether randomly generated perturbations are sufficient. If they are not, later designs can optimize the perturbation, apply structured transformations and masks, or protect a different set of sensitive blocks. The purpose of this evaluation is to make that decision from evidence rather than from a visually plausible generated sentence.
"""


def ensure_long_eval_file(path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(DEFAULT_LONG_EVAL_TEXT, encoding="utf-8")


def result_row(name, model, ppl, baseline, elapsed, rc, log_path):
    if ppl is None or baseline is None:
        delta = None
        relative = None
    else:
        delta = ppl - baseline
        relative = delta / baseline if baseline > 0 else None
    return {
        "name": name,
        "model": str(model),
        "returncode": rc,
        "ppl": ppl,
        "ppl_delta": delta,
        "ppl_relative_delta": relative,
        "elapsed_s": round(elapsed, 3),
        "log": str(log_path),
        "stable": rc == 0 and ppl is not None,
    }


def main():
    parser = argparse.ArgumentParser(description="Verify one FFN candidate with long-text public-only and public+TEE PPL.")
    parser.add_argument("model", type=Path, help="original GGUF model")
    parser.add_argument("--work-dir", type=Path, default=Path("/home/radxa/file/llm-tz-scan"))
    parser.add_argument("--eval-file", type=Path, default=None)
    parser.add_argument("--block", type=int, default=2)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--scale", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260526)
    parser.add_argument("--ctx-size", type=int, default=128)
    parser.add_argument("--nofile", type=int, default=65536)
    parser.add_argument("--timeout", type=int, default=0, help="seconds per command, 0 disables timeout")
    parser.add_argument("--effect-threshold", type=float, default=0.10)
    parser.add_argument("--recovery-threshold", type=float, default=0.03)
    parser.add_argument("--llama-perplexity", type=Path, default=REPO_ROOT / "build-llmtz/bin/llama-perplexity")
    parser.add_argument("--obfuscate-script", type=Path, default=REPO_ROOT / "tools/gguf_split/obfuscate_protected_linear.py")
    parser.add_argument("--host-bin", type=Path, default=REPO_ROOT / "llm-tz/host/llm_tz_host")
    parser.add_argument("--skip-provision", action="store_true", help="assume matching secret is already stored in TEE")
    parser.add_argument("--skip-tee", action="store_true", help="run original and public-only only")
    parser.add_argument("--perplexity-extra-arg", action="append", default=[], help="extra arg passed to llama-perplexity")
    args = parser.parse_args()

    if args.block < 0 or args.rank <= 0 or args.scale <= 0:
        raise SystemExit("block must be non-negative, rank and scale must be positive")

    timeout = args.timeout if args.timeout > 0 else None
    eval_file = args.eval_file or (args.work_dir / "eval_long.txt")
    logs_dir = args.work_dir / f"verify_blk_{args.block:03d}" / "logs"
    output_dir = args.work_dir / f"verify_blk_{args.block:03d}"
    public_model = args.work_dir / "public_current.gguf"
    secret_dir = output_dir / "secrets"
    runtime_meta = output_dir / "runtime_public.meta.json"
    summary_path = output_dir / "summary.json"

    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    ensure_long_eval_file(eval_file)
    set_nofile(args.nofile)

    public_env = os.environ.copy()
    public_env.pop("LLM_TZ_META", None)
    tee_env = os.environ.copy()
    tee_env["LLM_TZ_META"] = str(runtime_meta)

    print(f"candidate block: {args.block}")
    print(f"work dir: {args.work_dir}")
    print(f"eval file: {eval_file}")
    print(f"public model (overwritten): {public_model}")
    print(f"rank={args.rank} scale={args.scale} seed={args.seed} ctx={args.ctx_size}")

    print("generating candidate public model and secret bundle...")
    obf_log = logs_dir / "obfuscate.log"
    obf_rc, obf_elapsed, _ = make_public_model(
        args.obfuscate_script,
        args.model,
        public_model,
        secret_dir,
        runtime_meta,
        args.block,
        args.rank,
        args.scale,
        args.seed,
        obf_log,
        public_env,
        timeout,
    )
    if obf_rc != 0:
        raise SystemExit(f"obfuscation failed, log={obf_log}")

    print("computing original long-text PPL...")
    base_log = logs_dir / "original.ppl.log"
    base_rc, base_elapsed, base_out = run_ppl(
        args.llama_perplexity, args.model, eval_file, args.ctx_size, base_log, public_env, timeout,
        args.perplexity_extra_arg,
    )
    baseline = parse_ppl(base_out)
    if base_rc != 0 or baseline is None:
        raise SystemExit(f"original PPL failed, log={base_log}")
    print(f"original: PPL={baseline:.4f}")

    print("computing candidate public-only long-text PPL...")
    public_log = logs_dir / "public_only.ppl.log"
    public_rc, public_elapsed, public_out = run_ppl(
        args.llama_perplexity, public_model, eval_file, args.ctx_size, public_log, public_env, timeout,
        args.perplexity_extra_arg,
    )
    public_ppl = parse_ppl(public_out)
    public_result = result_row("public_only", public_model, public_ppl, baseline, public_elapsed, public_rc, public_log)
    if public_result["stable"]:
        print(
            f"public-only: PPL={public_ppl:.4f} "
            f"delta={public_result['ppl_delta']:.4f} rel={public_result['ppl_relative_delta']:.2%}"
        )
    else:
        print(f"public-only failed, log={public_log}")

    tee_result = None
    provision = None
    if not args.skip_tee:
        if not args.skip_provision:
            print("provisioning candidate secret bundle into TEE...")
            provision_log = logs_dir / "provision.log"
            provision_rc, provision_elapsed, provision_out = run_command(
                [str(args.host_bin), "provision-protected-linear-bundle", str(secret_dir)],
                tee_env,
                provision_log,
                timeout,
            )
            provision = {
                "returncode": provision_rc,
                "elapsed_s": round(provision_elapsed, 3),
                "log": str(provision_log),
            }
            if provision_rc != 0:
                print(f"provision failed, log={provision_log}")
            else:
                info_log = logs_dir / "protected_linear_info.log"
                info_rc, info_elapsed, _ = run_command(
                    [str(args.host_bin), "protected-linear-info", str(args.block)],
                    tee_env,
                    info_log,
                    timeout,
                )
                provision.update({
                    "info_returncode": info_rc,
                    "info_elapsed_s": round(info_elapsed, 3),
                    "info_log": str(info_log),
                })
                if info_rc != 0:
                    print(f"protected-linear-info failed, log={info_log}")

        if args.skip_provision or (provision is not None and provision["returncode"] == 0):
            print("computing candidate public+TEE long-text PPL...")
            tee_log = logs_dir / "public_tee.ppl.log"
            tee_rc, tee_elapsed, tee_out = run_ppl(
                args.llama_perplexity, public_model, eval_file, args.ctx_size, tee_log, tee_env, timeout,
                args.perplexity_extra_arg,
            )
            tee_ppl = parse_ppl(tee_out)
            tee_result = result_row("public_tee", public_model, tee_ppl, baseline, tee_elapsed, tee_rc, tee_log)
            if tee_result["stable"]:
                print(
                    f"public+TEE: PPL={tee_ppl:.4f} "
                    f"delta={tee_result['ppl_delta']:.4f} rel={tee_result['ppl_relative_delta']:.2%}"
                )
            else:
                print(f"public+TEE failed, log={tee_log}")

    original_result = result_row("original", args.model, baseline, baseline, base_elapsed, base_rc, base_log)
    public_effective = (
        public_result["stable"] and public_result["ppl_relative_delta"] is not None
        and public_result["ppl_relative_delta"] >= args.effect_threshold
    )
    recovery_good = (
        tee_result is not None and tee_result["stable"] and tee_result["ppl_relative_delta"] is not None
        and abs(tee_result["ppl_relative_delta"]) <= args.recovery_threshold
    )
    summary = {
        "block": args.block,
        "rank": args.rank,
        "scale": args.scale,
        "seed": args.seed,
        "ctx_size": args.ctx_size,
        "eval_file": str(eval_file),
        "public_model": str(public_model),
        "secret_dir": str(secret_dir),
        "runtime_meta": str(runtime_meta),
        "effect_threshold": args.effect_threshold,
        "recovery_threshold": args.recovery_threshold,
        "results": [original_result, public_result] + ([tee_result] if tee_result is not None else []),
        "provision": provision,
        "public_effective": public_effective,
        "recovery_good": recovery_good,
        "candidate_confirmed": bool(public_effective and recovery_good),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"summary: {summary_path}")
    print(f"public effective: {public_effective}")
    if not args.skip_tee:
        print(f"recovery good: {recovery_good}")
        print(f"candidate confirmed: {summary['candidate_confirmed']}")


if __name__ == "__main__":
    main()
