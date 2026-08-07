#!/usr/bin/env bash
set -Eeuo pipefail

repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
bin="$repo/build-llmtz/bin"
teec="$repo/../darknetz-work/sdk_bundle/teec_export_usr/lib"
policy_dir=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval
policy="$policy_dir/policy.json"
model="$policy_dir/public_protected.gguf"
meta="$policy_dir/runtime_public.meta.json"
ta=/lib/optee_armtz/8aaaf200-2450-4d0e-8f0b-2b55566d1101.ta
tnb_ta=/lib/optee_armtz/96d83ee6-5ca4-427e-b3ea-90a785d2e8a3.ta
log=/tmp/llmtz-full-model.log
runtime=
test_prompt=${LLM_TZ_TEST_PROMPT:-hello}
test_n=${LLM_TZ_TEST_N:-32}
test_trace=${LLM_TZ_TNB_TRACE_CALLS:-0}
test_reset_after_chain=${LLM_TZ_TNB_RESET_AFTER_CHAIN:-0}
test_tnb_real=${LLM_TZ_TNB_REAL:-1}
test_seed=${LLM_TZ_TEST_SEED:-}
test_temp=${LLM_TZ_TEST_TEMP:-}
sampling_args=()

if [[ "$test_tnb_real" != "0" && "$test_tnb_real" != "1" ]]; then
    echo "LLM_TZ_TNB_REAL must be 0 or 1" >&2
    exit 2
fi
if [[ -n "$test_seed" ]]; then
    sampling_args+=(--seed "$test_seed")
fi
if [[ -n "$test_temp" ]]; then
    sampling_args+=(--temp "$test_temp")
fi
model_args=()
if [[ "$test_tnb_real" == "1" ]]; then
    model_args+=(--fit off --no-kv-offload)
fi

cleanup()
{
    if [[ -n "$runtime" ]]; then
        rm -rf "$runtime"
    fi
}

trap cleanup EXIT

if ((EUID != 0)); then
    exec sudo -- "$0"
fi

printf '%s  %s\n' \
    bb836201c4aad7092de1f94637c8f19b21f0a6a205eb01eed0a75febd010e1f7 "$bin/llama-cli" \
    ad293f408b1ccbaf8be79c7596283e6605a8c1b838cbe11a1775111cd6172b1c "$bin/libggml-rknpu2.so.0.9.11" \
    6e3337bb3782f42f75078ad6c5650faf463ed34335260cdba9f2dd17f3914b9b "$bin/libllama.so.0.0.8710" \
    fb1294b4779532e70034e36f9f6f506d1fb27a20f5057df1d09a791ff3522ea8 "$ta" \
    a97891377e3450c974cb2e9c166f16da45c6f6655611901c737d679aaccdf477 "$tnb_ta" \
    74dec70a96dd43d35188e50a55e39582a5463152883b37af6b85d1ed5bbff0b2 "$model" \
    f92f1a7b828d59d3b0ba3cb3b5e93a17ea91957737e6e6cbcc6964be1a075e11 "$meta" |
    sha256sum -c -

test -r "$policy"
id -u llmtz-runner >/dev/null

for governor in \
    /sys/bus/cpu/devices/cpu[0-7]/cpufreq/scaling_governor \
    /sys/class/devfreq/fb000000.gpu/governor \
    /sys/class/devfreq/fdab0000.npu/governor; do
    [[ ! -w "$governor" ]] || printf '%s\n' performance >"$governor"
done

runtime=$(mktemp -d /tmp/llmtz-full-model-runtime.XXXXXX)
chmod 0755 "$runtime"
install -m 0755 "$bin/llama-cli" "$runtime/llama-cli"
for lib in \
    libggml-base.so.0 \
    libggml-cpu.so.0 \
    libggml-rknpu2.so.0 \
    libggml.so.0 \
    libllama.so.0 \
    libmtmd.so.0; do
    install -m 0644 "$(readlink -f "$bin/$lib")" "$runtime/$lib"
done
install -m 0644 "$repo/ggml/src/ggml-rknpu2/libs/librknnrt.so" \
    "$runtime/librknnrt.so"
install -m 0644 "$teec/libteec.so.2.0.0" "$runtime/libteec.so.2"

set +e
runuser -u llmtz-runner -- bash -c '
ulimit -n 65536 || exit 125
if (( $(ulimit -n) < 65536 )); then
    echo "failed to set open-file limit to 65536" >&2
    exit 125
fi
echo "LLM-TZ: open-file limit=$(ulimit -n)" >&2
exec env -i "$@"
' _ \
    HOME=/nonexistent \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH="$runtime" \
    LLM_TZ_POLICY="$policy" \
    LLM_TZ_META="$meta" \
    LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS=0,14,27 \
    LLM_TZ_TNB_REAL="$test_tnb_real" \
    LLM_TZ_TNB_TRACE_CALLS="$test_trace" \
    LLM_TZ_TNB_RESET_AFTER_CHAIN="$test_reset_after_chain" \
    "$runtime/llama-cli" \
    -m "$model" \
    "${model_args[@]}" \
    -c 128 \
    --no-warmup \
    --single-turn \
    --simple-io \
    -p "$test_prompt" \
    -n "$test_n" \
    "${sampling_args[@]}" \
    --no-display-prompt 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
set -e

if ((rc != 0)); then
    echo "full-model inference failed: rc=$rc log=$log" >&2
    exit "$rc"
fi

grep -F 'LLM-TZ: protection active:' "$log" >/dev/null
if [[ "$test_tnb_real" == "1" ]]; then
    grep -F 'LLM-TZ: TNB direct registered-weight path active' "$log" >/dev/null
    grep -F 'LLM-TZ: TNB three-core chained matmul path active' "$log" >/dev/null
    grep -F 'LLM-TZ: TNB protected-linear full-model path active' "$log" >/dev/null
    grep -E 'LLM-TZ: TNB timings .*chain=[1-9][0-9]*/[1-9][0-9]*/[1-9][0-9]*' "$log" >/dev/null
elif grep -F 'LLM-TZ: TNB protected-linear full-model path active' "$log" >/dev/null; then
    echo "TNB path active while LLM_TZ_TNB_REAL=0" >&2
    exit 1
fi

echo "TNB FULL-MODEL INFERENCE PASS mode=$([[ "$test_tnb_real" == "1" ]] && echo tnb || echo legacy)"
