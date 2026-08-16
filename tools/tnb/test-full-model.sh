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
test_profile=${LLM_TZ_PROFILE:-0}
test_tnb_layer_profile=${LLM_TZ_TNB_LAYER_PROFILE:-0}
test_tnb_fused_ffn=${LLM_TZ_TNB_FUSED_FFN:-1}
test_bench=${LLM_TZ_BENCH:-}
test_bench_label=${LLM_TZ_BENCH_LABEL:-}
test_no_warmup=${LLM_TZ_TEST_NO_WARMUP:-1}
sampling_args=()
warmup_args=()

counter_value()
{
    local line=$1
    local key=$2
    local regex="(^|[[:space:]])${key}=([0-9]+)(/|[[:space:]]|$)"

    if [[ ! $line =~ $regex ]]; then
        echo "missing counter $key in: $line" >&2
        return 1
    fi
    printf '%s\n' "${BASH_REMATCH[2]}"
}

if [[ "$test_tnb_real" != "0" && "$test_tnb_real" != "1" ]]; then
    echo "LLM_TZ_TNB_REAL must be 0 or 1" >&2
    exit 2
fi
if [[ "$test_tnb_fused_ffn" != "0" && "$test_tnb_fused_ffn" != "1" &&
      "$test_tnb_fused_ffn" != "2" ]]; then
    echo "LLM_TZ_TNB_FUSED_FFN must be 0, 1, or 2" >&2
    exit 2
fi
if [[ "$test_no_warmup" != "0" && "$test_no_warmup" != "1" ]]; then
    echo "LLM_TZ_TEST_NO_WARMUP must be 0 or 1" >&2
    exit 2
fi
if [[ "$test_no_warmup" == "1" ]]; then
    warmup_args+=(--no-warmup)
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
    8da7bbbeb26ccc96918c66fc11058a5a0b6dcbe5fb798a4f700bb1fed5e99cc2 "$bin/llama-cli" \
    ce8a00df6d048fe53587ad13a05816b252366cf40676b56cba8ea6da683d1782 "$bin/libggml-rknpu2.so.0.9.11" \
    6e3337bb3782f42f75078ad6c5650faf463ed34335260cdba9f2dd17f3914b9b "$bin/libllama.so.0.0.8710" \
    e9ce89e84fe6786bbd6016dd0ec033d2a2dcadbe594fa7424ad21b7c56ee7320 "$ta" \
    34ce6c7f036605e1a81a3ff95530e4cbcc1ad8cabd68036a5d3ec36c31c63f02 "$tnb_ta" \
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
    LLM_TZ_PROFILE="$test_profile" \
    LLM_TZ_TNB_LAYER_PROFILE="$test_tnb_layer_profile" \
    LLM_TZ_TNB_FUSED_FFN="$test_tnb_fused_ffn" \
    LLM_TZ_BENCH="$test_bench" \
    LLM_TZ_BENCH_LABEL="$test_bench_label" \
    "$runtime/llama-cli" \
    -m "$model" \
    "${model_args[@]}" \
    -c 128 \
    "${warmup_args[@]}" \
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

if grep -Eq \
    'Error: Compute error|graph_compute: .*failed|process_ubatch: failed to compute|llama_decode: failed to decode|srv .*Compute error' \
    "$log"; then
    echo "full-model inference reported a compute/decode error: log=$log" >&2
    exit 1
fi

if ! grep -Eq \
    'Generation: ([1-9][0-9]*(\.[0-9]+)?|0\.[0-9]*[1-9][0-9]*) t/s' \
    "$log"; then
    echo "full-model inference produced no positive generation result: log=$log" >&2
    exit 1
fi

grep -F 'LLM-TZ: protection active:' "$log" >/dev/null
if [[ "$test_tnb_real" == "1" ]]; then
    grep -F 'LLM-TZ: TNB direct registered-weight path active' "$log" >/dev/null
    if [[ "$test_tnb_fused_ffn" == "1" ]]; then
        grep -F 'LLM-TZ: TNB staged FFN three-weight window active' "$log" >/dev/null
        grep -E 'LLM-TZ: TNB timings .*ffn=[1-9][0-9]*/' "$log" >/dev/null
    elif [[ "$test_tnb_fused_ffn" == "2" ]]; then
        core_line=
        slot_prepare=0
        slot_repatch=0
        slot_set=0
        slot_select=0
        fused_slot_select=0
        slot_commands=0
        chain=0
        chain_jobs=0
        chain_rows=0
        pta_commands=0
        run=0
        activate=0
        close=0
        import=0
        export=0
        destroy=0

        grep -F 'LLM-TZ: TNB cached slot-select fused into gate/up PTA command active' "$log" >/dev/null
        if ((test_n > 1)); then
            grep -F 'LLM-TZ: TNB host I/O fused into layer-TA FFN active' "$log" >/dev/null
        fi
        grep -E 'LLM-TZ: TNB timings .*ffn=[1-9][0-9]*/' "$log" >/dev/null
        grep -E 'LLM-TZ: TNB core timings .*weight_remap=0/0\.000ms .*slot_prepare=[1-9][0-9]*/.* slot_repatch=[1-9][0-9]*/.*slot_set=[1-9][0-9]*/.*slot_select=0/0\.000ms .*fused_slot_select=[0-9]+/.*chain=[1-9][0-9]*/.*chain_jobs=[1-9][0-9]* chain_rows=[1-9][0-9]* pta_commands=[1-9][0-9]*' "$log" >/dev/null
        core_line=$(grep -F 'LLM-TZ: TNB core timings ' "$log" | tail -n 1)
        slot_prepare=$(counter_value "$core_line" slot_prepare)
        slot_repatch=$(counter_value "$core_line" slot_repatch)
        slot_set=$(counter_value "$core_line" slot_set)
        slot_select=$(counter_value "$core_line" slot_select)
        fused_slot_select=$(counter_value "$core_line" fused_slot_select)
        slot_commands=$((slot_set + slot_select + fused_slot_select))
        chain=$(counter_value "$core_line" chain)
        chain_jobs=$(counter_value "$core_line" chain_jobs)
        chain_rows=$(counter_value "$core_line" chain_rows)
        pta_commands=$(counter_value "$core_line" pta_commands)
        run=$(counter_value "$core_line" run)
        activate=$(counter_value "$core_line" activate)
        close=$(counter_value "$core_line" close)
        tnb_line=$(grep -F 'LLM-TZ: TNB timings ' "$log" | tail -n 1)
        import=$(counter_value "$tnb_line" import)
        export=$(counter_value "$tnb_line" export)
        destroy=$(counter_value "$tnb_line" destroy)
        if ((pta_commands != slot_set + slot_select + chain ||
            chain != slot_commands * 2 || chain_jobs != slot_commands * 3 ||
            slot_prepare != chain_jobs || chain_rows != run ||
            chain_rows != slot_repatch || activate != slot_commands ||
            close != slot_commands)); then
            echo "mode2 PTA command/profile invariant failed: $core_line" >&2
            exit 1
        fi
        if ((import != 28 || export != 28 || destroy != 56)); then
            echo "mode2 fused-I/O count mismatch: $tnb_line" >&2
            exit 1
        fi
        if [[ "$test_no_warmup" == "1" &&
              "$test_prompt" == "hello" && "$test_n" == "16" ]] &&
           ((slot_set != 28 || slot_select != 0 ||
             fused_slot_select != 420 || chain != 896 ||
             chain_jobs != 1344 ||
             chain_rows != 1344 || pta_commands != 924)); then
            echo "mode2 N=16 PTA count mismatch: $core_line" >&2
            exit 1
        fi
        if [[ "$test_no_warmup" == "1" &&
              "$test_prompt" == "hello" && "$test_n" == "1" ]] &&
           ((slot_set != 28 || slot_select != 0 ||
             fused_slot_select != 0 || chain != 56 ||
             chain_jobs != 84 || chain_rows != 84 ||
             pta_commands != 84)); then
            echo "mode2 N=1 PTA count mismatch: $core_line" >&2
            exit 1
        fi
        if [[ "$test_prompt" == "hello" &&
              ("$test_n" == "1" || "$test_n" == "16") ]]; then
            grep -F 'LLM-TZ: TNB M=9 batched prompt template active' "$log" >/dev/null
        fi
        if [[ "$test_profile" == "1" || "$test_tnb_layer_profile" == "1" ]]; then
            grep -E 'LLM_TZ_PROFILE_TA.*tnb_direct_ffn_calls=[1-9][0-9]*.*tnb_direct_projection_calls=[1-9][0-9]*' "$log" >/dev/null
            if grep -E 'LLM_TZ_PROFILE_TA.*tnb_matmul_child_calls=[1-9][0-9]*' "$log" >/dev/null; then
                echo "mode2 unexpectedly invoked the TNB user TA matmul path" >&2
                exit 1
            fi
        fi
    else
        grep -F 'LLM-TZ: TNB three-core chained matmul path active' "$log" >/dev/null
        grep -E 'LLM-TZ: TNB timings .*matmul=[1-9][0-9]*/' "$log" >/dev/null
    fi
    grep -F 'LLM-TZ: TNB protected-linear full-model path active' "$log" >/dev/null
    grep -E 'LLM-TZ: TNB timings .*chain=[1-9][0-9]*/[1-9][0-9]*/[1-9][0-9]*' "$log" >/dev/null
elif grep -F 'LLM-TZ: TNB protected-linear full-model path active' "$log" >/dev/null; then
    echo "TNB path active while LLM_TZ_TNB_REAL=0" >&2
    exit 1
fi

echo "TNB FULL-MODEL INFERENCE PASS mode=$([[ "$test_tnb_real" == "1" ]] && echo tee-tnb || echo protected)"
