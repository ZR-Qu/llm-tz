#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: sudo llm-tz-run --policy-id ID --mode protected|tee-tnb|public-only [llama-cli args...]"
  exit 0
fi

if (( $# < 4 )) || [[ "$1" != --policy-id || "$3" != --mode ]]; then
  echo "Usage: sudo llm-tz-run --policy-id ID --mode protected|tee-tnb|public-only [llama-cli args...]" >&2
  exit 2
fi
POLICY_ID=$2
MODE=$4
shift 4
[[ "$POLICY_ID" =~ ^[A-Za-z0-9._-]+$ && "$POLICY_ID" != . && "$POLICY_ID" != .. ]]
case "$MODE" in
  protected|tee-tnb|public-only) ;;
  *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac

. /etc/llm-tz/runner.conf
POLICY="$POLICY_DIR/$POLICY_ID/policy.json"

POLICY_VALUES=$(python3 - "$POLICY" <<'PY'
import json
import os
import sys

path = os.path.abspath(sys.argv[1])
base = os.path.dirname(path)
with open(path, encoding="utf-8") as f:
    policy = json.load(f)

for key in ("model", "runtime_meta"):
    value = policy[key]
    print(value if os.path.isabs(value) else os.path.abspath(os.path.join(base, value)))

print(",".join(map(str, policy["activation_group_permutation"]["blocks"])))
orthmix = policy.get("activation_group_orthogonal_mix", {})
print(",".join(map(str, orthmix.get("blocks", []))) if orthmix.get("enabled") else "")
PY
)
mapfile -t POLICY_VALUES <<< "$POLICY_VALUES"
PUBLIC_MODEL=${POLICY_VALUES[0]}
RUNTIME_META=${POLICY_VALUES[1]}
ACT_GROUP_BLOCKS=${POLICY_VALUES[2]:-}
ACT_ORTHMIX_BLOCKS=${POLICY_VALUES[3]:-}

echo performance | sudo tee /sys/bus/cpu/devices/cpu[0-7]/cpufreq/scaling_governor
echo performance | sudo tee /sys/class/devfreq/fb000000.gpu/governor
echo performance | sudo tee /sys/class/devfreq/fdab0000.npu/governor

cmd=("$LLAMA_CLI" -m "$PUBLIC_MODEL" "$@")
runner_env=(
  env -i
  PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
  LC_ALL=C.UTF-8
  LD_LIBRARY_PATH="$TEEC_LIBRARY_PATH"
  LLM_TZ_BENCH="${LLM_TZ_BENCH:-}"
  LLM_TZ_BENCH_LABEL="${LLM_TZ_BENCH_LABEL:-}"
)

if [[ "$MODE" != "public-only" ]]; then
  runner_env+=(
    LLM_TZ_POLICY="$POLICY"
    LLM_TZ_META="$RUNTIME_META"
    LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS="$ACT_GROUP_BLOCKS"
    LLM_TZ_ACT_ORTHMIX_BLOCKS="$ACT_ORTHMIX_BLOCKS"
    LLM_TZ_FFN_CHUNK_M="${LLM_TZ_FFN_CHUNK_M:-}"
    LLM_TZ_PROFILE="${LLM_TZ_PROFILE:-}"
    LLM_TZ_PROFILE_SCHED="${LLM_TZ_PROFILE_SCHED:-}"
    LLM_TZ_PROFILE_SCHED_SPLITS="${LLM_TZ_PROFILE_SCHED_SPLITS:-}"
  )
fi

if [[ "$MODE" == "tee-tnb" ]]; then
  runner_env+=(LLM_TZ_TNB_REAL=1 LLM_TZ_TNB_FUSED_FFN=2
    LLM_TZ_TNB_LAYER_PROFILE="${LLM_TZ_TNB_LAYER_PROFILE:-}")
elif [[ "$MODE" == "protected" ]]; then
  runner_env+=(LLM_TZ_TNB_REAL=0 LLM_TZ_TNB_FUSED_FFN=0)
fi

exec sudo -u llmtz-runner bash -c 'ulimit -n 65536 && exec "$@"' bash \
  "${runner_env[@]}" "${cmd[@]}"
