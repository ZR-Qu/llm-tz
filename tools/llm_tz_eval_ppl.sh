#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: tools/llm_tz_eval_ppl.sh --policy-id ID ORIGINAL_MODEL.gguf OUTPUT_DIR [--ctx-size N]"
  exit 0
fi
if (( $# < 4 )) || [[ "$1" != --policy-id ]]; then
  echo "Usage: tools/llm_tz_eval_ppl.sh --policy-id ID ORIGINAL_MODEL.gguf OUTPUT_DIR [--ctx-size N]" >&2
  exit 2
fi

POLICY_ID=$2
ORIGINAL_MODEL=$3
OUTPUT_DIR=$4
shift 4
[[ "$POLICY_ID" =~ ^[A-Za-z0-9._-]+$ && "$POLICY_ID" != . && "$POLICY_ID" != .. ]]
CTX_SIZE=64
while (($#)); do
  case "$1" in
    --ctx-size)
      CTX_SIZE=${2:?missing context size}
      shift 2
      ;;
    *)
      echo "unknown option: $1" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
EVAL_TOOL=$REPO_ROOT/tools/gguf_split/eval_existing_ffn_ppl.py
LLAMA_PERPLEXITY=$REPO_ROOT/build-llmtz/bin/llama-perplexity

. /etc/llm-tz/runner.conf
POLICY=$POLICY_DIR/$POLICY_ID/policy.json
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
PY
)
mapfile -t POLICY_VALUES <<< "$POLICY_VALUES"
PUBLIC_MODEL=${POLICY_VALUES[0]}
RUNTIME_META=${POLICY_VALUES[1]}
ACT_GROUP_BLOCKS=${POLICY_VALUES[2]:-}

ulimit -n 65536
echo performance | sudo tee /sys/bus/cpu/devices/cpu[0-7]/cpufreq/scaling_governor
echo performance | sudo tee /sys/class/devfreq/fb000000.gpu/governor
echo performance | sudo tee /sys/class/devfreq/fdab0000.npu/governor

mkdir -p "$OUTPUT_DIR"
export LD_LIBRARY_PATH="$TEEC_LIBRARY_PATH"
export LLM_TZ_POLICY="$POLICY"
export LLM_TZ_META="$RUNTIME_META"
export LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS="$ACT_GROUP_BLOCKS"
python3 "$EVAL_TOOL" "$ORIGINAL_MODEL" \
  --public-model "$PUBLIC_MODEL" \
  --runtime-meta "$RUNTIME_META" \
  --work-dir "$OUTPUT_DIR" \
  --eval-file "$OUTPUT_DIR/eval_long.txt" \
  --ctx-size "$CTX_SIZE" \
  --llama-perplexity "$LLAMA_PERPLEXITY" \
  --tee-runner-user llmtz-runner
