#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: tools/llm_tz_run.sh --policy policy.json [--mode tee|public-only] [--prompt TEXT] [llama-cli args...]

Examples:
  tools/llm_tz_run.sh --policy /home/radxa/file/llm-tz-v2.8-work/policy.json --mode tee --prompt 'Hello' -n 64
  tools/llm_tz_run.sh --policy /home/radxa/file/llm-tz-v2.8-work/policy.json --mode public-only --prompt 'Hello' -n 64

Environment:
  LLAMA_CLI can override the llama-cli path.
  TEEC_LIB_DIR can override the OP-TEE client library directory.
EOF
}

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$REPO_ROOT/build-llmtz/bin/llama-cli}"
TEEC_LIB_DIR="${TEEC_LIB_DIR:-/home/radxa/file/darknetz-work/sdk_bundle/teec_export_usr/lib}"

POLICY=
MODE=tee
PROMPT=
EXTRA_ARGS=()

while (($#)); do
  case "$1" in
    --policy)
      POLICY="${2:?missing --policy value}"
      shift 2
      ;;
    --mode)
      MODE="${2:?missing --mode value}"
      shift 2
      ;;
    --tee)
      MODE=tee
      shift
      ;;
    --public-only|--public)
      MODE=public-only
      shift
      ;;
    --prompt|-p)
      PROMPT="${2:?missing prompt value}"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$POLICY" ]]; then
  usage >&2
  exit 2
fi

validate_runtime_hashes() {
  python3 - "$POLICY" <<'PY'
import hashlib
import json
import os
import sys

policy = os.path.abspath(sys.argv[1])
base = os.path.dirname(policy)
with open(policy, "r", encoding="utf-8") as f:
    obj = json.load(f)

def resolve(ref):
    return ref if os.path.isabs(ref) else os.path.abspath(os.path.join(base, ref))

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

for path_key, hash_key in (
    ("model", "public_model_sha256"),
    ("runtime_meta", "runtime_meta_sha256"),
):
    path = resolve(obj[path_key])
    expected = obj[hash_key]
    actual = sha256_file(path)
    if actual != expected:
        print(f"policy hash mismatch for {path}", file=sys.stderr)
        print(f"expected={expected}", file=sys.stderr)
        print(f"actual  ={actual}", file=sys.stderr)
        sys.exit(1)
PY
}

policy_value() {
  python3 - "$POLICY" "$1" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    obj = json.load(f)

cur = obj
for part in sys.argv[2].split("."):
    cur = cur[part]
if isinstance(cur, list):
    print(",".join(str(x) for x in cur))
else:
    print(cur)
PY
}

policy_abs_path() {
  python3 - "$POLICY" "$1" <<'PY'
import json
import os
import sys

policy = os.path.abspath(sys.argv[1])
base = os.path.dirname(policy)
with open(policy, "r", encoding="utf-8") as f:
    obj = json.load(f)

cur = obj
for part in sys.argv[2].split("."):
    cur = cur[part]
print(cur if os.path.isabs(cur) else os.path.abspath(os.path.join(base, cur)))
PY
}

PUBLIC_MODEL="$(policy_abs_path model)"
RUNTIME_META="$(policy_abs_path runtime_meta)"
ACT_GROUP_BLOCKS="$(policy_value activation_group_permutation.blocks)"

validate_runtime_hashes

if [[ -d "$TEEC_LIB_DIR" ]]; then
  export LD_LIBRARY_PATH="$TEEC_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

set_sysfs_value() {
  local value="$1"
  shift
  local path
  local found=0
  for path in "$@"; do
    [[ -e "$path" ]] || continue
    found=1
    if [[ -w "$path" ]]; then
      printf '%s\n' "$value" > "$path" || { echo "failed to write $path" >&2; exit 1; }
    else
      printf '%s\n' "$value" | sudo tee "$path" >/dev/null || { echo "failed to write $path via sudo" >&2; exit 1; }
    fi
  done
  if [[ "$found" == "0" ]]; then
    echo "missing required performance governor path: $*" >&2
    exit 1
  fi
}

setup_performance_profile() {
  ulimit -n 65536

  shopt -s nullglob
  local cpu_governors=(/sys/bus/cpu/devices/cpu[0-7]/cpufreq/scaling_governor)
  shopt -u nullglob

  set_sysfs_value performance "${cpu_governors[@]}"
  set_sysfs_value performance /sys/class/devfreq/fb000000.gpu/governor
  set_sysfs_value performance /sys/class/devfreq/fdab0000.npu/governor
}

setup_performance_profile

case "$MODE" in
  tee)
    export LLM_TZ_POLICY="$POLICY"
    export LLM_TZ_META="$RUNTIME_META"
    export LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS="$ACT_GROUP_BLOCKS"
    unset LLM_TZ_ACT_GROUP_PERMUTE_BLOCK
    unset LLM_TZ_ACT_PERMUTE_BLOCK
    unset LLM_TZ_DISABLE_ACT_INVERSE
    ;;
  public-only)
    unset LLM_TZ_POLICY
    unset LLM_TZ_META
    unset LLM_TZ_ACT_GROUP_PERMUTE_BLOCK
    unset LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS
    unset LLM_TZ_ACT_PERMUTE_BLOCK
    unset LLM_TZ_DISABLE_ACT_INVERSE
    ;;
  *)
    echo "unknown mode: $MODE" >&2
    usage >&2
    exit 2
    ;;
esac

cmd=("$LLAMA_CLI" -m "$PUBLIC_MODEL")
if [[ -n "$PROMPT" ]]; then
  cmd+=(-p "$PROMPT")
fi
cmd+=("${EXTRA_ARGS[@]}")

exec "${cmd[@]}"
