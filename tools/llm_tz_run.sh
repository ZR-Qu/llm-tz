#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: tools/llm_tz_run.sh [--policy-id ID|--policy policy.json] [--mode protected|tee-tnb|public-only] [--prompt TEXT] [llama-cli args...]

Examples:
  tools/llm_tz_run.sh --policy-id qwen3-1.7b-v2.10 --mode protected --prompt 'Hello' -n 64
  tools/llm_tz_run.sh --policy-id qwen3-1.7b-v2.10 --mode tee-tnb --prompt 'Hello' -n 64
  tools/llm_tz_run.sh --policy /home/radxa/file/llm-tz-v2.8-work/policy.json --mode public-only --prompt 'Hello' -n 64

Environment:
  public-only mode may use LLAMA_CLI and TEEC_LIB_DIR for local testing.
  protected and tee-tnb modes only use root-owned /etc/llm-tz/runner.conf.
EOF
}

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$REPO_ROOT/build-llmtz/bin/llama-cli}"
TEEC_LIB_DIR="${TEEC_LIB_DIR:-/home/radxa/file/darknetz-work/sdk_bundle/teec_export_usr/lib}"
RUNNER_CONF=/etc/llm-tz/runner.conf

POLICY=
POLICY_ID=
MODE=protected
PROMPT=
EXTRA_ARGS=()

while (($#)); do
  case "$1" in
    --policy)
      POLICY="${2:?missing --policy value}"
      shift 2
      ;;
    --policy-id)
      POLICY_ID="${2:?missing --policy-id value}"
      shift 2
      ;;
    --mode)
      MODE="${2:?missing --mode value}"
      shift 2
      ;;
    --protected|--tee-tnb)
      MODE="${1#--}"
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

load_runner_conf() {
  if [[ ! -f "$RUNNER_CONF" ]]; then
    echo "missing tee runner config: $RUNNER_CONF" >&2
    echo "run: tools/llm_tz_deploy.sh" >&2
    exit 1
  fi
  local owner mode
  owner="$(stat -c '%u' "$RUNNER_CONF")"
  mode="$(stat -c '%a' "$RUNNER_CONF")"
  if [[ "$owner" != "0" ]] || (( (8#$mode & 022) != 0 )); then
    echo "unsafe tee runner config permissions: $RUNNER_CONF" >&2
    exit 1
  fi
  # shellcheck disable=SC1090
  . "$RUNNER_CONF"
  : "${LLAMA_CLI:?missing LLAMA_CLI in runner.conf}"
  : "${TEEC_LIBRARY_PATH:?missing TEEC_LIBRARY_PATH in runner.conf}"
  : "${POLICY_DIR:?missing POLICY_DIR in runner.conf}"
}

resolve_policy_id() {
  local id="$1"
  if [[ ! "$id" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "invalid policy id: $id" >&2
    exit 2
  fi
  POLICY="$POLICY_DIR/$id/policy.json"
}

case "$MODE" in
  protected|tee-tnb)
    if [[ -n "$POLICY" ]]; then
      echo "$MODE mode does not accept arbitrary --policy paths; use --policy-id" >&2
      exit 2
    fi
    load_runner_conf
    if [[ -z "$POLICY_ID" ]]; then
      POLICY_ID="${DEFAULT_POLICY_ID:-}"
    fi
    if [[ -z "$POLICY_ID" ]]; then
      echo "missing --policy-id and DEFAULT_POLICY_ID is empty in $RUNNER_CONF" >&2
      exit 2
    fi
    resolve_policy_id "$POLICY_ID"
    ;;
  public-only)
    if [[ -z "$POLICY" && -n "$POLICY_ID" ]]; then
      load_runner_conf
      resolve_policy_id "$POLICY_ID"
    fi
    if [[ -z "$POLICY" ]]; then
      usage >&2
      exit 2
    fi
    ;;
  *)
    echo "unknown mode: $MODE" >&2
    usage >&2
    exit 2
    ;;
esac

if [[ "$MODE" == "tee-tnb" ]]; then
  LLM_TZ_TNB_REAL=1
  LLM_TZ_TNB_FUSED_FFN=2
elif [[ "$MODE" == "protected" ]]; then
  LLM_TZ_TNB_REAL=0
  LLM_TZ_TNB_FUSED_FFN=0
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

policy_orthmix_blocks() {
  python3 - "$POLICY" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    policy = json.load(f)

orthmix = policy.get("activation_group_orthogonal_mix")
if not isinstance(orthmix, dict) or orthmix.get("enabled") is not True:
    print("")
    raise SystemExit(0)

blocks = orthmix.get("blocks")
if not isinstance(blocks, list) or any(not isinstance(block, int) for block in blocks):
    raise SystemExit("invalid activation_group_orthogonal_mix.blocks")

print(",".join(str(block) for block in blocks))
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
ACT_ORTHMIX_BLOCKS="$(policy_orthmix_blocks)"

validate_runtime_hashes

if [[ "$MODE" == "protected" || "$MODE" == "tee-tnb" ]]; then
  TEEC_LIB_DIR="$TEEC_LIBRARY_PATH"
fi
if [[ -d "$TEEC_LIB_DIR" ]]; then
  export LD_LIBRARY_PATH="$TEEC_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

set_sysfs_value() {
  local value="$1"
  shift
  local path
  local found=0
  local got
  for path in "$@"; do
    [[ -e "$path" ]] || continue
    found=1
    if [[ -w "$path" ]]; then
      printf '%s\n' "$value" > "$path" || { echo "failed to write $path" >&2; exit 1; }
    else
      printf '%s\n' "$value" | sudo tee "$path" >/dev/null || { echo "failed to write $path via sudo" >&2; exit 1; }
    fi
    got="$(cat "$path")"
    if [[ "$got" != "$value" ]]; then
      echo "failed to set $path: expected $value, got $got" >&2
      exit 1
    fi
  done
  if [[ "$found" == "0" ]]; then
    echo "missing required performance governor path: $*" >&2
    exit 1
  fi
}

setup_performance_profile() {
  ulimit -n 65536
  if (( $(ulimit -n) < 65536 )); then
    echo "failed to set open-file limit to 65536" >&2
    exit 1
  fi

  shopt -s nullglob
  local cpu_governors=(/sys/bus/cpu/devices/cpu[0-7]/cpufreq/scaling_governor)
  shopt -u nullglob

  set_sysfs_value performance "${cpu_governors[@]}"
  set_sysfs_value performance /sys/class/devfreq/fb000000.gpu/governor
  set_sysfs_value performance /sys/class/devfreq/fdab0000.npu/governor
}

if [[ "${LLM_TZ_SKIP_PERF_PROFILE:-0}" != "1" ]]; then
  setup_performance_profile
fi

case "$MODE" in
  protected|tee-tnb)
    :
    ;;
  public-only)
    unset LLM_TZ_POLICY
    unset LLM_TZ_META
    unset LLM_TZ_ACT_GROUP_PERMUTE_BLOCK
    unset LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS
    unset LLM_TZ_ACT_ORTHMIX_BLOCKS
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
if [[ "$MODE" == "tee-tnb" ]]; then
  cmd+=(--fit off --no-kv-offload)
  echo "LLM-TZ: tee-tnb mode uses CPU-backed KV cache and disables fit probing" >&2
fi

if [[ "$MODE" == "protected" || "$MODE" == "tee-tnb" ]]; then
  tee_env=(
    env -i
    PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    LC_ALL=C.UTF-8
    LD_LIBRARY_PATH="$TEEC_LIB_DIR"
    LLM_TZ_POLICY="$POLICY"
    LLM_TZ_META="$RUNTIME_META"
    LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS="$ACT_GROUP_BLOCKS"
    LLM_TZ_ACT_ORTHMIX_BLOCKS="$ACT_ORTHMIX_BLOCKS"
    LLM_TZ_BENCH="${LLM_TZ_BENCH:-}"
    LLM_TZ_BENCH_LABEL="${LLM_TZ_BENCH_LABEL:-}"
    LLM_TZ_FFN_CHUNK_M="${LLM_TZ_FFN_CHUNK_M:-}"
  )
  if [[ -n "${LLM_TZ_TNB_REAL:-}" ]]; then
    tee_env+=(LLM_TZ_TNB_REAL="$LLM_TZ_TNB_REAL")
  fi
  if [[ -n "${LLM_TZ_TNB_FUSED_FFN:-}" ]]; then
    tee_env+=(LLM_TZ_TNB_FUSED_FFN="$LLM_TZ_TNB_FUSED_FFN")
  fi
  if [[ -n "${LLM_TZ_TNB_LAYER_PROFILE:-}" ]]; then
    tee_env+=(LLM_TZ_TNB_LAYER_PROFILE="$LLM_TZ_TNB_LAYER_PROFILE")
  fi
  if [[ -n "${LLM_TZ_PROFILE:-}" ]]; then
    tee_env+=(LLM_TZ_PROFILE="$LLM_TZ_PROFILE")
  fi
  if [[ -n "${LLM_TZ_PROFILE_SCHED:-}" ]]; then
    tee_env+=(LLM_TZ_PROFILE_SCHED="$LLM_TZ_PROFILE_SCHED")
  fi
  if [[ -n "${LLM_TZ_PROFILE_SCHED_SPLITS:-}" ]]; then
    tee_env+=(LLM_TZ_PROFILE_SCHED_SPLITS="$LLM_TZ_PROFILE_SCHED_SPLITS")
  fi
  if [[ "$(id -un)" == "llmtz-runner" ]]; then
    ulimit -n 65536
    if (( $(ulimit -n) < 65536 )); then
      echo "failed to set llmtz-runner open-file limit to 65536" >&2
      exit 1
    fi
    exec "${tee_env[@]}" "${cmd[@]}"
  fi
  exec sudo -u llmtz-runner "${tee_env[@]}" \
    bash -c 'ulimit -n 65536 || exit 1; if [ "$(ulimit -n)" -lt 65536 ]; then echo "failed to set llmtz-runner open-file limit to 65536" >&2; exit 1; fi; exec "$@"' bash "${cmd[@]}"
else
  exec "${cmd[@]}"
fi
