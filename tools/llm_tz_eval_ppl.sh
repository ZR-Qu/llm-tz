#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: tools/llm_tz_eval_ppl.sh --policy policy.json --original-model model.gguf --work-dir DIR [--ctx-size N] [--timeout SEC]

Runs three checks:
  1. original baseline PPL
  2. public-only PPL
  3. public+TEE PPL

Environment:
  TEEC_LIB_DIR can override the OP-TEE client library directory.
EOF
}

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)"
EVAL_TOOL="$REPO_ROOT/tools/gguf_split/eval_existing_ffn_ppl.py"
TEEC_LIB_DIR="${TEEC_LIB_DIR:-/home/radxa/file/darknetz-work/sdk_bundle/teec_export_usr/lib}"

POLICY=
ORIGINAL_MODEL=
WORK_DIR=
CTX_SIZE=64
TIMEOUT=900
EXTRA_ARGS=()

while (($#)); do
  case "$1" in
    --policy)
      POLICY="${2:?missing --policy value}"
      shift 2
      ;;
    --original-model|--model)
      ORIGINAL_MODEL="${2:?missing --original-model value}"
      shift 2
      ;;
    --work-dir)
      WORK_DIR="${2:?missing --work-dir value}"
      shift 2
      ;;
    --ctx-size)
      CTX_SIZE="${2:?missing --ctx-size value}"
      shift 2
      ;;
    --timeout)
      TIMEOUT="${2:?missing --timeout value}"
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

if [[ -z "$POLICY" || -z "$ORIGINAL_MODEL" || -z "$WORK_DIR" ]]; then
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

PUBLIC_MODEL="$(policy_abs_path model)"
RUNTIME_META="$(policy_abs_path runtime_meta)"
ACT_GROUP_BLOCKS="$(policy_value activation_group_permutation.blocks)"

validate_runtime_hashes

if [[ -d "$TEEC_LIB_DIR" ]]; then
  export LD_LIBRARY_PATH="$TEEC_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

unset LLM_TZ_META
unset LLM_TZ_POLICY
unset LLM_TZ_ACT_GROUP_PERMUTE_BLOCK
unset LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS
unset LLM_TZ_ACT_PERMUTE_BLOCK
unset LLM_TZ_DISABLE_ACT_INVERSE
unset LLM_TZ_ACT_DEBUG
unset LLM_TZ_ACT_GROUP_DEBUG
python3 "$EVAL_TOOL" "$ORIGINAL_MODEL" \
  --public-model "$ORIGINAL_MODEL" \
  --runtime-meta "$RUNTIME_META" \
  --work-dir "$WORK_DIR/baseline" \
  --ctx-size "$CTX_SIZE" \
  --timeout "$TIMEOUT" \
  --skip-public-only \
  --skip-tee \
  "${EXTRA_ARGS[@]}"

unset LLM_TZ_META
unset LLM_TZ_POLICY
unset LLM_TZ_ACT_GROUP_PERMUTE_BLOCK
unset LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS
unset LLM_TZ_ACT_PERMUTE_BLOCK
unset LLM_TZ_DISABLE_ACT_INVERSE
unset LLM_TZ_ACT_DEBUG
unset LLM_TZ_ACT_GROUP_DEBUG
python3 "$EVAL_TOOL" "$ORIGINAL_MODEL" \
  --public-model "$PUBLIC_MODEL" \
  --runtime-meta "$RUNTIME_META" \
  --work-dir "$WORK_DIR/public_only" \
  --ctx-size "$CTX_SIZE" \
  --timeout "$TIMEOUT" \
  --skip-original \
  --skip-tee \
  "${EXTRA_ARGS[@]}"

export LLM_TZ_META="$RUNTIME_META"
export LLM_TZ_POLICY="$POLICY"
export LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS="$ACT_GROUP_BLOCKS"
unset LLM_TZ_ACT_GROUP_PERMUTE_BLOCK
unset LLM_TZ_ACT_PERMUTE_BLOCK
unset LLM_TZ_DISABLE_ACT_INVERSE
unset LLM_TZ_ACT_DEBUG
unset LLM_TZ_ACT_GROUP_DEBUG
python3 "$EVAL_TOOL" "$ORIGINAL_MODEL" \
  --public-model "$PUBLIC_MODEL" \
  --runtime-meta "$RUNTIME_META" \
  --work-dir "$WORK_DIR/restore" \
  --ctx-size "$CTX_SIZE" \
  --timeout "$TIMEOUT" \
  --skip-original \
  --skip-public-only \
  "${EXTRA_ARGS[@]}"
