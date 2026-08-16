#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)"
POLICY_ID="${1:-}"
PREFIX="${LLM_TZ_PREFIX:-/opt/llm-tz}"
TA_DEV="${TA_DEV_KIT_DIR:-$REPO_ROOT/../tnb-host-optee/out/arm-plat-rockchip-v22-pgt40-dynshm/export-ta_arm64}"
TA_NAME=8aaaf200-2450-4d0e-8f0b-2b55566d1101.ta
TA_INSTALLED="/lib/optee_armtz/$TA_NAME"
WORK="$(mktemp -d "$SCRIPT_DIR/tmp/ffn-memory.XXXXXX")"
BACKUP="$WORK/stable.ta"
TEST_TA="$WORK/residency.ta"
SCANNER="$WORK/memory_scan"
RUNNER_CONF=/etc/llm-tz/runner.conf
ACTIVE_PID=
RESTORE_NEEDED=0
STABLE_SHA=
declare -A STAGE_SCANS
declare -A STAGE_MAX_MS

usage() {
  echo "usage: AttackValidation/test-ffn-memory.sh POLICY_ID" >&2
}

cleanup() {
  if [[ -n "$ACTIVE_PID" ]]; then
    sudo -n kill -TERM "$ACTIVE_PID" 2>/dev/null || true
  fi
  if [[ "$RESTORE_NEEDED" == "1" && -f "$BACKUP" ]]; then
    sudo -n install -m 0644 "$BACKUP" "$TA_INSTALLED" || true
  fi
}
trap cleanup EXIT INT TERM

if [[ -z "$POLICY_ID" || ! "$POLICY_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
  usage
  exit 2
fi
POLICY="$PREFIX/policies/$POLICY_ID/policy.json"
if [[ ! -f "$POLICY" || ! -f "$RUNNER_CONF" ||
      ! -f "$TA_DEV/mk/ta_dev_kit.mk" ]]; then
  echo "missing policy, runner config, or TA dev kit" >&2
  exit 2
fi

sudo -v
# shellcheck disable=SC1090
. "$RUNNER_CONF"
: "${TEEC_LIBRARY_PATH:?missing TEEC_LIBRARY_PATH}"

readarray -t POLICY_VALUES < <(python3 - "$POLICY" <<'PY'
import json
import os
import sys

policy = os.path.abspath(sys.argv[1])
base = os.path.dirname(policy)
with open(policy, encoding="utf-8") as f:
    obj = json.load(f)

def resolve(value):
    return value if os.path.isabs(value) else os.path.abspath(os.path.join(base, value))

group = obj.get("activation_group_permutation", {})
orth = obj.get("activation_group_orthogonal_mix", {})
print(resolve(obj["model"]))
print(resolve(obj["runtime_meta"]))
print(",".join(str(x) for x in group.get("blocks", [])) if group.get("enabled") else "")
print(",".join(str(x) for x in orth.get("blocks", [])) if orth.get("enabled") else "")
PY
)
MODEL="${POLICY_VALUES[0]}"
META="${POLICY_VALUES[1]}"
GROUP_BLOCKS="${POLICY_VALUES[2]}"
ORTH_BLOCKS="${POLICY_VALUES[3]}"
CLI="$REPO_ROOT/build-llmtz/bin/llama-cli"

echo "[BUILD] test-only Layer TA and local llama-cli"
make -C "$REPO_ROOT/llm-tz/ta" TA_DEV_KIT_DIR="$TA_DEV" clean >/dev/null
make -C "$REPO_ROOT/llm-tz/ta" TA_DEV_KIT_DIR="$TA_DEV" \
  CFG_LLM_TZ_RESIDENCY_TEST=y -j"$(nproc)" >/dev/null
cp "$REPO_ROOT/llm-tz/ta/$TA_NAME" "$TEST_TA"
cmake --build "$REPO_ROOT/build-llmtz" -j"$(nproc)" >/dev/null
gcc -Wall -Wextra -Werror -O2 \
  -o "$SCANNER" "$SCRIPT_DIR/probes/memory_scan.c"
"$SCANNER" --selftest

sudo -n cp "$TA_INSTALLED" "$BACKUP"
sudo -n chown "$(id -u):$(id -g)" "$BACKUP"
STABLE_SHA="$(sha256sum "$BACKUP" | awk '{print $1}')"
sudo -n install -m 0644 "$TEST_TA" "$TA_INSTALLED"
RESTORE_NEEDED=1
echo "[INSTALL] test-only TA installed; stable_sha256=$STABLE_SHA"

STAGE_INDEX=0
for STAGE in gate up hidden down; do
  STAGE_INDEX=$((STAGE_INDEX + 1))
  LOG="$SCRIPT_DIR/reports/samples/ffn-memory-$STAGE.log"
  SCAN_LOG="$WORK/scan-$STAGE.log"
  PID_FILE="$WORK/pid-$STAGE"
  READY_FILE="$WORK/ready-$STAGE"
  CONTROL_FILE="$WORK/control-$STAGE"
  CONTINUE_FILE="$WORK/continue-$STAGE"
  : >"$LOG"
  : >"$SCAN_LOG"
  : >"$PID_FILE"
  : >"$READY_FILE"
  : >"$CONTROL_FILE"
  rm -f "$CONTINUE_FILE"
  chmod 0666 "$PID_FILE"
  chmod 0666 "$READY_FILE"
  chmod 0666 "$CONTROL_FILE"

  sudo -n "$REPO_ROOT/tools/tnb/reset" >/dev/null
  printf '\n============================================================\n'
  printf '[TENSOR %d/4] %s\n' "$STAGE_INDEX" "${STAGE^^}"
  printf '============================================================\n'
  echo "[ATTACK] root scans the real llama-cli writable REE VA"
  sudo -n env -i \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH="$REPO_ROOT/build-llmtz/bin:$TEEC_LIBRARY_PATH" \
    LLM_TZ_POLICY="$POLICY" \
    LLM_TZ_META="$META" \
    LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS="$GROUP_BLOCKS" \
    LLM_TZ_ACT_ORTHMIX_BLOCKS="$ORTH_BLOCKS" \
    LLM_TZ_TNB_REAL=1 \
    LLM_TZ_TNB_FUSED_FFN=2 \
    LLM_TZ_TNB_RESIDENCY_STAGE="$STAGE" \
    LLM_TZ_TNB_RESIDENCY_BLOCK=0 \
    LLM_TZ_TNB_RESIDENCY_READY_FILE="$READY_FILE" \
    LLM_TZ_TNB_RESIDENCY_CONTROL_FILE="$CONTROL_FILE" \
    LLM_TZ_TNB_RESIDENCY_CONTINUE_FILE="$CONTINUE_FILE" \
    bash -c 'echo $$ >"$1"; shift; ulimit -n 65536; exec "$@"' \
    bash "$PID_FILE" "$CLI" \
      -m "$MODEL" -p hello --single-turn --simple-io \
      --no-display-prompt --no-warmup --fit off --no-kv-offload \
      -c 128 -n 1 --seed 1 --temp 0.8 >"$LOG" 2>&1 &
  WRAPPER_PID=$!

  for _ in $(seq 1 100); do
    ACTIVE_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ "$ACTIVE_PID" =~ ^[0-9]+$ ]] && break
    sleep 0.1
  done
  if [[ ! "$ACTIVE_PID" =~ ^[0-9]+$ ]]; then
    echo "[FAIL] stage=$STAGE llama-cli PID was not published" >&2
    exit 1
  fi

  CONTROL_DEADLINE=$((SECONDS + 60))
  while ! grep -Fxq control "$CONTROL_FILE"; do
    if [[ ! -d "/proc/$ACTIVE_PID" ]]; then
      echo "[FAIL] stage=$STAGE victim exited before scanner calibration" >&2
      exit 1
    fi
    if (( SECONDS >= CONTROL_DEADLINE )); then
      echo "[INCONCLUSIVE] stage=$STAGE calibration was not reached" >&2
      exit 1
    fi
    sleep 0.05
  done
  echo "[CALIBRATE] plant a canary in the real llama-cli heap"
  CONTROL_SCAN="$WORK/control-scan-$STAGE.log"
  if ! sudo -n "$SCANNER" "$ACTIVE_PID" present "$STAGE" \
      >"$CONTROL_SCAN" 2>&1; then
    cat "$CONTROL_SCAN" >>"$SCAN_LOG"
    echo "[FAIL] stage=$STAGE positive control was not found" >&2
    exit 1
  fi
  cat "$CONTROL_SCAN" >>"$SCAN_LOG"
  CONTROL_PID="$(sed -n 's/^MEM_SCAN verdict=found pid=\([0-9][0-9]*\).*/\1/p' "$CONTROL_SCAN" | head -1)"
  CONTROL_MAP="$(sed -n 's/^MEM_SCAN verdict=found .* map=\([^ ]*\).*/\1/p' "$CONTROL_SCAN" | head -1)"
  printf '  control : FOUND\n'
  printf '  victim  : pid=%s\n' "${CONTROL_PID:-unknown}"
  printf '  mapping : %s\n' "${CONTROL_MAP:-unknown}"
  : >"$CONTINUE_FILE"

  READY_DEADLINE=$((SECONDS + 60))
  while ! grep -Fxq ready "$READY_FILE"; do
    if [[ ! -d "/proc/$ACTIVE_PID" ]]; then
      echo "[FAIL] stage=$STAGE victim exited before FFN probe request" >&2
      exit 1
    fi
    if (( SECONDS >= READY_DEADLINE )); then
      echo "[INCONCLUSIVE] stage=$STAGE FFN probe request was not reached" >&2
      exit 1
    fi
    sleep 0.05
  done
  echo "[VERIFY] protected FFN request reached; scanning during TA hold"

  SCANS=0
  MAX_SCAN_MS=0
  FOUND=0
  DEADLINE=$((SECONDS + 90))
  while [[ -d "/proc/$ACTIVE_PID" ]]; do
    if grep -Fq 'probe=completed' "$LOG"; then
      break
    fi
    if (( SECONDS >= DEADLINE )); then
      echo "[INCONCLUSIVE] stage=$STAGE victim exceeded 90 seconds" >&2
      exit 1
    fi
    if [[ -r "/proc/$ACTIVE_PID/stat" ]] &&
       [[ "$(awk '{print $3}' "/proc/$ACTIVE_PID/stat")" == "Z" ]]; then
      break
    fi
    START_NS="$(date +%s%N)"
    ATTEMPT_LOG="$WORK/scan-attempt-$STAGE.log"
    : >"$ATTEMPT_LOG"
    set +e
    sudo -n "$SCANNER" "$ACTIVE_PID" absent "$STAGE" \
      >"$ATTEMPT_LOG" 2>&1
    SCAN_RC=$?
    set -e
    cat "$ATTEMPT_LOG" >>"$SCAN_LOG"
    END_NS="$(date +%s%N)"
    ELAPSED_MS=$(( (END_NS - START_NS) / 1000000 ))
    echo "SCAN stage=$STAGE rc=$SCAN_RC elapsed_ms=$ELAPSED_MS" \
      >>"$SCAN_LOG"
    (( ELAPSED_MS > MAX_SCAN_MS )) && MAX_SCAN_MS=$ELAPSED_MS
    if grep -Fq 'result=found' "$ATTEMPT_LOG"; then
      FOUND=1
      break
    fi
    if [[ "$SCAN_RC" == "0" ]]; then
      SCANS=$((SCANS + 1))
    elif grep -Fq 'probe=completed' "$LOG"; then
      break
    else
      echo "[INCONCLUSIVE] stage=$STAGE scan lost coverage before probe completed" >&2
      exit 1
    fi
  done

  set +e
  wait "$WRAPPER_PID"
  RUN_RC=$?
  set -e
  ACTIVE_PID=
  if [[ "$FOUND" == "1" ]]; then
    echo "[FAIL] stage=$STAGE canary leaked into REE VA" >&2
    exit 1
  fi
  if [[ "$RUN_RC" != "0" ]] ||
     ! grep -Fq 'probe=completed' "$LOG" ||
     (( SCANS < 2 )) || (( MAX_SCAN_MS >= 15000 )); then
    echo "[INCONCLUSIVE] stage=$STAGE run_rc=$RUN_RC scans=$SCANS max_scan_ms=$MAX_SCAN_MS" >&2
    exit 1
  fi
  STAGE_SCANS["$STAGE"]="$SCANS"
  STAGE_MAX_MS["$STAGE"]="$MAX_SCAN_MS"
  printf '  protected: ABSENT\n'
  printf '  verdict  : BLOCKED\n'
  printf '  coverage : %d complete scans, max %d ms\n' \
    "$SCANS" "$MAX_SCAN_MS"
done

sudo -n install -m 0644 "$BACKUP" "$TA_INSTALLED"
RESTORED_SHA="$(sudo -n sha256sum "$TA_INSTALLED" | awk '{print $1}')"
if [[ "$RESTORED_SHA" != "$STABLE_SHA" ]]; then
  echo "[FAIL] stable Layer TA restore hash mismatch" >&2
  exit 1
fi
RESTORE_NEEDED=0
printf '\n============================================================\n'
printf 'SUMMARY\n'
printf '============================================================\n'
printf '%-10s %-12s %-12s %-8s %-10s\n' \
  TENSOR CONTROL PROTECTED SCANS MAX_MS
for STAGE in gate up hidden down; do
  printf '%-10s %-12s %-12s %-8s %-10s\n' \
    "$STAGE" FOUND ABSENT "${STAGE_SCANS[$STAGE]}" \
    "${STAGE_MAX_MS[$STAGE]}"
done
printf '\n[RESTORE] stable Layer TA restored\n'
printf '  sha256: %s\n' "$RESTORED_SHA"
printf '\n'
echo "LLM_TZ_FFN_MEMORY_TEST result=pass stages=gate,up,hidden,down block=0"
