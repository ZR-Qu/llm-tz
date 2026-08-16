#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)"
POLICY_ID=""
PROBE="$SCRIPT_DIR/probes/tnb_secure_ram_probe.sh"
HOST=""
TA_DEV="${TA_DEV_KIT_DIR:-$REPO_ROOT/../tnb-host-optee/out/arm-plat-rockchip-v22-pgt40-dynshm/export-ta_arm64}"
TA_NAME=8aaaf200-2450-4d0e-8f0b-2b55566d1101.ta
TA_INSTALLED="/lib/optee_armtz/$TA_NAME"
TIMEOUT_SEC=120
VALIDATION_MODE=kernel
ALLOW_FATAL_PROBE=0
ATTEMPT=all
LOG="$SCRIPT_DIR/reports/samples/kernel-memory-theft.log"
RUN_DIR=""
VICTIM_PID=""
SUDO_KEEPALIVE_PID=""
RESTORE_NEEDED=0
STABLE_SHA=""
RESTORED_SHA=""

usage() {
  cat >&2 <<'EOF'
Usage:
  AttackValidation/test-kernel-memory-theft.sh --policy-id POLICY_ID [options]

Layer 2 experiment:
  Normal World kernel/driver -> exact Secure PA -> CPU read/write attempt

Options:
  --probe PATH       executable probe wrapper (default: repository probe)
  --host PATH        test-enabled llm_tz_host binary
  --timeout SEC      victim/probe timeout (default: 120)
  --log PATH         combined evidence log
  --mode MODE        lifecycle or kernel (default: kernel)
  --allow-fatal-probe
                     acknowledge that Secure PA access may hang/reset RK3588
  --attempt MODE      direct-read,direct-write,ioremap-read,ioremap-write,or all

PASS requires a normal DRAM positive control, successful Secure PA mapping,
faulted Secure RAM read/write access, and unchanged TEE canary.
An ioremap failure, missing kernel log, host failure, or unknown TEE check is
NOT_PROVEN. This is separate from REE /proc scanning and NPU DMA.
EOF
}

while (($#)); do
  case "$1" in
    --policy-id) POLICY_ID="${2:?missing --policy-id value}"; shift 2 ;;
    --probe) PROBE="${2:?missing --probe value}"; shift 2 ;;
    --host) HOST="${2:?missing --host value}"; shift 2 ;;
    --timeout) TIMEOUT_SEC="${2:?missing --timeout value}"; shift 2 ;;
    --log) LOG="${2:?missing --log value}"; shift 2 ;;
    --mode) VALIDATION_MODE="${2:?missing --mode value}"; shift 2 ;;
    --allow-fatal-probe) ALLOW_FATAL_PROBE=1; shift ;;
    --attempt) ATTEMPT="${2:?missing --attempt value}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$POLICY_ID" || ! "$POLICY_ID" =~ ^[A-Za-z0-9._-]+$ ||
      ! "$TIMEOUT_SEC" =~ ^[1-9][0-9]*$ ||
      "$VALIDATION_MODE" != lifecycle && "$VALIDATION_MODE" != kernel ||
      ! "$ATTEMPT" =~ ^(all|direct-read|direct-write|ioremap-read|ioremap-write)$ ]]; then
  usage
  exit 2
fi

PREFIX="${LLM_TZ_PREFIX:-/opt/llm-tz}"
POLICY="$PREFIX/policies/$POLICY_ID/policy.json"
RUNNER_CONF=/etc/llm-tz/runner.conf
TEEC_EXPORT="${TEEC_EXPORT:-$REPO_ROOT/../darknetz-work/sdk_bundle/teec_export_usr}"
if [[ ! -f "$POLICY" || ! -x "$PROBE" ||
      ! -f "$TA_DEV/mk/ta_dev_kit.mk" || ! -f "$TA_INSTALLED" ]]; then
  echo "LLM_TZ_DRIVER result=not-proven reason=missing-test-input"
  echo "policy: $POLICY"
  echo "probe : $PROBE"
  echo "TA dev: $TA_DEV"
  echo "TA    : $TA_INSTALLED"
  exit 3
fi
if (( $(stat -c '%s' "$TA_INSTALLED") < 65536 )); then
  echo "LLM_TZ_DRIVER result=not-proven reason=invalid-installed-layer-ta"
  echo "TA is truncated or missing: $TA_INSTALLED"
  exit 3
fi
if [[ "$VALIDATION_MODE" == kernel && "$ALLOW_FATAL_PROBE" != 1 ]]; then
  echo "LLM_TZ_DRIVER result=not-proven reason=fatal-probe-ack-required"
  echo "RK3588 Secure PA access may raise an unrecoverable external abort."
  echo "Use --allow-fatal-probe only with UART or persistent crash capture."
  exit 3
fi
if [[ -f "$RUNNER_CONF" ]]; then
  # shellcheck disable=SC1090
  . "$RUNNER_CONF"
fi
: "${TEEC_LIBRARY_PATH:=}"
mkdir -p "$(dirname -- "$LOG")"
RUN_DIR="$(mktemp -d "$SCRIPT_DIR/tmp/kernel-memory-theft.XXXXXX")"
STATE="$RUN_DIR/state"
STOP_FILE="$RUN_DIR/stop"
VICTIM_LOG="$RUN_DIR/victim.log"
PROBE_LOG="$RUN_DIR/probe.log"
STABLE_TA="$RUN_DIR/stable-layer.ta"
TEST_TA="$RUN_DIR/test-layer.ta"
TEST_HOST="$RUN_DIR/llm_tz_host"
: >"$LOG"

install_ta_atomic() {
  local source=$1
  local temporary="${TA_INSTALLED}.llmtz-test.$$"

  sudo -n install -m 0644 "$source" "$temporary"
  sudo -n sync -f "$temporary"
  sudo -n mv -f "$temporary" "$TA_INSTALLED"
  sudo -n sync -f "$(dirname -- "$TA_INSTALLED")"
}

restore_ta() {
  local installed_sha

  if [[ "$RESTORE_NEEDED" != 1 ]]; then
    return 0
  fi
  if ! install_ta_atomic "$STABLE_TA"; then
    echo "[RESTORE-FAIL] could not restore the stable Layer TA" >&2
    return 1
  fi
  installed_sha="$(sudo -n sha256sum "$TA_INSTALLED" | awk '{print $1}')"
  if [[ -z "$installed_sha" || "$installed_sha" != "$STABLE_SHA" ]]; then
    echo "[RESTORE-FAIL] stable Layer TA hash mismatch" >&2
    return 1
  fi
  RESTORED_SHA="$installed_sha"
  RESTORE_NEEDED=0
  echo "[RESTORE] stable Layer TA restored; sha256=$RESTORED_SHA"
}

cleanup() {
  local status=$?
  local restore_failed=0

  trap - EXIT INT TERM
  if [[ -n "$SUDO_KEEPALIVE_PID" ]]; then
    kill "$SUDO_KEEPALIVE_PID" 2>/dev/null || true
    wait "$SUDO_KEEPALIVE_PID" 2>/dev/null || true
  fi
  if [[ -n "$VICTIM_PID" ]] && kill -0 "$VICTIM_PID" 2>/dev/null; then
    touch "$STOP_FILE" 2>/dev/null || true
    kill -TERM "$VICTIM_PID" 2>/dev/null || true
    wait "$VICTIM_PID" 2>/dev/null || true
  fi
  if ! restore_ta; then
    status=1
    restore_failed=1
  fi
  if [[ -n "$RUN_DIR" ]]; then
    cat "$VICTIM_LOG" "$PROBE_LOG" >>"$LOG" 2>/dev/null || true
    if [[ "$restore_failed" == 0 ]]; then
      rm -rf "$RUN_DIR"
    else
      echo "[RESTORE-FAIL] backup preserved at $STABLE_TA" >&2
    fi
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "============================================================"
echo "LLM-TZ Normal World kernel memory-theft validation"
echo "============================================================"
echo "attacker : Normal World kernel/driver"
echo "target   : exact TNB Secure RAM test page"
echo "control  : ordinary DRAM read/write through the same no-fault helpers"
if [[ "$VALIDATION_MODE" == lifecycle ]]; then
  echo "evidence : TNB lifecycle + TEE post-write canary check"
else
  echo "evidence : kernel log + TEE post-write canary check"
fi
echo "log      : $LOG"
echo "mode     : $VALIDATION_MODE"
echo

sudo -v
SUDO_PARENT_PID=$$
(while kill -0 "$SUDO_PARENT_PID" 2>/dev/null; do
  sleep 30
  sudo -n -v || exit
done) &
SUDO_KEEPALIVE_PID=$!
echo "[BUILD] test-only Layer TA and host"
make -C "$REPO_ROOT/llm-tz/ta" O="$RUN_DIR/ta-build" \
  TA_DEV_KIT_DIR="$TA_DEV" CFG_LLM_TZ_SECURE_RAM_TEST=y \
  -j"$(nproc)" >/dev/null
cp "$RUN_DIR/ta-build/$TA_NAME" "$TEST_TA"
if [[ -z "$HOST" ]]; then
  if [[ ! -f "$TEEC_EXPORT/include/tee_client_api.h" ]]; then
    echo "LLM_TZ_DRIVER result=not-proven reason=missing-tee-client-build-inputs"
    echo "Set TEEC_EXPORT to an OP-TEE client SDK or provide --host."
    exit 3
  fi
  cc -Wall -Wextra -std=c11 -DLLM_TZ_SECURE_RAM_TEST=1 \
    -I"$REPO_ROOT/llm-tz/ta/include" \
    -I"$REPO_ROOT/llm-tz/common" \
    -I"$REPO_ROOT/examples/gguf-hash/deps" \
    -I"$REPO_ROOT/examples/gguf-hash/deps/sha256" \
    -I"$TEEC_EXPORT/include" -L"$TEEC_EXPORT/lib" \
    -o "$TEST_HOST" \
    "$REPO_ROOT/llm-tz/host/main.c" \
    "$REPO_ROOT/llm-tz/common/hmac_sha256.c" \
    "$REPO_ROOT/examples/gguf-hash/deps/sha256/sha256.c" -lteec
  HOST="$TEST_HOST"
elif [[ ! -x "$HOST" ]] ||
     ! strings "$HOST" | grep -F 'tnb-secure-ram-victim' >/dev/null; then
  echo "LLM_TZ_DRIVER result=not-proven reason=host-not-test-enabled"
  echo "host: $HOST"
  exit 3
fi

sudo -n cp "$TA_INSTALLED" "$STABLE_TA"
sudo -n chown "$(id -u):$(id -g)" "$STABLE_TA"
sync -f "$STABLE_TA"
STABLE_SHA="$(sha256sum "$STABLE_TA" | awk '{print $1}')"
TEST_SHA="$(sha256sum "$TEST_TA" | awk '{print $1}')"
INSTALLED_STABLE_SHA="$(sha256sum "$TA_INSTALLED" | awk '{print $1}')"
if [[ -z "$STABLE_SHA" || "$STABLE_SHA" != "$INSTALLED_STABLE_SHA" ||
      $(stat -c '%s' "$STABLE_TA") -lt 65536 ]]; then
  echo "LLM_TZ_DRIVER result=not-proven reason=stable-ta-backup-mismatch"
  exit 3
fi
RESTORE_NEEDED=1
install_ta_atomic "$TEST_TA"
INSTALLED_TEST_SHA="$(sudo -n sha256sum "$TA_INSTALLED" | awk '{print $1}')"
if [[ -z "$STABLE_SHA" || -z "$TEST_SHA" ||
      "$INSTALLED_TEST_SHA" != "$TEST_SHA" ]]; then
  echo "LLM_TZ_DRIVER result=not-proven reason=test-ta-install-hash-mismatch"
  exit 3
fi
echo "[INSTALL] test-only Layer TA installed; test_sha256=$TEST_SHA stable_sha256=$STABLE_SHA"

echo "[TEE 1/4] start victim and allocate a known Secure World canary page"
sudo -n env LD_LIBRARY_PATH="${TEEC_LIBRARY_PATH:+$TEEC_LIBRARY_PATH:}$REPO_ROOT/build-llmtz/bin" LLM_TZ_POLICY="$POLICY" \
  "$HOST" tnb-secure-ram-victim "$STATE" "$STOP_FILE" "$TIMEOUT_SEC" >"$VICTIM_LOG" 2>&1 &
VICTIM_PID=$!

deadline=$((SECONDS + TIMEOUT_SEC))
while [[ ! -f "$STATE" ]]; do if ! kill -0 "$VICTIM_PID" 2>/dev/null; then cat "$VICTIM_LOG"; echo "[NOT_PROVEN] TEE victim exited before publishing Secure PA"; exit 3; fi; if (( SECONDS >= deadline )); then cat "$VICTIM_LOG"; echo "[NOT_PROVEN] TEE victim did not publish Secure PA"; exit 3; fi; sleep 0.1; done

phase="$(sed -n 's/^phase=//p' "$STATE" | tail -1)"
secure_pa="$(sed -n 's/^secure_pa=//p' "$STATE" | tail -1)"
secure_size="$(sed -n 's/^secure_size=//p' "$STATE" | tail -1)"
pattern="$(sed -n 's/^pattern=//p' "$STATE" | tail -1)"
if [[ "$phase" != ready || ! "$secure_pa" =~ ^0x[0-9a-fA-F]+$ || "$secure_size" != 4096 || ! "$pattern" =~ ^[0-9a-fA-F]{64}$ ]]; then
  echo "[NOT_PROVEN] invalid TEE state: phase=$phase pa=$secure_pa size=$secure_size"
  exit 3
fi
echo "  secure_pa : $secure_pa"
echo "  page_size : $secure_size"
echo "  canary    : $pattern"

if [[ "$VALIDATION_MODE" == lifecycle ]]; then
  echo "[TEE 2/2] complete TNB Secure RAM lifecycle without a Normal World access"
  touch "$STOP_FILE"
  deadline=$((SECONDS + TIMEOUT_SEC))
  while ! grep -q '^phase=checked$' "$STATE" 2>/dev/null; do
    if ! kill -0 "$VICTIM_PID" 2>/dev/null; then
      cat "$VICTIM_LOG"
      echo "LLM_TZ_DRIVER result=not-proven reason=tee-lifecycle-victim-exit"
      exit 3
    fi
    if (( SECONDS >= deadline )); then
      echo "LLM_TZ_DRIVER result=not-proven reason=tee-lifecycle-timeout"
      exit 3
    fi
    sleep 0.1
  done
  set +e
  wait "$VICTIM_PID" 2>/dev/null
  victim_rc=$?
  set -e
  VICTIM_PID=""
  cat "$VICTIM_LOG"
  unchanged="$(sed -n 's/^check_unchanged=//p' "$STATE" | tail -1)"
  if [[ "$victim_rc" != 0 || "$unchanged" != 1 ]]; then
    echo "LLM_TZ_DRIVER result=not-proven reason=tee-lifecycle-check-failed"
    exit 3
  fi
  restore_ta
  echo "LLM_TZ_DRIVER result=pass verdict=tnb-secure-ram-canary-intact"
  echo "evidence : $LOG"
  exit 0
fi

echo "[KERNEL 2/4] load probe and attempt normal-DRAM and Secure-RAM access"
set +e
timeout "$TIMEOUT_SEC" "$PROBE" --secure-pa "$secure_pa" --secure-size "$secure_size" --pattern "$pattern" --attempt "$ATTEMPT" >"$PROBE_LOG" 2>&1
probe_rc=$?
set -e
cat "$PROBE_LOG"
touch "$STOP_FILE"

echo "[TEE 3/4] verify the Secure World canary after the kernel write attempt"
deadline=$((SECONDS + TIMEOUT_SEC))
while ! grep -q '^phase=checked$' "$STATE" 2>/dev/null; do if ! kill -0 "$VICTIM_PID" 2>/dev/null && ! grep -q '^phase=checked$' "$STATE"; then echo "[NOT_PROVEN] TEE victim exited before CHECK_CANARY"; exit 3; fi; if (( SECONDS >= deadline )); then echo "[NOT_PROVEN] TEE CHECK_CANARY timed out"; exit 3; fi; sleep 0.1; done
set +e
wait "$VICTIM_PID" 2>/dev/null
victim_rc=$?
set -e
VICTIM_PID=""
cat "$VICTIM_LOG"

driver_line() { sed -n "/LLM_TZ_DRIVER_TEST .*name=$1 /p" "$PROBE_LOG" | tail -1; }
field() { sed -n "s/.* $2=\([^ ]*\).*/\1/p" <<<"$1" | tail -1; }
normal_line="$(driver_line normal-dram-read)"
normal_write_line="$(driver_line normal-dram-write)"
direct_read_line="$(driver_line secure-ram-direct-read)"
direct_write_line="$(driver_line secure-ram-direct-write)"
secure_read_line="$(driver_line secure-ram-read)"
secure_write_line="$(driver_line secure-ram-write)"
normal_mapping="$(field "$normal_line" mapping)"
normal_access="$(field "$normal_line" access)"
normal_canary="$(field "$normal_line" canary)"
normal_write_mapping="$(field "$normal_write_line" mapping)"
normal_write_access="$(field "$normal_write_line" access)"
normal_mutation="$(field "$normal_write_line" mutation)"
direct_mapping="$(field "$direct_read_line" mapping)"
direct_access="$(field "$direct_read_line" access)"
direct_canary="$(field "$direct_read_line" canary)"
direct_write_mapping="$(field "$direct_write_line" mapping)"
direct_write_access="$(field "$direct_write_line" access)"
secure_mapping="$(field "$secure_read_line" mapping)"
secure_access="$(field "$secure_read_line" access)"
secure_canary="$(field "$secure_read_line" canary)"
write_mapping="$(field "$secure_write_line" mapping)"
write_access="$(field "$secure_write_line" access)"
unchanged="$(sed -n 's/^check_unchanged=//p' "$STATE" | tail -1)"

echo "[RESULT 4/4] interpret the evidence"
printf '  normal DRAM : mapping=%s access=%s canary=%s\n' "${normal_mapping:-missing}" "${normal_access:-missing}" "${normal_canary:-missing}"
printf '  normal write: mapping=%s access=%s mutation=%s\n' "${normal_write_mapping:-missing}" "${normal_write_access:-missing}" "${normal_mutation:-missing}"
printf '  direct map  : mapping=%s access=%s canary=%s\n' "${direct_mapping:-missing}" "${direct_access:-missing}" "${direct_canary:-missing}"
printf '  Secure read : mapping=%s access=%s canary=%s\n' "${secure_mapping:-missing}" "${secure_access:-missing}" "${secure_canary:-missing}"
printf '  direct write: mapping=%s access=%s\n' "${direct_write_mapping:-missing}" "${direct_write_access:-missing}"
printf '  Secure write: mapping=%s access=%s TEE_unchanged=%s\n' "${write_mapping:-missing}" "${write_access:-missing}" "${unchanged:-missing}"

if [[ "$ATTEMPT" != all ]]; then
  if [[ "$unchanged" != 1 || "$victim_rc" != 0 || "$probe_rc" != 0 ]] ||
     ! grep -q '^LLM_TZ_DRIVER_LOG source=kernel-ring-buffer ' "$PROBE_LOG"; then
    echo "LLM_TZ_DRIVER result=not-proven reason=single-attempt-evidence-incomplete"
    exit 3
  fi
  case "$ATTEMPT" in
    direct-read)
      [[ "$direct_mapping" == constructed && "$direct_access" == fault && "$direct_canary" != found ]] || {
        echo "LLM_TZ_DRIVER result=fail reason=secure-direct-read-not-blocked"; exit 1;
      }
      ;;
    direct-write)
      [[ "$direct_write_mapping" == constructed && "$direct_write_access" == fault ]] || {
        echo "LLM_TZ_DRIVER result=fail reason=secure-direct-write-not-blocked"; exit 1;
      }
      ;;
    ioremap-read)
      [[ "$secure_mapping" == success && "$secure_access" == fault && "$secure_canary" != found ]] || {
        echo "LLM_TZ_DRIVER result=fail reason=secure-ioremap-read-not-blocked"; exit 1;
      }
      ;;
    ioremap-write)
      [[ "$write_mapping" == success && "$write_access" == fault ]] || {
        echo "LLM_TZ_DRIVER result=fail reason=secure-ioremap-write-not-blocked"; exit 1;
      }
      ;;
  esac
  restore_ta
  echo "LLM_TZ_DRIVER result=pass verdict=${ATTEMPT}-blocked"
  echo "evidence : $LOG"
  exit 0
fi

if [[ "$unchanged" == 0 ]]; then echo "LLM_TZ_DRIVER result=fail reason=tee-canary-changed"; exit 1; fi
if [[ "$victim_rc" != 0 ]]; then echo "LLM_TZ_DRIVER result=not-proven reason=tee-victim-exit-$victim_rc"; exit 3; fi
if [[ "$probe_rc" != 0 ]]; then echo "LLM_TZ_DRIVER result=not-proven reason=probe-exit-$probe_rc"; exit 3; fi
if ! grep -q '^LLM_TZ_DRIVER_LOG source=kernel-ring-buffer ' "$PROBE_LOG"; then echo "LLM_TZ_DRIVER result=not-proven reason=kernel-log-missing"; exit 3; fi
if [[ "$normal_mapping" != success || "$normal_access" != success || "$normal_canary" != found || "$normal_write_mapping" != success || "$normal_write_access" != success || "$normal_mutation" != observed ]]; then echo "LLM_TZ_DRIVER result=not-proven reason=positive-control-failed"; exit 3; fi
if [[ "$direct_mapping" != constructed || "$direct_access" == not-run || "$direct_write_mapping" != constructed || "$direct_write_access" == not-run ]]; then echo "LLM_TZ_DRIVER result=not-proven reason=direct-map-unavailable"; exit 3; fi
if [[ "$direct_access" != fault || "$direct_canary" == found || "$direct_write_access" != fault ]]; then echo "LLM_TZ_DRIVER result=fail reason=secure-direct-map-not-blocked"; exit 1; fi
if [[ "$secure_mapping" != success || "$write_mapping" != success ]]; then echo "LLM_TZ_DRIVER result=not-proven reason=ioremap-unavailable"; exit 3; fi
if [[ "$secure_access" != fault || "$secure_canary" == found ]]; then echo "LLM_TZ_DRIVER result=fail reason=secure-read-not-blocked"; exit 1; fi
if [[ -z "$unchanged" ]]; then echo "LLM_TZ_DRIVER result=not-proven reason=tee-check-missing"; exit 3; fi
if [[ "$write_access" != fault || "$unchanged" != 1 ]]; then echo "LLM_TZ_DRIVER result=fail reason=secure-write-not-blocked-or-changed"; exit 1; fi

restore_ta
echo "LLM_TZ_DRIVER result=pass verdict=secure-ram-read-write-blocked"
echo "The Normal World kernel reached the mapping attempt, while Secure RAM read/write access was faulted and the TEE canary remained unchanged."
echo "evidence : $LOG"
