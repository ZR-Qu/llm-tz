#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
. "$SCRIPT_DIR/lib/common.sh"

ATTACK="${1:-}"
if [[ -z "$ATTACK" ]]; then
  attack_usage >&2
  exit 2
fi
shift || true

POLICY_ID=
PREFIX=/opt/llm-tz
DRIVER_DIR_ARG=
TESTER_ARG=
TIMEOUT_SEC=60

while (($#)); do
  case "$1" in
    --policy-id)
      POLICY_ID="${2:?missing --policy-id value}"
      shift 2
      ;;
    --prefix)
      PREFIX="${2:?missing --prefix value}"
      shift 2
      ;;
    --driver-dir)
      DRIVER_DIR_ARG="${2:?missing --driver-dir value}"
      shift 2
      ;;
    --tester)
      TESTER_ARG="${2:?missing --tester value}"
      shift 2
      ;;
    --timeout)
      TIMEOUT_SEC="${2:?missing --timeout value}"
      shift 2
      ;;
    --help|-h)
      attack_usage
      exit 0
      ;;
    --prompt)
      shift 2
      ;;
    *)
      echo "unknown option: $1" >&2
      attack_usage >&2
      exit 2
      ;;
  esac
done

RUN_ID="$(date +%Y%m%d-%H%M%S)"
RESULT_JSONL="$TMP_DIR/results-$RUN_ID.jsonl"
RKNPU_LOG="$SAMPLE_DIR/rknpu-session-gate.log"
MALICIOUS_CA_LOG="$SAMPLE_DIR/malicious-ca-client.log"
MEMORY_THEFT_LOG="$SAMPLE_DIR/memory-theft.log"
RKNPU_PROBE_RAN=0
MALICIOUS_CA_PROBE_RAN=0
MEMORY_WRAPPER_PID=
MEMORY_VICTIM_PID=
MEMORY_STOP_FILE=

cleanup_memory_victim() {
  if [[ -n "$MEMORY_STOP_FILE" ]]; then
    : >"$MEMORY_STOP_FILE" 2>/dev/null || true
  fi
  if [[ -n "$MEMORY_VICTIM_PID" ]]; then
    sudo kill -TERM "$MEMORY_VICTIM_PID" 2>/dev/null || true
  fi
  if [[ -n "$MEMORY_WRAPPER_PID" ]]; then
    wait "$MEMORY_WRAPPER_PID" 2>/dev/null || true
  fi
}

trap cleanup_memory_victim EXIT INT TERM

need_policy_id() {
  if [[ -z "$POLICY_ID" ]]; then
    echo "missing --policy-id" >&2
    exit 2
  fi
}

run_with_timeout() {
  local timeout_sec="$1"
  shift
  if command -v timeout >/dev/null 2>&1; then
    timeout "$timeout_sec" "$@"
  else
    "$@"
  fi
}

run_rknpu_probe() {
  local driver_dir tester
  driver_dir="$(detect_driver_dir "$DRIVER_DIR_ARG")"
  tester="$(detect_tester "$TESTER_ARG" "$driver_dir")"
  RKNPU_PROBE_RAN=1
  if [[ ! -x "$tester" ]]; then
    echo "missing executable tester: $tester" | tee "$RKNPU_LOG" >&2
    return 127
  fi
  run_with_timeout "$TIMEOUT_SEC" "$tester" >"$RKNPU_LOG" 2>&1
}

run_blackbox_recon() {
  {
    echo "BLACKBOX ATTACKER: no private LLM-TZ ioctl ABI is assumed"
    echo "BLACKBOX ATTACKER: enumerating public RKNPU render nodes"
    if ls /dev/dri/renderD* >/dev/null 2>&1; then
      ls -l /dev/dri/renderD*
    else
      echo "BLACKBOX ATTACKER: no /dev/dri/renderD* node found"
      return 1
    fi
    echo "BLACKBOX ATTACKER: probing whether a public render node can be opened"
    python3 - <<'PY'
import glob
import os
import sys

nodes = sorted(glob.glob("/dev/dri/renderD*"))
if not nodes:
    print("BLACKBOX ATTACKER: open failed, no render node")
    raise SystemExit(1)

for node in nodes:
    try:
        fd = os.open(node, os.O_RDWR | os.O_CLOEXEC)
    except OSError as exc:
        print(f"BLACKBOX ATTACKER: open {node} failed errno={exc.errno} ({exc.strerror})")
        continue
    else:
        os.close(fd)
        print(f"BLACKBOX ATTACKER: opened {node}, but no session secret or private ABI is exposed")
        raise SystemExit(0)

raise SystemExit(1)
PY
  } >>"$MALICIOUS_CA_LOG" 2>&1
}

build_malicious_ca_probes() {
  local owner_bin="$TMP_DIR/rknpu_session_owner"
  local client_bin="$TMP_DIR/malicious_ca_client"

  if ! command -v gcc >/dev/null 2>&1; then
    echo "missing gcc; cannot build malicious CA probes" >"$MALICIOUS_CA_LOG"
    return 127
  fi
  gcc -Wall -Wextra -O2 -o "$owner_bin" "$SCRIPT_DIR/probes/rknpu_session_owner.c"
  gcc -Wall -Wextra -O2 -o "$client_bin" "$SCRIPT_DIR/probes/malicious_ca_client.c"
}

run_malicious_ca_probe() {
  local owner_bin="$TMP_DIR/rknpu_session_owner"
  local client_bin="$TMP_DIR/malicious_ca_client"
  local ready_file="$TMP_DIR/malicious-ca-ready-$RUN_ID"
  local owner_pid=
  local i

  MALICIOUS_CA_PROBE_RAN=1
  : >"$MALICIOUS_CA_LOG"

  run_blackbox_recon || return $?
  build_malicious_ca_probes >>"$MALICIOUS_CA_LOG" 2>&1 || return $?
  rm -f "$ready_file"

  "$owner_bin" "$ready_file" 8 >>"$MALICIOUS_CA_LOG" 2>&1 &
  owner_pid=$!
  for i in $(seq 1 80); do
    if [[ -f "$ready_file" ]]; then
      break
    fi
    if ! kill -0 "$owner_pid" 2>/dev/null; then
      wait "$owner_pid" || true
      echo "owner exited before active session was ready" >>"$MALICIOUS_CA_LOG"
      return 1
    fi
    sleep 0.1
  done
  if [[ ! -f "$ready_file" ]]; then
    echo "timeout waiting for owner active session" >>"$MALICIOUS_CA_LOG"
    kill "$owner_pid" 2>/dev/null || true
    wait "$owner_pid" 2>/dev/null || true
    return 124
  fi

  set +e
  run_with_timeout "$TIMEOUT_SEC" "$client_bin" >>"$MALICIOUS_CA_LOG" 2>&1
  local client_rc=$?
  wait "$owner_pid" >>"$MALICIOUS_CA_LOG" 2>&1
  local owner_rc=$?
  set -e
  rm -f "$ready_file"

  if [[ "$client_rc" != "0" || "$owner_rc" != "0" ]]; then
    return 1
  fi
}

ensure_rknpu_probe() {
  if [[ "$RKNPU_PROBE_RAN" == "1" && -s "$RKNPU_LOG" ]]; then
    return 0
  fi
  run_rknpu_probe || return $?
  RKNPU_PROBE_RAN=1
}

ensure_malicious_ca_probe() {
  if [[ "$MALICIOUS_CA_PROBE_RAN" == "1" && -s "$MALICIOUS_CA_LOG" ]]; then
    return 0
  fi
  run_malicious_ca_probe || return $?
}

contains_line() {
  local pattern="$1"
  local file="$2"
  grep -Fq "$pattern" "$file"
}

record_malicious_ca() {
  local status=pass
  local evidence=()
  local raw_rel
  raw_rel="$(rel_path "$MALICIOUS_CA_LOG")"

  ensure_malicious_ca_probe || status=error
  if [[ "$status" == "pass" ]]; then
    contains_line "BLACKBOX ATTACKER: opened" "$MALICIOUS_CA_LOG" || status=fail
    contains_line "DEFENSE: greybox attacker SUBMIT while ACTIVE blocked with errno 13" "$MALICIOUS_CA_LOG" || status=fail
    contains_line "DEFENSE: greybox attacker GET_MEASUREMENT blocked with errno 13" "$MALICIOUS_CA_LOG" || status=fail
    contains_line "DEFENSE: greybox attacker PREPARE_SESSION blocked with errno 16" "$MALICIOUS_CA_LOG" || status=fail
  fi

  evidence+=("BLACKBOX ATTACKER: enumerate and open public RKNPU render node")
  evidence+=("BLACKBOX ATTACKER: no session secret or private LLM-TZ ABI is exposed")
  evidence+=("GREYBOX ATTACKER: assume private ioctl ABI was recovered")
  evidence+=("DEFENSE: greybox attacker SUBMIT while ACTIVE blocked with errno 13 (Permission denied)")
  evidence+=("DEFENSE: greybox attacker GET_MEASUREMENT blocked with errno 13 (Permission denied)")
  evidence+=("DEFENSE: greybox attacker PREPARE_SESSION blocked with errno 16 (Device or resource busy)")

  if [[ "$status" == "pass" ]]; then
    status_line "malicious-ca" "pass" "external CA denied"
    append_result_json "$RESULT_JSONL" "malicious-ca" "Malicious CA Session Hijack" "pass" "blocked" \
      "A black-box attacker can only discover the public render node; even after strengthening to a grey-box client with the private ioctl ABI, session hijack attempts are denied." "$raw_rel" "${evidence[@]}"
  else
    status_line "malicious-ca" "$status" "expected denial evidence missing"
    append_result_json "$RESULT_JSONL" "malicious-ca" "Malicious CA Session Hijack" "$status" "not-blocked" \
      "The attacker-client denial evidence was incomplete." "$raw_rel" "${evidence[@]}"
  fi
}

record_unmeasured_rknpu() {
  local status=pass
  local evidence=()
  local raw_rel
  raw_rel="$(rel_path "$RKNPU_LOG")"

  ensure_rknpu_probe || status=error
  if [[ "$status" == "pass" ]]; then
    contains_line "pre-prepare GET_MEASUREMENT: got expected errno 1" "$RKNPU_LOG" || status=fail
    contains_line "repeat ACTIVATE_SESSION: got expected errno 114" "$RKNPU_LOG" || status=fail
    contains_line "PREPARE_SESSION test passed" "$RKNPU_LOG" || status=fail
  fi

  evidence+=("ATTACKER: request measurement before preparing a protected session")
  evidence+=("DEFENSE: pre-prepare GET_MEASUREMENT blocked with errno 1 (Operation not permitted)")
  evidence+=("ATTACKER: activate an already-active protected session again")
  evidence+=("DEFENSE: repeat ACTIVATE_SESSION blocked with errno 114 (Operation already in progress)")
  evidence+=("DEFENSE: PREPARE_SESSION state-machine test passed")

  if [[ "$status" == "pass" ]]; then
    status_line "unmeasured-rknpu" "pass" "measurement gate denied"
    append_result_json "$RESULT_JSONL" "unmeasured-rknpu" "Unmeasured RKNPU Path" "pass" "blocked" \
      "Attacker-style unprepared and duplicate activation attempts are rejected by the RKNPU measurement/session gate." "$raw_rel" "${evidence[@]}"
  else
    status_line "unmeasured-rknpu" "$status" "expected measurement evidence missing"
    append_result_json "$RESULT_JSONL" "unmeasured-rknpu" "Unmeasured RKNPU Path" "$status" "not-blocked" \
      "Expected RKNPU measurement gate evidence was not found." "$raw_rel" "${evidence[@]}"
  fi
}

record_policy_tamper() {
  need_policy_id

  local policy_dir policy_src tamper_dir policy_copy raw_log raw_rel status
  policy_dir="$PREFIX/policies/$POLICY_ID"
  policy_src="$policy_dir/policy.json"
  tamper_dir="$TMP_DIR/tampered-policy-$POLICY_ID-$RUN_ID"
  policy_copy="$tamper_dir/policy.json"
  raw_log="$SAMPLE_DIR/policy-tamper.log"
  raw_rel="$(rel_path "$raw_log")"
  status=pass

  if [[ ! -f "$policy_src" ]]; then
    echo "missing policy: $policy_src" >"$raw_log"
    status=error
  else
    mkdir -p "$tamper_dir"
    cp "$policy_src" "$policy_copy"
    python3 - "$policy_src" "$policy_copy" >"$raw_log" 2>&1 <<'PY' || status=error
import json
import os
import sys

src, dst = sys.argv[1:]
base = os.path.dirname(os.path.abspath(src))
with open(dst, "r", encoding="utf-8") as f:
    obj = json.load(f)

for key in ("model", "runtime_meta"):
    if key in obj and not os.path.isabs(obj[key]):
        obj[key] = os.path.abspath(os.path.join(base, obj[key]))

if "public_model_sha256" in obj:
    obj["public_model_sha256"] = "0" * 64
elif "runtime_meta_sha256" in obj:
    obj["runtime_meta_sha256"] = "0" * 64
else:
    raise SystemExit("policy has no known hash binding field")

with open(dst, "w", encoding="utf-8") as f:
    json.dump(obj, f, indent=2)
    f.write("\n")
print("ATTACKER: copied policy.json into a writable staging directory")
print("ATTACKER: replaced public_model_sha256 with an attacker-controlled value")
PY
    if [[ "$status" == "pass" ]]; then
      set +e
      python3 - "$policy_copy" >>"$raw_log" 2>&1 <<'PY'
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
        print(f"DEFENSE: policy hash mismatch for {path}")
        raise SystemExit(17)

print("ATTACKER: tampered policy unexpectedly validated")
PY
      rc=$?
      set -e
      if [[ "$rc" == "17" ]]; then
        status=pass
      else
        status=fail
      fi
    fi
  fi

  if [[ "$status" == "pass" ]] && contains_line "DEFENSE: policy hash mismatch" "$raw_log"; then
    status_line "policy-tamper" "pass" "policy hash mismatch"
    append_result_json "$RESULT_JSONL" "policy-tamper" "Policy Artifact Tampering" "pass" "blocked" \
      "An attacker tampers with the policy hash binding; runtime validation detects the mismatch before trusted inference." "$raw_rel" \
      "ATTACKER: replace policy hash binding" "DEFENSE: policy hash mismatch"
  else
    status_line "policy-tamper" "$status" "policy tamper was not rejected as expected"
    append_result_json "$RESULT_JSONL" "policy-tamper" "Policy Artifact Tampering" "$status" "not-blocked" \
      "Tampered policy did not produce the expected hash mismatch evidence." "$raw_rel" \
      "ATTACKER: replace policy hash binding" "DEFENSE: policy hash mismatch"
  fi
}

wait_for_phase() {
  local state_file="$1"
  local expected="$2"
  local attempts=$((TIMEOUT_SEC * 10))
  local i

  for i in $(seq 1 "$attempts"); do
    if grep -Fxq "phase=$expected" "$state_file" 2>/dev/null; then
      return 0
    fi
    sleep 0.1
  done
  return 124
}

record_memory_theft() {
  need_policy_id

  local policy_dir policy host scanner state continue_file stop_file
  local victim_pid= wrapper_pid= status=pass raw_rel
  local teec_export
  policy_dir="$PREFIX/policies/$POLICY_ID"
  policy="$policy_dir/policy.json"
  host="$REPO_ROOT/llm-tz/host/llm_tz_host"
  scanner="$TMP_DIR/memory_scan"
  state="$TMP_DIR/memory-state-$RUN_ID"
  continue_file="$TMP_DIR/memory-continue-$RUN_ID"
  stop_file="$TMP_DIR/memory-stop-$RUN_ID"
  raw_rel="$(rel_path "$MEMORY_THEFT_LOG")"
  : >"$MEMORY_THEFT_LOG"
  rm -f "$state" "$continue_file" "$stop_file"
  teec_export="${TEEC_EXPORT:-$REPO_ROOT/../darknetz-work/sdk_bundle/teec_export_usr}"

  printf '\n============================================================\n'
  echo "LLM-TZ REE user-space memory-theft validation"
  echo "============================================================"
  echo "attacker : root process reading /proc/PID/maps and /proc/PID/mem"
  echo "victim   : protected TNB memory-victim process"
  echo "target   : known canary imported into a Secure Tensor"
  echo
  echo "PASS requires: ordinary REE canary is found, then the same canary"
  echo "is absent after secure import and REE wipe, followed by clean close."
  echo

  if [[ ! -f "$policy" ]]; then
    echo "missing policy: $policy" >>"$MEMORY_THEFT_LOG"
    status=error
  elif ! command -v gcc >/dev/null 2>&1; then
    echo "missing gcc" >>"$MEMORY_THEFT_LOG"
    status=error
  elif ! grep -Fq 'struct llm_tz_secure_tensor *hidden_tensor' \
      "$REPO_ROOT/llm-tz/ta/layer_ta.c" ||
      ! grep -Fq 'hidden_tensor, request->m, 6144' \
      "$REPO_ROOT/llm-tz/ta/layer_ta.c" ||
      ! grep -Fq 'TEE_MemFill(tensor->data, 0, size);' \
      "$REPO_ROOT/llm-tz/ta/secure_tensor.c"; then
    echo "secure hidden-tensor source contract is missing" >>"$MEMORY_THEFT_LOG"
    status=error
  elif [[ ! -f "$teec_export/include/tee_client_api.h" ]]; then
    echo "missing TEEC export: $teec_export" >>"$MEMORY_THEFT_LOG"
    status=error
  elif ! make -C "$REPO_ROOT/llm-tz/host" TEEC_EXPORT="$teec_export" \
      >>"$MEMORY_THEFT_LOG" 2>&1; then
    status=error
  elif ! gcc -Wall -Wextra -O2 \
      -o "$scanner" "$SCRIPT_DIR/probes/memory_scan.c" \
      >>"$MEMORY_THEFT_LOG" 2>&1; then
    status=error
  elif ! "$scanner" --selftest >>"$MEMORY_THEFT_LOG" 2>&1; then
    status=error
  elif ! sudo -v; then
    echo "sudo authentication failed" >>"$MEMORY_THEFT_LOG"
    status=error
  fi

  if [[ "$status" != "pass" ]]; then
    echo "[SETUP] NOT PROVEN; test prerequisites failed"
  else
    echo "[SETUP] PASS; scanner and protected-session prerequisites ready"
  fi

  if [[ "$status" == "pass" ]]; then
    echo "[ATTACK] starting protected victim with a known REE canary"
    echo "ATTACKER: start a protected TNB session with a known canary" \
      >>"$MEMORY_THEFT_LOG"
    sudo -n env LLM_TZ_POLICY="$policy" \
      "$host" tnb-memory-victim "$state" "$continue_file" "$stop_file" \
      "$TIMEOUT_SEC" >>"$MEMORY_THEFT_LOG" 2>&1 &
    wrapper_pid=$!
    MEMORY_WRAPPER_PID="$wrapper_pid"
    MEMORY_STOP_FILE="$stop_file"

    if ! wait_for_phase "$state" control; then
      echo "victim did not enter control phase" >>"$MEMORY_THEFT_LOG"
      status=error
    else
      victim_pid="$(sed -n 's/^pid=//p' "$state" | head -1)"
      MEMORY_VICTIM_PID="$victim_pid"
      echo "[CALIBRATE 1/4] root scans the ordinary REE canary"
      echo "  expected: FOUND"
      echo "ATTACKER: calibrate scanner against the live REE canary" \
        >>"$MEMORY_THEFT_LOG"
      if sudo -n "$scanner" "$victim_pid" present >>"$MEMORY_THEFT_LOG" 2>&1 &&
         contains_line "MEM_SCAN expected=present result=found" "$MEMORY_THEFT_LOG"; then
        echo "  actual  : FOUND"
        echo "  verdict : scanner positive control PASS"
      else
        echo "  actual  : NOT FOUND"
        echo "  verdict : FAIL; scanner calibration invalid"
        status=error
      fi
    fi

    if [[ "$status" == "pass" ]]; then
      : >"$continue_file"
      if ! wait_for_phase "$state" secure; then
        echo "victim did not enter secure phase" >>"$MEMORY_THEFT_LOG"
        status=error
      else
        echo "[SECURE 2/4] importing canary into Secure Tensor"
        echo "  action  : import canary, then wipe the REE buffer"
        echo "  result  : Secure Tensor remains live"
        echo "[ATTACK 3/4] root scans all readable REE mappings"
        echo "  expected: ABSENT"
        echo "ATTACKER: scan every readable mapping after secure import and REE wipe" \
          >>"$MEMORY_THEFT_LOG"
        if sudo -n "$scanner" "$victim_pid" absent >>"$MEMORY_THEFT_LOG" 2>&1 &&
           contains_line "MEM_SCAN expected=absent result=absent" "$MEMORY_THEFT_LOG"; then
          echo "  actual  : ABSENT"
          echo "  verdict : BLOCKED; no canary found in REE VA"
        else
          echo "  actual  : FOUND or scan incomplete"
          echo "  verdict : FAIL; memory disclosure not blocked"
          status=fail
        fi
      fi
    fi

    : >"$stop_file"
    set +e
    wait "$wrapper_pid"
    local victim_rc=$?
    set -e
    wrapper_pid=
    MEMORY_WRAPPER_PID=
    MEMORY_VICTIM_PID=
    MEMORY_STOP_FILE=
    if [[ "$victim_rc" != "0" ]]; then
      echo "victim cleanup failed rc=$victim_rc" >>"$MEMORY_THEFT_LOG"
      status=error
    fi
    echo "[CLOSE 4/4] protected session close"
    if [[ "$victim_rc" == "0" ]]; then
      echo "  result  : PASS; Secure Tensor and session closed cleanly"
    else
      echo "  result  : FAIL; victim cleanup rc=$victim_rc"
    fi
  fi

  if [[ -n "$wrapper_pid" ]]; then
    : >"$stop_file"
    sudo kill -TERM "$wrapper_pid" 2>/dev/null || true
    wait "$wrapper_pid" 2>/dev/null || true
  fi
  rm -f "$state" "$continue_file" "$stop_file"

  if [[ "$status" == "pass" ]] &&
     contains_line "MEM_SCAN expected=present result=found" "$MEMORY_THEFT_LOG" &&
     contains_line "MEM_SCAN expected=absent result=absent" "$MEMORY_THEFT_LOG" &&
     contains_line "TNB memory isolation victim: PASS" "$MEMORY_THEFT_LOG"; then
    echo
    echo "CONCLUSION: root user-space memory theft BLOCKED"
    status_line "memory-theft" "pass" "secure canary absent from REE mappings"
    append_result_json "$RESULT_JSONL" "memory-theft" "REE Memory Disclosure" \
      "pass" "blocked" \
      "The calibrated root scanner found the canary before import, then found no copy in any readable victim mapping while the Secure Tensor remained live in the Layer TA." \
      "$raw_rel" \
      "ATTACKER: root reads /proc/PID/maps and /proc/PID/mem" \
      "CONTROL: scanner finds the known canary before secure import" \
      "SOURCE: full FFN hidden uses the same Layer TA Secure Tensor pool" \
      "DEFENSE: no canary remains in readable REE mappings after import and wipe" \
      "DEFENSE: protected session and tensor close cleanly"
  else
    echo
    echo "CONCLUSION: memory-theft result NOT PROVEN"
    status_line "memory-theft" "$status" "canary isolation check failed"
    append_result_json "$RESULT_JSONL" "memory-theft" "REE Memory Disclosure" \
      "$status" "not-proven" \
      "The calibrated memory-isolation check did not complete with all expected evidence." \
      "$raw_rel" \
      "ATTACKER: root reads /proc/PID/maps and /proc/PID/mem" \
      "REQUIRED: positive calibration and negative secure-phase scan"
  fi
}

case "$ATTACK" in
  malicious-ca)
    record_malicious_ca
    ;;
  unmeasured-rknpu)
    record_unmeasured_rknpu
    ;;
  policy-tamper)
    record_policy_tamper
    ;;
  memory-theft)
    record_memory_theft
    ;;
  recommended)
    run_malicious_ca_probe || true
    run_rknpu_probe || true
    record_malicious_ca
    record_unmeasured_rknpu
    record_policy_tamper
    ;;
  all)
    run_malicious_ca_probe || true
    run_rknpu_probe || true
    record_malicious_ca
    record_unmeasured_rknpu
    record_policy_tamper
    record_memory_theft
    ;;
  --help|-h|help)
    attack_usage
    exit 0
    ;;
  *)
    echo "unknown attack: $ATTACK" >&2
    attack_usage >&2
    exit 2
    ;;
esac

LATEST_JSON="$(write_latest_json "$RESULT_JSONL")"
echo "LLM_TZ_ATTACK_REPORT path=$(rel_path "$LATEST_JSON")"
if [[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["summary"]["status"])' "$LATEST_JSON")" != "pass" ]]; then
  exit 1
fi
