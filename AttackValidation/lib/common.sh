#!/usr/bin/env bash
set -euo pipefail

ATTACK_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$ATTACK_DIR/.." && pwd)"
REPORT_DIR="$ATTACK_DIR/reports"
SAMPLE_DIR="$REPORT_DIR/samples"
TMP_DIR="$ATTACK_DIR/tmp"

mkdir -p "$REPORT_DIR" "$SAMPLE_DIR" "$TMP_DIR"

attack_usage() {
  cat <<'EOF'
Usage:
  AttackValidation/llm_tz_attack_demo.sh malicious-ca [options]
  AttackValidation/llm_tz_attack_demo.sh unmeasured-rknpu [options]
  AttackValidation/llm_tz_attack_demo.sh policy-tamper --policy-id ID [options]
  AttackValidation/llm_tz_attack_demo.sh memory-theft --policy-id ID [options]
  AttackValidation/llm_tz_attack_demo.sh recommended --policy-id ID [options]
  AttackValidation/llm_tz_attack_demo.sh all --policy-id ID [options]

Options:
  --policy-id ID       Policy id under /opt/llm-tz/policies.
  --prefix PATH        Runtime prefix. Default: /opt/llm-tz.
  --driver-dir PATH    driver-npu directory. Default: repo driver-npu if present.
  --tester PATH        rknpu_llmtz_prepare_test path.
  --timeout SEC        Command timeout. Default: 60.
  -h, --help           Show this help.

Examples:
  AttackValidation/llm_tz_attack_demo.sh recommended --policy-id qwen3-1.7b-v2.13-eval
  AttackValidation/llm_tz_attack_demo.sh policy-tamper --policy-id qwen3-4b-act3
EOF
}

json_escape() {
  python3 -c 'import json,sys; print(json.dumps(sys.stdin.read())[1:-1])'
}

rel_path() {
  local path="$1"
  python3 - "$REPO_ROOT" "$path" <<'PY'
import os
import sys

root = os.path.abspath(sys.argv[1])
path = os.path.abspath(sys.argv[2])
try:
    print(os.path.relpath(path, root))
except ValueError:
    print(path)
PY
}

status_line() {
  local name="$1"
  local status="$2"
  local evidence="$3"
  printf 'LLM_TZ_ATTACK name=%s status=%s evidence="%s"\n' \
    "$name" "$status" "$evidence"
}

detect_driver_dir() {
  local explicit="${1:-}"
  local candidate
  if [[ -n "$explicit" ]]; then
    printf '%s\n' "$explicit"
    return
  fi
  for candidate in \
    "$REPO_ROOT/driver-npu" \
    "$REPO_ROOT/../driver-npu" \
    "$HOME/driver-npu" \
    "/home/radxa/file/driver-npu" \
    "/home/radxa/driver-npu"; do
    if [[ -x "$candidate/build-tools/rknpu_llmtz_prepare_test" ]]; then
      printf '%s\n' "$candidate"
      return
    fi
  done
  for candidate in \
    "$REPO_ROOT/driver-npu" \
    "$REPO_ROOT/../driver-npu" \
    "$HOME/driver-npu" \
    "/home/radxa/file/driver-npu" \
    "/home/radxa/driver-npu"; do
    if [[ -d "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return
    fi
  done
  printf '%s\n' "$REPO_ROOT/driver-npu"
}

detect_tester() {
  local explicit="${1:-}"
  local driver_dir="$2"
  local candidate
  if [[ -n "$explicit" ]]; then
    printf '%s\n' "$explicit"
    return
  fi
  for candidate in \
    "$driver_dir/build-tools/rknpu_llmtz_prepare_test" \
    "$REPO_ROOT/driver-npu/build-tools/rknpu_llmtz_prepare_test" \
    "$REPO_ROOT/../driver-npu/build-tools/rknpu_llmtz_prepare_test" \
    "$HOME/driver-npu/build-tools/rknpu_llmtz_prepare_test" \
    "/home/radxa/file/driver-npu/build-tools/rknpu_llmtz_prepare_test" \
    "/home/radxa/driver-npu/build-tools/rknpu_llmtz_prepare_test"; do
    if [[ -x "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return
    fi
  done
  printf '%s\n' "$driver_dir/build-tools/rknpu_llmtz_prepare_test"
}

write_latest_json() {
  local result_jsonl="$1"
  python3 - "$result_jsonl" "$REPORT_DIR/latest.json" <<'PY'
import datetime
import json
import pathlib
import sys

src = pathlib.Path(sys.argv[1])
dst = pathlib.Path(sys.argv[2])
results = []
if src.exists():
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))

passed = sum(1 for item in results if item.get("status") == "pass")
total = len(results)
status = "pass" if total and passed == total else "fail"
message = "all blocked as expected" if status == "pass" else "some checks failed"
obj = {
    "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "summary": {
        "status": status,
        "passed": passed,
        "total": total,
        "message": message,
    },
    "results": results,
}
dst.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(str(dst))
PY
}

append_result_json() {
  local result_jsonl="$1"
  local name="$2"
  local title="$3"
  local status="$4"
  local verdict="$5"
  local summary="$6"
  local raw_log_path="$7"
  shift 7
  python3 - "$result_jsonl" "$name" "$title" "$status" "$verdict" "$summary" "$raw_log_path" "$@" <<'PY'
import json
import pathlib
import sys

result_jsonl, name, title, status, verdict, summary, raw_log_path, *evidence = sys.argv[1:]
stages = {
    "malicious-ca": ["Black-box Recon", "Owner Session", "Grey-box Client", "Permission Denied"],
    "unmeasured-rknpu": ["Unmeasured Request", "RKNPU Measurement Gate", "TEE Policy Check", "Refused"],
    "policy-tamper": ["Tampered Policy", "Hash Binding", "Runtime Verification", "Refused"],
    "memory-theft": ["Scanner Calibration", "Secure Import", "REE Memory Scan", "Session Close"],
}.get(name, [])
obj = {
    "name": name,
    "title": title,
    "status": status,
    "verdict": verdict,
    "summary": summary,
    "stages": stages,
    "evidence": evidence,
    "raw_log_path": raw_log_path,
}
with pathlib.Path(result_jsonl).open("a", encoding="utf-8") as f:
    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
PY
}
