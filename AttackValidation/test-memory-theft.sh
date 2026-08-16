#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
POLICY_ID=""

usage() {
  cat >&2 <<'EOF'
Usage:
  AttackValidation/test-memory-theft.sh --policy-id POLICY_ID

This test models a root user-space attacker. It scans the protected victim
process through /proc/PID/maps and /proc/PID/mem after a known canary has been
imported into a Secure Tensor and wiped from the REE.
EOF
}

while (($#)); do
  case "$1" in
    --policy-id)
      POLICY_ID="${2:?missing --policy-id value}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown option: $1" >&2
      usage
      exit 2
      ;;
  esac
done

if [[ -z "$POLICY_ID" || ! "$POLICY_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "missing or invalid --policy-id" >&2
  usage
  exit 2
fi

set +e
"$SCRIPT_DIR/llm_tz_attack_demo.sh" memory-theft \
  --policy-id "$POLICY_ID"
rc=$?
set -e

echo
if [[ "$rc" == 0 ]]; then
  echo "LLM_TZ_MEMORY_THEFT result=pass verdict=blocked"
  echo "scope   : REE user-space virtual-memory disclosure"
  echo "not-tested: hostile kernel physical-memory access and NPU DMA hijack"
else
  echo "LLM_TZ_MEMORY_THEFT result=not-proven verdict=inspect-logs"
  echo "scope   : no security conclusion; the scan did not complete"
  echo "logs    : AttackValidation/reports/samples/memory-theft.log"
fi

exit "$rc"
