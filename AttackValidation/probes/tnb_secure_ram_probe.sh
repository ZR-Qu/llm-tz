#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODULE="$SCRIPT_DIR/tnb_secure_ram_probe.ko"
SECURE_PA=""
SECURE_SIZE="4096"
PATTERN=""
KDIR="${KDIR:-/lib/modules/$(uname -r)/build}"
RUN_ID="llm-tz-$(date +%s)-$$"
ATTEMPT="all"

usage() {
  cat >&2 <<'EOF'
Usage:
  AttackValidation/probes/tnb_secure_ram_probe.sh \
    --secure-pa PA --secure-size BYTES --pattern HEX64 \
    [--attempt all|direct-read|direct-write|ioremap-read|ioremap-write]

The wrapper builds and loads the test-only kernel module, then prints the
module's serial-visible dmesg records. It must be run on the target board.
EOF
}

while (($#)); do
  case "$1" in
    --secure-pa) SECURE_PA="${2:?missing --secure-pa value}"; shift 2 ;;
    --secure-size) SECURE_SIZE="${2:?missing --secure-size value}"; shift 2 ;;
    --pattern) PATTERN="${2:?missing --pattern value}"; shift 2 ;;
    --attempt) ATTEMPT="${2:?missing --attempt value}"; shift 2 ;;
    --module) MODULE="${2:?missing --module value}"; shift 2 ;;
    --kdir) KDIR="${2:?missing --kdir value}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ ! "$SECURE_PA" =~ ^(0x)?[0-9a-fA-F]+$ ||
      ! "$SECURE_SIZE" =~ ^[1-9][0-9]*$ ||
      ! "$PATTERN" =~ ^[0-9a-fA-F]{64}$ ||
      ! "$ATTEMPT" =~ ^(all|direct-read|direct-write|ioremap-read|ioremap-write)$ ]]; then
  echo "invalid probe arguments" >&2
  usage
  exit 2
fi

if [[ ! -f "$MODULE" || "$SCRIPT_DIR/tnb_secure_ram_probe.c" -nt "$MODULE" ]]; then
  make -C "$SCRIPT_DIR" KDIR="$KDIR" >/dev/null
fi

sudo -v
cleanup() {
  sudo -n rmmod tnb_secure_ram_probe 2>/dev/null || true
}
trap cleanup EXIT

if ! sudo -n insmod "$MODULE" \
    "secure_pa=$SECURE_PA" "secure_size=$SECURE_SIZE" \
    "pattern_hex=$PATTERN" "run_id=$RUN_ID" "attempt=$ATTEMPT"; then
  echo "LLM_TZ_DRIVER_LOG source=kernel-ring-buffer run=$RUN_ID"
  sudo -n dmesg | grep "run=$RUN_ID" || true
  echo "LLM_TZ_DRIVER_TEST run=$RUN_ID name=probe mapping=failed access=not-run reason=insmod-failed"
  exit 3
fi

sleep 1
echo "LLM_TZ_DRIVER_LOG source=kernel-ring-buffer run=$RUN_ID"
sudo -n dmesg | grep "run=$RUN_ID" || true
