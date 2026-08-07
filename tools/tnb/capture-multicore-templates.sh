#!/bin/bash
set -Eeuo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
MATMUL="$ROOT/tools/tnb/matmul"
INSPECT="$ROOT/tools/tnb/inspect.py"
CAPTURE_PARAM=/sys/module/rknpu/parameters/capture_id
CAPTURE_DATA=/sys/kernel/debug/rknpu/task_capture
OUT=${1:-/tmp/tnb-multicore-captures}
capture_id=$(date +%s)

if (( EUID != 0 )); then
	echo "run this script with sudo" >&2
	exit 1
fi
if [[ ! -x "$MATMUL" || ! -r "$INSPECT" ]]; then
	echo "missing capture tools under $ROOT/tools/tnb" >&2
	exit 1
fi
if [[ ! -w "$CAPTURE_PARAM" || ! -r "$CAPTURE_DATA" ]]; then
	echo "loaded rknpu module does not expose task capture" >&2
	exit 1
fi

install -d -m 0755 "$OUT"

capture()
{
	local name=$1
	shift

	printf '%u\n' "$capture_id" > "$CAPTURE_PARAM"
	"$MATMUL" "$@"
	cp "$CAPTURE_DATA" "$OUT/$name.bin"
	test -s "$OUT/$name.bin"
	chmod 0644 "$OUT/$name.bin"
	capture_id=$((capture_id + 1))
}

# Gate/up: 6144 output channels split equally across three cores.
capture up-2048-c0 --k 2048 --n 2048 --core 0
capture up-2048-c0-shift --k 2048 --n 2048 --core 0 --reserve 1048576
capture up-2048-c1 --k 2048 --n 2048 --core 1
capture up-2048-c2 --k 2048 --n 2048 --core 2

# Down: 2048 output channels split at the backend's 32-channel alignment.
capture down-704-c0 --k 6144 --n 704 --core 0
capture down-704-c0-shift --k 6144 --n 704 --core 0 --reserve 1048576
capture down-672-c1 --k 6144 --n 672 --core 1
capture down-672-c1-shift --k 6144 --n 672 --core 1 --reserve 1048576
capture down-672-c2 --k 6144 --n 672 --core 2

python3 "$INSPECT" --verify-equivalent \
	"$OUT/up-2048-c0.bin" \
	"$OUT/up-2048-c1.bin" \
	"$OUT/up-2048-c2.bin"
python3 "$INSPECT" --verify-equivalent \
	"$OUT/down-672-c1.bin" \
	"$OUT/down-672-c2.bin"

python3 "$INSPECT" --emit-template \
	"$OUT/up-2048-c0.bin" \
	"$OUT/up-2048-c0-shift.bin" \
	linear_2048x2048 2048 4194304 8192 > \
	"$OUT/linear_2048x2048.h"
python3 "$INSPECT" --emit-template \
	"$OUT/down-704-c0.bin" \
	"$OUT/down-704-c0-shift.bin" \
	linear_6144x704 6144 4325376 2816 > \
	"$OUT/linear_6144x704.h"
python3 "$INSPECT" --emit-template \
	"$OUT/down-672-c1.bin" \
	"$OUT/down-672-c1-shift.bin" \
	linear_6144x672 6144 4128768 2688 > \
	"$OUT/linear_6144x672.h"

chmod 0644 "$OUT"/*.h
sha256sum "$OUT"/*.bin "$OUT"/*.h | tee "$OUT/SHA256SUMS"
chmod 0644 "$OUT/SHA256SUMS"
echo "TNB MULTICORE TEMPLATE CAPTURE PASS: $OUT"
