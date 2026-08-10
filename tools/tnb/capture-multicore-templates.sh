#!/bin/bash
set -Eeuo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
MATMUL="$ROOT/tools/tnb/matmul"
INSPECT="$ROOT/tools/tnb/inspect.py"
CAPTURE_PARAM=/sys/module/rknpu/parameters/capture_id
CAPTURE_DATA=/sys/kernel/debug/rknpu/task_capture
OUT=${1:-/tmp/tnb-multicore-captures}
M=${TNB_CAPTURE_M:-1}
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
if [[ ! "$M" =~ ^[0-9]+$ ]] || ((M < 1 || M > 32)); then
	echo "TNB_CAPTURE_M must be between 1 and 32" >&2
	exit 2
fi

if ((M == 1)); then
	tag=
	template_prefix=linear
else
	tag="m${M}-"
	template_prefix="linear_m${M}"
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
capture "${tag}up-2048-c0" --m "$M" --k 2048 --n 2048 --core 0
capture "${tag}up-2048-c0-shift" --m "$M" --k 2048 --n 2048 --core 0 --reserve 1048576
capture "${tag}up-2048-c1" --m "$M" --k 2048 --n 2048 --core 1
capture "${tag}up-2048-c2" --m "$M" --k 2048 --n 2048 --core 2

# Down: 2048 output channels split at the backend's 32-channel alignment.
capture "${tag}down-704-c0" --m "$M" --k 6144 --n 704 --core 0
capture "${tag}down-704-c0-shift" --m "$M" --k 6144 --n 704 --core 0 --reserve 1048576
capture "${tag}down-672-c1" --m "$M" --k 6144 --n 672 --core 1
capture "${tag}down-672-c1-shift" --m "$M" --k 6144 --n 672 --core 1 --reserve 1048576
capture "${tag}down-672-c2" --m "$M" --k 6144 --n 672 --core 2

python3 "$INSPECT" --verify-equivalent \
	"$OUT/${tag}up-2048-c0.bin" \
	"$OUT/${tag}up-2048-c1.bin" \
	"$OUT/${tag}up-2048-c2.bin"
python3 "$INSPECT" --verify-equivalent \
	"$OUT/${tag}down-672-c1.bin" \
	"$OUT/${tag}down-672-c2.bin"

python3 "$INSPECT" --emit-template \
	"$OUT/${tag}up-2048-c0.bin" \
	"$OUT/${tag}up-2048-c0-shift.bin" \
	"${template_prefix}_2048x2048" "$((M * 2048))" 4194304 \
	"$((M * 2048 * 4))" > \
	"$OUT/${template_prefix}_2048x2048.h"
python3 "$INSPECT" --emit-template \
	"$OUT/${tag}down-704-c0.bin" \
	"$OUT/${tag}down-704-c0-shift.bin" \
	"${template_prefix}_6144x704" "$((M * 6144))" 4325376 \
	"$((M * 704 * 4))" > \
	"$OUT/${template_prefix}_6144x704.h"
python3 "$INSPECT" --emit-template \
	"$OUT/${tag}down-672-c1.bin" \
	"$OUT/${tag}down-672-c1-shift.bin" \
	"${template_prefix}_6144x672" "$((M * 6144))" 4128768 \
	"$((M * 672 * 4))" > \
	"$OUT/${template_prefix}_6144x672.h"

chmod 0644 "$OUT"/*.h
sha256sum "$OUT"/*.bin "$OUT"/*.h | tee "$OUT/SHA256SUMS"
chmod 0644 "$OUT/SHA256SUMS"
echo "TNB MULTICORE TEMPLATE CAPTURE PASS: $OUT"
