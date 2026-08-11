#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkimage=${MKIMAGE:-$(command -v mkimage || true)}
dumpimage=${DUMPIMAGE:-$(command -v dumpimage || true)}
output=${OUTPUT:-$root/u-boot-tnb.itb}
tee_image=${TEE_IMAGE:-}
baseline_fit=${BASELINE_FIT:-}
work=$(mktemp -d "${TMPDIR:-/tmp}/tnb-fit.XXXXXX")

cleanup()
{
	rm -rf "$work"
}

trap cleanup EXIT HUP INT TERM

test -n "$mkimage" && test -x "$mkimage"
test -n "$dumpimage" && test -x "$dumpimage"
test -n "$tee_image"
test -f "$tee_image"
test -f "$root/tnb.its"
test "$output" != "$baseline_fit"

mkdir -p "$work/base" "$work/readback"
cp "$root/tnb.its" "$work/tnb.its"

if [ -n "$baseline_fit" ]; then
	test -f "$baseline_fit"
	"$dumpimage" -T flat_dt -p 0 -o "$work/base/u-boot.bin" "$baseline_fit"
	"$dumpimage" -T flat_dt -p 1 -o "$work/base/atf-1.bin" "$baseline_fit"
	"$dumpimage" -T flat_dt -p 2 -o "$work/base/atf-2.bin" "$baseline_fit"
	"$dumpimage" -T flat_dt -p 4 -o "$work/base/fdt.bin" "$baseline_fit"
else
	printf '%s  %s\n' \
		'd00b5093f6fe883161cd416965ca65574b25dbb74fa64f4fe50bf5983c1ca593' "$root/base/u-boot.bin" \
		'6f66aa156c979e778d98c9221f967f15197478fbaac876ea277d078dacfa74db' "$root/base/atf-1.bin" \
		'20d7ba5854c06cb364d8b6e6cb7cefc091f1566356df711ca26b33c51b8cea29' "$root/base/atf-2.bin" \
		'd889be9625754d06c24aa91207adc98bd9b6b15d7c26ceb38d8e4314c9d653b8' "$root/base/fdt.bin" |
		sha256sum --check --status
	cp "$root/base/u-boot.bin" "$work/base/u-boot.bin"
	cp "$root/base/atf-1.bin" "$work/base/atf-1.bin"
	cp "$root/base/atf-2.bin" "$work/base/atf-2.bin"
	cp "$root/base/fdt.bin" "$work/base/fdt.bin"
fi

magic=$(od -An -tx1 -N4 "$tee_image" | tr -d ' \n')
version=$(od -An -tu1 -j4 -N1 "$tee_image" | tr -d ' \n')
arch=$(od -An -tu1 -j5 -N1 "$tee_image" | tr -d ' \n')
payload_size=$(od -An -tu4 -j8 -N4 "$tee_image" | tr -d ' \n')
load_address=$(od -An -tu4 -j16 -N4 "$tee_image" | tr -d ' \n')
image_size=$(wc -c < "$tee_image" | tr -d ' ')

test "$magic" = 4f505445
test "$version" = 1
test "$arch" = 1
test "$load_address" = 805306368
test "$image_size" -eq $((payload_size + 28))

dd if="$tee_image" of="$work/tee-payload.bin" bs=1 skip=28 status=none
test "$(wc -c < "$work/tee-payload.bin" | tr -d ' ')" -eq "$payload_size"

(cd "$work" && "$mkimage" -E -B 0x8 -f tnb.its output.itb)
test "$(wc -c < "$work/output.itb" | tr -d ' ')" -le 8388608

"$dumpimage" -T flat_dt -l "$work/output.itb"
"$dumpimage" -T flat_dt -p 0 -o "$work/readback/u-boot.bin" "$work/output.itb"
"$dumpimage" -T flat_dt -p 1 -o "$work/readback/atf-1.bin" "$work/output.itb"
"$dumpimage" -T flat_dt -p 2 -o "$work/readback/atf-2.bin" "$work/output.itb"
"$dumpimage" -T flat_dt -p 3 -o "$work/readback/tee-payload.bin" "$work/output.itb"
"$dumpimage" -T flat_dt -p 4 -o "$work/readback/fdt.bin" "$work/output.itb"

cmp "$work/base/u-boot.bin" "$work/readback/u-boot.bin"
cmp "$work/base/atf-1.bin" "$work/readback/atf-1.bin"
cmp "$work/base/atf-2.bin" "$work/readback/atf-2.bin"
cmp "$work/base/fdt.bin" "$work/readback/fdt.bin"
cmp "$work/tee-payload.bin" "$work/readback/tee-payload.bin"

cp "$work/output.itb" "$output"
