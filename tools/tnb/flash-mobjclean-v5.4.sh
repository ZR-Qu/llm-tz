#!/usr/bin/env bash
set -euo pipefail

device=${1:-/dev/mmcblk1}
image=/home/radxa/file/tnb-ffnslots-pgt40-dynshm-mobjclean-v5.4-region-20260809.bin
expected_current=41e38a45ea56544d35d72870940a93bdb23d24d09adbb287895639dfe8a838f9
expected_image=3aa1b502c34b135c84349210c395b50b144016cebff9c9f64c5c3b45057c07cd
stamp=$(date +%Y%m%d-%H%M%S)
backup=/home/radxa/file/tnb-pre-mobjclean-v5.4-${stamp}.bin
readback=/home/radxa/file/tnb-mobjclean-v5.4-readback-${stamp}.bin

if ((EUID != 0)); then
    echo "run as root: sudo $0 [device]" >&2
    exit 2
fi
if [[ ! -b "$device" ]]; then
    echo "not a block device: $device" >&2
    exit 2
fi
if [[ ! -f "$image" || $(stat -c %s "$image") != 8388608 ]]; then
    echo "invalid 8 MiB firmware region: $image" >&2
    exit 2
fi
if [[ $(sha256sum "$image" | cut -d' ' -f1) != "$expected_image" ]]; then
    echo "firmware region hash mismatch: $image" >&2
    exit 2
fi

dd if="$device" of="$backup" bs=512 skip=16384 count=16384 status=none
current_hash=$(sha256sum "$backup" | cut -d' ' -f1)
if [[ "$current_hash" != "$expected_current" ]]; then
    echo "live firmware baseline mismatch: got=$current_hash expected=$expected_current" >&2
    echo "backup retained at $backup" >&2
    exit 1
fi

dd if="$image" of="$device" bs=512 seek=16384 count=16384 \
    conv=fsync,notrunc status=none
dd if="$device" of="$readback" bs=512 skip=16384 count=16384 status=none
cmp "$image" "$readback"
readback_hash=$(sha256sum "$readback" | cut -d' ' -f1)
if [[ "$readback_hash" != "$expected_image" ]]; then
    echo "firmware readback hash mismatch: got=$readback_hash expected=$expected_image" >&2
    exit 1
fi

echo "firmware write verified"
echo "device=$device"
echo "backup=$backup sha256=$current_hash"
echo "readback=$readback sha256=$readback_hash"
echo "reboot was not performed"
