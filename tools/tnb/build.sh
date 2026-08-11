#!/usr/bin/env bash
set -euo pipefail

repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
optee=${OPTEE_ROOT:-/home/radxa/file/tnb-host-optee}
out=${OPTEE_OUT:-$optee/out/arm-plat-rockchip-v22-pgt40-dynshm}

make -C "$optee" \
    O="$out" \
    PLATFORM=rockchip \
    PLATFORM_FLAVOR=rk3588 \
    CROSS_COMPILE64=aarch64-linux-gnu- \
    CFG_USER_TA_TARGETS=ta_arm64 \
    CFG_CORE_ARM64_PA_BITS=48 \
    CFG_CORE_DYN_SHM=y \
    CFG_CORE_RESERVED_SHM=y \
    CFG_TEE_RAM_VA_SIZE=8388608 \
    CFG_CORE_HEAP_SIZE=4194304 \
    CFG_PGT_CACHE_ENTRIES=40 \
    CFG_DRAM_BASE=0x00200000 \
    CFG_DRAM_SIZE=0xefe00000 \
    CFG_NSEC_DDR_1_BASE=0x100000000 \
    CFG_NSEC_DDR_1_SIZE=0x2fc000000 \
    CFG_NSEC_DDR_2_BASE=0x3fc500000 \
    CFG_NSEC_DDR_2_SIZE=0x03a00000 \
    CFG_NSEC_DDR_3_BASE=0x4f0000000 \
    CFG_NSEC_DDR_3_SIZE=0x10000000 \
    -j"${JOBS:-$(nproc)}"

tee_bin="$out/core/tee.bin"
test -f "$tee_bin"

for key in \
    CFG_CORE_ARM64_PA_BITS \
    CFG_CORE_DYN_SHM \
    CFG_CORE_RESERVED_SHM \
    CFG_TEE_RAM_VA_SIZE \
    CFG_CORE_HEAP_SIZE \
    CFG_PGT_CACHE_ENTRIES \
    CFG_DRAM_BASE CFG_DRAM_SIZE \
    CFG_NSEC_DDR_1_BASE CFG_NSEC_DDR_1_SIZE \
    CFG_NSEC_DDR_2_BASE CFG_NSEC_DDR_2_SIZE \
    CFG_NSEC_DDR_3_BASE CFG_NSEC_DDR_3_SIZE
do
    grep -nE "^${key}(=| )" "$out/conf.mk" "$out/include/generated/conf.h"
done

printf 'tee=%s\n' "$tee_bin"
sha256sum "$tee_bin"
