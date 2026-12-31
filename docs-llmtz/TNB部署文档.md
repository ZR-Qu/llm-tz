# TNB 部署文档

测试板为 ROCK 5B Plus，配备 RK3588 和 16 GB 内存。刷写前核对目标板的 FDT、OP-TEE 内存布局和固件区域

```text
TNB PTA 源码 → tee.bin → FIT 镜像 → 8 MiB 固件区域 → 目标板 eMMC
```

TNB PTA 随 OP-TEE 固件部署。Layer TA 需单独安装。TNB User TA 用于兼容和诊断，推理时无需安装

## 1. 准备源码和工具

```bash
export RK_LLAMA_DIR="<rk-llama.cpp-dir>"
export OPTEE_DIR="$RK_LLAMA_DIR/platform/optee_os"
export WORK_DIR="<tnb-build-work-dir>"
export OPTEE_OUT="$OPTEE_DIR/out/p3"

mkdir -p "$WORK_DIR"
```

安装构建和 FIT 工具

```bash
sudo apt-get install build-essential gcc-aarch64-linux-gnu device-tree-compiler u-boot-tools
```

```bash
git -C "$RK_LLAMA_DIR" submodule update --init --recursive -- platform/optee_os
test -f "$OPTEE_DIR/Makefile"
```

使用其他 OP-TEE 源码时，将 OPTEE_DIR 设为对应目录。子模块版本管理见[平台源码说明](../platform/README.md)

## 2. 构建 TNB OP-TEE 和 Layer TA

```bash
OPTEE_ROOT="$OPTEE_DIR" \
OPTEE_OUT="$OPTEE_OUT" \
bash "$RK_LLAMA_DIR/tools/tnb/build.sh"
```

Layer TA 要求 TNB PTA 的 ABI 版本为 48。构建时核对内存和页表配置

| 配置 | 配置值 | 单位 |
| --- | ---: | --- |
| CFG_TEE_RAM_VA_SIZE | 33554432 | 字节 |
| CFG_CORE_HEAP_SIZE | 16777216 | 字节 |
| CFG_PGT_CACHE_ENTRIES | 128 | 项 |

```bash
export TEE_IMAGE="$OPTEE_OUT/core/tee.bin"

test -f "$TEE_IMAGE"
stat -c '%n size=%s' "$TEE_IMAGE"
sha256sum "$TEE_IMAGE"
```

使用本次 OP-TEE 构建导出的 TA 开发包编译 Layer TA

```bash
make -C "$RK_LLAMA_DIR/llm-tz/ta" \
  TA_DEV_KIT_DIR="$OPTEE_OUT/export-ta_arm64"
```

编译后的 Layer TA 文件路径

```text
<rk-llama.cpp-dir>/llm-tz/ta/8aaaf200-2450-4d0e-8f0b-2b55566d1101.ta
```

## 3. 确认目标固件区域

写错块设备或起始扇区会导致设备无法启动。必须根据目标板的实际启动布局确认参数

ROCK 5B Plus 的固件区域

| 参数 | 测试板配置 |
| --- | ---: |
| 块设备 | /dev/mmcblk1 |
| 扇区大小 | 512 字节 |
| 起始扇区 | 16384 |
| 扇区数 | 16384 |
| 区域大小 | 8 MiB |

按目标板的实际布局设置块设备和扇区范围

```bash
export BOOT_DEVICE="<boot-block-device>"
export REGION_START_SECTOR="<start-sector>"
export REGION_SECTOR_COUNT="<sector-count>"
```

核对设备和扇区大小

```bash
lsblk -o NAME,PATH,TYPE,SIZE,START,MOUNTPOINTS "$BOOT_DEVICE"
sudo fdisk -l "$BOOT_DEVICE"
sudo blockdev --getss "$BOOT_DEVICE"
```

确认设备、扇区大小、起始扇区和区域长度后，核对内核实际使用的 DTB 与 OP-TEE 构建配置

| RK3588 默认配置 | 起始地址 | 容量 / MiB |
| --- | --- | ---: |
| 安全内存 | 0x30000000 | 64 |
| 静态共享内存 | 0x34000000 | 4 |

从本次构建生成的 conf.mk 中读取实际地址和容量

```bash
grep -E '^CFG_(TZDRAM_START|TZDRAM_SIZE|SHMEM_START|SHMEM_SIZE)(=|[[:space:]])' "$OPTEE_OUT/conf.mk"
```

根据目标板的启动配置确认实际使用的内核 DTB，再检查其中的 reserved-memory。将 TARGET_DTB 设为该文件的路径

```bash
export TARGET_DTB="<target-kernel-dtb>"
dtc -I dtb -O dts -o "$WORK_DIR/target.dts" "$TARGET_DTB"
less "$WORK_DIR/target.dts"
```

DTB 的预留范围须覆盖安全内存，并与共享内存配置和其他内存区域相容。引导程序若会修改 FDT，还须核对传给内核的最终预留范围。范围不匹配或无法确认时，停止写入，先修正启动配置

## 4. 备份当前固件区域

备份目标板上完整的 8 MiB 固件区域，保留现有的 U-Boot、TF-A 和 FDT

```bash
export BASELINE_REGION="$WORK_DIR/firmware-region-before.bin"

sudo dd \
  if="$BOOT_DEVICE" \
  of="$BASELINE_REGION" \
  bs=512 \
  skip="$REGION_START_SECTOR" \
  count="$REGION_SECTOR_COUNT" \
  iflag=fullblock \
  status=progress

test "$(stat -c '%s' "$BASELINE_REGION")" -eq 8388608
sha256sum "$BASELINE_REGION"
```

记录备份的 SHA-256 校验和，并将备份复制到设备外保存。没有可恢复的备份时，不要写入固件区域

## 5. 生成 FIT 和 8 MiB 固件镜像

使用当前设备备份中的 U-Boot、TF-A 和 FDT，只替换 OP-TEE 载荷

```bash
export FIT_IMAGE="$WORK_DIR/u-boot-tnb.itb"

TEE_IMAGE="$TEE_IMAGE" \
BASELINE_FIT="$BASELINE_REGION" \
OUTPUT="$FIT_IMAGE" \
"$RK_LLAMA_DIR"/platform/tnb-firmware/pack.sh
```

生成完整的 8 MiB 固件区域

```bash
export REGION_IMAGE="$WORK_DIR/firmware-region-tnb.bin"

cp "$BASELINE_REGION" "$REGION_IMAGE"
dd if="$FIT_IMAGE" of="$REGION_IMAGE" bs=4M conv=notrunc status=progress

test "$(stat -c '%s' "$REGION_IMAGE")" -eq 8388608
FIT_SIZE="$(stat -c '%s' "$FIT_IMAGE")"
cmp -n "$FIT_SIZE" "$FIT_IMAGE" "$REGION_IMAGE"
cmp -i "$FIT_SIZE:$FIT_SIZE" "$REGION_IMAGE" "$BASELINE_REGION"
sha256sum "$FIT_IMAGE" "$REGION_IMAGE"
```

保留 conv=notrunc 参数，避免截断 FIT 镜像之后的固件内容

## 6. 写入并读回校验

写入前再次确认目标设备、区域和镜像

```bash
printf 'device=%s start=%s count=%s image=%s\n' \
  "$BOOT_DEVICE" "$REGION_START_SECTOR" "$REGION_SECTOR_COUNT" "$REGION_IMAGE"
```

确认无误后写入

```bash
sudo dd \
  if="$REGION_IMAGE" \
  of="$BOOT_DEVICE" \
  bs=512 \
  seek="$REGION_START_SECTOR" \
  count="$REGION_SECTOR_COUNT" \
  conv=notrunc,fsync \
  status=progress
```

立即读回并比较

```bash
export READBACK_IMAGE="$WORK_DIR/firmware-region-readback.bin"

sudo dd \
  if="$BOOT_DEVICE" \
  of="$READBACK_IMAGE" \
  bs=512 \
  skip="$REGION_START_SECTOR" \
  count="$REGION_SECTOR_COUNT" \
  iflag=fullblock \
  status=progress

cmp "$REGION_IMAGE" "$READBACK_IMAGE"
sha256sum "$REGION_IMAGE" "$READBACK_IMAGE"
```

只有 cmp 比较成功后才能重启

## 7. 安装 Layer TA 并重启

使用本次 TNB OP-TEE 构建生成的 Layer TA

```bash
sudo install -m 0644 \
  "$RK_LLAMA_DIR/llm-tz/ta/8aaaf200-2450-4d0e-8f0b-2b55566d1101.ta" \
  /lib/optee_armtz/

sudo reboot
```

## 8. 验证 TNB 推理

启动后检查 OP-TEE 和 RKNPU 日志

```bash
uname -a
dmesg | grep -Ei 'optee|rknpu|tnb'
```

完成 [RKNPU 驱动部署](./RKNPU驱动部署文档.md)并导入模型策略后，使用 Qwen3-1.7B、4B 或 8B 对应的策略 ID 运行推理

```bash
"$RK_LLAMA_DIR"/tools/llm_tz_run.sh \
  --policy-id "<policy-id>" \
  --mode tee-tnb \
  --prompt hello \
  --fit off \
  --no-kv-offload \
  -n 16
```

日志应出现 TNB FFN path active，且推理正常结束。需要逐层统计耗时时，可设置 LLM_TZ_TNB_LAYER_PROFILE=1。TNB 发生硬件超时并进入 LOCKED 状态后，通常需要重启。此时不要继续运行探针或命令捕获程序

## 9. 可选诊断组件

只有需要运行 tnb-caps 时，才构建并安装 TNB User TA

```bash
make -C "$RK_LLAMA_DIR/llm-tz/tnb/ta" \
  TA_DEV_KIT_DIR="$OPTEE_OUT/export-ta_arm64"

sudo install -m 0644 \
  "$RK_LLAMA_DIR/llm-tz/tnb/ta/96d83ee6-5ca4-427e-b3ea-90a785d2e8a3.ta" \
  /lib/optee_armtz/

"$RK_LLAMA_DIR/llm-tz/host/llm_tz_host" tnb-caps
```

## 10. 恢复原固件

新固件无法启动时，通过可启动的恢复系统访问目标 eMMC，将 BASELINE_REGION 写回原区域。恢复前须重新确认块设备、起始扇区和扇区数，并核对设备外备份的 SHA-256 校验和

```bash
sudo dd \
  if="$BASELINE_REGION" \
  of="$BOOT_DEVICE" \
  bs=512 \
  seek="$REGION_START_SECTOR" \
  count="$REGION_SECTOR_COUNT" \
  conv=notrunc,fsync \
  status=progress
```
