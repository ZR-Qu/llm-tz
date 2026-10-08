# TNB部署文档

> **当前开发状态（2026-09-27）**：本分支的 TNB 已切换到 P0 参数化 GEMM 实验：命令由 OP-TEE Core 的 TNB PTA 生成，旧的模板推理 ABI 已删除。本文后续安装步骤仍描述旧模板式部署，不能用于构建、安装或刷写当前 P0 源码；平台补丁也尚未更新。当前只完成源码和组件构建，没有在板上安装或运行新路径。完成板上交叉组合验证、更新补丁和部署步骤前，不要按本文后续命令部署当前分支。

本文其余步骤保留旧模板式 TNB 在 RK3588 Rock 5B Plus 16GB 上的部署记录，仅用于理解旧版流程。

当前固件输入和内存布局只在该配置上完成验证，非通用RK3588固件

其他设备必须重新确认FDT、OP-TEE内存布局和固件区域，不能直接刷写

TNB的部署产物关系如下：

```text
TNB PTA源码 → tee.bin → FIT镜像 → 8MiB固件区域 → 目标板eMMC
```

旧版推理路径为`Layer TA→tnb_core_client→TNB PTA`

TNB PTA随OP-TEE固件部署，作为TEE侧微驱动，Layer TA需单独安装

TNB User TA仅用于兼容和诊断，不是TNB推理必需组件

## 1. 准备源码和工具

设置目录：

```bash
export RK_LLAMA_DIR="<rk-llama.cpp-dir>"
export OPTEE_DIR="<optee-os-dir>"
export WORK_DIR="<tnb-build-work-dir>"
export OPTEE_OUT="$OPTEE_DIR/out/arm-plat-rockchip-v22-pgt40-dynshm"

mkdir -p "$WORK_DIR"
```

安装构建和FIT工具：

```bash
sudo apt-get install build-essential gcc-aarch64-linux-gnu device-tree-compiler u-boot-tools
```

从上游基线获取OP-TEE并应用TNB补丁：

```bash
git clone https://github.com/OP-TEE/optee_os.git "$OPTEE_DIR"
git -C "$OPTEE_DIR" checkout 336dabcbd5a730227c584d4e7c1eb8eb34c49763
git -C "$OPTEE_DIR" am "$RK_LLAMA_DIR"/platform/patches/optee-os/*.patch
```

补丁基线和目录用途见[`platform/README.md`](../platform/README.md)

## 2. 构建TNB OP-TEE和Layer TA

构建包含TNB PTA的OP-TEE Core：

```bash
OPTEE_ROOT="$OPTEE_DIR" \
OPTEE_OUT="$OPTEE_OUT" \
"$RK_LLAMA_DIR"/tools/tnb/build.sh
```

检查输出：

```bash
export TEE_IMAGE="$OPTEE_OUT/core/tee.bin"

test -f "$TEE_IMAGE"
stat -c '%n size=%s' "$TEE_IMAGE"
sha256sum "$TEE_IMAGE"
```

使用同一次OP-TEE构建生成的TA开发包构建Layer TA：

```bash
make -C "$RK_LLAMA_DIR/llm-tz/ta" \
  TA_DEV_KIT_DIR="$OPTEE_OUT/export-ta_arm64"
```

Layer TA输出为：

```text
<rk-llama.cpp-dir>/llm-tz/ta/8aaaf200-2450-4d0e-8f0b-2b55566d1101.ta
```

## 3. 确认目标固件区域

写错块设备或起始扇区会导致设备无法启动。必须根据目标板实际启动布局确认参数

当前Rock 5B Plus 16GB测试板的真实记录为：

```text
块设备：/dev/mmcblk1
扇区大小：512字节
起始扇区：16384
扇区数：16384
区域大小：8MiB
```

设置目标参数。以下变量必须替换为目标板确认后的值：

```bash
export BOOT_DEVICE="<boot-block-device>"
export REGION_START_SECTOR="<start-sector>"
export REGION_SECTOR_COUNT="<sector-count>"
```

检查设备和扇区大小：

```bash
lsblk -o NAME,PATH,TYPE,SIZE,START,MOUNTPOINTS "$BOOT_DEVICE"
sudo fdisk -l "$BOOT_DEVICE"
sudo blockdev --getss "$BOOT_DEVICE"
```

当前测试板应得到512字节扇区。只有在设备、起始扇区和区域长度均已确认后才能继续

## 4. 备份当前固件区域

默认使用目标板当前8MiB区域作为baseline，以保留现有U-Boot、TF-A和FDT：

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

将该备份复制到设备外保存。没有可恢复备份时不要写入固件区域

## 5. 生成FIT和8MiB固件镜像

使用当前设备备份中的U-Boot、TF-A和FDT，只替换OP-TEE payload：

```bash
export FIT_IMAGE="$WORK_DIR/u-boot-tnb.itb"

TEE_IMAGE="$TEE_IMAGE" \
BASELINE_FIT="$BASELINE_REGION" \
OUTPUT="$FIT_IMAGE" \
"$RK_LLAMA_DIR"/platform/tnb-firmware/pack.sh
```

`pack.sh`会检查`tee.bin`头部和加载地址，并验证重新打包后的非TEE组件未发生变化

生成完整8MiB固件区域：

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

`conv=notrunc`用于保留FIT镜像之后的原固件区域内容，不能省略

## 6. 写入并读回校验

再次确认变量：

```bash
printf 'device=%s start=%s count=%s image=%s\n' \
  "$BOOT_DEVICE" "$REGION_START_SECTOR" "$REGION_SECTOR_COUNT" "$REGION_IMAGE"
```

确认无误后写入：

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

立即读回并比较：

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

只有`cmp`成功后才能重启

## 7. 安装Layer TA并重启

安装与当前TNB OP-TEE一起构建的Layer TA：

```bash
sudo install -m 0644 \
  "$RK_LLAMA_DIR/llm-tz/ta/8aaaf200-2450-4d0e-8f0b-2b55566d1101.ta" \
  /lib/optee_armtz/

sudo reboot
```

## 8. 验证TNB推理

启动后检查OP-TEE和RKNPU日志：

```bash
uname -a
dmesg | grep -Ei 'optee|rknpu|tnb'
```

当前TNB推理只适配Qwen3-1.7B。完成RKNPU驱动部署、runtime部署和policy provisioning后执行：

```bash
"$RK_LLAMA_DIR"/tools/llm_tz_run.sh \
  --policy-id "<policy-id>" \
  --mode tee-tnb \
  --prompt hello \
  --fit off \
  --no-kv-offload \
  -n 16
```

日志应出现TNB direct registered-weight path和TNB core timings，且推理正常结束。TNB发生硬件超时并进入`LOCKED`状态后通常需要重启，不应继续运行旧的probe或capture程序

## 9. 可选诊断组件

TNB User TA不是推理必需组件。只有需要运行`tnb-caps`或TNB self-test时才构建并安装：

```bash
make -C "$RK_LLAMA_DIR/llm-tz/tnb/ta" \
  TA_DEV_KIT_DIR="$OPTEE_OUT/export-ta_arm64"

sudo install -m 0644 \
  "$RK_LLAMA_DIR/llm-tz/tnb/ta/96d83ee6-5ca4-427e-b3ea-90a785d2e8a3.ta" \
  /lib/optee_armtz/

"$RK_LLAMA_DIR/llm-tz/host/llm_tz_host" tnb-caps
```

## 10. 恢复原固件

如果新固件无法启动，需要通过可启动的恢复系统重新访问目标eMMC，再将`$BASELINE_REGION`写回相同区域。恢复前仍需重新确认块设备和起始扇区：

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
