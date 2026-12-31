# RKNPU 驱动部署文档

LLM-TZ 在 REE 侧使用外置 RKNPU 驱动模块。为避免运行中替换驱动导致系统崩溃，安装模块后须重启开发板

编译前检查内核和设备树

1. 目标内核导出 iommu_get_dma_cookie 符号
2. 设备树文件 DTB 为 OP-TEE 预留完整的安全内存，地址范围与固件配置一致

## 1. 准备驱动源码

设置仓库目录和目标内核版本

```bash
export RK_LLAMA_DIR="<rk-llama.cpp-dir>"
export KERNEL_DIR="$RK_LLAMA_DIR/platform/driver-npu"
export KREL="<target-kernel-release>"
export KBUILD="/lib/modules/$KREL/build"
export MODDIR="/lib/modules/$KREL/kernel/drivers/rknpu"
```

在主仓库中获取子模块，并检查驱动源码

```bash
git -C "$RK_LLAMA_DIR" submodule update --init --recursive -- platform/driver-npu
test -f "$KERNEL_DIR/drivers/rknpu/Makefile"
```

使用其他内核源码时，将 KERNEL_DIR 设为对应目录。子模块同步方式见[平台源码说明](../platform/README.md)

## 2. 确认目标内核

目标内核镜像、头文件和 DTB 应已安装。KBUILD 必须指向 KREL 对应的构建目录

```bash
uname -r
ls -ld "/lib/modules/$KREL" "$KBUILD" "$MODDIR"
readlink -f "$KBUILD"
grep '^CONFIG_ROCKCHIP_RKNPU=' "$KBUILD/.config"
```

确认内核已启用 CONFIG_ROCKCHIP_RKNPU=m

ROCK 5B 设备树预留的安全内存小于 OP-TEE 的 RK3588 默认配置

| 配置来源 | 安全内存起始地址 | 容量 / MiB |
| --- | --- | ---: |
| OP-TEE 的 RK3588 平台配置 | 0x30000000 | 64 |
| 内核设备树 rk3588-rock-5b.dts | 0x30000000 | 32 |

部署到 ROCK 5B Plus 时，核对该板实际加载的 DTB 与 OP-TEE 构建输出 conf.mk 中的安全内存、共享内存范围。核对步骤见 [TNB 部署文档第 3 节](./TNB部署文档.md#3-确认目标固件区域)

## 3. 编译 RKNPU 模块

```bash
make -C "$KBUILD" \
  M="$KERNEL_DIR/drivers/rknpu" \
  clean
```

```bash
make -C "$KBUILD" \
  M="$KERNEL_DIR/drivers/rknpu" \
  EXTRA_CFLAGS="-I$KERNEL_DIR/include" \
  modules \
  -j"$(nproc)"
```

检查模块版本

```bash
export RKNPU_MODULE="$KERNEL_DIR/drivers/rknpu/rknpu.ko"

test -f "$RKNPU_MODULE"
/sbin/modinfo "$RKNPU_MODULE" | grep -E 'version|srcversion|vermagic'
```

确认模块的 vermagic 与目标内核版本 KREL 一致后再部署

## 4. 冷部署模块

测试板使用压缩模块 rknpu.ko.xz。首次安装前先备份原模块，后续更新时保留这份备份

```bash
export INSTALLED_MODULE="$MODDIR/rknpu.ko.xz"
export STOCK_BACKUP="$MODDIR/rknpu.ko.xz.stock"

test -f "$INSTALLED_MODULE"
if [ ! -e "$STOCK_BACKUP" ]; then
  sudo cp -a "$INSTALLED_MODULE" "$STOCK_BACKUP"
fi
```

压缩并安装新模块

```bash
xz -c "$RKNPU_MODULE" > /tmp/rknpu.ko.xz
sudo install -m 0644 /tmp/rknpu.ko.xz "$INSTALLED_MODULE"
sudo depmod -a "$KREL"
```

检查磁盘上的模块

```bash
/sbin/modinfo "$INSTALLED_MODULE" | grep -E 'version|srcversion|vermagic'
/sbin/modinfo -k "$KREL" -n rknpu
```

确认启动配置将选择目标内核后重启，避免在旧内核中加载新模块

```bash
sudo sed -n '1,240p' /boot/extlinux/extlinux.conf
sudo reboot
```

## 5. 验证驱动加载

重启后确认运行中的内核和模块

```bash
uname -r
/sbin/modinfo -n rknpu
/sbin/modinfo rknpu | grep -E 'version|srcversion|vermagic'
lsmod | grep rknpu
```

模块未自动加载时，手动加载驱动

```bash
sudo modprobe rknpu
```

检查日志

```bash
sudo dmesg | \
  grep -Ei 'rknpu|invalid module|unknown symbol|iommu|probe failed' | \
  tail -100
```

日志中不应出现 Invalid module format、Unknown symbol iommu_get_dma_cookie 或 probe failed

## 6. 验证普通 NPU 计算

先验证不依赖 LLM-TZ 策略的 REE 侧矩阵乘

```bash
make -C "$RK_LLAMA_DIR/tools/tnb" matmul
"$RK_LLAMA_DIR"/tools/tnb/matmul
```

预期输出以 PASS: INT8 开头。普通 NPU 计算失败时，先检查并修复 RKNPU 驱动部署

## 7. 诊断 RKNPU 受保护会话

诊断程序检查会话状态转换是否正常，以及会话激活后驱动能否拒绝其他进程提交的 NPU 任务

```bash
mkdir -p "$KERNEL_DIR/build-tools"
gcc -Wall -Wextra -O2 \
  -o "$KERNEL_DIR/build-tools/rknpu_llmtz_prepare_test" \
  "$KERNEL_DIR/tools/rknpu_llmtz_prepare_test.c"
```

运行诊断程序

```bash
"$KERNEL_DIR/build-tools/rknpu_llmtz_prepare_test"
```

预期输出

```text
PREPARE_SESSION test passed
```

## 8. 验证 TNB 推理

部署固件、Layer TA 和策略包后，填入 Qwen3-1.7B、4B 或 8B 对应的策略 ID

```bash
"$RK_LLAMA_DIR"/tools/llm_tz_run.sh \
  --policy-id "<policy-id>" \
  --mode tee-tnb \
  --prompt hello \
  --fit off \
  --no-kv-offload \
  -n 16
```

日志应包含 RKNPU protected session active、LLM-TZ: protection active 和 TNB FFN path active

## 9. 回退模块

新模块无法工作时，进入可启动的系统，恢复与目标内核匹配的原始模块

```bash
sudo cp -a "$STOCK_BACKUP" "$INSTALLED_MODULE"
sudo depmod -a "$KREL"
sudo reboot
```

## 10. 常见问题

### vermagic 不匹配

确认 KBUILD 指向目标内核的头文件和构建目录，清理旧产物后重新编译

### 缺少 drivers/devfreq/governor.h

编译命令必须包含 EXTRA_CFLAGS="-I$KERNEL_DIR/include"

### Unknown symbol iommu_get_dma_cookie

目标内核未导出所需符号。重新构建并安装包含平台修改的内核后再部署模块

### RKNPU 受保护会话建立失败

确认运行中的 RKNPU 驱动支持 PREPARE_SESSION 和 ACTIVATE_SESSION，并查看主机程序报告的 ioctl 错误

### 驱动正在使用

停止所有 NPU 任务，按冷部署步骤安装模块并重启。不要在运行中的内核上热替换模块
