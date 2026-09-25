# RKNPU驱动部署文档

本文说明如何为LLM-TZ编译和部署REE-side RKNPU driver

采用外置模块冷部署

注意：热替换驱动将导致板端崩溃

TNB还要求目标kernel和DTB包含平台前置修改：
1. 导出`iommu_get_dma_cookie()`

2. 在`0x30000000`预留32MiB OP-TEE内存

只替换`rknpu.ko`不足以补齐这两项修改

## 1. 准备驱动源码

设置目录和目标kernel版本：

```bash
export RK_LLAMA_DIR="<rk-llama.cpp-dir>"
export KERNEL_DIR="<radxa-kernel-dir>"
export KREL="<target-kernel-release>"
export KBUILD="/lib/modules/$KREL/build"
export MODDIR="/lib/modules/$KREL/kernel/drivers/rknpu"
```

从Radxa kernel上游基线获取源码并应用LLM-TZ补丁：

```bash
git clone --branch linux-6.1-stan-rkr4.1 \
  https://github.com/radxa/kernel.git \
  "$KERNEL_DIR"

git -C "$KERNEL_DIR" checkout 480d06fa8e28977528f3be242cf63021b5e4661b
git -C "$KERNEL_DIR" am "$RK_LLAMA_DIR"/platform/patches/rknpu/*.patch
```

如果已经使用完整的`driver-npu`源码仓库，不需要再次应用补丁

补丁基线见[`platform/README.md`](../platform/README.md)

## 2. 确认目标kernel

目标kernel image、Headers和DTB应已安装，`KBUILD`必须指向`$KREL`对应的构建目录：

```bash
uname -r
ls -ld "/lib/modules/$KREL" "$KBUILD" "$MODDIR"
readlink -f "$KBUILD"
grep '^CONFIG_ROCKCHIP_RKNPU=' "$KBUILD/.config"
```

应使用`CONFIG_ROCKCHIP_RKNPU=m`。目标kernel还必须包含`platform/patches/rknpu/0001-rk3588-platform-prerequisites.patch`中的kernel和DTB修改

完整kernel和DTB的构建、安装方式取决于目标系统镜像

## 3. 编译RKNPU模块

清理旧kernel的构建产物：

```bash
make -C "$KBUILD" \
  M="$KERNEL_DIR/drivers/rknpu" \
  clean
```

使用目标kernel Headers编译：

```bash
make -C "$KBUILD" \
  M="$KERNEL_DIR/drivers/rknpu" \
  EXTRA_CFLAGS="-I$KERNEL_DIR/include" \
  modules \
  -j"$(nproc)"
```

`EXTRA_CFLAGS`用于解析完整kernel tree中的私有header。缺少该参数时将找不到`drivers/devfreq/governor.h`

检查模块版本：

```bash
export RKNPU_MODULE="$KERNEL_DIR/drivers/rknpu/rknpu.ko"

test -f "$RKNPU_MODULE"
/sbin/modinfo "$RKNPU_MODULE" | grep -E 'version|srcversion|vermagic'
```

`vermagic`必须与`$KREL`一致，不一致时不能部署

## 4. 冷部署模块

当前测试环境使用压缩模块`rknpu.ko.xz`。先保存目标kernel自带模块：

```bash
export INSTALLED_MODULE="$MODDIR/rknpu.ko.xz"
export STOCK_BACKUP="$MODDIR/rknpu.ko.xz.stock"

test -f "$INSTALLED_MODULE"
if [ ! -e "$STOCK_BACKUP" ]; then
  sudo cp -a "$INSTALLED_MODULE" "$STOCK_BACKUP"
fi
```

压缩并安装新模块：

```bash
xz -c "$RKNPU_MODULE" > /tmp/rknpu.ko.xz
sudo install -m 0644 /tmp/rknpu.ko.xz "$INSTALLED_MODULE"
sudo depmod -a "$KREL"
```

检查磁盘上的模块：

```bash
/sbin/modinfo "$INSTALLED_MODULE" | grep -E 'version|srcversion|vermagic'
/sbin/modinfo -k "$KREL" -n rknpu
```

不要在旧kernel中加载为新kernel编译的模块。确认启动配置后重启：

```bash
sudo sed -n '1,240p' /boot/extlinux/extlinux.conf
sudo reboot
```

## 5. 验证驱动加载

重启后确认运行kernel和模块：

```bash
uname -r
/sbin/modinfo -n rknpu
/sbin/modinfo rknpu | grep -E 'version|srcversion|vermagic'
lsmod | grep rknpu
```

模块未自动加载时执行：

```bash
sudo modprobe rknpu
```

检查日志：

```bash
sudo dmesg | \
  grep -Ei 'rknpu|invalid module|unknown symbol|iommu|probe failed' | \
  tail -100
```

不能出现`Invalid module format`、`Unknown symbol iommu_get_dma_cookie`或`probe failed`

## 6. 验证普通NPU计算

先验证不依赖LLM-TZ policy的REE侧矩阵乘：

```bash
make -C "$RK_LLAMA_DIR/tools/tnb" matmul
"$RK_LLAMA_DIR"/tools/tnb/matmul
```

预期输出以`PASS: INT8`开头。普通NPU计算失败时先修复RKNPU驱动部署。

## 7. 诊断RKNPU受保护会话

Layer TA不再保存或比较RKNPU驱动完整性度量基线。部署方案信任当前运行的REE kernel和驱动；受保护推理仍要求host成功完成RKNPU `PREPARE_SESSION`与`ACTIVATE_SESSION`，驱动在会话激活期间阻止其他进程提交NPU任务。

可构建并运行驱动会话诊断程序：

```bash
mkdir -p "$KERNEL_DIR/build-tools"
gcc -Wall -Wextra -O2 \
  -o "$KERNEL_DIR/build-tools/rknpu_llmtz_prepare_test" \
  "$KERNEL_DIR/tools/rknpu_llmtz_prepare_test.c"
```

完成编译后执行：

```bash
"$KERNEL_DIR/build-tools/rknpu_llmtz_prepare_test"
```

诊断程序检查`PREPARE_SESSION→GET_MEASUREMENT→ACTIVATE_SESSION→CLOSE_SESSION`状态机、非owner提交拦截和当前启动内重复读取的一致性。

成功输出应包含：

```text
PREPARE_SESSION test passed
```

## 8. 验证TNB推理

当前TNB推理只适配Qwen3-1.7B：

```bash
"$RK_LLAMA_DIR"/tools/llm_tz_run.sh \
  --policy-id "<policy-id>" \
  --mode tee-tnb \
  --prompt hello \
  --fit off \
  --no-kv-offload \
  -n 16
```

日志应包含`RKNPU protected session active`、LLM-TZ protection active和TNB direct registered-weight path

## 9. 回退模块

新模块无法工作时，从可启动系统恢复与目标kernel匹配的原始模块：

```bash
sudo cp -a "$STOCK_BACKUP" "$INSTALLED_MODULE"
sudo depmod -a "$KREL"
sudo reboot
```

不能使用其他kernel版本的`rknpu.ko`回退

## 10. 常见问题

### `vermagic`不匹配

确认`KBUILD`指向目标kernel Headers，清理旧产物后重新编译

### 缺少`drivers/devfreq/governor.h`

编译命令必须包含`EXTRA_CFLAGS="-I$KERNEL_DIR/include"`

### `Unknown symbol iommu_get_dma_cookie`

目标kernel未包含平台前置补丁，需要重新构建并安装kernel，不能通过强制加载模块解决

### RKNPU受保护会话建立失败

确认运行中的RKNPU驱动支持`PREPARE_SESSION`和`ACTIVATE_SESSION`，并查看host报告的ioctl错误。不再使用驱动哈希基线provisioning。

### 驱动正在使用

停止所有NPU任务，采用冷部署并重启，不在运行中的kernel上热替换模块
