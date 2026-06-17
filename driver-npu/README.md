# LLM-TZ v2.11 RKNPU 驱动 overlay

保存 LLM-TZ v2.11 相关的 RKNPU 驱动改动。不是完整 kernel tree，也不是完整 RKNPU driver 源码，而是覆盖到匹配内核源码上的 overlay

应从下面这个内核源码版本开始：

```text
branch: linux-6.1-stan-rkr4.1
base commit: 480d06fa8e28977528f3be242cf63021b5e4661b
target kernel: 6.1.84-1001-rk2410
```

本地开发树里还有一个后续本地 commit：

```text
b8fac6e9a51b1bc2d3c074c105bda16d94f74a0e
驱动模块化，修改预留区域
```

这个 commit 不改 `drivers/rknpu/`。它只记录本地板级前置条件，例如 OP-TEE reserved memory 和模块化 RKNPU 构建所需的 `iommu_get_dma_cookie` export。这些板级改动不放在本目录。

## 目录内容

```text
driver-npu/
├── README.md
├── drivers/rknpu/
│   ├── Makefile
│   ├── rknpu_drv.c
│   ├── rknpu_job.c
│   ├── rknpu_llmtz.c
│   └── include/
│       ├── rknpu_drv.h
│       ├── rknpu_ioctl.h
│       └── rknpu_llmtz.h
└── tools/
    ├── llmtz-provision-rknpu.sh
    └── rknpu_llmtz_prepare_test.c
```

这些文件覆盖的功能：

```text
RKNPU LLM-TZ session state machine
PREPARE_SESSION / GET_MEASUREMENT / ACTIVATE_SESSION / CLOSE_SESSION ioctl
RKNPU module text SHA-256 measurement
TA verify 通过后的 ACTIVE submit gate
外部 tgid submit 反例测试
RKNPU measurement provision helper
```

## 使用方法

假设：

```text
rk-llama.cpp 仓库路径: /path/to/rk-llama.cpp
driver kernel tree: /path/to/driver-npu
```

覆盖 RKNPU 驱动文件：

```bash
RK_LLAMA=/path/to/rk-llama.cpp
DRIVER=/path/to/driver-npu

cp -a "$RK_LLAMA/driver-npu/drivers/rknpu/." \
      "$DRIVER/drivers/rknpu/"

cp -a "$RK_LLAMA/driver-npu/tools/llmtz-provision-rknpu.sh" \
      "$DRIVER/tools/"

cp -a "$RK_LLAMA/driver-npu/tools/rknpu_llmtz_prepare_test.c" \
      "$DRIVER/tools/"
```

确认 RKNPU 被配置为模块：

```text
CONFIG_ROCKCHIP_RKNPU=m
```

如果模块化编译时报 `iommu_get_dma_cookie` 未导出，需要在协作者自己的 kernel tree 中加入等价的 `EXPORT_SYMBOL_GPL(iommu_get_dma_cookie)`。如果 OP-TEE reserved memory 还没配置，也需要按板级 OP-TEE 配置补齐。这些属于平台前置条件，不属于本 RKNPU overlay。

编译并替换 `rknpu.ko` 后：

```bash
sudo depmod
sudo reboot
```

不要热卸载 RKNPU：

```text
不要执行 modprobe -r rknpu
不要热替换已加载的 rknpu.ko
```

## 验证 driver state machine

编译 tester：

```bash
cd /path/to/driver-npu
mkdir -p build-tools
gcc -Wall -Wextra -O2 \
  -o build-tools/rknpu_llmtz_prepare_test \
  tools/rknpu_llmtz_prepare_test.c
```

运行：

```bash
cd /path/to/driver-npu
./build-tools/rknpu_llmtz_prepare_test
```

预期关键输出：

```text
pre-prepare GET_MEASUREMENT: got expected errno 1 (Operation not permitted)
first PREPARE_SESSION: ok
owner GET_MEASUREMENT: ...
owner ACTIVATE_SESSION: ok
repeat ACTIVATE_SESSION: got expected errno 114 (Operation already in progress)
external-tgid SUBMIT while ACTIVE: got expected errno 13 (Permission denied)
second-fd GET_MEASUREMENT: got expected errno 13 (Permission denied)
second-fd PREPARE_SESSION: got expected errno 16 (Device or resource busy)
owner CLOSE_SESSION: ok
post-close PREPARE_SESSION: ok
PREPARE_SESSION test passed
```

确认内核 rejected 日志：

```bash
sudo dmesg -T | grep 'llm-tz submit rejected' | tail -5
```

预期能看到：

```text
llm-tz submit rejected: pid=... tgid=... owner_tgid=... comm=rknpu_llmtz_pre
```

## Provision 当前 RKNPU measurement

驱动替换并 reboot 后，运行：

```bash
cd /path/to/driver-npu
tools/llmtz-provision-rknpu.sh
```

当前已验证 measurement：

```text
driver_version_code=908
text_size=32768
text_sha256=fc35f972afc913f02bc90afb225339514913c4e1cae74ce599d7e94e86754950
```

如果重新编译或替换 `rknpu.ko` 导致 module text hash 变化，需要重新 provision。

## 正式 runtime 验证

回到 `rk-llama.cpp` 部署 runtime / TA 后运行：

```bash
/usr/local/bin/llm-tz-run \
  --policy-id qwen3-1.7b-v2.10 \
  --mode tee \
  --prompt "Hello" \
  -n 16
```

预期输出包含：

```text
LLM-TZ: RKNPU measurement from /dev/dri/renderD130: text_size=32768
LLM-TZ: enabled protected-linear low-rank offload blocks=28 rank=8
LLM-TZ: enabled activation group permutation forward blocks=3
LLM-TZ: restore_swiglu ...
LLM-TZ: restore_down ...
```

查看 submit probe：

```bash
sudo dmesg -T | grep 'llm-tz submit probe' | tail -40
```

预期：

```text
state=2
comm=llama-cli
```

注意：`file != owner` 是正常现象。LLM-TZ measurement fd 和 RKNN/librknnrt 实际 submit fd 不同，所以 gate 不能按 `drm_file` 严格比较。当前 v2.11 的 submit gate 是按 `owner_tgid` 放行。

## 安全边界

v2.11 已完成：

```text
RKNPU driver module text measurement
TA VERIFY_RKNPU_MEASUREMENT
TA verify 通过后 ACTIVATE_SESSION
ACTIVE 期间 owner_tgid submit gate
外部 tgid submit -> -EACCES
CLOSE_SESSION 后可重新 PREPARE_SESSION
```

v2.11 没有完成：

```text
DMA buffer 保护
protected GEM 标记
IOMMU domain 隔离
同一 tgid 内恶意代码防护
root / 恶意 kernel 防护
完整 remote attestation
```

