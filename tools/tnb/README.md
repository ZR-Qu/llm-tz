# TNB工具说明

`tools/tnb/`包含TNB固件构建、链路诊断、NPU复位和command template采集工具

TNB完整部署流程见[`docs-llmtz/TNB部署文档.md`](../../docs-llmtz/TNB部署文档.md)

## 1. 工具分类

| 文件 | 用途 | 使用场景 |
|---|---|---|
| `build.sh` | 构建包含TNB PTA的OP-TEE Core | TNB固件构建 |
| `matmul.c` | 运行确定性REE侧RKNN矩阵乘并校验CPU结果 | NPU基础验证、测试数据生成 |
| `chain.c` | 验证Gate/Up、SwiGLU、Down和输出恢复链 | TNB链路诊断 |
| `reset.c` | 通过RKNPU ioctl复位NPU | TNB超时后的诊断恢复 |
| `capture.sh` | 采集多NPU core的真实RKNPU任务 | command template重新采集 |
| `inspect.py` | 解析capture、识别地址字段并生成模板 | command template审计 |
| `test-chain.sh` | 固定开发环境的链路回归 | 开发回归 |
| `test-full-model.sh` | 固定Qwen3-1.7B环境的完整模型回归 | 开发回归 |


## 2. 构建TNB OP-TEE

`build.sh`默认使用`platform/optee_os`子模块，按当前RK3588 TNB内存参数构建OP-TEE Core。需要使用其他源码或输出目录时，可设置`OPTEE_ROOT`和`OPTEE_OUT`。

```bash
git submodule update --init --recursive -- platform/optee_os
bash tools/tnb/build.sh
```

默认输出位于`platform/optee_os/out/arm-plat-rockchip-v22-pgt40-dynshm/`下，包括`core/tee.bin`和`export-ta_arm64/`。设置`OPTEE_OUT`可更改输出目录。

## 3. 构建诊断工具

构建REE侧矩阵乘和NPU复位工具：

```bash
make -C tools/tnb matmul reset
```

`chain`依赖已经构建的`build-llmtz/bin/libggml-rknpu2.so`：

```bash
make -C tools/tnb chain
```

清理生成文件：

```bash
make -C tools/tnb clean
```

## 4. 验证普通NPU矩阵乘

`matmul`通过REE侧RKNN接口执行INT8矩阵乘，并将NPU输出与CPU结果比较。它不经过Layer TA或TNB PTA，不能证明受保护推理链可用

```bash
./tools/tnb/matmul
./tools/tnb/matmul --down
./tools/tnb/matmul --small
```

生成`chain`需要的测试输入和weight：

```bash
mkdir -p /tmp/tnb-linear /tmp/tnb-linear-down
./tools/tnb/matmul --dump /tmp/tnb-linear
./tools/tnb/matmul --down --dump /tmp/tnb-linear-down
```

## 5. 验证TNB FFN链

`chain`通过`matmul_client`进入Layer TA，再由`tnb_core_client`调用TNB PTA。它使用诊断weight验证secure tensor权限、形状、生命周期和输出有效性，不验证模型精度

```bash
sudo env \
  LLM_TZ_POLICY="<policy.json>" \
  LLM_TZ_META="<runtime_public.meta.json>" \
  ./tools/tnb/chain --rows 2
```

重复完整FFN链：

```bash
sudo env \
  LLM_TZ_POLICY="<policy.json>" \
  LLM_TZ_META="<runtime_public.meta.json>" \
  ./tools/tnb/chain --rows 1 --iterations 100
```

仅测试Gate/Up连续执行：

```bash
sudo env \
  LLM_TZ_POLICY="<policy.json>" \
  LLM_TZ_META="<runtime_public.meta.json>" \
  ./tools/tnb/chain --forward-only --rows 1 --iterations 100
```

`--standalone-forward`会为每次forward执行独立的prepare、activate、run和close，用于区分连续chain状态与NPU所有权切换问题

## 6. 复位NPU

TNB硬件超时后，可在没有其他NPU client运行时执行：

```bash
sudo ./tools/tnb/reset
```

该工具扫描`/dev/dri/renderD*`，找到RKNPU设备后调用`RKNPU_ACT_RESET`。TNB已经进入`LOCKED`状态时仍可能需要重启系统

## 7. 采集command template

`capture.sh`和`inspect.py`只用于重新生成或审计command template，不属于正常部署和推理流程

前置条件：

- REE-side RKNPU driver暴露`capture_id`模块参数和`task_capture`debugfs节点
- 没有其他NPU任务运行
- 已构建`tools/tnb/matmul`

采集decode模板：

```bash
sudo ./tools/tnb/capture.sh "<output-dir>"
```

采集其他batch行数：

```bash
sudo env TNB_CAPTURE_M="<rows>" \
  ./tools/tnb/capture.sh "<output-dir>"
```

脚本会为不同NPU core采集任务，通过额外GEM移动IOVA，调用`inspect.py`识别input、weight和output地址字段，并输出模板header和`SHA256SUMS`

单独比较capture：

```bash
python3 tools/tnb/inspect.py "<capture-a.bin>" "<capture-b.bin>"
```

command template发生变化时，必须重新审计允许变化的字段，不能直接把新capture作为可信模板

## 8. 回归脚本

`test-chain.sh`和`test-full-model.sh`包含固定文件hash、policy路径和实验参数，只用于复现当前开发环境，不作为通用部署入口

普通用户验证TNB时应使用：

```bash
tools/llm_tz_run.sh \
  --policy-id "<policy-id>" \
  --mode tee-tnb \
  --prompt hello \
  --fit off \
  --no-kv-offload \
  -n 16
```
