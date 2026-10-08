# TNB工具说明

`tools/tnb/`包含TNB固件构建、NPU诊断和命令捕获工具。

TNB完整部署流程见[`docs-llmtz/TNB部署文档.md`](../../docs-llmtz/TNB部署文档.md)

## 1. 工具分类

| 文件 | 用途 | 使用场景 |
|---|---|---|
| `build.sh` | 构建包含TNB PTA的OP-TEE Core | TNB固件构建 |
| `matmul.c` | 运行确定性REE侧RKNN矩阵乘并校验CPU结果 | NPU基础验证、测试数据生成 |
| `reset.c` | 通过RKNPU ioctl复位NPU | TNB超时后的诊断恢复 |
| `capture.sh` | 捕获普通RKNPU命令 | 参数化生成器研究 |
| `inspect.py` | 比较和解析命令捕获 | 参数化生成器研究 |


## 2. 构建TNB OP-TEE

`build.sh`使用当前RK3588 TNB内存参数构建OP-TEE Core：

```bash
export OPTEE_ROOT="<optee-os-dir>"
export OPTEE_OUT="<optee-output-dir>"

./tools/tnb/build.sh
```

主要输出为`$OPTEE_OUT/core/tee.bin`和`$OPTEE_OUT/export-ta_arm64`

## 3. 构建诊断工具

构建REE侧矩阵乘和NPU复位工具：

```bash
make -C tools/tnb matmul reset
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

## 5. 验证参数化 GEMM

P0诊断命令由REE提供A、native-layout B和CPU参考C，经Layer TA、TNB User TA提交描述；PTA只接受当前W8A8候选域。示例：

```bash
sudo /opt/llm-tz/bin/llm_tz_host tnb-gemm M K N A.bin B.bin C.bin
```

当前仅支持 `M=2`，以及源码中列出的 `K/N` 值；这条诊断路径还不等于模型推理集成。

## 6. 复位NPU

TNB硬件超时后，可在没有其他NPU client运行时执行：

```bash
sudo ./tools/tnb/reset
```

该工具扫描`/dev/dri/renderD*`，找到RKNPU设备后调用`RKNPU_ACT_RESET`。TNB已经进入`LOCKED`状态时仍可能需要重启系统

## 7. 命令捕获

`capture.sh`和`inspect.py`用于研究和比较普通RKNPU捕获。它们生成的捕获或模板文件不会被TNB PTA读取；REE也不能向PTA提交raw command。

前置条件：

- REE-side RKNPU driver暴露`capture_id`模块参数和`task_capture`debugfs节点
- 没有其他NPU任务运行
- 已构建`tools/tnb/matmul`

采集普通RKNPU命令：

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

新捕获只用于验证生成规则，不作为运行时命令来源。
