# TNB 工具说明

## 1. 工具分类

| 文件 | 用途 |
| --- | --- |
| build.sh | 构建包含 TNB PTA 的 OP-TEE Core |
| matmul.c | 验证 NPU 矩阵乘法结果 |
| reset.c | 复位 NPU |
| capture.sh | 采集 RKNPU 命令 |
| inspect.py | 解析并比较采集的命令 |

## 2. 构建 TNB OP-TEE

```bash
git submodule update --init --recursive -- platform/optee_os
bash tools/tnb/build.sh
```

编译 Layer TA 和核对内存布局的步骤见 [TNB 部署文档](../../docs-llmtz/TNB部署文档.md)

## 3. 构建诊断工具

```bash
make -C tools/tnb matmul reset
```

清理生成文件

```bash
make -C tools/tnb clean
```

## 4. 验证普通 NPU 矩阵乘法

比较 NPU 与 CPU 的 INT8 矩阵乘法结果，验证驱动和 NPU 能否正常工作

```bash
./tools/tnb/matmul
./tools/tnb/matmul --down
./tools/tnb/matmul --small
```

## 5. TNB 模型推理

部署固件、Layer TA 和驱动后，将 POLICY_ID 设为已导入的策略 ID

```bash
tools/llm_tz_run.sh --policy-id "$POLICY_ID" --mode tee-tnb --prompt "Hello" -n 64
```

日志出现 TNB FFN path active 表示 FFN 已进入 TNB 路径。模型维度须满足通用 W8A8 的分块和对齐要求

## 6. 复位 NPU

TNB 硬件超时后，先确认其他 NPU 客户端已退出，再运行复位工具

```bash
sudo ./tools/tnb/reset
```

TNB 已进入 LOCKED 状态时，仍可能需要重启系统

## 7. 命令捕获

capture.sh 和 inspect.py 用于采集和比较普通 RKNPU 命令，捕获和模板文件供离线分析

运行前须满足以下条件

- REE 侧 RKNPU 驱动提供 capture_id 模块参数和 task_capture debugfs 节点
- 没有其他 NPU 任务运行
- 已构建 tools/tnb/matmul

采集普通 RKNPU 命令

```bash
sudo ./tools/tnb/capture.sh "<output-dir>"
```

通过 TNB_CAPTURE_M 设置每批的行数，取值范围为 1 到 32

```bash
sudo env TNB_CAPTURE_M="<rows>" \
  ./tools/tnb/capture.sh "<output-dir>"
```

比较两次采集的命令

```bash
python3 tools/tnb/inspect.py "<capture-a.bin>" "<capture-b.bin>"
```
