# 2026年全国大学生计算机系统能力大赛-操作系统设计赛(全国)-OS功能挑战赛道

## LLM-TZ：基于 OP-TEE 与 RKNPU 的端侧大模型可信推理系统

## 参赛信息

| 项目 | 内容 |
| --- | --- |
| 院校 | 华中科技大学 |
| 队伍 ID | T2026104879910616 |
| 队伍名称 | 星期四吃麦当劳 |
| 赛题 ID | proj42 |
| 赛题中文名称 | 面向终端设备的可信AI软件栈构建技术研究 |
| 赛题英文名称 | Research on the Construction Technology of Trusted AI Software Stack for Terminal Devices |
| 赛题类型 | 学术型 |
| 难度等级 | A |
| 项目名称 | LLM-TZ：基于 OP-TEE 与 RKNPU 的边缘大模型可信推理系统 |
| 作者 | 屈子睿、刘益冰、姚孟含 |

## 文档说明

| 内容 | 文档 |
| --- | --- |
| 设计与实现 | [系统设计](./docs-llmtz/设计文档-基于TEE-RKNPU协同的端侧大模型可信推理系统设计.pdf) · [代码说明](./docs-llmtz/代码说明文档.md) |
| 源码与工具 | [平台子模块](./platform/README.md) · [TNB 工具](./tools/tnb/README.md) |
| 板端部署 | [RKNPU 驱动](./docs-llmtz/RKNPU驱动部署文档.md) · [TNB 固件与 Layer TA](./docs-llmtz/TNB部署文档.md) |
| 测试与验证 | [性能测试](./docs-llmtz/性能测试文档.md) · [稳定性测试](./docs-llmtz/稳定性测试文档.md) · [安全性验证](./docs-llmtz/安全性验证文档.md) |
| 系统演示 | [演示视频](./docs-llmtz/演示视频-含配音-7分钟.mp4) · [Web 演示说明](./demo/README.md) |

## 项目简介

LLM-TZ 基于 rk-llama.cpp 和 llama.cpp 开发，在 RK3588 上结合 RKNPU 和 OP-TEE 运行受保护的大模型

离线工具对模型权重施加扰动，单独保存低秩因子和激活变换参数。推理时，RKNPU 用扰动后的权重进行矩阵计算，OP-TEE 中的可信应用 Layer TA 用安全存储中的参数校正结果、保护中间激活

在 Protected LLM-TZ 模式下，普通执行环境 REE 中的 RKNPU 后端负责提交计算任务。在 TEE-TNB 模式下，受保护前馈网络 FFN 的计算由可信 NPU 后端 TNB 调度。TNB 支持 Qwen3-1.7B、Qwen3-4B 和 Qwen3-8B

测试选用 Qwen、Hermes 和 Ministral 系列的 Q8_0 量化模型。以困惑度 PPL 衡量输出质量，以首 token 延迟 TTFT、单样本推理时间和生成吞吐量衡量推理性能，详见[测试结果](#测试结果)

## 系统架构

![LLM-TZ TNB系统架构图](assets/README/LLM-TZ-TNB系统架构图-终版.png)

非安全世界中的推理程序加载公开扰动模型，构建 GGML 计算图。RKNPU2 后端管理公开扰动权重的设备缓冲区

Layer TA 将模型与保护策略绑定，管理低秩因子和激活变换参数，协调 Gate、Up 和 Down 的计算，并在安全世界中执行校正和 SwiGLU

TNB PTA 是 OP-TEE 中的可信 NPU 微驱动。它根据矩阵乘法计划生成并校验命令，管理安全输入输出、权重映射和 NPU IOMMU，再向 RK3588 NPU 提交任务

REE 侧的 RKNPU 驱动管理受保护会话，限制其他进程提交 NPU 任务

```text
public_protected.gguf       公开扰动模型
policy.json                 策略绑定文件
runtime_public.meta.json    公开运行时元数据
Layer TA 安全存储           低秩因子和激活变换参数
```

公开扰动模型可以单独运行，但输出质量会下降。启用 LLM-TZ 后，模型的困惑度恢复到接近原始模型的水平

## 核心技术路线

### 1. 可信策略绑定与安全存储

策略包将公开扰动模型、运行时元数据和保护参数绑定到同一个策略 ID。部署时，主机工具把保护参数导入 Layer TA 的安全存储。推理前，Layer TA 验证推理程序的身份，检查请求是否与已部署的策略一致

### 2. 关键计算可信校正与激活保护

受保护线性层包括 Transformer 中的 Gate、Up 和 Down 投影。RKNPU 使用公开扰动权重计算矩阵乘积，Layer TA 通过低秩可信校正恢复结果

多个线性层可以从同一个因子池中选取低秩因子。每层只需额外记录因子的组合方式，从而减少安全存储用量

Layer TA 在 Gate 和 Up 校正后执行 SwiGLU，在 Down 计算后再次校正，并支持分组置换和 OrthMix 激活保护

### 3. RKNPU2 后端接入

RKNPU2 后端直接执行普通计算，遇到受保护的计算时调用 Layer TA 进行校正

### 4. 可信 NPU 后端 TNB

在 TEE-TNB 模式下，Layer TA 根据模型维度、权重布局和可用内存对 FFN 的矩阵计算分块，TNB PTA 生成命令并提交给 NPU

三款模型的矩阵乘法都沿 N 维分块。Qwen3-4B 和 Qwen3-8B 的 Down 投影还需沿 K 维分成两段

| 模型 | FFN 层数 | Gate 和 Up 的 K × N | Down 的 K 维分片 |
| --- | ---: | ---: | ---: |
| Qwen3-1.7B | 28 | 2048×6144 | 6144 |
| Qwen3-4B | 36 | 2560×9728 | 4864 + 4864 |
| Qwen3-8B | 36 | 4096×12288 | 6144 + 6144 |

### 5. RKNPU 驱动的会话管理

受保护会话激活后，RKNPU 驱动限制其他进程提交任务。发生故障时，驱动根据 TNB 会话状态处理关闭请求

### 6. 性能优化与验证

TNB 复用已注册的 FFN 权重和矩阵乘法计划，批量提交分块任务，减少重复映射和 REE 与 TEE 之间的调用。测试以原始模型为基线，比较两种模式的首 token 延迟和生成吞吐量

## 目录结构

```text
.
├── llm-tz/
│   ├── ta/                       # Layer TA、可信校正和 TNB FFN 编排
│   ├── host/                     # 策略导入与会话工具
│   └── tnb/                      # TNB 兼容与诊断 TA
├── ggml/src/ggml-rknpu2/         # RKNPU2 后端及 Layer TA 客户端
├── platform/
│   ├── optee_os/                 # OP-TEE 与 TNB PTA 子模块
│   ├── driver-npu/               # Linux 内核与 RKNPU 驱动子模块
│   └── tnb-firmware/             # RK3588 固件打包输入
├── tools/                        # 离线处理、部署和测试工具
├── AttackValidation/             # 安全性验证工具
├── demo/                         # Web 演示系统
├── docs-llmtz/                   # 设计、部署与测试文档
└── LICENSE
```

## 完整部署流程

首次克隆

```bash
git clone --branch llm-tz-tnb-compact --recurse-submodules https://github.com/ZR-Qu/llm-tz.git
cd llm-tz
```

已有本地仓库时，在仓库根目录初始化子模块

```bash
git submodule update --init --recursive
```

### 1. 部署 RKNPU 驱动

按 [RKNPU 驱动部署文档](./docs-llmtz/RKNPU驱动部署文档.md) 编译并安装驱动，确认内核、设备树和驱动模块版本匹配

### 2. 构建 TNB OP-TEE 与 Layer TA

```bash
bash tools/tnb/build.sh
make -C llm-tz/ta TA_DEV_KIT_DIR="$PWD/platform/optee_os/out/p3/export-ta_arm64" -j"$(nproc)"
```

按 [TNB 部署文档](./docs-llmtz/TNB部署文档.md) 核对目标板的内存布局和固件区域，备份并写入固件，安装 Layer TA

### 3. 构建运行时

准备好 OP-TEE Client SDK 后，在仓库根目录执行

```bash
TEEC_EXPORT="$(cd .. && pwd)/sdk_bundle/teec_export_usr"
TEEC_INCLUDE_DIR="$TEEC_EXPORT/include"
TEEC_LIB_DIR="$TEEC_EXPORT/lib"
cmake -B build-llmtz \
  -DGGML_RKNPU2=ON -DGGML_RKNPU2_LLM_TZ=ON \
  -DTEEC_INCLUDE_DIR="$TEEC_INCLUDE_DIR" -DTEEC_LIB_DIR="$TEEC_LIB_DIR"
cmake --build build-llmtz -j"$(nproc)"
make -C llm-tz/host TEEC_INCLUDE_DIR="$TEEC_INCLUDE_DIR" TEEC_LIB_DIR="$TEEC_LIB_DIR"
```

### 4. 生成和部署策略包

以 Qwen3-4B 的 Q8_0 GGUF 模型为例，先生成线性层保护策略，再加入 OrthMix 激活保护。运行前将模型路径和工作目录改为本机路径。工作目录中含有保护参数，应限制访问权限

```bash
MODEL="/path/to/Qwen3-4B-Q8_0.gguf"
WORK_DIR="/path/to/private/llm-tz-work"
POLICY_ID="qwen3-4b-tnb-orthmix"
FFN_POLICY_ID="$POLICY_ID-ffn"
FFN="$WORK_DIR/$FFN_POLICY_ID"
OFFLINE_PACKAGE_DIR="$WORK_DIR/$POLICY_ID"
ORIGINAL_MODEL="$MODEL"
PPL_OUTPUT_DIR="$WORK_DIR/$POLICY_ID-ppl"

test -f "$MODEL" || exit 1
test ! -e "$FFN" && test ! -e "$OFFLINE_PACKAGE_DIR" || exit 1
mkdir -p "$WORK_DIR"

python3 tools/gguf_split/obfuscate_protection_policy.py "$MODEL" \
  --public-model "$FFN/public_protected.gguf" \
  --secret-dir "$FFN/secrets" \
  --runtime-meta "$FFN/runtime_public.meta.json" \
  --policy "$FFN/policy.json" \
  --policy-id "$FFN_POLICY_ID" \
  --act-blocks "" \
  --rank 8 --mask-mode loro-fm --scale 0.35 \
  --noise-mag 0.04 --min-delta-ratio 0.02 --delta-limit-ratio 0.25 \
  --cornerstone-count 4 --fm-terms 2

python3 tools/gguf_split/compose_ffn_orthmix.py "$FFN" \
  --output-dir "$OFFLINE_PACKAGE_DIR" \
  --policy-id "$POLICY_ID" \
  --policy-binding-source "policy.json:policy_id"
```

示例在第 0、13、27 块启用 OrthMix。要重复生成相同的保护参数，可分别用 --protected-linear-seed 和 --seed 指定随机种子，并妥善保存

消融实验可为原始模型单独生成 TNB 对照包。该包使用 rank 0，不执行低秩校正，须使用独立策略 ID

```bash
ORIGINAL_TNB_POLICY_ID="qwen3-4b-original-tnb"
ORIGINAL_TNB_DIR="$WORK_DIR/$ORIGINAL_TNB_POLICY_ID"
python3 tools/gguf_split/original_tnb.py \
  --model "$MODEL" --output "$ORIGINAL_TNB_DIR" \
  --policy-id "$ORIGINAL_TNB_POLICY_ID"
```

部署受保护模型的策略包。运行消融实验时，另行部署 ORIGINAL_TNB_DIR 中的对照包

```bash
sudo tools/llm_tz_deploy.sh "$OFFLINE_PACKAGE_DIR"
```

### 5. 推理与性能评估

分别使用 Protected LLM-TZ 和 TEE-TNB 运行同一模型

```bash
sudo llm-tz-run --policy-id "$POLICY_ID" --mode protected --prompt "Hello" -n 64
sudo llm-tz-run --policy-id "$POLICY_ID" --mode tee-tnb --prompt "Hello" -n 64
```

日志中出现 TNB FFN path active 表示 TNB 已接管 FFN 计算。性能和困惑度测试方法见[性能测试文档](./docs-llmtz/性能测试文档.md)

```bash
tools/llm_tz_benchmark.sh --policy-id "$POLICY_ID" --mode tee-tnb -p Hello -n 64 -r 5
tools/llm_tz_eval_ppl.sh --policy-id "$POLICY_ID" "$ORIGINAL_MODEL" "$PPL_OUTPUT_DIR" --ctx-size 64
```

## 测试结果

### Qwen3-4B、8B TEE-TNB 性能

消融实验以原始模型在常规 RKNPU 上的生成吞吐量为基线

| 模型 | 受保护模型使用 TNB 时的吞吐量变化 | 原始模型使用 TNB 时的吞吐量变化 |
| --- | ---: | ---: |
| Qwen3-4B、Qwen3-8B | 约 +10% | 约 −4% |

### Qwen3-1.7B TEE-TNB 性能

测试使用 Qwen3-1.7B Q8_0 模型和 qwen3-1.7b-0.35 策略。输入 hello，提示长度为 9 个 token。每种模式重复 5 次，生成上限为 64 个 token

| 模式 | TTFT / ms | 单样本推理时间 / ms | 吞吐量 / tok/s |
| --- | ---: | ---: | ---: |
| 基线 | 513.045 | 10964.022 | 6.123850 |
| Protected LLM-TZ | 602.858 | 13285.601 | 5.052224 |
| TEE-TNB LLM-TZ | 573.208 | 10504.934 | 6.444021 |

TEE-TNB 相对两种对照模式的性能变化

| 对照模式 | TTFT 变化 | 单样本推理时间变化 | 生成吞吐量变化 |
| --- | ---: | ---: | ---: |
| Protected LLM-TZ | −4.92% | −20.93% | +27.55% |
| 基线 | +11.73% | −4.19% | +5.23% |

测试配置和截图见[性能测试文档](./docs-llmtz/性能测试文档.md)

### Protected LLM-TZ 推理性能

Qwen3-1.7B、Qwen3-4B 和 Hermes-3-3B 的 TTFT 增幅均低于 30%

| 模型 | 基线 TTFT / ms | Protected LLM-TZ TTFT / ms | 绝对变化 / ms | 增幅 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-1.7B | 503.878 | 611.554 | +107.676 | +21.37% |
| Qwen3-4B | 858.072 | 1094.962 | +236.890 | +27.61% |
| Hermes-3-3B | 596.497 | 764.722 | +168.225 | +28.20% |
| Qwen2.5-7B | 1216.324 | 1787.495 | +571.171 | +46.96% |

将生成上限设为 128 个 token，比较各模型的单样本推理时间和生成吞吐量

| 模型 | 指标 | 基线 | Protected LLM-TZ | 绝对变化 | 相对变化 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-1.7B | 单样本推理时间 / ms | 11237.938 | 13385.368 | +2147.430 | +19.11% |
| Qwen3-1.7B | 吞吐量 / tok/s | 5.962354 | 5.010450 | −0.951904 | −15.97% |
| Qwen3-4B | 单样本推理时间 / ms | 39520.005 | 30755.609 | −8764.396 | −22.18% |
| Qwen3-4B | 吞吐量 / tok/s | 3.310751 | 2.629787 | −0.680964 | −20.57% |
| Ministral-3-3B | 单样本推理时间 / ms | 18144.832 | 28845.991 | +10701.159 | +58.98% |
| Ministral-3-3B | 吞吐量 / tok/s | 3.524309 | 3.026820 | −0.497489 | −14.12% |
| Hermes-3-3B | 单样本推理时间 / ms | 7449.840 | 5418.154 | −2031.686 | −27.27% |
| Hermes-3-3B | 吞吐量 / tok/s | 4.813489 | 3.653278 | −1.160211 | −24.10% |
| Qwen2.5-7B | 单样本推理时间 / ms | 4933.115 | 6507.562 | +1574.447 | +31.91% |
| Qwen2.5-7B | 吞吐量 / tok/s | 2.690785 | 2.119883 | −0.570902 | −21.22% |

### 多模型 PPL 恢复效果

公开扰动模型单独运行时，PPL 高于基线。启用 Protected LLM-TZ 后，PPL 恢复到接近基线的水平

| 模型 | 保护块数 | 基线 | 公开扰动模型单独运行 | Protected LLM-TZ | 恢复偏差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B | 28 | 83.51 | 19185638.10 | 80.42 | −3.70% |
| Ministral-3-3B | 26 | 30.82 | 394.46 | 31.19 | +1.22% |
| Qwen3-4B | 36 | 72.98 | 24611.24 | 73.32 | +0.46% |
| Hermes-3-3B | 28 | 71.94 | 387.93 | 74.44 | +3.47% |
| Qwen2.5-7B | 28 | 97.58 | 448361.88 | 97.25 | −0.34% |

## 安全验证

| 验证项 | 实测结果 |
| --- | --- |
| 未授权应用访问受保护会话 | 提交任务和读取度量值均返回 EACCES，创建竞争会话返回 EBUSY |
| 非法会话状态转换 | 无会话时读取度量值返回 EPERM，重复激活会话返回 EALREADY |
| 策略篡改 | 模型哈希与策略不符，系统在推理前报告 policy hash mismatch 并中止请求 |
| REE 用户态内存扫描 | 正对照中找到标记数据，导入安全张量并清空输入缓冲区后未找到 |
| FFN 中间张量驻留 | Gate、Up、hidden 和 Down 四个阶段均未在 REE 内存中检出对应的标记数据 |
| Secure RAM 写入 | 普通内核写入目标地址时触发异步 SError，内核随即崩溃 |

脚本用法见[AttackValidation 说明](./AttackValidation/README.md)，测试环境和结果见[安全性验证文档](./docs-llmtz/安全性验证文档.md)

## 可视化演示

按 [Web 演示说明](./demo/README.md) 配置模型和策略，在两个终端中分别从仓库根目录启动后端和前端

启动后端服务

```bash
cd demo/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

启动前端服务

```bash
cd demo/frontend
npm install
npm run dev -- --host 0.0.0.0
```

在浏览器中访问以下地址，将 board-ip 替换为开发板的 IP 地址

```text
http://<board-ip>:5173
```

界面可对比公开扰动模型在启用校正前后的输出，并显示会话和校正状态

![前后端展示](assets/README/前后端展示.jpg)

## 相关资源

- [ROCK 5B+ 官方文档](https://docs.radxa.com/rock5/rock5b/getting-started/introduction)
- [OP-TEE 官方文档](https://optee.readthedocs.io/en/latest/)
- [llama.cpp 项目](https://github.com/ggml-org/llama.cpp)
- [rk-llama.cpp 项目](https://github.com/invisiofficial/rk-llama.cpp)

## 开源许可与第三方来源

仓库中继承或修改的第三方代码遵循原许可证，并保留原版权声明和许可证文本

本队新增的 LLM-TZ 可信推理代码采用 BSD-3-Clause 许可证

| 来源 | 使用目的 | 许可证说明 |
| --- | --- | --- |
| llama.cpp/ggml | 大模型推理基础框架、GGUF 模型加载和计算图执行 | 保留上游 MIT 许可证 |
| rk-llama.cpp | RK3588 和 RKNPU 推理后端 | 保留上游许可证与版权声明 |
| OP-TEE | TEE 的 CA、TA 接口、安全世界运行环境和安全存储 | 保留 OP-TEE 原项目许可证 |
| ROCK 5B+ 官方文档 | 开发板部署与调试参考 | 按 Radxa 官方文档声明 |
