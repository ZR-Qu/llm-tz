# 2026年全国大学生计算机系统能力大赛-操作系统设计赛(全国)-OS功能挑战赛道

## LLM-TZ：基于 OP-TEE 与 RKNPU 的端侧大模型可信推理系统

## 参赛信息

- 院校：华中科技大学
- 队伍 ID：T2026104879910616
- 队伍名称：星期四吃麦当劳
- 赛题 ID：proj42
- 赛题中文名称：面向终端设备的可信AI软件栈构建技术研究
- 赛题英文名称：Research on the Construction Technology of Trusted AI Software Stack for Terminal Devices
- 赛题类型：学术型
- 难度等级：A
- 项目名称：LLM-TZ：基于 OP-TEE 与 RKNPU 的边缘大模型可信推理系统
- 作者：屈子睿、刘益冰、姚孟含

## 文档说明

设计方案文档、代码说明文档、性能测试文档、稳定性测试文档、演示 PPT 和演示视频均放在 `./docs-llmtz`

## 项目简介

LLM-TZ 基于 rk-llama.cpp / llama.cpp 框架开发，面向 RK3588 终端设备上的 RKNPU 大模型推理路径，引入 OP-TEE 可信执行环境，构建端侧大模型可信推理系统

项目目标是在保留 RKNPU 硬件加速效率的同时，将策略校验、私有参数、关键计算可信校正和激活保护逻辑放入 Secure World，降低公开模型文件被离线复用、运行路径被绕过以及关键中间数据被篡改的风险

当前端侧大模型推理已经能够在 NPU 上运行，但推理过程仍然经过 AI runtime、加速器 backend、NPU driver、模型文件加载和内存管理等多层软件栈

LLM-TZ 将大规模公开计算保留在 Normal World 和 RKNPU 路径中执行，将小规模可信校正和可信校验放入 OP-TEE TA 中，从而在可信保护与推理性能之间取得平衡

新增的核心实现主要位于 `./llm-tz` 目录，包含 OP-TEE TA、host provision 工具、安全存储、策略校验、关键计算可信校正和激活保护逻辑

`ggml/src/ggml-rknpu2`中包含RKNPU backend接入代码，`platform/patches/`中包含OP-TEE和RKNPU平台补丁，`tools/`中包含部署、运行、评测和攻击验证脚本

项目以 Qwen、Hermes、Ministral 等量化大模型为实验对象，围绕首 token 延迟、单样本推理时间、吞吐量、PPL 恢复质量和公开模型单独运行退化效果进行验证

代表性模型的推理性能损耗控制在赛题要求的 30% 以内

## 系统架构

LLM-TZ 将推理系统划分为公开计算路径和 TEE 可信路径：

![系统架构图](assets/README/系统架构图.png)

Normal World 负责模型加载、图执行、RKNPU 调度和大规模矩阵计算

Secure World 负责保存私有参数、绑定运行策略、校验可信路径，并在关键位置完成小规模可信校正和激活保护

运行时主要产物包括：

```text
public_protected.gguf       公开保护模型
policy.json                 策略绑定文件
runtime_public.meta.json    公开运行时元数据
TA secure storage           TEE 中保存的私有参数
```

公开模型可以独立部署，但未启用 TEE 可信路径时模型质量会明显下降

启用 LLM-TZ 后，运行时通过 TA 中保存的私有参数对关键计算进行可信校正，使输出质量接近原始模型

## 核心技术路线

### 1. 可信策略绑定与安全存储

系统通过 policy package 将公开模型、运行时元数据和 TEE 中保存的私有参数绑定

部署阶段将私有参数 provision 到 TA secure storage

运行时通过 runner 身份认证、策略哈希校验和 RKNPU 测量验证，确认当前推理任务与已部署策略一致

### 2. 关键计算可信校正与激活保护

LLM-TZ 保留 RKNPU 的主要推理计算能力，将少量私有参数、策略校验和关键校正逻辑放入 OP-TEE TA

推理过程中，RKNPU 负责公开计算，TEE 在关键位置对公开计算结果进行可信校正，并完成必要的非线性激活处理

系统还对 attention 输出激活引入分组置换，使公开模型单独运行时难以保持正确的内部表示对齐

启用 TEE 可信路径后，激活表示重新对齐，模型质量恢复到接近 baseline 的水平

### 3. RKNPU 后端接入

在 `ggml-rknpu2` 后端中，系统遍历 GGML graph，识别需要保护的矩阵计算和激活张量

普通计算继续走 RKNPU，protected 节点通过 `matmul_client.c` 调用 OP-TEE TA 完成可信校正或置换，再写回推理路径

### 4. RKNPU 驱动可信接入模块

项目在`platform/patches/rknpu/`中提供RKNPU补丁，引入LLM-TZ session state machine，增加`PREPARE_SESSION`、`GET_MEASUREMENT`、`ACTIVATE_SESSION`、`CLOSE_SESSION`等ioctl流程

驱动侧提供 RKNPU module text measurement，并在 TA 验证通过后进入 ACTIVE 状态，对非 owner 进程的 submit 进行拦截，从而把 RKNPU 提交路径纳入可信推理会话

### 5. 性能优化与演示验证

系统通过私有参数预加载、按 token 维度分块、prefill/decode 分路径优化等机制降低 TEE 开销；同时提供 benchmark、PPL、攻击验证脚本和 Web 演示系统，用于展示 baseline、公开模型单独运行和 TEE 可信路径三种模式下的效果

## 目录结构

```text
.
├── llm-tz/                     # OP-TEE TA、host CA 与安全存储逻辑
│   ├── ta/                     # TA 侧命令分发、安全存储、可信校正与激活保护
│   └── host/                   # provision、measurement、self-test 等 host 工具
├── ggml/src/ggml-rknpu2/       # RKNPU backend 与 LLM-TZ runtime bridge
│   └── llm-tz/                 # Normal World 到 OP-TEE TA 的 client bridge
├── platform/                   # TNB平台补丁和固件打包输入
│   ├── patches/optee-os/       # TNB PTA补丁
│   ├── patches/rknpu/          # REE-side RKNPU driver补丁
│   └── tnb-firmware/           # TNB OP-TEE FIT打包输入
├── tools/                      # 部署、运行、benchmark、PPL 评估脚本
├── tools/gguf_split/           # 保护模型与 policy package 生成工具
├── AttackValidation/           # 攻击验证与对比脚本
├── demo/                       # Web 前后端演示系统
├── docs-llmtz/                 # 设计、代码说明和测试文档
├── docs/                       # 上游及项目相关文档
└── LICENSE                     # 上游许可证文本
```

关键文件：

```text
tools/llm_tz_deploy.sh                  部署 LLM-TZ runtime
tools/llm_tz_run.sh                     受控运行入口
tools/llm_tz_benchmark.sh               推理性能测试
tools/llm_tz_eval_ppl.sh                PPL 恢复质量测试
platform/patches/rknpu/                 REE-side RKNPU driver补丁
platform/patches/optee-os/              TNB PTA补丁
platform/tnb-firmware/pack.sh           TNB OP-TEE FIT打包
platform/README.md                       TNB平台源码与补丁基线
tools/tnb/README.md                      TNB构建与诊断工具说明
llm-tz/ta/layer_ta.c                    TA command 分发
llm-tz/ta/ffn_store.c                   关键线性层与非线性恢复
llm-tz/ta/act_group_perm_store.c        激活分组置换
ggml/src/ggml-rknpu2/llm-tz/matmul_client.c  Normal World 到 TA 的 bridge
ggml/src/ggml-rknpu2/ggml-rknpu2.cpp    RKNPU graph 执行与 protected 节点接入
docs-llmtz/代码说明文档.md              代码结构与调用链说明
docs-llmtz/TNB部署文档.md               TNB OP-TEE固件部署
docs-llmtz/RKNPU驱动部署文档.md         REE-side RKNPU driver部署
```

## 完整部署流程

### 1. RKNPU 驱动可信接入模块

RKNPU驱动以`platform/patches/rknpu/`补丁集交付，需要应用到匹配的完整kernel tree

该模块提供 RKNPU session state machine、module text measurement 和 ACTIVE submit gate

```bash
git -C <rknpu-kernel-tree> am \
  <rk-llama.cpp>/platform/patches/rknpu/*.patch
```

编译并替换 `rknpu.ko` 后重启系统

源码基线和补丁应用方式见[`platform/README.md`](./platform/README.md)，模块编译、冷部署和measurement provisioning见[`RKNPU驱动部署文档`](./docs-llmtz/RKNPU驱动部署文档.md)

### 2. RKNPU measurement provision

驱动替换并重启后，先验证 RKNPU session state machine，再将当前 RKNPU module measurement 写入 TA：

```bash
cd <rknpu-driver-tree>
mkdir -p build-tools

gcc -Wall -Wextra -O2 \
  -o build-tools/rknpu_llmtz_prepare_test \
  tools/rknpu_llmtz_prepare_test.c

./build-tools/rknpu_llmtz_prepare_test
tools/llmtz-provision-rknpu.sh
```

### 3. OP-TEE TA 构建与安装

设置 OP-TEE TA dev kit 路径后构建：

```bash
make -C llm-tz/ta \
  TA_DEV_KIT_DIR=<export-ta_arm64> \
  -j$(nproc)
```

生成的 TA 文件：

```text
llm-tz/ta/8aaaf200-2450-4d0e-8f0b-2b55566d1101.ta
```

安装到开发板 TA 目录：

```bash
sudo install -o root -g root -m 0644 \
  llm-tz/ta/8aaaf200-2450-4d0e-8f0b-2b55566d1101.ta \
  /lib/optee_armtz/8aaaf200-2450-4d0e-8f0b-2b55566d1101.ta
```

### 4. 构建 LLM-TZ runtime

```bash
cmake -B build-llmtz \
  -DGGML_RKNPU2=ON \
  -DGGML_RKNPU2_LLM_TZ=ON \
  -DTEEC_INCLUDE_DIR=<teec-include-dir> \
  -DTEEC_LIB_DIR=<teec-lib-dir>

cmake --build build-llmtz -j$(nproc)
```

### 5. 离线生成保护模型

离线工具先生成覆盖全部完整FFN块的public disturbed model和protection secrets，再组合OrthMix。通用参数固定使用35%扰动、rank 8和Factor Multiplexing

当前限制：

- 输入模型需为Q8_0 GGUF；
- Protected Linear自动选择全部完整FFN块，当前最多48块；
- OrthMix当前固定处理`0,13,27`；
- `compose_ffn_orthmix.py`当前只接受2048或4096通道模型。

生成FFN-only包：

```bash
MODEL="<original-model.gguf>"
FFN="<ffn-output-dir>"
FFN_POLICY_ID="<ffn-policy-id>"
PROTECTED_LINEAR_SEED="<private-random-seed>"

test -f "$MODEL" || { echo "找不到模型：$MODEL"; exit 1; }
test ! -e "$FFN" || { echo "输出目录已存在：$FFN"; exit 1; }
mkdir -p "$FFN"

python3 tools/gguf_split/obfuscate_protection_policy.py \
  "$MODEL" \
  --public-model "$FFN/public_protected.gguf" \
  --secret-dir "$FFN/secrets" \
  --runtime-meta "$FFN/runtime_public.meta.json" \
  --policy "$FFN/policy.json" \
  --policy-id "$FFN_POLICY_ID" \
  --act-blocks "" \
  --rank 8 \
  --mask-mode loro-fm \
  --scale 0.35 \
  --noise-mag 0.04 \
  --min-delta-ratio 0.02 \
  --delta-limit-ratio 0.25 \
  --cornerstone-count 4 \
  --fm-terms 2 \
  --protected-linear-seed "$PROTECTED_LINEAR_SEED"
```

不传`--ffn-blocks`时，脚本自动保护模型中的全部完整FFN块。`PROTECTED_LINEAR_SEED`用于生成protection secrets，应随机生成、保密，且不同policy不应复用

组合OrthMix：

```bash
HYBRID="<hybrid-output-dir>"
POLICY_ID="<policy-id>"
FFN_SHA="$(sha256sum "$FFN/public_protected.gguf" | awk '{print $1}')"

test ! -e "$HYBRID" || { echo "输出目录已存在：$HYBRID"; exit 1; }

python3 tools/gguf_split/compose_ffn_orthmix.py \
  "$FFN" \
  --output-dir "$HYBRID" \
  --expected-ffn-model-sha256 "$FFN_SHA" \
  --policy-id "$POLICY_ID" \
  --policy-binding-source "policy.json:policy_id"
```

最终的`$HYBRID`包含public disturbed model、runtime meta、policy和provision-only的protection secrets。运行时不应依赖明文protection secrets

### 6. 部署policy package

policy package 包含公开模型、公开元数据、策略文件和 provision-only 的私有参数

私有参数只用于部署阶段，运行时由 TA secure storage 提供

```bash
tools/llm_tz_deploy.sh \
  --policy-id <policy-id> \
  --work-dir <policy-workdir>
```

### 7. 推理验证

```bash
tools/llm_tz_run.sh \
  --policy-id <policy-id> \
  -- --prompt "Hello" -n 64 --log-disable
```

运行日志中应包含：

```text
RKNPU measurement verified
protection active
```

### 8. PPL评估

```bash
LLM_TZ_FFN_CHUNK_M=<chunk-m> \
tools/llm_tz_eval_ppl.sh \
  --policy-id <policy-id> \
  --original-model <original-model.gguf> \
  --work-dir <ppl-workdir> \
  --ctx-size <ctx-size> \
  --timeout <seconds>
```

该脚本会依次计算 baseline、公开模型单独运行和 TEE 可信路径三种模式的 PPL，并在 `<ppl-workdir>` 下生成 summary 和 csv 结果

## 测试结果

### Protected LLM-TZ推理性能（历史数据）

以下历史五模型数据使用Protected LLM-TZ恢复路径，未启用TNB

Qwen3-1.7B、Qwen3-4B、Hermes-3-3B 的首 token 延迟损耗控制在 30% 以内，Ministral-3-3B 的首 token 数据未纳入下表汇总

| 模型 | Baseline首token延迟 | Protected LLM-TZ首token延迟 | 绝对变化 | 损耗 |
|---|---:|---:|---:|---:|
| Qwen3-1.7B | 503.878 ms | 611.554 ms | +107.676 ms | +21.37% |
| Qwen3-4B | 858.072 ms | 1094.962 ms | +236.890 ms | +27.61% |
| Hermes-3-3B | 596.497 ms | 764.722 ms | +168.225 ms | +28.20% |
| Qwen2.5-7B | 1216.324 ms | 1787.495 ms | +571.171 ms | +46.96% |

128 token 单样本推理时间和吞吐量对比如下：

| 模型 | 指标 | Baseline | Protected LLM-TZ | 绝对变化 | 损耗 |
|---|---|---:|---:|---:|---:|
| Qwen3-1.7B | 单样本推理时间 | 11237.938 ms | 13385.368 ms | +2147.430 ms | +19.11% |
| Qwen3-1.7B | 吞吐量 | 5.962354 tok/s | 5.010450 tok/s | -0.951904 tok/s | -15.97% |
| Qwen3-4B | 单样本推理时间 | 39520.005 ms | 30755.609 ms | -8764.396 ms | -22.18% |
| Qwen3-4B | 吞吐量 | 3.310751 tok/s | 2.629787 tok/s | -0.680964 tok/s | -20.57% |
| Ministral-3-3B | 单样本推理时间 | 18144.832 ms | 28845.991 ms | +10701.159 ms | +58.98% |
| Ministral-3-3B | 吞吐量 | 3.524309 tok/s | 3.026820 tok/s | -0.497489 tok/s | -14.12% |
| Hermes-3-3B | 单样本推理时间 | 7449.840 ms | 5418.154 ms | -2031.686 ms | -27.27% |
| Hermes-3-3B | 吞吐量 | 4.813489 tok/s | 3.653278 tok/s | -1.160211 tok/s | -24.10% |
| Qwen2.5-7B | 单样本推理时间 | 4933.115 ms | 6507.562 ms | +1574.447 ms | +31.91% |
| Qwen2.5-7B | 吞吐量 | 2.690785 tok/s | 2.119883 tok/s | -0.570902 tok/s | -21.22% |

### Qwen3-1.7B TEE-TNB性能

使用Qwen3-1.7B Q8_0、policy ID`qwen3-1.7b-0.35`、`hello`输入9token、生成64token，每种模式重复5次

| 模式 | TTFT | 运行时样本时间 | 吞吐量 |
|---|---:|---:|---:|
| Baseline | 513.045ms | 10964.022ms | 6.123850tok/s |
| Protected LLM-TZ | 602.858ms | 13285.601ms | 5.052224tok/s |
| TEE-TNB LLM-TZ | 573.208ms | 10504.934ms | 6.444021tok/s |

TEE-TNB LLM-TZ相对Protected LLM-TZ的吞吐量提高27.55%，本次测试吞吐量为6.44tok/s，Baseline为6.12tok/s

完整测试方法、数据和真实截图见[性能测试文档](./docs-llmtz/性能测试文档.md)

### 多模型 PPL 恢复效果

在多模型 PPL 对照实验中，公开模型单独运行时模型质量明显退化

启用Protected LLM-TZ可信路径后，PPL基本恢复到baseline水平

| 模型 | 保护块数 | Baseline | Public-only | Protected LLM-TZ | 恢复偏差 |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 28 | 83.51 | 19185638.10 | 80.42 | -3.70% |
| Ministral-3-3B | 26 | 30.82 | 394.46 | 31.19 | +1.22% |
| Qwen3-4B | 36 | 72.98 | 24611.24 | 73.32 | +0.46% |
| Hermes-3-3B | 28 | 71.94 | 387.93 | 74.44 | +3.47% |
| Qwen2.5-7B | 28 | 97.58 | 448361.88 | 97.25 | -0.34% |

## 安全验证

项目提供 baseline、公开模型单独运行和 TEE 可信路径三种模式的对比验证

公开模型单独运行时只使用公开保护模型，不启用 TA 内部私有参数

TEE 可信路径通过策略绑定、RKNPU 测量验证和 TA 可信校正流程完成可信推理

攻击验证脚本位于：

```text
AttackValidation/
```

运行示例：

```bash
AttackValidation/llm_tz_attack_demo.sh
```

验证重点包括：

```text
公开模型离线运行退化
TEE 恢复后的 PPL 回归
策略绑定与运行路径校验
关键中间表示置换后的恢复效果
```

## 可视化演示

Web 演示系统位于：

```text
demo/
```

后端启动：

```bash
cd demo/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

前端启动：

```bash
cd demo/frontend
npm install
npm run dev -- --host 0.0.0.0
```

浏览器访问：

```text
http://<board-ip>:5173
```

演示界面用于展示 TEE 可信路径、公开模型单独运行对比和可信路径证据

![前后端展示](assets/README/前后端展示.jpg)



## 相关资源

- 开发板 ROCK 5B+ 官方文档：https://docs.radxa.com/rock5/rock5b/getting-started/introduction
- OP-TEE 官方文档：https://optee.readthedocs.io/en/latest/
- llama.cpp 项目：https://github.com/ggml-org/llama.cpp
- rk-llama.cpp 项目：https://github.com/invisiofficial/rk-llama.cpp

## 开源许可与第三方来源

本项目基于 llama.cpp / rk-llama.cpp 等开源项目扩展实现

仓库中继承或修改的第三方开源代码继续遵循其原始许可证，并保留原始版权声明和许可证文本

本队新增的 LLM-TZ 可信推理相关源代码采用 BSD-3-Clause License

主要第三方来源如下：

| 来源 | 使用目的 | 许可证说明 |
|---|---|---|
| llama.cpp / ggml | 大模型推理基础框架、GGUF 模型加载、graph 执行 | 保留上游 MIT License |
| rk-llama.cpp | RK3588 / RKNPU 推理后端 | 保留上游许可证与版权声明 |
| OP-TEE | TEE CA/TA 接口、安全世界运行环境、secure storage | 保留 OP-TEE 原项目许可证 |
| ROCK 5B+ 官方文档 | 开发板部署与调试参考 | 按 Radxa 官方文档声明 |
