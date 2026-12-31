# 2026年全国大学生计算机系统能力大赛-操作系统设计赛(全国)-OS功能挑战赛道

## LLM-TZ: 基于OP-TEE与RKNPU的端侧大模型可信推理系统

## 参赛信息

- 院校:华中科技大学
- 队伍ID: T2026104879910616
- 队伍名称: 星期四吃麦当劳
- 赛题ID: proj42
- 赛题中文名称: 面向终端设备的可信AI软件栈构建技术研究
- 赛题英文名称: Research on the Construction Technology of Trusted AI Software Stack for Terminal Devices
- 赛题类型: 学术型
- 难度等级: A
- 项目名称: "LLM-TZ: 基于OP-TEE与RKNPU的边缘大模型可信推理系统"
- 作者: 屈子睿、刘益冰、姚孟含

## 文档说明

设计方案文档、代码说明文档、性能测试文档、稳定性测试文档、安全性验证文档、RKNPU驱动部署文档、TNB部署文档、演示PPT和演示视频均放在`./docs-llmtz`

## 项目简介

LLM-TZ基于rk-llama.cpp/llama.cpp开发，面向RK3588终端设备上的RKNPU大模型推理路径，引入OP-TEE可信执行环境，构建端侧大模型可信推理系统

项目将公开大规模计算保留在非安全世界(Normal World)和RKNPU路径，将策略校验、保护秘密(protection secrets)、低秩可信校正和激活保护放入安全世界(Secure World)，在模型保护与推理性能之间取得平衡

LLM-TZ使用公开扰动模型执行公开计算，通过Layer TA中的保护秘密恢复正确推理语义，并由REE侧RKNPU驱动约束受保护推理会话和NPU任务提交

可信NPU后端(Trusted NPU Backend，TNB)进一步为受保护线性层建立可信NPU数据路径，由TNB PTA管理安全命令区域、安全输入输出区域、公开扰动权重映射槽位、NPU IOMMU和任务提交

项目以Qwen、Hermes、Ministral等Q8_0量化模型验证PPL恢复质量、公开模型单独运行退化效果、TTFT、运行时样本时间和吞吐量

当前Qwen3-1.7B TEE-TNB路径的TTFT额外开销约为10%，5次重复测试为11.73%；生成吞吐量为6.44tok/s，相比基线的6.12tok/s提高5.23%。

该结果达到赛题运行性能损耗控制在30%以内的要求，并将TTFT额外开销控制在10%左右

## 系统架构

![LLM-TZ TNB系统架构图](assets/README/LLM-TZ-TNB系统架构图-终版.png)

非安全世界负责模型加载、GGML计算图、RKNPU2后端和公开扰动权重设备缓冲区

Layer TA负责策略绑定、保护秘密、因子复用(FM)、低秩可信校正、SwiGLU、中间激活保护和Gate/Up/Down编排

TNB PTA是TNB的核心OP-TEE实现和可信NPU微驱动，负责校验命令模板，管理安全输入输出区域、公开扰动权重映射槽位和NPU IOMMU，并向RK3588 NPU提交任务

REE侧RKNPU驱动负责受保护推理会话、完整性度量和REE任务提交约束

运行时主要产物包括:

```text
public_protected.gguf       公开扰动模型
policy.json                 策略绑定文件
runtime_public.meta.json    公开运行时元数据
Layer TA安全存储            保护秘密
```

公开扰动模型可以独立部署，但未启用可信路径时模型质量会明显下降

启用LLM-TZ后，Layer TA通过保护秘密完成低秩可信校正，使输出质量恢复到接近原始模型

## 核心技术路线

### 1.可信策略绑定与安全存储

系统通过策略包绑定公开扰动模型、运行时元数据和保护秘密

部署阶段将保护秘密导入Layer TA安全存储

运行时通过runner身份认证、策略哈希校验和RKNPU完整性度量，确认推理任务与已部署策略一致

### 2.关键计算可信校正与激活保护

受保护线性层包括Transformer中的Gate、Up和Down投影，RKNPU负责公开扰动权重的矩阵计算，Layer TA通过低秩可信校正恢复正确结果

因子复用(FM)通过共享因子池和紧凑的因子组合描述复用可信因子，降低保护秘密存储开销

Layer TA在Gate/Up校正后执行SwiGLU，在Down计算后再次执行可信校正，并支持分组置换激活保护和OrthMix激活保护

### 3.RKNPU2后端接入

`ggml-rknpu2.cpp`遍历GGML计算图，识别需要保护的矩阵计算和中间激活张量

普通节点继续由RKNPU2后端执行，受保护节点通过`matmul_client.c`进入Layer TA

### 4.Trusted NPU Backend(TNB)

TEE-TNB路径的主要调用链为:

```text
GGML计算图
→RKNPU2后端
→matmul_client
→Layer TA
→tnb_core_client
→TNB PTA
→RK3588 NPU
```

Layer TA负责模型保护语义和Gate/Up/Down连续受保护执行，`tnb_core_client`负责Layer TA到TNB PTA的调用

TNB PTA校验命令模板，将安全命令、安全输入、公开扰动权重和安全输出映射到TNB管理的NPU IOMMU地址空间，再将命令中的访问地址替换为受控的NPU虚拟地址后提交任务

公开扰动权重仍是公开数据，通过权重映射槽位进入NPU IOMMU地址空间，不将完整原始权重或保护秘密交给TNB

注：当前TEE-TNB推理只适配Qwen3-1.7B，其他已支持模型使用Protected LLM-TZ路径

### 5.REE侧RKNPU驱动可信接入

`platform/driver-npu/`提供包含REE侧RKNPU驱动的Linux内核源码，引入`PREPARE_SESSION`、`GET_MEASUREMENT`、`ACTIVATE_SESSION`和`CLOSE_SESSION`等ioctl流程

驱动提供模块代码段完整性度量，并在Layer TA验证后进入ACTIVE状态，对非会话所有者进程的任务提交进行拦截

REE侧RKNPU驱动负责RKNPU保护会话和REE任务提交约束，TNB负责可信NPU数据路径，两者职责不同

### 6.性能优化与验证

系统复用TNB会话、受保护线性层权重映射槽位和已准备的NPU执行状态，并通过Gate/Up/Down连续执行、槽位选择合并和主机输入输出合并减少重复映射、数据往返和REE↔TEE切换

仓库提供性能测试、PPL和安全性验证脚本，并提供Web演示系统展示基线、公开模型单独运行、Protected LLM-TZ和TEE-TNB路径

## 目录结构

以下目录展示主仓库和平台子模块。

TNB PTA和REE侧RKNPU驱动通过Git子模块获取。

```text
.
├── llm-tz/
│   ├── ta/                     # Layer TA、可信校正、激活保护和TNB客户端
│   │   └── tnb_core_client.*   # Layer TA到TNB PTA的调用
│   ├── host/                   # 策略导入、完整性度量和自检工具
│   └── tnb/                    # TNB兼容与诊断User TA
├── ggml/src/ggml-rknpu2/
│   └── llm-tz/                 # RKNPU2后端到Layer TA的客户端桥接
├── platform/
│   ├── optee_os/               # 包含TNB PTA的OP-TEE源码子模块
│   ├── driver-npu/             # 包含RKNPU驱动的Linux内核子模块
│   └── tnb-firmware/           # TNB OP-TEE FIT打包输入
├── tools/
│   ├── gguf_split/             # 公开扰动模型和策略包生成工具
│   └── tnb/                    # TNB构建、诊断和full-model测试工具
├── AttackValidation/           # 安全性验证脚本
├── assets/README/              # README图片资源
├── demo/                       # Web前后端演示系统
├── docs-llmtz/                 # LLM-TZ设计、代码、部署和测试文档
├── docs/                       # 上游及项目相关文档
└── LICENSE                     # 上游许可证文本
```

关键文件:

```text
tools/llm_tz_deploy.sh                       部署LLM-TZ运行时和策略包
tools/llm_tz_run.sh                          Protected和TEE-TNB受控运行入口
tools/llm_tz_benchmark.sh                    推理性能测试
tools/llm_tz_eval_ppl.sh                     PPL恢复质量测试
tools/gguf_split/obfuscate_protection_policy.py 生成受保护线性层保护包
tools/gguf_split/compose_ffn_orthmix.py       组合OrthMix保护
tools/tnb/README.md                           TNB构建与诊断工具说明
platform/driver-npu/                        Linux内核和REE侧RKNPU驱动
platform/optee_os/                          TNB PTA和OP-TEE源码
platform/tnb-firmware/pack.sh                TNB OP-TEE FIT打包
platform/README.md                           平台子模块使用和更新说明
llm-tz/ta/layer_ta.c                        Layer TA命令分发和受保护线性层编排
llm-tz/ta/tnb_core_client.c                  Layer TA到TNB PTA的调用
llm-tz/ta/ffn_store.c                        受保护线性层的保护秘密和可信校正
llm-tz/ta/secure_tensor.c                    secure tensor管理
llm-tz/ta/act_group_perm_store.c             分组置换激活保护
llm-tz/ta/act_orthmix_store.c                OrthMix激活保护
ggml/src/ggml-rknpu2/llm-tz/matmul_client.c  非安全世界到Layer TA的客户端桥接
ggml/src/ggml-rknpu2/ggml-rknpu2.cpp         RKNPU计算图和protected节点接入
AttackValidation/README.md                   安全性验证入口
docs-llmtz/代码说明文档.md                   代码结构与调用链说明
docs-llmtz/TNB部署文档.md                    TNB OP-TEE固件部署
docs-llmtz/RKNPU驱动部署文档.md              REE侧RKNPU驱动部署
docs-llmtz/性能测试文档.md                   完整性能测试
docs-llmtz/安全性验证文档.md                 完整安全性验证
```

## 完整部署流程

先获取平台子模块。新克隆时执行：

```bash
git clone --recurse-submodules https://github.com/ZR-Qu/llm-tz.git
```

已克隆主仓库时，在仓库根目录执行`git submodule update --init --recursive`。
普通`git clone`可以跳过平台源码。完整内核包含仅大小写不同的文件，请在区分大小写的Linux文件系统中检出。

### 1.部署REE侧RKNPU驱动

REE侧RKNPU驱动源码位于`platform/driver-npu/drivers/rknpu/`。目标kernel和DTB还需包含平台前置修改。

```bash
KERNEL_DIR="$PWD/platform/driver-npu"
```

编译、冷部署和回退方式见[RKNPU驱动部署文档](./docs-llmtz/RKNPU驱动部署文档.md)，子模块版本管理见[platform说明](./platform/README.md)

### 2.部署TNB OP-TEE固件

TEE-TNB路径需要部署包含TNB PTA的OP-TEE固件，并使用同一次OP-TEE构建生成的TA开发包构建Layer TA

固件构建、备份、写入、读回校验和恢复流程见[TNB部署文档](./docs-llmtz/TNB部署文档.md)

Protected LLM-TZ路径不要求启用TEE-TNB执行模式

### 3.构建并安装Layer TA

```bash
make -C llm-tz/ta \
  TA_DEV_KIT_DIR=<export-ta_arm64> \
  -j"$(nproc)"

sudo install -o root -g root -m 0644 \
  llm-tz/ta/8aaaf200-2450-4d0e-8f0b-2b55566d1101.ta \
  /lib/optee_armtz/8aaaf200-2450-4d0e-8f0b-2b55566d1101.ta
```

### 4.构建LLM-TZ runtime和host工具

```bash
cmake -B build-llmtz \
  -DGGML_RKNPU2=ON \
  -DGGML_RKNPU2_LLM_TZ=ON \
  -DTEEC_INCLUDE_DIR=<teec-include-dir> \
  -DTEEC_LIB_DIR=<teec-lib-dir>

cmake --build build-llmtz -j"$(nproc)"

make -C llm-tz/host \
  TEEC_INCLUDE_DIR=<teec-include-dir> \
  TEEC_LIB_DIR=<teec-lib-dir>
```

### 5.离线生成保护模型

输入模型必须为Q8_0 GGUF。离线工具先生成覆盖全部受保护线性层的公开扰动模型和保护秘密，再组合OrthMix

通用参数使用35%扰动、rank 8和因子复用(FM)。受保护线性层当前自动覆盖最多48个完整Transformer块，OrthMix固定处理`0,13,27`，`compose_ffn_orthmix.py`只接受2048或4096通道模型

生成受保护线性层保护包:

```bash
MODEL="<original-model.gguf>"
FFN="<ffn-output-dir>"
FFN_POLICY_ID="<ffn-policy-id>"
PROTECTED_LINEAR_SEED="<private-random-integer>"

test -f "$MODEL" || { echo "找不到模型:$MODEL"; exit 1; }
test ! -e "$FFN" || { echo "输出目录已存在:$FFN"; exit 1; }
mkdir -p "$FFN"

PYTHONDONTWRITEBYTECODE=1 python3 \
  tools/gguf_split/obfuscate_protection_policy.py \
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

不传`--ffn-blocks`时，脚本自动选择模型全部完整Transformer块中的Gate、Up和Down受保护线性层。`PROTECTED_LINEAR_SEED`用于生成保护秘密，必须随机生成并保密，不同策略不应复用

组合OrthMix:

```bash
HYBRID="<hybrid-output-dir>"
POLICY_ID="<policy-id>"
FFN_SHA="$(sha256sum "$FFN/public_protected.gguf" | awk '{print $1}')"

test ! -e "$HYBRID" || { echo "输出目录已存在:$HYBRID"; exit 1; }

PYTHONDONTWRITEBYTECODE=1 python3 \
  tools/gguf_split/compose_ffn_orthmix.py \
  "$FFN" \
  --output-dir "$HYBRID" \
  --expected-ffn-model-sha256 "$FFN_SHA" \
  --policy-id "$POLICY_ID" \
  --policy-binding-source "policy.json:policy_id"
```

最终的`$HYBRID`包含公开扰动模型、运行时元数据、策略文件和仅用于导入的保护秘密，运行时不依赖明文保护秘密

### 6.部署策略包和运行时

```bash
tools/llm_tz_deploy.sh \
  --policy-id "$POLICY_ID" \
  --work-dir "$HYBRID" \
  --llama-cli build-llmtz/bin/llama-cli \
  --host llm-tz/host/llm_tz_host \
  --teec-lib-dir <teec-lib-dir>
```

该脚本安装运行时、公开扰动模型和公开元数据，并将保护秘密导入Layer TA安全存储

### 7.导入RKNPU完整性度量基线

部署runtime并重启到目标kernel后，构建session测试程序:

```bash
KERNEL_DIR="$PWD/platform/driver-npu"

mkdir -p "$KERNEL_DIR/build-tools"
gcc -Wall -Wextra -O2 \
  -o "$KERNEL_DIR/build-tools/rknpu_llmtz_prepare_test" \
  "$KERNEL_DIR/tools/rknpu_llmtz_prepare_test.c"

TESTER="$KERNEL_DIR/build-tools/rknpu_llmtz_prepare_test" \
HOST="/opt/llm-tz/bin/llm_tz_host" \
TEEC_LIB_DIR="/opt/llm-tz/lib" \
bash "$KERNEL_DIR/tools/llmtz-provision-rknpu.sh"
```

每次重新编译REE侧RKNPU驱动或更换kernel后都要重新执行，不能复制其他kernel或模块的完整性度量值

### 8.推理验证

Protected LLM-TZ路径:

```bash
tools/llm_tz_run.sh \
  --mode protected \
  --policy-id <policy-id> \
  --prompt "Hello" \
  -n 64 \
  --log-disable
```

Qwen3-1.7B TEE-TNB路径:

```bash
tools/llm_tz_run.sh \
  --mode tee-tnb \
  --policy-id <policy-id> \
  --prompt "Hello" \
  -n 64 \
  --log-disable
```

Protected路径日志应包含`RKNPU measurement verified`和`protection active`，TEE-TNB路径还应包含`TNB direct registered-weight path active`

### 9.PPL评估

```bash
LLM_TZ_FFN_CHUNK_M=<chunk-m> \
tools/llm_tz_eval_ppl.sh \
  --policy-id <policy-id> \
  --original-model <original-model.gguf> \
  --work-dir <ppl-workdir> \
  --ctx-size <ctx-size> \
  --timeout <seconds>
```

脚本依次计算基线、公开模型单独运行和Protected LLM-TZ三种模式的PPL，并在`<ppl-workdir>`生成汇总和CSV结果

## 测试结果

### Qwen3-1.7B TEE-TNB性能

使用Qwen3-1.7B Q8_0、policy ID`qwen3-1.7b-0.35`、`hello`输入9token、生成64token，每种模式重复5次

| 模式 | TTFT | 运行时样本时间 | 吞吐量 |
|---|---:|---:|---:|
| 基线 | 513.045ms | 10964.022ms | 6.123850tok/s |
| Protected LLM-TZ | 602.858ms | 13285.601ms | 5.052224tok/s |
| TEE-TNB LLM-TZ | 573.208ms | 10504.934ms | 6.444021tok/s |

TEE-TNB LLM-TZ相对Protected LLM-TZ的TTFT降低4.92%，运行时样本时间降低20.93%，吞吐量提高27.55%

TEE-TNB LLM-TZ相对基线的TTFT增加11.73%，运行时样本时间降低4.19%，吞吐量提高5.23%。该结果只适用于当前Qwen3-1.7B测试配置

完整测试方法、日志和真实截图见[性能测试文档](./docs-llmtz/性能测试文档.md)

### Protected LLM-TZ推理性能(历史数据)

以下历史五模型数据使用Protected LLM-TZ恢复路径，未启用TNB

Qwen3-1.7B、Qwen3-4B和Hermes-3-3B的TTFT损耗控制在30%以内，Ministral-3-3B的TTFT未纳入下表汇总

| 模型 | 基线TTFT | Protected LLM-TZ TTFT | 绝对变化 | 损耗 |
|---|---:|---:|---:|---:|
| Qwen3-1.7B | 503.878ms | 611.554ms | +107.676ms | +21.37% |
| Qwen3-4B | 858.072ms | 1094.962ms | +236.890ms | +27.61% |
| Hermes-3-3B | 596.497ms | 764.722ms | +168.225ms | +28.20% |
| Qwen2.5-7B | 1216.324ms | 1787.495ms | +571.171ms | +46.96% |

128token单样本推理时间和吞吐量如下:

| 模型 | 指标 | 基线 | Protected LLM-TZ | 绝对变化 | 损耗 |
|---|---|---:|---:|---:|---:|
| Qwen3-1.7B | 单样本推理时间 | 11237.938ms | 13385.368ms | +2147.430ms | +19.11% |
| Qwen3-1.7B | 吞吐量 | 5.962354tok/s | 5.010450tok/s | -0.951904tok/s | -15.97% |
| Qwen3-4B | 单样本推理时间 | 39520.005ms | 30755.609ms | -8764.396ms | -22.18% |
| Qwen3-4B | 吞吐量 | 3.310751tok/s | 2.629787tok/s | -0.680964tok/s | -20.57% |
| Ministral-3-3B | 单样本推理时间 | 18144.832ms | 28845.991ms | +10701.159ms | +58.98% |
| Ministral-3-3B | 吞吐量 | 3.524309tok/s | 3.026820tok/s | -0.497489tok/s | -14.12% |
| Hermes-3-3B | 单样本推理时间 | 7449.840ms | 5418.154ms | -2031.686ms | -27.27% |
| Hermes-3-3B | 吞吐量 | 4.813489tok/s | 3.653278tok/s | -1.160211tok/s | -24.10% |
| Qwen2.5-7B | 单样本推理时间 | 4933.115ms | 6507.562ms | +1574.447ms | +31.91% |
| Qwen2.5-7B | 吞吐量 | 2.690785tok/s | 2.119883tok/s | -0.570902tok/s | -21.22% |

### 多模型PPL恢复效果

公开扰动模型单独运行时模型质量明显退化，启用Protected LLM-TZ后PPL基本恢复到基线水平

| 模型 | 保护块数 | 基线 | 公开扰动模型单独运行 | Protected LLM-TZ | 恢复偏差 |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 28 | 83.51 | 19185638.10 | 80.42 | -3.70% |
| Ministral-3-3B | 26 | 30.82 | 394.46 | 31.19 | +1.22% |
| Qwen3-4B | 36 | 72.98 | 24611.24 | 73.32 | +0.46% |
| Hermes-3-3B | 28 | 71.94 | 387.93 | 74.44 | +3.47% |
| Qwen2.5-7B | 28 | 97.58 | 448361.88 | 97.25 | -0.34% |

## 安全验证

当前验证结果如下:

| 验证项 | 实测结果 | 结论 |
|---|---|---|
| 未授权CA | `SUBMIT`和`GET_MEASUREMENT`返回`EACCES`，竞争`PREPARE_SESSION`返回`EBUSY` | 阻断 |
| 未度量RKNPU路径 | 无会话测量返回`EPERM`，重复激活返回`EALREADY` | 阻断 |
| policy篡改 | 运行前检测`policy hash mismatch` | 阻断 |
| REE用户态内存扫描 | 正对照FOUND，secure tensor存活期间ABSENT | 未在被扫描REE映射中检出canary |
| 受保护线性层中间数据驻留 | Gate、Up、hidden和Down均为ABSENT | 未在被扫描REE映射中检出阶段canary |
| Secure RAM写入 | 非安全世界内核写入触发异步SError和kernel panic | 被测写入的硬件级阻断证据 |

运行基础验证:

```bash
AttackValidation/llm_tz_attack_demo.sh recommended \
  --policy-id <policy-id>
```

各项验证只证明对应脚本、攻击面和当前软硬件配置下的结果，不代表覆盖全部攻击面

脚本用法见[AttackValidation说明](./AttackValidation/README.md)，测试环境、完整结果和安全边界见[安全性验证文档](./docs-llmtz/安全性验证文档.md)

## 可视化演示

Web演示系统位于`demo/`

后端启动:

```bash
cd demo/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

前端启动:

```bash
cd demo/frontend
npm install
npm run dev -- --host 0.0.0.0
```

浏览器访问`http://<board-ip>:5173`

演示界面用于展示可信路径、公开扰动模型单独运行对比和可信路径证据

![前后端展示](assets/README/前后端展示.jpg)

## 相关资源

- 开发板ROCK 5B+官方文档:https://docs.radxa.com/rock5/rock5b/getting-started/introduction
- OP-TEE官方文档:https://optee.readthedocs.io/en/latest/
- llama.cpp项目:https://github.com/ggml-org/llama.cpp
- rk-llama.cpp项目:https://github.com/invisiofficial/rk-llama.cpp

## 开源许可与第三方来源

本项目基于llama.cpp/rk-llama.cpp等开源项目扩展实现

仓库中继承或修改的第三方开源代码继续遵循其原始许可证，并保留原始版权声明和许可证文本

本队新增的LLM-TZ可信推理相关源代码采用BSD-3-Clause License

主要第三方来源如下:

| 来源 | 使用目的 | 许可证说明 |
|---|---|---|
| llama.cpp/ggml | 大模型推理基础框架、GGUF模型加载和graph执行 | 保留上游MIT License |
| rk-llama.cpp | RK3588/RKNPU推理后端 | 保留上游许可证与版权声明 |
| OP-TEE | TEE CA/TA接口、安全世界运行环境和安全存储 | 保留OP-TEE原项目许可证 |
| ROCK 5B+官方文档 | 开发板部署与调试参考 | 按Radxa官方文档声明 |
