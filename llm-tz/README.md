# LLM-TZ OP-TEE 组件

## 1. 构建

使用与 OP-TEE 固件配套的 TA 开发包编译 Layer TA。TNB PTA 的 ABI 版本需为 48

```sh
make -C llm-tz/ta TA_DEV_KIT_DIR="$OPTEE_OUT/export-ta_arm64"
make -C llm-tz/host \
  TEEC_INCLUDE_DIR=/path/to/teec_export_usr/include \
  TEEC_LIB_DIR=/path/to/teec_export_usr/lib
```

按[TNB 部署文档](../docs-llmtz/TNB部署文档.md)将 Layer TA 安装到板端。TNB User TA 可选，用于诊断

## 2. 策略包与部署

```text
llm-tz-work/
├── public_protected.gguf
├── policy.json
├── runtime_public.meta.json
├── secrets/
└── results/
```

策略文件将公开扰动模型、运行时元数据和 TA 中的保护参数绑定在一起。不要将秘密因子或能重建这些因子的信息写入策略文件

部署时，主机工具将保护参数导入 TA 安全存储。推理程序读取已安装的策略、公开模型和元数据，由 TA 从安全存储中取出保护参数。部署后，明文参数文件应离线保存

在仓库根目录生成策略包

```sh
export LLM_TZ_WORK=/path/to/llm-tz-work
export MODEL_GGUF=/path/to/Qwen3-1.7B-Q8_0.gguf
export POLICY_ID=qwen3-1.7b-example

python3 tools/gguf_split/obfuscate_protection_policy.py \
  "$MODEL_GGUF" \
  --public-model "$LLM_TZ_WORK/public_protected.gguf" \
  --secret-dir "$LLM_TZ_WORK/secrets" \
  --runtime-meta "$LLM_TZ_WORK/runtime_public.meta.json" \
  --policy-id "$POLICY_ID"
```

重新生成策略时，沿用原策略 ID

```sh
python3 tools/gguf_split/obfuscate_protection_policy.py \
  --policy-only \
  --public-model "$LLM_TZ_WORK/public_protected.gguf" \
  --secret-dir "$LLM_TZ_WORK/secrets" \
  --runtime-meta "$LLM_TZ_WORK/runtime_public.meta.json" \
  --policy-id "$POLICY_ID"
```

部署策略包

```sh
sudo tools/llm_tz_deploy.sh "$LLM_TZ_WORK"
```

按策略 ID 运行推理

```sh
tools/llm_tz_run.sh --policy-id "$POLICY_ID" --mode protected --prompt "Hello" -n 64
tools/llm_tz_run.sh --policy-id "$POLICY_ID" --mode public-only --prompt "Hello" -n 64
tools/llm_tz_run.sh --policy-id "$POLICY_ID" --mode tee-tnb --prompt "Hello" -n 64
```

TEE-TNB 需要版本匹配的固件、Layer TA 和 RKNPU 驱动。配置方法见[TNB 部署文档](../docs-llmtz/TNB部署文档.md)和[RKNPU 驱动部署文档](../docs-llmtz/RKNPU驱动部署文档.md)

## 3. PPL 评估

```sh
tools/llm_tz_eval_ppl.sh --policy-id "$POLICY_ID" \
  "$MODEL_GGUF" "$LLM_TZ_WORK/results/ppl" --ctx-size 64
```
