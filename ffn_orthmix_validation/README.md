# FFN 与 OrthMix 混合保护功能说明

## 功能范围

使用 Qwen3-1.7B 验证 FFN 和 OrthMix 两条保护路径

- Layer TA 利用低秩因子校正 28 个 Transformer 块中 Gate、Up 和 Down 三个线性层的输出
- OrthMix 使用组内正交混合恢复第 0、13、27 块的 attn_output_before_wo 激活

公开模型只包含变换后的权重。TA 保存 FFN 因子和 OrthMix 变换参数。RKNPU 后端识别计算图中的受保护节点，请求 TA 恢复计算结果。主机端的推理进程无需保存这些参数

两条路径共用一个认证会话。TA 校验公开模型、运行时元数据、策略与各保护对象的绑定关系，并在会话中固定已认证的对象身份，防止不同部署批次的 FFN 因子与 OrthMix 参数混用

## 运行条件

运行时指定元数据、策略和启用 OrthMix 恢复的块编号

```bash
PKG=/path/to/ffn-orthmix-package
BUILD_ROOT=/path/to/project/build

sudo -u llmtz-runner env -i \
  HOME=/nonexistent \
  PATH=/usr/local/bin:/usr/bin:/bin \
  LD_LIBRARY_PATH="$BUILD_ROOT/bin:/opt/llm-tz/lib" \
  LLM_TZ_META="$PKG/runtime_public.meta.json" \
  LLM_TZ_POLICY="$PKG/policy.json" \
  LLM_TZ_ACT_ORTHMIX_BLOCKS=0,13,27 \
  bash -c 'ulimit -n 65536; exec "$@"' bash \
  "$BUILD_ROOT/bin/llama-cli" \
  -m "$PKG/public_ffn_orthmix.gguf" \
  -c 2048 -n 512 -cnv --reasoning on
```

初始化成功时的日志

```text
LLM-TZ: pinned authenticated group_orthogonal_mix Meta to this Session
LLM-TZ: enabled group_orthogonal_mix activation restore blocks=0,13,27
LLM-TZ: enabled protected-linear low-rank offload blocks=28 rank=8
```

## 验收结果

| 测试项 | 结果 |
| --- | --- |
| 启用 FFN 与 OrthMix 恢复 | 推理正常完成，输出可读 |
| 未指定 OrthMix 恢复的块 | 输出失真，对话模式下也可能因格式非法而被输出解析器中止 |
| 篡改第 0 块的 OrthMix 参数包 | TA 拒绝部署请求，返回 TEEC_ERROR_SECURITY |
| 重新部署未篡改的包 | 部署成功，策略会话自检通过 |

## 性能测试

原始模型和启用恢复的混合保护模型使用相同的测试配置

| 平台 | 模型 | 上下文长度 / token | 输入 | 生成上限 / token | 次数 |
| --- | --- | ---: | --- | ---: | ---: |
| Radxa Rock 5B Plus，RK3588 | Qwen3-1.7B-Q8_0 | 2048 | hello | 64 | 3 |

测试使用 llama-cli 的 -cnv -st --reasoning on 参数，表中为三次测试的平均值

| 场景 | 提示处理吞吐量 / tok/s | 生成吞吐量 / tok/s |
| --- | ---: | ---: |
| 原始模型 | 18.0 | 6.2 |
| 混合保护模型，启用恢复 | 14.9 | 5.6 |

启用混合保护后，平均生成吞吐量比原始模型低约 9.7%

## 离线检查

```bash
PYTHONDONTWRITEBYTECODE=1 \
  python3 group_orthogonal_mix_validation/test_hybrid_runtime_contract.py

PYTHONDONTWRITEBYTECODE=1 \
  python3 group_orthogonal_mix_validation/test_hybrid_package_contract.py \
  --package /path/to/ffn-orthmix-package
```
