# FFN 与 orthmix 混合保护功能说明

## 功能范围

该功能在同一模型部署中同时保护两条计算路径：

- FFN：28 个 Transformer Block 的 gate、up、down 线性层使用低秩因子恢复；
- orthmix：Block 0、13、27 的 `attn_output_before_wo` 激活使用组内正交混合恢复。

公开模型只包含变换后的权重。FFN 因子和 orthmix 私密变换材料由 TA 保存；Runtime 在
RKNPU 计算图中分别拦截对应路径并请求 TA 恢复，Host 不保存这些私密材料。

两条路径使用同一个认证会话。TA 校验公共模型、Runtime Meta、Policy 和各保护对象的
绑定关系，并在会话中固定已认证的对象身份，避免不同部署批次的 FFN 因子与 orthmix
材料混用。

## 运行条件

运行混合保护模型时，需提供 Runtime Meta、Policy 和 orthmix Block 列表：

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

初始化成功时，日志应包含：

```text
LLM-TZ: pinned authenticated group_orthogonal_mix Meta to this Session
LLM-TZ: enabled group_orthogonal_mix activation restore blocks=0,13,27
LLM-TZ: enabled protected-linear low-rank offload blocks=28 rank=8
```

前两行分别表示 orthmix 会话 Meta 已认证并且恢复路径已启用；第三行表示 28 个 FFN
Block 的低秩恢复已启用。

## 验收结果

| 测试项 | 结果 |
|---|---|
| 启用 FFN 与 orthmix 恢复 | 正常完成推理，输出保持可读 |
| 未设置 orthmix 恢复 Block | 输出失真；在对话模式下也可能被输出解析器以非法格式中止 |
| 篡改 orthmix Block 0 私密 Bundle | TA 拒绝 Provision，请求返回 `TEEC_ERROR_SECURITY` |
| 重新 Provision 未篡改部署 | 成功，Policy Session 自检通过 |

## 性能测试

测试平台为 Radxa Rock 5B Plus（RK3588），模型为 Qwen3-1.7B-Q8_0。使用
`llama-cli -cnv -st --reasoning on`，context 为 2048，输入 `hello`，生成 64 token。
每个正向场景执行三次，表中为平均吞吐。

| 场景 | Prompt 吞吐 | Generation 吞吐 |
|---|---:|---:|
| 原始模型 | 18.0 t/s | 6.2 t/s |
| 混合保护模型，启用恢复 | 14.9 t/s | 5.6 t/s |

混合保护的生成吞吐相对原始模型下降约 9.7%。未启用 orthmix 恢复时，输出会失真，
因此不作为性能基准。

## 离线检查

```bash
PYTHONDONTWRITEBYTECODE=1 \
  python3 group_orthogonal_mix_validation/test_hybrid_runtime_contract.py

PYTHONDONTWRITEBYTECODE=1 \
  python3 group_orthogonal_mix_validation/test_hybrid_package_contract.py \
  --package /path/to/ffn-orthmix-package
```

前者检查 Runtime 对混合 Meta 的解析和接线；后者检查包内模型、Runtime Meta、Policy、
FFN 因子和 orthmix 对象之间的身份绑定。
