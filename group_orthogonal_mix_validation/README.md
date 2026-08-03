# orthmix功能说明

## 功能范围

orthmix 用于保护 Qwen3 attention output 路径上的激活。当前固定处理 Block 0、13、27，
位置为 `attn_output_before_wo`，通道数为 2048，组大小为 32。

受保护模型运行时，RKNPU 后端在对应 W_O 计算前取得激活数据并调用 TA。TA 根据已认证
的会话 Meta 对激活执行恢复，然后将结果写回计算图。恢复不在 Host 侧保存私密变换参数。

运行会话须同时通过模型哈希、Policy binding 和 Runtime Meta 哈希校验。会话建立后，TA
固定该会话使用的已认证 Meta；后续对象更新不会与旧会话缓存混用。

## 运行条件

恢复由 `LLM_TZ_ACT_ORTHMIX_BLOCKS` 控制。设置为 `0,13,27` 时，三个目标 Block 的
W_O 激活会进入 TA 恢复路径。未设置该变量时，orthmix 配置仍可被加载和认证，但不会
插入恢复节点。

```bash
V2_ROOT=/path/to/qwen3-1.7b-attn-orthmix-v1
BUILD_ROOT=/path/to/project/build
MODEL=/path/to/protected-model

sudo -u llmtz-runner env -i \
  HOME=/nonexistent \
  PATH=/usr/local/bin:/usr/bin:/bin \
  LD_LIBRARY_PATH="$BUILD_ROOT/bin:/opt/llm-tz/lib" \
  LLM_TZ_META="$V2_ROOT/runtime_public.meta.json" \
  LLM_TZ_POLICY="$V2_ROOT/policy.json" \
  LLM_TZ_ACT_ORTHMIX_BLOCKS=0,13,27 \
  bash -c 'ulimit -n 65536; exec "$@"' bash \
  "$BUILD_ROOT/bin/llama-cli" \
  -m "$MODEL" \
  -c 2048 -n 512 -cnv --reasoning on
```

会话初始化成功时，标准错误输出包含：

```text
LLM-TZ: pinned authenticated group_orthogonal_mix Meta to this Session
LLM-TZ: enabled group_orthogonal_mix activation restore blocks=0,13,27
```

第一行表示 TA 已固定本会话的认证 Meta；第二行表示 Runtime 已加载 orthmix 配置。
实际恢复仍取决于 `LLM_TZ_ACT_ORTHMIX_BLOCKS` 是否设置。

## 验收项

| 测试项 | 结果要求 |
|---|---|
| 原始模型 | 对话结果正常 |
| 受保护模型，启用恢复 | 对话结果正常 |
| 受保护模型，不启用恢复 | 输出无语义或解析失败 |
| 错误 Meta、Policy、模型身份或 Block 对象 | TA 拒绝请求 |

## 性能测试

测试平台为 Radxa Rock 5B Plus（RK3588）。模型为 Qwen3-1.7B-Q8_0；聊天参数为
`llama-cli -cnv -st --reasoning on`、context 2048、输入 `hello`、生成 64 token。
每个场景连续执行三次，下表为平均值。

| 场景 | Prompt 吞吐 | Generation 吞吐 | 总耗时 |
|---|---:|---:|---:|
| 原始模型 | 18.1 t/s | 6.20 t/s | 19.50 s |
| 受保护模型，启用恢复 | 17.2 t/s | 5.80 t/s | 21.24 s |
| 受保护模型，不启用恢复 | 17.4 t/s | 5.87 t/s | 20.70 s |

三组按原始、启用恢复、不启用恢复的顺序执行，设备温度和频率会影响绝对数值。启用和
不启用恢复的生成吞吐接近；该表仅用于上述平台和模型配置的验收记录。

## 离线检查

```bash
PYTHONDONTWRITEBYTECODE=1 \
  python3 group_orthogonal_mix_validation/test_stage2.py
```

该测试检查固定 Block、Policy binding、对象身份不匹配拒绝、发布中断清理、维度约束和
错误输入模型拒绝。
