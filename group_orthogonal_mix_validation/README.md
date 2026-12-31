# OrthMix 功能说明

## 功能范围

OrthMix 通过组内正交混合保护注意力输出投影前的激活。验证使用 Qwen3-1.7B，选取第 0、13、27 块的 attn_output_before_wo 张量。每个张量有 2048 个通道，每 32 个通道分为一组

运行受保护模型时，RKNPU 后端在输出投影 W_O 前调用 TA。TA 根据已认证的会话元数据恢复激活，再将结果写回计算图。主机端推理进程不保存变换参数

建立会话时需要通过模型哈希、策略绑定和运行时元数据哈希校验。TA 将已认证的元数据固定在当前会话中，避免更新后的对象与旧会话缓存混用

## 运行条件

将 LLM_TZ_ACT_ORTHMIX_BLOCKS 设为 0,13,27 后，TA 会在这三个块执行输出投影前恢复激活。未设置该变量时，运行时仍可加载并认证 OrthMix 配置，但不会插入恢复节点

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

会话初始化成功时的日志

```text
LLM-TZ: pinned authenticated group_orthogonal_mix Meta to this Session
LLM-TZ: enabled group_orthogonal_mix activation restore blocks=0,13,27
```

## 验收项

| 测试项 | 结果要求 |
| --- | --- |
| 原始模型 | 对话结果正常 |
| 受保护模型，启用恢复 | 对话结果正常 |
| 受保护模型，未启用恢复 | 输出无语义或解析失败 |
| 元数据、策略、模型身份或块对象不匹配 | TA 拒绝请求 |

## 性能测试

测试依次运行原始模型、启用恢复的受保护模型和未启用恢复的受保护模型

| 平台 | 模型 | 上下文长度 / token | 输入 | 生成上限 / token | 次数 |
| --- | --- | ---: | --- | ---: | ---: |
| Radxa Rock 5B Plus，RK3588 | Qwen3-1.7B-Q8_0 | 2048 | hello | 64 | 3 |

测试使用 llama-cli 的 -cnv -st --reasoning on 参数，表中为三次测试的平均值

| 场景 | 提示处理吞吐量 / tok/s | 生成吞吐量 / tok/s | 总耗时 / s |
| --- | ---: | ---: | ---: |
| 原始模型 | 18.1 | 6.20 | 19.50 |
| 受保护模型，启用恢复 | 17.2 | 5.80 | 21.24 |
| 受保护模型，未启用恢复 | 17.4 | 5.87 | 20.70 |

## 离线检查

```bash
PYTHONDONTWRITEBYTECODE=1 \
  python3 group_orthogonal_mix_validation/test_stage2.py
```

离线测试检查块编号、策略绑定和张量维度。对象身份不匹配或模型输入错误时，程序应拒绝请求。发布中断后，程序应清理临时文件
