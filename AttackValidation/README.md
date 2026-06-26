# LLM-TZ Attack Validation

本目录提供 LLM-TZ 的命令行攻击验证脚本，用于检查 protected session、measurement gate 和 policy hash binding 是否按预期拒绝未授权访问

## 用法

在仓库根目录运行

```bash
cd <repo>
```

运行全部验证：

```bash
AttackValidation/llm_tz_attack_demo.sh recommended \
  --policy-id <policy-id>
```

单独运行某一项：

```bash
AttackValidation/llm_tz_attack_demo.sh malicious-ca

AttackValidation/llm_tz_attack_demo.sh unmeasured-rknpu

AttackValidation/llm_tz_attack_demo.sh policy-tamper \
  --policy-id <policy-id>
```

如果 `driver-npu` 不在默认位置：

```bash
AttackValidation/llm_tz_attack_demo.sh recommended \
  --policy-id <policy-id> \
  --driver-dir <driver-npu-dir> \
  --tester <driver-npu-dir>/build-tools/rknpu_llmtz_prepare_test
```

## 验证项

| 名称 | 内容 | 通过效果 |
| --- | --- | --- |
| `malicious-ca` | 未授权客户端尝试抢占 active RKNPU protected session | `SUBMIT`、`GET_MEASUREMENT`、`PREPARE_SESSION` 被拒绝 |
| `unmeasured-rknpu` | 未经过 measurement/session gate 的路径尝试访问受保护状态 | 未准备、重复激活、竞争 session 被拒绝 |
| `policy-tamper` | 篡改临时 policy 的 hash binding | 检测到 `policy hash mismatch` |

`policy-tamper` 只修改 `AttackValidation/tmp/` 下的临时副本，不会修改已安装的 policy 目录

## 预期输出

全部通过时会看到类似输出：

```text
LLM_TZ_ATTACK name=malicious-ca status=pass evidence="external CA denied"
LLM_TZ_ATTACK name=unmeasured-rknpu status=pass evidence="measurement gate denied"
LLM_TZ_ATTACK name=policy-tamper status=pass evidence="policy hash mismatch"
LLM_TZ_ATTACK_REPORT path=AttackValidation/reports/latest.json
```

结构化结果：

```text
AttackValidation/reports/latest.json
```

原始日志：

```text
AttackValidation/reports/samples/malicious-ca-client.log
AttackValidation/reports/samples/rknpu-session-gate.log
AttackValidation/reports/samples/policy-tamper.log
```

## 边界

脚本用于验证未授权用户态客户端、session hijack、未测量 RKNPU 路径和 policy/artifact 篡改防护
