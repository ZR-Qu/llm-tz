# LLM-TZ 安全性验证

测试环境和结果见[安全性验证文档](../docs-llmtz/安全性验证文档.md)

## 运行前准备

部署 LLM-TZ、TNB 和 REE 侧的 RKNPU 驱动，导入模型策略。在仓库根目录执行命令，使用已导入的策略 ID

使用驱动子模块时，需指定 platform/driver-npu 和对应的测试程序

```bash
AttackValidation/llm_tz_attack_demo.sh recommended \
  --policy-id <policy-id> \
  --driver-dir <driver-npu-dir> \
  --tester <driver-npu-dir>/build-tools/rknpu_llmtz_prepare_test
```

## 基础验证

基础验证检查未授权访问、会话状态转换和策略篡改。内存测试需单独运行

```bash
AttackValidation/llm_tz_attack_demo.sh recommended \
  --policy-id <policy-id>
```

单项验证

```bash
AttackValidation/llm_tz_attack_demo.sh malicious-ca
AttackValidation/llm_tz_attack_demo.sh unmeasured-rknpu
AttackValidation/llm_tz_attack_demo.sh policy-tamper \
  --policy-id <policy-id>
```

## REE 用户态内存残留验证

```bash
AttackValidation/test-memory-theft.sh \
  --policy-id <policy-id>
```

脚本先确认能在 REE 缓冲区找到标记数据。将数据导入安全张量并清空缓冲区后，再检查进程的可读内存中是否残留副本

## FFN 中间张量驻留验证

```bash
AttackValidation/test-ffn-memory.sh <policy-id>
```

测试使用 Qwen3-1.7B 模型，由 TNB 执行 FFN 计算。脚本临时安装测试版 Layer TA，分别检查 Gate、Up、hidden 和 Down 四个阶段的标记数据是否出现在 REE 内存中

测试结束后，检查日志，确认脚本已恢复稳定版 Layer TA

```text
[RESTORE] stable Layer TA restored
```

## Secure RAM 访问隔离验证

写入测试可能触发异步 SError，导致内核崩溃和设备重启。请在具备串口或能持久保存内核崩溃日志的测试设备上运行

固件和 Layer TA 需要启用以下测试选项

```text
CFG_TNB_SECURITY_TEST=y
CFG_LLM_TZ_SECURE_RAM_TEST=y
```

构建内核探针

```bash
make -C AttackValidation/probes
```

执行写入测试

```bash
AttackValidation/test-kernel-memory-theft.sh \
  --policy-id <policy-id> \
  --allow-fatal-probe \
  --attempt ioremap-write
```

## 输出文件

| 目录 | 内容 |
| --- | --- |
| AttackValidation/reports/ | 测试报告 |
| AttackValidation/tmp/ | 临时文件 |
| AttackValidation/probes/ | 内核模块构建产物 |
