# LLM-TZ安全性验证

用于检查受保护会话、完整性度量、策略绑定、REE内存残留、FFN中间数据驻留和Secure RAM访问隔离

完整测试环境、实测结果和安全边界见[安全性验证文档](../docs-llmtz/安全性验证文档.md)

## 运行前准备

- 完成LLM-TZ、TNB和REE-side RKNPU driver部署
- 准备已导入的`<policy-id>`
- 重启后先按[RKNPU驱动部署文档](../docs-llmtz/RKNPU驱动部署文档.md)完成measurement provisioning
- 从`rk-llama.cpp`仓库根目录运行命令

脚本默认查找主仓库相邻的`../driver-npu`。子模块布局中的驱动目录为`platform/driver-npu`，使用子模块或其他目录时执行：

```bash
AttackValidation/llm_tz_attack_demo.sh recommended \
  --policy-id <policy-id> \
  --driver-dir <driver-npu-dir> \
  --tester <driver-npu-dir>/build-tools/rknpu_llmtz_prepare_test
```

## 基础验证

推荐入口：

```bash
AttackValidation/llm_tz_attack_demo.sh recommended \
  --policy-id <policy-id>
```

`recommended`依次验证未授权CA、未度量RKNPU会话和策略篡改，不运行内存扫描或破坏性内核测试

单独运行：

```bash
AttackValidation/llm_tz_attack_demo.sh malicious-ca
AttackValidation/llm_tz_attack_demo.sh unmeasured-rknpu
AttackValidation/llm_tz_attack_demo.sh policy-tamper \
  --policy-id <policy-id>
```

## REE用户态内存残留验证

```bash
AttackValidation/test-memory-theft.sh \
  --policy-id <policy-id>
```

脚本先确认扫描器能够找到普通REE canary，再将相同canary导入secure tensor并擦除REE缓冲区，随后检查其是否仍出现在目标进程可读映射中

该测试覆盖REE用户态虚拟地址空间

## FFN中间数据驻留验证

```bash
AttackValidation/test-ffn-memory.sh <policy-id>
```

脚本临时构建并安装启用`CFG_LLM_TZ_RESIDENCY_TEST=y`的Layer TA，在实际推理请求暂停期间扫描Gate、Up、hidden和Down数据，结束后恢复稳定Layer TA

当前实测对象为Qwen3-1.7B的TNB路径，运行结束后必须确认输出包含`[RESTORE] stable Layer TA restored`

## Secure RAM访问隔离验证

该测试需要测试专用固件和Layer TA：

```text
CFG_TNB_SECURITY_TEST=y
CFG_LLM_TZ_SECURE_RAM_TEST=y
```

构建内核探针：

```bash
make -C AttackValidation/probes
```

执行写探测：

```bash
AttackValidation/test-kernel-memory-theft.sh \
  --policy-id <policy-id> \
  --allow-fatal-probe \
  --attempt ioremap-write
```

该命令可能触发异步SError、内核panic和设备重启，只能在具备串口或持久化panic日志的测试环境运行

当前结果说明被测地址上的Secure RAM写操作未按普通内存访问完成

## 输出文件

- `AttackValidation/reports/`：测试报告
- `AttackValidation/tmp/`：临时文件
- `AttackValidation/probes/`：内核模块构建产物

