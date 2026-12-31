# TNB 平台源码说明

| 目录 | 用途 |
| --- | --- |
| optee_os | 包含 TNB PTA 的 OP-TEE 源码 |
| driver-npu | 包含 RKNPU 驱动的 Linux 内核源码 |
| [tnb-firmware](./tnb-firmware/README.md) | TNB 固件打包文件 |

部署步骤见[TNB 部署文档](../docs-llmtz/TNB部署文档.md)和[RKNPU 驱动部署文档](../docs-llmtz/RKNPU驱动部署文档.md)

## 获取源码

首次克隆

```bash
git clone --branch llm-tz-tnb-compact --recurse-submodules https://github.com/ZR-Qu/llm-tz.git
```

已有本地仓库时，在仓库根目录初始化子模块。拉取主仓库更新后，用同一条命令同步子模块

```bash
git submodule update --init --recursive
```

## 更新子模块

日常同步使用主仓库记录的版本。升级平台源码时，加上 --remote 获取两个子模块各自 develop 分支的最新提交

```bash
git submodule update --remote -- platform/optee_os platform/driver-npu
git diff --submodule=log
```

验证新版本后，在主仓库提交子模块引用

```bash
git add platform/optee_os platform/driver-npu
git commit
```
