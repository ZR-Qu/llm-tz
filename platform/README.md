# TNB平台源码说明

`platform/`保存TNB平台源码子模块和固件打包输入。

- `optee_os/`为包含TNB PTA的OP-TEE源码。
- `driver-npu/`为包含REE侧RKNPU驱动和平台修改的完整Linux内核源码。
- `tnb-firmware/`包含FIT布局、基础镜像、command template和打包脚本。

部署步骤见[TNB部署文档](../docs-llmtz/TNB部署文档.md)和[RKNPU驱动部署文档](../docs-llmtz/RKNPU驱动部署文档.md)。

## 获取源码

克隆时获取子模块：

```bash
git clone --recurse-submodules https://github.com/ZR-Qu/llm-tz.git
```

已经克隆主仓库时，在仓库根目录执行：

```bash
git submodule update --init --recursive
```

普通克隆可以先跳过平台源码。完整内核体积较大，且有仅大小写不同的文件。
请在区分大小写的Linux文件系统中检出和构建，例如WSL的Linux主目录。

主仓库记录每个子模块的具体提交。上述命令会检出主仓库记录的版本，便于复现。

## 更新子模块

`.gitmodules`中的`llm-tz-tnb`分支用于显式更新。需要升级时执行：

```bash
git submodule update --remote -- platform/optee_os platform/driver-npu
git diff --submodule=log
```

验证新版本后，在主仓库提交子模块引用：

```bash
git add platform/optee_os platform/driver-npu
git commit
```

子仓库的新提交应先推送到可访问的远端，再更新主仓库引用。
