# TNB平台源码说明

`platform/`保存TNB平台相关补丁和固件打包输入

部署步骤见`docs-llmtz/TNB部署文档.md`、`docs-llmtz/RKNPU驱动部署文档.md`

## 目录用途

- `patches/optee-os/`：TNB PTA及RK3588平台支持补丁
- `patches/rknpu/`：REE-side RKNPU driver保护会话、完整性度量和TNB任务支持补丁
- `tnb-firmware/`：FIT布局、基础镜像、command template采集文件和打包脚本

## 上游基线

- OP-TEE upstream base：`336dabcbd5a730227c584d4e7c1eb8eb34c49763`
- Radxa kernel upstream base：`480d06fa8e28977528f3be242cf63021b5e4661b`，上游分支为`linux-6.1-stan-rkr4.1`


## 应用补丁

设置源码目录：

```bash
export RK_LLAMA_DIR="<rk-llama.cpp-dir>"
export OPTEE_DIR="<optee-os-dir>"
export KERNEL_DIR="<radxa-kernel-dir>"
```

应用OP-TEE补丁：

```bash
git -C "$OPTEE_DIR" checkout 336dabcbd5a730227c584d4e7c1eb8eb34c49763
git -C "$OPTEE_DIR" am "$RK_LLAMA_DIR"/platform/patches/optee-os/*.patch
```

应用RKNPU补丁：

```bash
git -C "$KERNEL_DIR" checkout 480d06fa8e28977528f3be242cf63021b5e4661b
git -C "$KERNEL_DIR" am "$RK_LLAMA_DIR"/platform/patches/rknpu/*.patch
```

补丁文件名已按应用顺序编号，见具体补丁仓库
