# TNB 固件打包文件

| 文件或目录 | 用途 |
| --- | --- |
| base | U-Boot、TF-A 和 RK3588 Rock 5B 的 FDT 载荷 |
| captures | 供离线分析的 RKNPU 命令样本 |
| tnb.its | FIT 镜像布局 |
| pack.sh | 替换 TEE 载荷并校验组件 |

在仓库根目录构建 OP-TEE，再打包生成的 tee.bin

```sh
git submodule update --init --recursive -- platform/optee_os
bash tools/tnb/build.sh
TEE_IMAGE="$PWD/platform/optee_os/out/p3/core/tee.bin" \
OUTPUT=/tmp/u-boot-tnb.itb \
./platform/tnb-firmware/pack.sh
```

如果 PATH 中找不到 mkimage 或 dumpimage，可通过 MKIMAGE 和 DUMPIMAGE 指定对应的可执行文件

固件配置适用于配备 RK3588 和 16 GB 内存的 ROCK 5B Plus。部署到其他设备前，须核对实际 FDT、内存布局和固件区域。写入和恢复步骤见[TNB 部署文档](../../docs-llmtz/TNB部署文档.md)
