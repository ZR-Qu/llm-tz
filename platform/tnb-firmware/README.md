# TNB firmware packaging inputs

This directory contains the small, audited inputs required to package the
current RK3588 TNB OP-TEE image. It intentionally excludes generated ITB and
8 MiB region images.

Inputs:

- `base/`: unchanged U-Boot, TF-A, and RK3588 Rock 5B FDT payloads
- `captures/`: relocated Linux RKNPU captures used to audit command templates
- `tnb.its`: FIT image layout
- `pack.sh`: replaces only the TEE payload and verifies every extracted image

Build OP-TEE first, then package its `tee.bin`:

```sh
TEE_IMAGE=/path/to/optee/out/arm-plat-rockchip/core/tee.bin \
OUTPUT=/tmp/u-boot-tnb.itb \
./platform/tnb-firmware/pack.sh
```

Set `MKIMAGE` and `DUMPIMAGE` when those tools are not available on `PATH`.
The current production firmware is specific to the RK3588 Rock 5B Plus 16 GB
platform configuration; these inputs are not a generic RK3588 firmware image.
