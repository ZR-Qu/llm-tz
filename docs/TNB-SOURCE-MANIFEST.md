# TNB source manifest

This manifest records the source repositories and exact revisions required to
rebuild the current stable TNB v7.5 stack. Generated models, policy secrets,
TA binaries, kernel modules, FIT images, and firmware regions are release or
provisioning artifacts and are not source-controlled here.

## Components

### LLM-TZ runtime and user TAs

- Repository: `https://gitlab.eduxiji.net/T2026104879910616/project3136859-387887.git`
- Mirror: `https://github.com/ZR-Qu/llm-tz.git`
- Branch: `llm-tz-tnb`
- Stable source revision: `ad1f45ca7`
- Contents: ggml-rknpu2 bridge, Layer TA, TNB User TA, provisioning host,
  model-policy tools, tests, and deployment scripts

### OP-TEE OS and TNB PTA

- Upstream: `https://github.com/OP-TEE/optee_os.git`
- Upstream base: `336dabcbd5a730227c584d4e7c1eb8eb34c49763`
- Planned maintained fork: `https://github.com/ZR-Qu/optee_os.git`
- Fork branch: `llm-tz-tnb`
- Stable source revision: `448f1a504`
- Reproducible patch range: `336dabcbd..448f1a504`
- Patch archive: `platform/patches/optee-os/`
- Authoritative TNB PTA: `core/pta/tnb.c`

### Radxa Linux and RKNPU driver

- Upstream: `https://github.com/radxa/kernel.git`
- Upstream branch: `linux-6.1-stan-rkr4.1`
- Upstream base: `480d06fa8e28977528f3be242cf63021b5e4661b`
- Maintained fork: `https://github.com/ZR-Qu/driver-npu.git`
- Fork branch: `llm-tz-v2.12`
- Stable source revision: `4f9c785e0`
- Reproducible patch range: `a6b4b138d..4f9c785e0`
- Patch archive: `platform/patches/rknpu/`

The imported driver base commit `a6b4b138d` and Radxa upstream commit
`480d06fa8e28977528f3be242cf63021b5e4661b` have identical Git tree IDs.

## Reconstruct OP-TEE

```sh
git clone https://github.com/OP-TEE/optee_os.git tnb-host-optee
git -C tnb-host-optee checkout 336dabcbd5a730227c584d4e7c1eb8eb34c49763
git -C tnb-host-optee am ../rk-llama.cpp/platform/patches/optee-os/*.patch
```

The production build parameters are recorded in
`tools/tnb/build-rk3588-pgt40-dynshm.sh`. Its output also supplies the
`export-ta_arm64` dev kit used to build both user TAs.

## Reconstruct the Linux/RKNPU tree

```sh
git clone --branch linux-6.1-stan-rkr4.1 \
    https://github.com/radxa/kernel.git driver-npu
git -C driver-npu checkout 480d06fa8e28977528f3be242cf63021b5e4661b
git -C driver-npu am ../rk-llama.cpp/platform/patches/rknpu/*.patch
```

## Build order

1. Apply the OP-TEE patch series and build TNB OP-TEE for RK3588.
2. Build the Layer TA and TNB User TA against that build's `export-ta_arm64`.
3. Package `tee.bin` with `platform/tnb-firmware/pack.sh`.
4. Apply the kernel patch series and build the matching RKNPU module/kernel.
5. Build rk-llama.cpp with `GGML_RKNPU2=ON` and
   `GGML_RKNPU2_LLM_TZ=ON`.
6. Provision the model policy and the target board's measured RKNPU module.

## Non-source deployment inputs

Keep these outside Git and distribute them through controlled release or
provisioning storage:

- `public_protected.gguf`
- `policy.json` and `runtime_public.meta.json`
- policy `secrets/`
- signed `.ta` files
- `rknpu.ko` or `rknpu.ko.xz`
- `.itb` and 8 MiB firmware region images
- OP-TEE client SDK libraries/toolchains

Policy secrets must never be pushed to GitLab or GitHub.
