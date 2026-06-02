# LLM-TZ prototype

This directory contains the OP-TEE pieces for the first LLM-TZ prototype.

Scope:

- one offline-selected protected tensor
- Q8_0 protected weight format
- trusted provisioning writes the protected weight to TA secure storage once
- runtime rk-llama.cpp never reads or sends protected weight bytes
- runtime protected MatMul probes and accepts natural `M`

## 1. Split GGUF

```sh
python3 tools/gguf_split/split_layer.py model.gguf \
  --tensor blk.0.ffn_down.weight \
  --public-model public_model.gguf \
  --protected-bin protected_layer.bin \
  --meta protected_layer.meta.json

python3 tools/gguf_split/inspect_meta.py protected_layer.meta.json protected_layer.bin \
  --public-model public_model.gguf
```

## 2. Build TA

Set `TA_DEV_KIT_DIR` to the exported OP-TEE TA dev kit. Do not use a full OP-TEE OS tree.

```sh
make -C llm-tz/ta TA_DEV_KIT_DIR=/path/to/export-ta_arm64
```

Install the generated `.ta` file to the board TA load directory, for example `/lib/optee_armtz`.

## 3. Provision

The host CA is used only in the trusted deployment/initialization phase.

Use the OP-TEE client/supplicant pair from the same SDK bundle. If a system
`tee-supplicant` is already running and does not match the SDK `libteec.so.2`,
stop it and start the SDK one:

```sh
sudo chmod 666 /dev/tee0 /dev/teepriv0
sudo pkill -f tee-supplicant || true
sudo env LD_LIBRARY_PATH=/home/radxa/file/darknetz-work/sdk_bundle/teec_export_usr/lib \
  /home/radxa/file/darknetz-work/bin/tee-supplicant -d
```

Keep this `tee-supplicant` process running in a separate terminal while testing.

```sh
make -C llm-tz/host \
  TEEC_INCLUDE_DIR=/path/to/teec_export_usr/include \
  TEEC_LIB_DIR=/usr/lib/aarch64-linux-gnu \
  TEEC_LIB=/usr/lib/aarch64-linux-gnu/libteec.so.1

./llm-tz/host/llm_tz_host provision protected_layer.meta.json protected_layer.bin
./llm-tz/host/llm_tz_host info
./llm-tz/host/llm_tz_host matmul-test protected_layer.meta.json
```

After provisioning, do not provide `protected_layer.bin` to runtime inference.

The TA stores the Q8_0 weight in secure storage shards of 128 rows each. This
keeps each persistent object below common OP-TEE secure storage object limits.

## 4. Build rk-llama.cpp with bridge

```sh
cmake -B build \
  -DGGML_RKNPU2=ON \
  -DGGML_RKNPU2_LLM_TZ=ON \
  -DTEEC_INCLUDE_DIR=/path/to/teec_export_usr/include \
  -DTEEC_LIB_DIR=/usr/lib/aarch64-linux-gnu
cmake --build build
```

## 5. Runtime

```sh
echo performance | sudo tee /sys/bus/cpu/devices/cpu[0-7]/cpufreq/scaling_governor
echo performance | sudo tee /sys/class/devfreq/fb000000.gpu/governor
echo performance | sudo tee /sys/devices/platform/dmc/devfreq/dmc/governor
echo performance | sudo tee /sys/class/devfreq/fdab0000.npu/governor
ulimit -n 65536

LLM_TZ_META=/path/to/protected_layer.meta.json \
./build/bin/llama-cli -m public_model.gguf -p "Hello"
```

`LLM_TZ_META` is non-secret metadata. The runtime must not open `protected_layer.bin`.
The public GGUF should use the `valid-q8-zero` placeholder for Q8_0 protected
tensors: each block is `fp16(1.0) + 32 * int8(0)`.

On boards where `-b 1 -ub 1` causes a kernel panic, do not force it. The bridge logs
observed protected MatMul shapes on stderr:

```text
LLM-TZ: observed protected matmul M=...
```

Expected comparison:

- original GGUF: normal output
- public GGUF without LLM-TZ: degraded output
- public GGUF with LLM-TZ: closer to original output

## 6. v2.8 policy package

The current policy-package flow uses a public protected GGUF, public runtime
metadata, provision-only secret artifacts, and TA secure storage:

```text
llm-tz-v2.8-work/
├── public_protected.gguf
├── policy.json
├── runtime_public.meta.json
├── secrets/
└── results/
```

`public_protected.gguf` is the public model artifact. It is expected to degrade
without the TEE runtime path. `policy.json` describes the public artifact, the
runtime metadata, non-secret hashes, protected block indices, and TA command
version. It must not contain low-rank factor values, FM factor contents,
activation permutation tables, random seeds, or any recipe that can recreate
secret material.

`secrets/` is a provision artifact, not a runtime dependency:

- before provision: `secrets/` may exist on the REE filesystem temporarily
- during provision: the host CA imports it into TA secure storage
- after provision: runtime inference does not read `secrets/`
- deployment: delete `secrets/` from the device or keep it offline

Runtime inference should only depend on:

```text
public_protected.gguf
policy.json
runtime_public.meta.json
TA secure storage
```

Create a full protected package:

```sh
export LLM_TZ_WORK=/home/radxa/file/llm-tz-v2.8-work
export MODEL_GGUF=/home/radxa/file/model/Qwen3-1.7B-Q8_0.gguf

python3 tools/gguf_split/obfuscate_protection_policy.py \
  "$MODEL_GGUF" \
  --public-model "$LLM_TZ_WORK/public_protected.gguf" \
  --secret-dir "$LLM_TZ_WORK/secrets" \
  --runtime-meta "$LLM_TZ_WORK/runtime_public.meta.json"
```

If the model artifacts already exist, regenerate only `policy.json`:

```sh
python3 tools/gguf_split/obfuscate_protection_policy.py \
  --policy-only \
  --public-model "$LLM_TZ_WORK/public_protected.gguf" \
  --secret-dir "$LLM_TZ_WORK/secrets" \
  --runtime-meta "$LLM_TZ_WORK/runtime_public.meta.json"
```

Provision all policy secrets through one command:

```sh
export LD_LIBRARY_PATH=/home/radxa/file/darknetz-work/sdk_bundle/teec_export_usr/lib:$LD_LIBRARY_PATH
./llm-tz/host/llm_tz_host provision-policy "$LLM_TZ_WORK/policy.json"
```

`provision-policy` first verifies the policy hashes for `public_protected.gguf`,
`runtime_public.meta.json`, and the provision manifests. It then stores the
policy binding (`policy_id`, public model hash, runtime meta hash) in TA secure
storage before importing the secret bundles. At runtime, `tools/llm_tz_run.sh`
sets `LLM_TZ_POLICY`, and the RKNPU2 bridge asks the TA to verify the policy
binding before enabling protected operations. A mismatched policy fails closed.

Run with TEE enabled:

```sh
tools/llm_tz_run.sh \
  --policy "$LLM_TZ_WORK/policy.json" \
  --mode tee \
  --prompt "Hello" \
  -n 64
```

Run public-only degradation:

```sh
tools/llm_tz_run.sh \
  --policy "$LLM_TZ_WORK/policy.json" \
  --mode public-only \
  --prompt "Hello" \
  -n 64
```

Run the full PPL check:

```sh
tools/llm_tz_eval_ppl.sh \
  --policy "$LLM_TZ_WORK/policy.json" \
  --original-model "$MODEL_GGUF" \
  --work-dir "$LLM_TZ_WORK/results/ppl_v2_8" \
  --ctx-size 64 \
  --timeout 900
```

The run script sets the CPU, GPU, and NPU governors to `performance` before
launching `llama-cli`, and exits if the required performance setup fails.
