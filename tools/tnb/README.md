# TNB Task Capture

`matmul` submits a deterministic `INT8 1x2048 x 2048x6144 -> INT32` operation and checks the result against a CPU reference. `inspect.py` only parses captures emitted by the temporary RKNPU driver patch.

Passing `--reserve BYTES` allocates an unused GEM before A/B/C so their IOVAs move. Comparing a normal capture with a reserved capture identifies relocatable command fields.

Passing `--down` changes the operation to the audited reverse shape,
`INT8 1x6144 x 6144x2048 -> INT32`.

Passing `--small` uses `INT8 1x64 x 64x64 -> INT32` for secure-memory and task-submission bring-up.

Passing `--dump DIR` writes the runtime A, native-layout B, and verified C buffers for a diagnostic vector.

`chain` exercises the protected-linear gate, up, SwiGLU recovery, down, and
final export path with the two captured template weights. It validates secure
tensor permissions, shapes, lifetime, and finite output for `1..10` rows. It
uses page-aligned weights so the client exercises direct registered-weight
mapping. It does not validate model accuracy because the diagnostic weights
are not model weights.

```sh
sudo env \
    LLM_TZ_POLICY=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/policy.json \
    LLM_TZ_META=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/runtime_public.meta.json \
    ./tools/tnb/chain --rows 2
```

Repeat the complete gate/up/recovery/down chain in one process and one TEE
session to isolate persistent device-state failures from full-model graph
execution:

```sh
sudo env \
    LLM_TZ_POLICY=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/policy.json \
    LLM_TZ_META=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/runtime_public.meta.json \
    LLM_TZ_TNB_TRACE_CALLS=1 \
    ./tools/tnb/chain --rows 1 --iterations 100
```

Use `--forward-only` to repeat only the two 2048x6144 tasks. This isolates the
template that appears in the current timeout reports from SwiGLU recovery and
the 6144x2048 down task:

```sh
sudo env \
    LLM_TZ_POLICY=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/policy.json \
    LLM_TZ_META=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/runtime_public.meta.json \
    LLM_TZ_TNB_TRACE_CALLS=1 \
    ./tools/tnb/chain --forward-only --rows 1 --iterations 500
```

Use `--standalone-forward` to repeat one independent 2048x6144 task per
iteration with no chain flags. Each call performs a complete
prepare/activate/run/close cycle. This distinguishes repeated NPU ownership
cycles from state retained between paired chain calls:

```sh
sudo env \
    LLM_TZ_POLICY=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/policy.json \
    LLM_TZ_META=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/runtime_public.meta.json \
    LLM_TZ_TNB_TRACE_CALLS=1 \
    ./tools/tnb/chain --standalone-forward --rows 1 --iterations 200
```

If the standalone three-core test fails, repeat the verified 1x64 single-core
selftest in one measured driver session. This is a diagnostic comparison only;
it does not replace the three-core production template:

```sh
sudo env \
    LLM_TZ_POLICY=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/policy.json \
    ./llm-tz/host/llm_tz_host tnb-selftest \
      --secure-pte=1 \
      --full-security=1 \
      --iommu=1 \
      --uncached-command=1 \
      --nonsecure-weight=1 \
      --iterations=200
```

If that small single-core test is stable, boot TNB Core v13 and install the
matching ABI 18 diagnostic TAs
and repeat the audited 2048x2048 core0 segment. The host compares every output
with the captured Linux-runtime result. The command accepts only public test
vectors and is separate from the production matmul API:

```sh
sudo ./tools/tnb/install-single-diag-v14.sh

sudo env \
    LLM_TZ_POLICY=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/policy.json \
    ./llm-tz/host/llm_tz_host tnb-single-linear-stress --iterations=200
```

For the observation-only three-core trace build, boot TNB Core v13 first and
install the matching ABI 18 TAs. Do not use the ABI 17 installer with the v13
Core. The failure report contains the last completed three-core snapshot and
the current failure snapshot:

```sh
sudo ./tools/tnb/install-multitrace-v14.sh

sudo env \
    LLM_TZ_POLICY=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/policy.json \
    LLM_TZ_META=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/runtime_public.meta.json \
    LLM_TZ_TNB_TRACE_CALLS=1 \
    ./tools/tnb/chain --standalone-forward --rows 1 --iterations 200
```

`regcfg_amount` counts register configurations only. The command GEM contains
four additional protocol entries ending in `OP_ENABLE`; `inspect.py --emit-c`
includes this fixed trailer in the generated command blob.

Build the tool:

```sh
make -C tools/tnb
```

After a TNB hardware timeout and reboot, reset all RK3588 NPU cores and the
IOMMU before opening an LLM-TZ measurement session. Run this with no other NPU
client active:

```sh
sudo ./tools/tnb/reset
```

TNB Core v15 asserts all six RK3588 RKNN A/H reset lines after collecting a
failure snapshot and entering LOCKED. The lines remain asserted, so reboot
before any further NPU operation. After booting the v15 Core, install the
matching ABI 18 TNB TA:

```sh
sudo ./tools/tnb/install-failclosed-v15.sh
```

TNB Core v16 changes this to the Linux-compatible reset pulse: assert all six
lines, wait 10 us, deassert them, and keep the PTA LOCKED. Install the matching
TA with:

```sh
sudo ./tools/tnb/install-reset-pulse-v16.sh
```

On the board, with no active NPU client, load the temporary module and collect two real runtime tasks:

```sh
sudo rmmod rknpu
sudo insmod ~/file/driver-npu/drivers/rknpu/rknpu.ko capture_id=1
./tools/tnb/matmul
sudo cp /sys/kernel/debug/rknpu/task_capture /tmp/tnb-1.bin
echo 2 | sudo tee /sys/module/rknpu/parameters/capture_id
./tools/tnb/matmul
sudo cp /sys/kernel/debug/rknpu/task_capture /tmp/tnb-2.bin
python3 tools/tnb/inspect.py /tmp/tnb-1.bin /tmp/tnb-2.bin
```

The temporary capture must be removed after task-template extraction; it is not part of the final TNB path.

Generate command-only headers for the two audited decode templates. The
relocated capture is required so generation fails unless only the three
whitelisted A/B/C addresses changed:

```sh
python3 tools/tnb/inspect.py --emit-template \
    ../tnb-platform/captures/up.bin \
    ../tnb-platform/captures/up-shift.bin \
    linear_2048x6144 2048 12582912 24576

python3 tools/tnb/inspect.py --emit-template \
    ../tnb-platform/captures/down.bin \
    ../tnb-platform/captures/down-shift.bin \
    linear_6144x2048 6144 12582912 8192
```
