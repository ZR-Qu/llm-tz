#!/usr/bin/env bash
set -euo pipefail

echo performance | sudo tee /sys/bus/cpu/devices/cpu[0-7]/cpufreq/scaling_governor >/dev/null
echo performance | sudo tee /sys/class/devfreq/fb000000.gpu/governor >/dev/null
echo performance | sudo tee /sys/class/devfreq/fdab0000.npu/governor >/dev/null

sudo install -o root -g root -m 0755 \
  /home/radxa/file/rk-llama.cpp/build-llmtz/bin/llama-server \
  /opt/llm-tz/bin/llama-server

sudo cp -a \
  /home/radxa/file/rk-llama.cpp/build-llmtz/bin/libggml*.so* \
  /home/radxa/file/rk-llama.cpp/build-llmtz/bin/libllama.so* \
  /home/radxa/file/rk-llama.cpp/build-llmtz/bin/libmtmd.so* \
  /opt/llm-tz/lib/

sudo -u llmtz-runner env -i \
  PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  LD_LIBRARY_PATH=/opt/llm-tz/lib \
  LLM_TZ_POLICY=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/policy.json \
  LLM_TZ_META=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/runtime_public.meta.json \
  LLM_TZ_ACT_GROUP_PERMUTE_BLOCKS=0,13,27 \
  bash -c 'ulimit -n 65536 || exit 1; exec "$@"' bash \
  /opt/llm-tz/bin/llama-server \
    -m /opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/public_protected.gguf \
    --host 127.0.0.1 \
    --port 18088 \
    --ctx-size 2048 \
    --parallel 1 \
    --no-cont-batching \
    --no-warmup
