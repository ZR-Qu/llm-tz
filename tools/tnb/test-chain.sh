#!/usr/bin/env bash
set -euo pipefail

repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
chain="$repo/tools/tnb/chain"
matmul="$repo/tools/tnb/matmul"
client_lib="$repo/build-llmtz/bin/libggml-rknpu2.so"
host="$repo/llm-tz/host/llm_tz_host"
main_ta=/lib/optee_armtz/8aaaf200-2450-4d0e-8f0b-2b55566d1101.ta
tnb_ta=/lib/optee_armtz/96d83ee6-5ca4-427e-b3ea-90a785d2e8a3.ta
policy=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/policy.json
meta=/opt/llm-tz/policies/qwen3-1.7b-v2.13-eval/runtime_public.meta.json
expected_chain_sha=2e0561bc55ebdd077f00485aa8b4c29eff118659f8e83206468b70a33165d49b
expected_matmul_sha=8f6b3602a6f83422363024dd9053ff8592ac0348d5dd540afa64202d9f2c0617
expected_client_lib_sha=ad293f408b1ccbaf8be79c7596283e6605a8c1b838cbe11a1775111cd6172b1c
expected_host_sha=0e417d64dbfdf283bd8c2f4d0b6e97622f80a0ea44b9afb80bdc311c79a3955d
expected_main_ta_sha=fb1294b4779532e70034e36f9f6f506d1fb27a20f5057df1d09a791ff3522ea8
expected_tnb_ta_sha=a97891377e3450c974cb2e9c166f16da45c6f6655611901c737d679aaccdf477

if ((EUID != 0)); then
    exec sudo -- "$0" "$@"
fi

printf '%s  %s\n' "$expected_chain_sha" "$chain" | sha256sum -c -
printf '%s  %s\n' "$expected_matmul_sha" "$matmul" | sha256sum -c -
printf '%s  %s\n' "$expected_client_lib_sha" "$client_lib" | sha256sum -c -
printf '%s  %s\n' \
    "$expected_host_sha" "$host" \
    "$expected_main_ta_sha" "$main_ta" \
    "$expected_tnb_ta_sha" "$tnb_ta" | sha256sum -c -
caps=$("$host" tnb-caps 2>&1)
printf '%s\n' "$caps"
grep -F 'features=0x1ffff' <<<"$caps" >/dev/null
grep -F 'abi=18' <<<"$caps" >/dev/null
grep -F 'core_abi=12' <<<"$caps" >/dev/null
grep -F 'core_build=0x49505431' <<<"$caps" >/dev/null
mkdir -p /tmp/tnb-linear /tmp/tnb-linear-down
"$matmul" --dump /tmp/tnb-linear
"$matmul" --down --dump /tmp/tnb-linear-down
env LLM_TZ_POLICY="$policy" LLM_TZ_META="$meta" "$chain" --rows 2
env LLM_TZ_POLICY="$policy" LLM_TZ_META="$meta" "$chain" --rows 10
echo "TNB PROTECTED-LINEAR CHAIN TEST PASS"
