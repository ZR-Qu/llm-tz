#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: tools/llm_tz_benchmark.sh --mode baseline|public-only|tee|legacy|tnb|current-legacy|current-tnb [options]

Metric scope:
  ttft_ms is llama.cpp internal prompt_ms: runtime prompt processing to first
  generated token. It excludes process startup, model load, TEE session setup,
  and RKNPU protection initialization.

Protected modes:
  tnb                    TEE policy with the TNB FFN backend
  legacy                 TEE policy with the legacy FFN restore backend
  tee                    TEE policy using backend settings from the environment

Options:
  --policy-id ID        policy id for tee/legacy/tnb mode (default: qwen3-1.7b-v2.13-eval)
  --policy PATH         policy path for public-only source-tree testing
  --prompt TEXT         prompt text (default: Hello)
  -n, --n-predict N     number of tokens to generate (default: 16)
  -r, --repetitions N   number of repetitions (default: 3)
  --llm-tz-run PATH     runner script (default: /usr/local/bin/llm-tz-run)
  --llama-cli PATH      direct llama-cli path for baseline mode
  --baseline-model PATH original GGUF for baseline mode
  --skip-perf-profile   do not set CPU/GPU/NPU governors before running
EOF
}

MODE=
REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
POLICY_ID=qwen3-1.7b-v2.13-eval
POLICY=
PROMPT=Hello
N_PREDICT=16
REPS=3
LLM_TZ_RUN=/usr/local/bin/llm-tz-run
LLAMA_CLI=
BASELINE_MODEL=/home/radxa/file/model/Qwen3-1.7B-Q8_0.gguf
SKIP_PERF_PROFILE=0

EXTRA_ARGS=()
BENCH_ARGS=(--single-turn --no-display-prompt --no-perf --skip-chat-parsing --simple-io)
MODE_ENV=()
while (($#)); do
  case "$1" in
    --mode)
      MODE="${2:?missing --mode value}"
      shift 2
      ;;
    --policy-id)
      POLICY_ID="${2:?missing --policy-id value}"
      shift 2
      ;;
    --policy)
      POLICY="${2:?missing --policy value}"
      shift 2
      ;;
    --prompt)
      PROMPT="${2:?missing --prompt value}"
      shift 2
      ;;
    -n|--n-predict)
      N_PREDICT="${2:?missing -n value}"
      shift 2
      ;;
    -r|--repetitions)
      REPS="${2:?missing -r value}"
      shift 2
      ;;
    --llm-tz-run)
      LLM_TZ_RUN="${2:?missing --llm-tz-run value}"
      shift 2
      ;;
    --llama-cli)
      LLAMA_CLI="${2:?missing --llama-cli value}"
      shift 2
      ;;
    --baseline-model)
      BASELINE_MODEL="${2:?missing --baseline-model value}"
      shift 2
      ;;
    --skip-perf-profile)
      SKIP_PERF_PROFILE=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$MODE" ]]; then
  usage >&2
  exit 2
fi

set_sysfs_value() {
  local value="$1"
  shift
  local path
  local found=0
  local got

  for path in "$@"; do
    [[ -e "$path" ]] || continue
    found=1
    got="$(cat "$path")"
    if [[ "$got" == "$value" ]]; then
      continue
    fi
    if [[ -w "$path" ]]; then
      printf '%s\n' "$value" > "$path" || {
        echo "failed to write $path" >&2
        exit 1
      }
    else
      printf '%s\n' "$value" | sudo tee "$path" >/dev/null || {
        echo "failed to write $path via sudo" >&2
        exit 1
      }
    fi
    got="$(cat "$path")"
    if [[ "$got" != "$value" ]]; then
      echo "failed to set $path: expected $value, got $got" >&2
      exit 1
    fi
  done

  if [[ "$found" == "0" ]]; then
    echo "missing required performance governor path: $*" >&2
    exit 1
  fi
}

setup_performance_profile() {
  shopt -s nullglob
  local cpu_governors=(/sys/bus/cpu/devices/cpu[0-7]/cpufreq/scaling_governor)
  shopt -u nullglob

  set_sysfs_value performance "${cpu_governors[@]}"
  set_sysfs_value performance /sys/class/devfreq/fb000000.gpu/governor
  set_sysfs_value performance /sys/class/devfreq/fdab0000.npu/governor
}

ulimit -n 65536 || {
  echo "failed to set open-file limit to 65536" >&2
  exit 1
}
if (( $(ulimit -n) < 65536 )); then
  echo "open-file limit is too low: $(ulimit -n)" >&2
  exit 1
fi

if [[ "$SKIP_PERF_PROFILE" != "1" ]]; then
  setup_performance_profile
fi

case "$MODE" in
  baseline)
    if [[ -z "$LLAMA_CLI" ]]; then
      LLAMA_CLI=/home/radxa/file/rk-llama.cpp/build-llmtz/bin/llama-cli
    fi
    CMD=("$LLAMA_CLI")
    ;;
  public-only)
    if [[ -n "$POLICY" ]]; then
      CMD=("$LLM_TZ_RUN" --mode public-only --policy "$POLICY")
    else
      CMD=("$LLM_TZ_RUN" --mode public-only --policy-id "$POLICY_ID")
    fi
    ;;
  tee|legacy|tnb)
    CMD=("$LLM_TZ_RUN" --mode tee --policy-id "$POLICY_ID")
    if [[ "$MODE" == "tnb" ]]; then
      MODE_ENV=(LLM_TZ_TNB_REAL=1 LLM_TZ_TNB_FUSED_FFN=2)
    elif [[ "$MODE" == "legacy" ]]; then
      MODE_ENV=(LLM_TZ_TNB_REAL=0 LLM_TZ_TNB_FUSED_FFN=0)
    fi
    ;;
  current-legacy|current-tnb)
    CMD=("$REPO/tools/tnb/test-full-model.sh")
    ;;
  *)
    echo "unknown mode: $MODE" >&2
    exit 2
    ;;
esac

if [[ "$MODE" == "baseline" ]]; then
  echo "mode=${MODE} baseline_model=${BASELINE_MODEL@Q} prompt=${PROMPT@Q} n_predict=${N_PREDICT} reps=${REPS}" >&2
elif [[ -n "$POLICY" ]]; then
  echo "mode=${MODE} policy=${POLICY@Q} prompt=${PROMPT@Q} n_predict=${N_PREDICT} reps=${REPS}" >&2
elif [[ "$MODE" == "current-legacy" || "$MODE" == "current-tnb" ]]; then
  echo "mode=${MODE} policy_id=qwen3-1.7b-v2.13-eval prompt=${PROMPT@Q} n_predict=${N_PREDICT} reps=${REPS}" >&2
else
  echo "mode=${MODE} policy_id=${POLICY_ID} prompt=${PROMPT@Q} n_predict=${N_PREDICT} reps=${REPS}" >&2
fi
echo "metric_scope=llama.cpp-runtime source=prompt_ms excludes=process_start,model_load,tee_session_setup,rknpu_protection_init" >&2

TMP_OUT="$(mktemp)"
trap 'rm -f "$TMP_OUT"' EXIT

for i in $(seq 1 "$REPS"); do
  label="${MODE}-${i}"
  run_log="$(mktemp)"
  if [[ "$MODE" == "current-legacy" || "$MODE" == "current-tnb" ]]; then
    if [[ "$MODE" == "current-tnb" ]]; then
      tnb_real=1
      fused_ffn=2
    else
      tnb_real=0
      fused_ffn=0
    fi
    sudo "$REPO/tools/tnb/reset"
    if sudo env \
      LLM_TZ_BENCH=1 \
      LLM_TZ_BENCH_LABEL="$label" \
      LLM_TZ_TEST_PROMPT="$PROMPT" \
      LLM_TZ_TEST_N="$N_PREDICT" \
      LLM_TZ_TEST_SEED="${LLM_TZ_TEST_SEED:-1}" \
      LLM_TZ_TEST_TEMP="${LLM_TZ_TEST_TEMP:-0.8}" \
      LLM_TZ_TNB_REAL="$tnb_real" \
      LLM_TZ_TNB_FUSED_FFN="$fused_ffn" \
      LLM_TZ_TEST_NO_WARMUP="${LLM_TZ_TEST_NO_WARMUP:-1}" \
      LLM_TZ_PROFILE="${LLM_TZ_PROFILE:-0}" \
      LLM_TZ_TNB_LAYER_PROFILE="${LLM_TZ_TNB_LAYER_PROFILE:-0}" \
      timeout 300s "${CMD[@]}" >"$run_log" 2>&1; then
      cat "$run_log"
      cat "$run_log" >> "$TMP_OUT"
    else
      status=$?
      cat "$run_log"
      cat "$run_log" >> "$TMP_OUT"
      rm -f "$run_log"
      exit "$status"
    fi
  elif [[ "$MODE" == "baseline" ]]; then
    if LLM_TZ_BENCH=1 \
      LLM_TZ_BENCH_LABEL="$label" \
      "${CMD[@]}" -m "$BASELINE_MODEL" -p "$PROMPT" -n "$N_PREDICT" "${BENCH_ARGS[@]}" "${EXTRA_ARGS[@]}" >"$run_log" 2>&1; then
      cat "$run_log"
      cat "$run_log" >> "$TMP_OUT"
    else
      status=$?
      cat "$run_log"
      cat "$run_log" >> "$TMP_OUT"
      rm -f "$run_log"
      exit "$status"
    fi
  else
    if env "${MODE_ENV[@]}" \
      LLM_TZ_BENCH=1 \
      LLM_TZ_BENCH_LABEL="$label" \
      LLM_TZ_SKIP_PERF_PROFILE=1 \
      "${CMD[@]}" --prompt "$PROMPT" -n "$N_PREDICT" "${BENCH_ARGS[@]}" "${EXTRA_ARGS[@]}" >"$run_log" 2>&1; then
      cat "$run_log"
      cat "$run_log" >> "$TMP_OUT"
    else
      status=$?
      cat "$run_log"
      cat "$run_log" >> "$TMP_OUT"
      rm -f "$run_log"
      exit "$status"
    fi
  fi
  if grep -Eq \
    'Error: Compute error|graph_compute: .*failed|process_ubatch: failed to compute|llama_decode: failed to decode|srv .*Compute error|policy session begin failed' \
    "$run_log"; then
    echo "benchmark reported an inference error: run=$i log=$run_log" >&2
    exit 1
  fi
  if ! awk '
    /LLM_TZ_BENCH[[:space:]]/ {
      prompt = generated = throughput = ""
      for (i = 1; i <= NF; i++) {
        split($i, field, "=")
        if (field[1] == "prompt_n") prompt = field[2] + 0
        if (field[1] == "generated_n") generated = field[2] + 0
        if (field[1] == "throughput_tps") throughput = field[2] + 0
      }
      if (prompt >= 0 && generated > 0 && throughput > 0) valid = 1
    }
    END { exit valid ? 0 : 1 }
  ' "$run_log"; then
    echo "benchmark produced no valid positive result: run=$i log=$run_log" >&2
    exit 1
  fi
  rm -f "$run_log"
done

python3 - "$TMP_OUT" "$MODE" <<'PY'
import re
import statistics
import sys
import unicodedata

path, mode = sys.argv[1:3]
rows = []
with open(path, "r", encoding="utf-8", errors="replace") as f:
    text = f.read()
    for match in re.finditer(r"LLM_TZ_BENCH[ \t]+([^\n\r]*)", text):
        row = {}
        keys = "label|prompt_n|generated_n|ttft_ms|generation_ms|total_ms|throughput_tps"
        pattern = rf"({keys})=(.*?)(?=(?:{keys})=|[ \t\r\n]|$)"
        for key, value in re.findall(pattern, match.group(1).strip()):
            row[key] = value
        if {"ttft_ms", "total_ms", "throughput_tps"} <= row.keys():
            rows.append(row)

if not rows:
    print("LLM_TZ_BENCH_SUMMARY\tmode=%s\truns=0" % mode)
    sys.exit(1)

def vals(key):
    return [float(row[key]) for row in rows]

def mean(key):
    return statistics.fmean(vals(key))

ttft_ms_avg = mean("ttft_ms")
total_ms_avg = mean("total_ms")
throughput_tps_avg = mean("throughput_tps")

print(
    "LLM_TZ_BENCH_SUMMARY"
    f"\tmode={mode}"
    f"\truns={len(rows)}"
    f"\tttft_ms_avg={ttft_ms_avg:.3f}"
    f"\ttotal_ms_avg={total_ms_avg:.3f}"
    f"\tthroughput_tps_avg={throughput_tps_avg:.6f}"
)

print()
print("---LLM-TZ Benchmark---")

def display_width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)

def pad_cell(text, width):
    return text + " " * max(0, width - display_width(text))

label_width = 18
value_width = 18
border = "+" + "-" * (label_width + 2) + "+" + "-" * (value_width + 2) + "+"
print(border)
print(f"| {pad_cell('指标', label_width)} | {pad_cell('数值', value_width)} |")
print(border)
print(f"| {pad_cell('运行时首token延迟', label_width)} | {pad_cell(f'{ttft_ms_avg:.3f} ms', value_width)} |")
print(f"| {pad_cell('运行时样本时间', label_width)} | {pad_cell(f'{total_ms_avg:.3f} ms', value_width)} |")
print(f"| {pad_cell('吞吐量', label_width)} | {pad_cell(f'{throughput_tps_avg:.6f} tok/s', value_width)} |")
print(border)
PY
