#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: tools/llm_tz_benchmark.sh --mode baseline|public-only|tee [options]

Options:
  --policy-id ID        policy id for tee mode (default: qwen3-1.7b-v2.10)
  --policy PATH         policy path for public-only source-tree testing
  --prompt TEXT         prompt text (default: Hello)
  -n, --n-predict N     number of tokens to generate (default: 16)
  -r, --repetitions N   number of repetitions (default: 3)
  --llm-tz-run PATH     runner script (default: /usr/local/bin/llm-tz-run)
  --llama-cli PATH      direct llama-cli path for baseline mode
  --baseline-model PATH original GGUF for baseline mode
  --skip-perf-profile   do not set CPU/GPU/NPU governors before running
  --warm-request        measure the second request in the same llama-cli process
  --warmup-prompt TEXT  warmup prompt for --warm-request (default: Hello)
EOF
}

MODE=
POLICY_ID=qwen3-1.7b-v2.10
POLICY=
PROMPT=Hello
N_PREDICT=16
REPS=3
LLM_TZ_RUN=/usr/local/bin/llm-tz-run
LLAMA_CLI=
BASELINE_MODEL=/home/radxa/file/model/Qwen3-1.7B-Q8_0.gguf
SKIP_PERF_PROFILE=0
WARM_REQUEST=0
WARMUP_PROMPT=Hello

EXTRA_ARGS=()
BENCH_ARGS=(--single-turn --no-display-prompt --no-perf --skip-chat-parsing --simple-io)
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
    --warm-request)
      WARM_REQUEST=1
      shift
      ;;
    --warmup-prompt)
      WARMUP_PROMPT="${2:?missing --warmup-prompt value}"
      shift 2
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

if [[ "$WARM_REQUEST" == "1" ]]; then
  BENCH_ARGS=(--no-display-prompt --no-perf --skip-chat-parsing --simple-io)
fi

write_warm_input() {
  local path="$1"
  local prompt="$2"

  {
    printf '/clear\n'
    python3 - "$prompt" <<'PY'
import sys
prompt = sys.argv[1]
lines = prompt.splitlines() or [""]
for line in lines[:-1]:
    print(line + "\\")
print(lines[-1] + "/")
PY
    printf '/exit\n'
  } > "$path"
}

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
  tee)
    CMD=("$LLM_TZ_RUN" --mode tee --policy-id "$POLICY_ID")
    ;;
  *)
    echo "unknown mode: $MODE" >&2
    exit 2
    ;;
esac

echo "mode=${MODE} policy_id=${POLICY_ID} prompt=${PROMPT@Q} n_predict=${N_PREDICT} reps=${REPS}" >&2
if [[ "$WARM_REQUEST" == "1" ]]; then
  echo "warm_request=1 warmup_prompt=${WARMUP_PROMPT@Q}" >&2
fi

TMP_OUT="$(mktemp)"
trap 'rm -f "$TMP_OUT"' EXIT

for i in $(seq 1 "$REPS"); do
  label="${MODE}-${i}"
  run_log="$(mktemp)"
  if [[ "$MODE" == "baseline" ]]; then
    if [[ "$WARM_REQUEST" == "1" ]]; then
      run_input="$(mktemp)"
      write_warm_input "$run_input" "$PROMPT"
      if LLM_TZ_BENCH=1 \
        LLM_TZ_BENCH_LABEL="$label" \
        "${CMD[@]}" -m "$BASELINE_MODEL" -p "$WARMUP_PROMPT" -n "$N_PREDICT" "${BENCH_ARGS[@]}" "${EXTRA_ARGS[@]}" < "$run_input" >"$run_log" 2>&1; then
        python3 - "$run_log" "$TMP_OUT" <<'PY'
import re
import sys
src, dst = sys.argv[1:3]
text = open(src, "r", encoding="utf-8", errors="replace").read()
matches = list(re.finditer(r"LLM_TZ_BENCH[ \t]+[^\n\r]*", text))
if len(matches) < 2:
    print("warm-request expected at least two LLM_TZ_BENCH rows", file=sys.stderr)
    sys.exit(1)
with open(dst, "a", encoding="utf-8") as f:
    f.write(matches[-1].group(0) + "\n")
PY
        cat "$run_log"
      else
        status=$?
        cat "$run_log"
        cat "$run_log" >> "$TMP_OUT"
        rm -f "$run_log" "$run_input"
        exit "$status"
      fi
      rm -f "$run_input"
    elif LLM_TZ_BENCH=1 \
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
    if [[ "$WARM_REQUEST" == "1" ]]; then
      run_input="$(mktemp)"
      write_warm_input "$run_input" "$PROMPT"
      if LLM_TZ_BENCH=1 \
        LLM_TZ_BENCH_LABEL="$label" \
        LLM_TZ_PROFILE="${LLM_TZ_PROFILE:-}" \
        LLM_TZ_SKIP_PERF_PROFILE=1 \
        "${CMD[@]}" --prompt "$WARMUP_PROMPT" -n "$N_PREDICT" "${BENCH_ARGS[@]}" "${EXTRA_ARGS[@]}" < "$run_input" >"$run_log" 2>&1; then
        python3 - "$run_log" "$TMP_OUT" <<'PY'
import re
import sys
src, dst = sys.argv[1:3]
text = open(src, "r", encoding="utf-8", errors="replace").read()
matches = list(re.finditer(r"LLM_TZ_BENCH[ \t]+[^\n\r]*", text))
if len(matches) < 2:
    print("warm-request expected at least two LLM_TZ_BENCH rows", file=sys.stderr)
    sys.exit(1)
with open(dst, "a", encoding="utf-8") as f:
    f.write(matches[-1].group(0) + "\n")
PY
        cat "$run_log"
      else
        status=$?
        cat "$run_log"
        cat "$run_log" >> "$TMP_OUT"
        rm -f "$run_log" "$run_input"
        exit "$status"
      fi
      rm -f "$run_input"
    elif LLM_TZ_BENCH=1 \
      LLM_TZ_BENCH_LABEL="$label" \
      LLM_TZ_PROFILE="${LLM_TZ_PROFILE:-}" \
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

label_width = 14
value_width = 18
border = "+" + "-" * (label_width + 2) + "+" + "-" * (value_width + 2) + "+"
print(border)
print(f"| {pad_cell('指标', label_width)} | {pad_cell('数值', value_width)} |")
print(border)
print(f"| {pad_cell('首token延迟', label_width)} | {pad_cell(f'{ttft_ms_avg:.3f} ms', value_width)} |")
print(f"| {pad_cell('单样本推理时间', label_width)} | {pad_cell(f'{total_ms_avg:.3f} ms', value_width)} |")
print(f"| {pad_cell('吞吐量', label_width)} | {pad_cell(f'{throughput_tps_avg:.6f} tok/s', value_width)} |")
print(border)
PY
