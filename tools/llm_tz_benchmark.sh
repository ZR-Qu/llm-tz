#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: tools/llm_tz_benchmark.sh --mode baseline --model MODEL.gguf [-p PROMPT] [-n TOKENS] [-r RUNS]"
  echo "       tools/llm_tz_benchmark.sh --policy-id ID --mode public-only|protected|tee-tnb [-p PROMPT] [-n TOKENS] [-r RUNS]"
}

if [[ "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
LLAMA_CLI=$REPO_ROOT/build-llmtz/bin/llama-cli
MODE=
POLICY_ID=
MODEL=
PROMPT=Hello
N_PREDICT=16
REPS=3
EXTRA_ARGS=()
BENCH_ARGS=(--single-turn --no-display-prompt --no-perf --skip-chat-parsing --simple-io)

while (($#)); do
  case "$1" in
    --mode)
      MODE=${2:?missing mode}
      shift 2
      ;;
    --policy-id)
      POLICY_ID=${2:?missing policy ID}
      shift 2
      ;;
    --model)
      MODEL=${2:?missing model}
      shift 2
      ;;
    -p|--prompt)
      PROMPT=${2:?missing prompt}
      shift 2
      ;;
    -n)
      N_PREDICT=${2:?missing token count}
      shift 2
      ;;
    -r)
      REPS=${2:?missing run count}
      shift 2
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

case "$MODE" in
  baseline)
    : "${MODEL:?baseline requires --model}"
    ulimit -n 65536
    echo performance | sudo tee /sys/bus/cpu/devices/cpu[0-7]/cpufreq/scaling_governor
    echo performance | sudo tee /sys/class/devfreq/fb000000.gpu/governor
    echo performance | sudo tee /sys/class/devfreq/fdab0000.npu/governor
    ;;
  public-only|protected|tee-tnb)
    : "${POLICY_ID:?missing --policy-id}"
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

TMP_OUT=$(mktemp)
trap 'rm -f "$TMP_OUT"' EXIT

for i in $(seq 1 "$REPS"); do
  LABEL=$MODE-$i
  LOG=$(mktemp)
  if [[ "$MODE" == baseline ]]; then
    CMD=(env LLM_TZ_BENCH=1 "LLM_TZ_BENCH_LABEL=$LABEL" "$LLAMA_CLI"
      -m "$MODEL" -p "$PROMPT" -n "$N_PREDICT" "${BENCH_ARGS[@]}" "${EXTRA_ARGS[@]}")
  else
    CMD=(sudo env LLM_TZ_BENCH=1 "LLM_TZ_BENCH_LABEL=$LABEL" llm-tz-run
      --policy-id "$POLICY_ID" --mode "$MODE"
      -p "$PROMPT" -n "$N_PREDICT" "${BENCH_ARGS[@]}" "${EXTRA_ARGS[@]}")
  fi
  if "${CMD[@]}" >"$LOG" 2>&1; then
    cat "$LOG"
    cat "$LOG" >> "$TMP_OUT"
  else
    STATUS=$?
    cat "$LOG"
    exit "$STATUS"
  fi
  rm -f "$LOG"
done

python3 - "$TMP_OUT" "$MODE" <<'PY'
import re
import statistics
import sys
import unicodedata

path, mode = sys.argv[1:3]
rows = []
with open(path, encoding="utf-8", errors="replace") as f:
    for match in re.finditer(r"LLM_TZ_BENCH[ \t]+([^\n\r]*)", f.read()):
        row = dict(re.findall(r"(label|prompt_n|generated_n|ttft_ms|generation_ms|total_ms|throughput_tps)=([^ \t]+)", match.group(1)))
        if {"ttft_ms", "total_ms", "throughput_tps"} <= row.keys():
            rows.append(row)

if not rows:
    print(f"LLM_TZ_BENCH_SUMMARY\tmode={mode}\truns=0")
    sys.exit(1)

average = lambda key: statistics.fmean(float(row[key]) for row in rows)
ttft = average("ttft_ms")
total = average("total_ms")
throughput = average("throughput_tps")
print(f"LLM_TZ_BENCH_SUMMARY\tmode={mode}\truns={len(rows)}\tttft_ms_avg={ttft:.3f}\ttotal_ms_avg={total:.3f}\tthroughput_tps_avg={throughput:.6f}")

def width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)

def cell(text, size):
    return text + " " * max(0, size - width(text))

print("\n---LLM-TZ Benchmark---")
border = "+" + "-" * 20 + "+" + "-" * 20 + "+"
print(border)
print(f"| {cell('指标', 18)} | {cell('数值', 18)} |")
print(border)
for name, value in (("运行时首token延迟", f"{ttft:.3f} ms"),
                    ("运行时样本时间", f"{total:.3f} ms"),
                    ("吞吐量", f"{throughput:.6f} tok/s")):
    print(f"| {cell(name, 18)} | {cell(value, 18)} |")
print(border)
PY
