#!/usr/bin/env bash
# Live progress for GEPA bit_manipulation run.
# Usage: ./nemotron_data/scripts/gepa_progress.sh
#        watch -n 30 ./nemotron_data/scripts/gepa_progress.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LOG="$ROOT/runs/gepa_bit_manipulation/run_full.log"
CONFIG="$ROOT/runs/gepa_bit_manipulation/run_config.json"
OUT="$ROOT/runs/gepa_bit_manipulation/program.json"

echo "=== GEPA bit_manipulation progress ==="
date
echo

if pgrep -f "nemotron_data/scripts/gepa_bit_manipulation.py" >/dev/null 2>&1; then
  echo "Status: RUNNING (PID $(pgrep -f 'nemotron_data/scripts/gepa_bit_manipulation.py' | head -1))"
else
  echo "Status: NOT RUNNING"
fi
echo

if [[ -f "$CONFIG" ]]; then
  echo "Run config:"
  cat "$CONFIG"
  echo
fi

if [[ ! -f "$LOG" ]]; then
  echo "No log yet: $LOG"
  exit 0
fi

echo "Log: $LOG ($(du -h "$LOG" | cut -f1)), updated $(stat -c '%y' "$LOG" 2>/dev/null | cut -d. -f1)"
echo

export GEPA_LOG="$LOG"
python3 <<'PY'
import os
import re
from pathlib import Path

text = Path(os.environ["GEPA_LOG"]).read_text(errors="replace")

def last(pat):
    hits = re.findall(pat, text)
    return hits[-1] if hits else None

budget = last(r"Running GEPA for approx (\d+) metric calls")
if budget:
    fe = last(r"amounts to ([\d.]+) full evals")
    print(f"Budget: {budget} metric calls (~{fe or '?'} full train+val evals)")

baseline = last(r"Baseline val accuracy: ([\d.]+)%")
if baseline:
    print(f"Baseline val accuracy: {baseline}%")

roll = last(r"(\d+)/(\d+) \[([^\]]+)\].*?([\d.]+)(s|m|h)/rollouts")
if roll:
    done, total, elapsed, eta, unit = roll
    pct = 100 * int(done) / int(total)
    print(f"Rollouts: {done}/{total} ({pct:.1f}%) | elapsed {elapsed} | ETA {eta}{unit}")

iters = re.findall(r"Iteration (\d+):", text)
if iters:
    print(f"GEPA iterations logged: {len(iters)} (latest: {iters[-1]})")

for pat, label in [
    (r"Iteration (\d+): Base program full valset score: ([\d.]+)", "Val score"),
    (r"Iteration (\d+): Selected program (\d+) score: ([\d.]+)", "Selected"),
]:
    m = re.findall(pat, text)
    if m:
        print(f"Latest {label}: {m[-1]}")

if re.findall(r"Iteration (\d+): Proposed new text", text):
    print(f"Latest proposal: iteration {re.findall(r'Iteration (\d+): Proposed new text', text)[-1]}")

opt = last(r"Optimized val accuracy: ([\d.]+)%")
full = last(r"FULL dataset accuracy.*?: ([\d.]+)%")
if opt:
    print(f"Optimized val accuracy: {opt}%")
if full:
    print(f"Full dataset accuracy: {full}%")

if "Saved optimized program" in text:
    print("DONE: program saved")

if "PicklingError" in text or "Exception during optimization" in text:
    err = last(r"Exception during optimization: ([^\n]+)")
    if err:
        print(f"ERROR: {err[:120]}")
    if "PicklingError" in text:
        print("ERROR: PicklingError — restart with fixed script")

errs = text.count("InternalServerError")
if errs:
    print(f"vLLM InternalServerError count (non-fatal): {errs}")

metrics = re.findall(r"Average Metric: ([\d.]+) / (\d+) \(([\d.]+)%\)", text)
if metrics:
    c, t, p = metrics[-1]
    print(f"Latest batch metric: {c}/{t} ({p}%)")

print()
print("Recent GEPA log lines:")
for line in [ln for ln in text.splitlines() if "dspy.teleprompt.gepa.gepa:" in ln][-5:]:
    print(" ", line[38:200])
PY

if [[ -f "$OUT" ]]; then
  echo
  echo "Output exists: $OUT"
fi
