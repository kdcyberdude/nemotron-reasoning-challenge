#!/usr/bin/env bash
# JOB-006 launcher: axis 06 verifier-tool exploratory variant.
# Single 4090 (default index 2 per user directive). Base 4B FP8 model
# emits <python>...</python> blocks; sandbox executes apply_rule(a,b)
# against every example in the prompt; if all pass, uses apply_rule(probe)
# as final answer. Otherwise falls back to model's \boxed{} output.
set -euo pipefail

cd "$(dirname "$0")/../.."

export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

OUT=equation_numeric_guess_plan/runs/06_verifier_tool/python_exec_singleshot
mkdir -p "$OUT"

for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
  echo "=== JOB-006: eval $split with python-tool ==="
  uv run python equation_numeric_guess_plan/scripts/eval_with_python_tool.py \
    --split "equation_numeric_guess_plan/eval/${split}.csv" \
    --out-json "$OUT/eval_${split}.json" \
    --exp-id "S06-${split}" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8 \
    --tool-prefix-file equation_numeric_guess_plan/axes/06_verifier_tool/tool_prompt_v1.txt \
    --max-tool-rounds 1 \
    --tool-timeout-s 5 \
    --max-new-tokens 1024 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 4096 \
    2>&1 | tee -a "$OUT/run.log"
  echo
done

echo "=== JOB-006 DONE — JSONs in $OUT/ ==="
