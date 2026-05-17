#!/usr/bin/env bash
# JOB-014 launcher: Axis 03 CoT SFT — synth_v1 20k with deterministic reasoning traces.
# Scale-up from JOB-013 (5k CoT → 17.33% holdout_real). Same r=16 α=32 1-epoch setup.
set -euo pipefail

cd "$(dirname "$0")/../.."

export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

OUT=equation_numeric_guess_plan/runs/03_synthetic_data/synth20k_v1_cot_r16_e1
mkdir -p "$OUT"

echo "=== JOB-014 stage 1: generate synth_v1 CoT corpus (first 20k rows) ==="
head -n 20000 equation_numeric_guess_plan/data/synth_v1.jsonl > /tmp/synth20k_raw.jsonl
uv run python -m equation_numeric_guess_plan.eqnum.synth_cot \
  --in /tmp/synth20k_raw.jsonl \
  --out "$OUT/train_20k_cot.jsonl"
echo "CoT corpus written. Sample verification:"
python3 -c "
import json, random
lines = open('$OUT/train_20k_cot.jsonl').readlines()
d = sum(1 for l in lines if json.loads(l).get('subtype') == 'deduce')
g = sum(1 for l in lines if json.loads(l).get('subtype') == 'guess')
has_cot = sum(1 for l in lines if json.loads(l).get('reasoning', ''))
print(f'  deduce={d}  guess={g}  has_reasoning={has_cot}/{d+g}')
"

echo
echo "=== JOB-014 stage 2: CoT SFT 20k synth_v1, r=16 alpha=32, 1 epoch ==="
uv run python -m equation_numeric_guess_plan.sft.train_eqnum_4b \
  --corpus      "$OUT/train_20k_cot.jsonl" \
  --output-dir  "$OUT" \
  --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
  --rank 16 \
  --alpha 32 \
  --max-seq 1024 \
  --epochs 1 \
  --lr 2e-4 \
  --warmup-steps 50 \
  --batch-size 4 \
  --grad-accum 2 \
  --seed 42 \
  2>&1 | tee "$OUT/train.log"

echo
echo "=== JOB-014 stage 3: eval on 3 splits (max_new_tokens=512 for CoT output) ==="
for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
  uv run python -m equation_numeric_guess_plan.eqnum.eval \
    --split "equation_numeric_guess_plan/eval/${split}.csv" \
    --out   "$OUT/eval_${split}.json" \
    --exp-id "S03-cot20k-${split}" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter "$OUT/adapter" \
    --backend vllm \
    --temperature 0.0 \
    --max-new-tokens 512 \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.9 \
    --chat-template \
    2>&1 | tee -a "$OUT/eval.log"
done

echo
echo "=== JOB-014 stage 4: subtype breakdown on holdout_real ==="
python3 -c "
import json
d = json.load(open('$OUT/eval_holdout_real.json'))
preds = d.get('preds', [])
deduce = [p for p in preds if p.get('subtype') == 'deduce']
guess  = [p for p in preds if p.get('subtype') == 'guess']
if deduce:
    dd = sum(1 for p in deduce if p.get('correct', False))
    print(f'  deduce: {dd}/{len(deduce)} = {dd/len(deduce):.2%}')
if guess:
    gg = sum(1 for p in guess if p.get('correct', False))
    print(f'  guess:  {gg}/{len(guess)} = {gg/len(guess):.2%}')
" 2>/dev/null || echo "  (subtype breakdown unavailable)"

echo "=== JOB-014 DONE — adapter + evals in $OUT/ ==="
