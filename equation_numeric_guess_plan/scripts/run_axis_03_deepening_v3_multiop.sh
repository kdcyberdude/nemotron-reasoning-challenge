#!/usr/bin/env bash
# JOB-010 launcher: Axis 03 quality pivot — synth_v3 with multi-operator example blocks.
# Key fix: 92% of real puzzles show multiple operator symbols in examples.
# v1/v2 used single-operator blocks — structural mismatch. v3 adds distractors.
set -euo pipefail

cd "$(dirname "$0")/../.."

export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-5}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

OUT=equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_v3_multiop_r16_e1
mkdir -p "$OUT"

echo "=== JOB-010 stage 1: generate synth_v3 (multi-op example blocks, seed 200) ==="
uv run python -m equation_numeric_guess_plan.eqnum.synth \
  --n 5000 \
  --guess-fraction 0.3 \
  --seed 200 \
  --out equation_numeric_guess_plan/data/synth_v3.jsonl

cp equation_numeric_guess_plan/data/synth_v3.jsonl "$OUT/train_5k.jsonl"
echo "corpus written — verifying multi-op structure:"
python3 -c "
import json
lines = open('$OUT/train_5k.jsonl').readlines()[:20]
multi = 0
for l in lines:
    p = json.loads(l)
    if p['subtype'] == 'deduce':
        ops = set(e['operator'] for e in p['examples'])
        if len(ops) > 1:
            multi += 1
total_deduce = sum(1 for l in lines if json.loads(l).get('subtype')=='deduce')
print(f'  First 20: {multi}/{total_deduce} deduce puzzles have multi-op examples')
sample = json.loads(lines[0])
print(f'  Sample ({sample[\"subtype\"]}): {[e[\"lhs\"]+\"=\"+e[\"rhs\"] for e in sample[\"examples\"][:3]]}...')
print(f'  Probe: {sample[\"probe_lhs\"]} = ? (gold={sample[\"answer\"]})')
"

echo
echo "=== JOB-010 stage 2: SFT 5k synth_v3 ==="
uv run python -m equation_numeric_guess_plan.sft.train_eqnum_4b \
  --corpus      "$OUT/train_5k.jsonl" \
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
echo "=== JOB-010 stage 3: eval on 3 splits ==="
for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
  uv run python -m equation_numeric_guess_plan.eqnum.eval \
    --split "equation_numeric_guess_plan/eval/${split}.csv" \
    --out   "$OUT/eval_${split}.json" \
    --exp-id "S03-v3mo-${split}" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter "$OUT/adapter" \
    --backend vllm \
    --temperature 0.0 \
    --max-new-tokens 256 \
    --max-model-len 2048 \
    --chat-template \
    2>&1 | tee -a "$OUT/eval.log"
done

echo
echo "=== JOB-010 stage 4: subtype breakdown on holdout_real ==="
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
" 2>/dev/null || echo "  (subtype breakdown unavailable — check preds field)"

echo "=== JOB-010 DONE — adapter + evals in $OUT/ ==="
