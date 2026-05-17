#!/usr/bin/env bash
# JOB-009 launcher: Axis 03 quality pivot — synth_v2 with 50% guess fraction.
# Same 5k/r16/1-epoch config as JOB-004, but guess_fraction 0.30 → 0.50.
# Tests whether guess-subtype bottleneck is trainable via more guess examples.
set -euo pipefail

cd "$(dirname "$0")/../.."

export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

OUT=equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_v2_guess50_r16_e1
mkdir -p "$OUT"

echo "=== JOB-009 stage 1: generate synth_v2 (50% guess fraction, seed 100) ==="
uv run python -m equation_numeric_guess_plan.eqnum.synth \
  --n 5000 \
  --guess-fraction 0.5 \
  --seed 100 \
  --out equation_numeric_guess_plan/data/synth_v2.jsonl

cp equation_numeric_guess_plan/data/synth_v2.jsonl "$OUT/train_5k.jsonl"
echo "corpus written — subtype distribution:"
python3 -c "
import json
lines = open('$OUT/train_5k.jsonl').readlines()
d = sum(1 for l in lines if json.loads(l).get('subtype') == 'deduce')
g = sum(1 for l in lines if json.loads(l).get('subtype') == 'guess')
print(f'  deduce={d}  guess={g}  total={d+g}  guess_frac={g/(d+g):.2f}')
"

echo "=== JOB-009 stage 2: SFT 5k synth_v2 ==="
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
echo "=== JOB-009 stage 3: eval on 3 splits ==="
for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
  uv run python -m equation_numeric_guess_plan.eqnum.eval \
    --split "equation_numeric_guess_plan/eval/${split}.csv" \
    --out   "$OUT/eval_${split}.json" \
    --exp-id "S03-v2g50-${split}" \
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
echo "=== JOB-009 stage 4: subtype breakdown on holdout_real ==="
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
"

echo "=== JOB-009 DONE — adapter + evals in $OUT/ ==="
