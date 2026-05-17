#!/usr/bin/env bash
# JOB-011 launcher: Axis 03 capacity test — synth_v1 5k, r=32 (vs r=16 in JOB-004).
# Hypothesis: LoRA rank is the bottleneck at the 22-25% deduce plateau.
# All other config identical to JOB-004 (synth_v1, 5k, 1 epoch, lr 2e-4).
set -euo pipefail

cd "$(dirname "$0")/../.."

export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

OUT=equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_v1_r32_e1
mkdir -p "$OUT"

echo "=== JOB-011 stage 1: prepare synth_v1 corpus (5k rows, reusing existing) ==="
if [ -f equation_numeric_guess_plan/data/synth_v1.jsonl ]; then
  head -n 5000 equation_numeric_guess_plan/data/synth_v1.jsonl > "$OUT/train_5k.jsonl"
  echo "corpus: first 5000 rows of data/synth_v1.jsonl (identical to JOB-004)"
else
  uv run python -m equation_numeric_guess_plan.eqnum.synth \
    --n 5000 \
    --guess-fraction 0.3 \
    --seed 42 \
    --out "$OUT/train_5k.jsonl"
  echo "corpus regenerated (synth_v1.jsonl missing)"
fi
python3 -c "
import json
lines = open('$OUT/train_5k.jsonl').readlines()
d = sum(1 for l in lines if json.loads(l).get('subtype') == 'deduce')
g = sum(1 for l in lines if json.loads(l).get('subtype') == 'guess')
print(f'  deduce={d}  guess={g}  total={d+g}  guess_frac={g/(d+g):.2f}')
"

echo
echo "=== JOB-011 stage 2: SFT 5k synth_v1, r=32 alpha=64 ==="
uv run python -m equation_numeric_guess_plan.sft.train_eqnum_4b \
  --corpus      "$OUT/train_5k.jsonl" \
  --output-dir  "$OUT" \
  --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
  --rank 32 \
  --alpha 64 \
  --max-seq 1024 \
  --epochs 1 \
  --lr 2e-4 \
  --warmup-steps 50 \
  --batch-size 4 \
  --grad-accum 2 \
  --seed 42 \
  2>&1 | tee "$OUT/train.log"

echo
echo "=== JOB-011 stage 3: eval on 3 splits ==="
for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
  uv run python -m equation_numeric_guess_plan.eqnum.eval \
    --split "equation_numeric_guess_plan/eval/${split}.csv" \
    --out   "$OUT/eval_${split}.json" \
    --exp-id "S03-r32-${split}" \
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
echo "=== JOB-011 stage 4: subtype breakdown on holdout_real ==="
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

echo "=== JOB-011 DONE — adapter + evals in $OUT/ ==="
