---
id: JOB-017h
axis: 05_grpo
variant: axis_closure_diagnostic
hypothesis: "JOB-017d through JOB-017g (+ thinking_warmstart) all produce exactly 22/150 (14.67%) on holdout_real. The consistent 22/150 across all corpus variants and training approaches suggests these are always the same 22 structurally-easy puzzles, not random variation. This job closes the GRPO axis by: (1) identifying which 22 holdout puzzles the model always solves correctly (to understand the capability boundary), and (2) testing if a stronger thinking prompt (explicit step-by-step instruction) improves the 128 unsolved puzzles. If both diagnostics still show 14.67%, the GRPO axis is closed and resources pivot to other categories."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "any free GPU (eval only, no training)"
estimated_wall: "~10 min total (two quick evals)"
prereq: "Any completed JOB-017* adapter. eval/holdout_real.csv. equation_numeric_guess_plan/eqnum/eval.py."
---

# Diagnostic A: Which 22 puzzles does the model always solve?

Run eval on holdout_real with --per-puzzle flag (or by examining prediction JSONs from multiple runs).
Compare predictions across JOB-017g and JOB-017f adapters. Find the intersection of correct predictions.

```bash
cd /home/kd/Desktop/proj/kaggle/nemotron
export PATH="$HOME/.local/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Check if eval JSON has per-puzzle breakdown
python3 -c "
import json
res = json.load(open('equation_numeric_guess_plan/runs/05_grpo/mixed1k732_grpo_r4_warmstart_T1p5/eval_holdout_real.json'))
print(type(res))
print(list(res.keys())[:10] if isinstance(res, dict) else res[:2])
"
```

# Diagnostic B: Explicit reasoning prompt

Test if adding step-by-step reasoning instruction to the eval prompt improves the 128 unsolved puzzles.
Uses the synth5k_r16_e1 SFT adapter (best established baseline).

```bash
cd /home/kd/Desktop/proj/kaggle/nemotron
export PATH="$HOME/.local/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

CUDA_VISIBLE_DEVICES=0 uv run python -m equation_numeric_guess_plan.eqnum.eval \
  --split equation_numeric_guess_plan/eval/holdout_real.csv \
  --out   equation_numeric_guess_plan/runs/05_grpo/holdout_real_cot_prompt.json \
  --exp-id S05h-cot-prompt-holdout_real \
  --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
  --adapter equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_r16_e1/adapter \
  --backend vllm --temperature 0.0 --max-new-tokens 512 --max-model-len 2048 \
  --gpu-memory-utilization 0.9 --chat-template \
  2>&1 | tee equation_numeric_guess_plan/runs/05_grpo/holdout_real_cot_prompt_eval.log
```

NOTE: If eval.py doesn't support a reasoning-prompt flag, check if the prompt can be modified
directly in equation_numeric_guess_plan/eqnum/eval.py (look for BOXED_SUFFIX or prompt construction).

# Result

**Diagnostic A**: TBD — which specific puzzles are always solved?
**Diagnostic B**: TBD — does CoT prompt improve above 14.67%?

**GRPO AXIS CLOSURE CRITERION**: If both diagnostics fail to show improvement above 14.67%:
- Mark all JOB-017* as complete/failed
- Close the 05_grpo axis for equation_numeric
- Pivot resources to: bit_manipulation (above 87.77% ceiling) or cipher (above 7.58%) or other categories
- Document: 4B Nemotron cannot learn equation_numeric real operator induction via GRPO at this scale
