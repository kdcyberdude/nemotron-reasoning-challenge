# All-Hard-Categories Uplift

Self-contained, parallel workstream for lifting accuracy on **all six hard categories** of the NVIDIA Nemotron-3-Nano-30B Kaggle Reasoning Challenge:

- `cipher`
- `bit_manipulation`
- `equation_numeric_deduce`
- `equation_numeric_guess`
- `cryptarithm_deduce`
- `cryptarithm_guess`

Runs **independently in parallel** with [`cipher_plan/`](../cipher_plan) and [`cryptarithm_plan/`](../cryptarithm_plan). The user consolidates winners across all three workstreams before the final 30B cloud transfer.

## Goal

Lift average exact-match accuracy across the 6 hard categories on a 4B Nemotron proxy by **≥ +15 percentage points** vs the no-LoRA baseline, then transfer the winning recipe to the 30B target.

## Where things live

| Path | Purpose |
|---|---|
| [`../docs/superpowers/specs/2026-05-15-all-hard-categories-design.md`](../docs/superpowers/specs/2026-05-15-all-hard-categories-design.md) | Full design — goals, constraints, axis catalog, gates |
| `plan.md` | Foundation implementation plan (TDD, bite-sized) — written by writing-plans next |
| `HARD_CATEGORIES_LOG.md` | Append-only rolling experiments log |
| `ahc/` | Python package: categories, verifiers, generators, eval, training, STaR/RAFT |
| `tests/` | Pytest suite (run via `uv run pytest all_hard_categories_plan/tests/`) |
| `data/` | Holdout splits, synth corpora, classified parquets |
| `runs/` | Per-experiment artifacts (`<exp-id>/eval.json`, `train.log`, `adapter/`, `config.yaml`) |
| `queue/` | GPU job manifests (`pending/`, `approved/`, `done/`, `rejected/`) — mirrors cipher_plan/queue |
| `scripts/` | Bash launchers (4B baseline, single-axis runner, combo runner) |

## Locked decisions (do not re-litigate)

- **LoRA rank**: `r=32` (Kaggle cap)
- **LoRA targets**: all linear (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`)
- **LoRA alpha**: `α=64` (2× rank — proven stable for SFT)
- **Inference**: vLLM, temperature `0.0`, `\boxed{}` answer extraction
- **Submission**: one multi-task LoRA, no inference-time routing
- **Method order**: SFT + rejection sampling first; RL (GRPO) only if SFT plateaus
- **Promotion gate per axis**: ≥ +5% absolute lift on real holdout AND on synth holdout vs no-LoRA baseline
- **Combination gate**: ≥ +15% average lift, no easy-category regression → 30B transfer

## Status (auto-updated by the log)

| Phase | Status |
|---|---|
| F0 — Scaffold + spec + deps + JOB-TEMPLATE | ✅ done |
| F1 — `categories.py` + classifier reconciliation | ✅ done — 100% hard agreement (4733/4733) |
| F2 — `splits.py` (id-hash holdouts) | ✅ done — 864 real holdout rows across 6 cats |
| F3 — `verifiers/` (4 modules) | ✅ done — cipher / bit_manip / eq_numeric / cryptarithm |
| F4 — `generators/` (4 modules) | ✅ done — every generated row round-trips through verifier |
| F5 — `eval.py` + `score.py` (HF/vLLM/Mock backends) | ✅ done |
| F6 — 4B baseline (no-LoRA) on 6 holdouts | ✅ done — real overall 6.83%; cipher 0%, crypta_d 0.51%, crypta_g 0%, bit_manip 8%, eq_num_d 21.91%, eq_num_g 7.5% (see HARD_CATEGORIES_LOG #EXP-F6) |
| F7 — `train_sft.py` (TRL wrapper, single YAML config) | ✅ done |
| F8 — `star.py` + `raft.py` rejection-sampling helpers | ✅ done |
| Group A axes (4) — SFT data composition | ❌ A1 (3 variants) DONE-FAIL: all three regressed below baseline due to SFT-eats-reasoning (no CoT in training data). A2/A3/A4 dropped — same root cause would apply. See HARD_CATEGORIES_LOG entry `EXP-A1-all3`. Pivot: Group B3 (RAFT self-distillation). |
| Group B axes (4) — synthetic data strategy | ⏸ pending |
| Group C axes (4) — reasoning trace shape | ⏸ pending |
| Group D axes (2) — RL escalation, test-time rerank (gated) | ⏸ pending |
| Combination phase | ⏸ pending |
| 30B cloud transfer | ⏸ awaits 4B win |

## Running things

Tests:

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run pytest all_hard_categories_plan/tests/ -v
```

Eval (HF backend on Mac for dev; vLLM backend on home server for production):

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run python -m all_hard_categories_plan.ahc.eval \
  --split all_hard_categories_plan/data/splits/real_holdout.parquet \
  --backend hf \
  --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
  --output all_hard_categories_plan/runs/<exp-id>/eval.json
```

Single-axis training (after F7):

```bash
uv run python -m all_hard_categories_plan.ahc.train_sft \
  --config all_hard_categories_plan/runs/<exp-id>/config.yaml
```

## Queue protocol

Every GPU job is a markdown file under `queue/pending/JOB-AHC-NNN.md` with the YAML schema in [`queue/JOB-TEMPLATE.md`](queue/JOB-TEMPLATE.md). User approves or rejects via chat; on approval the file moves to `queue/approved/`, on rejection to `queue/rejected/` with reason. On completion the file moves to `queue/done/` with a `result:` block.

## Last updated

2026-05-15 — initiative kicked off.
