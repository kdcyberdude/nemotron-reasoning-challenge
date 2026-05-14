# Cipher Sub-Score Improvement — Initiative Tracker

**Goal**: raise cipher-category accuracy on the NVIDIA Nemotron-3-Nano-30B Reasoning Challenge.
**Proxy**: Nemotron-3-Nano-4B (same tokenizer).
**Deadline**: 2026-06-15 final submission.
**Workflow**: all axis experiments train + eval on 4B locally (home rig). The 30B model trains only as the final combined-recipe run on cloud GPUs.
**Spec**: [docs/superpowers/specs/2026-05-15-cipher-axes-plan-design.md](../docs/superpowers/specs/2026-05-15-cipher-axes-plan-design.md)
**Implementation plan**: [docs/superpowers/plans/2026-05-15-cipher-axes-plan.md](../docs/superpowers/plans/2026-05-15-cipher-axes-plan.md) *(written by writing-plans next)*

## State

| Axis | Status | Winner | Notes |
|---|---|---|---|
| 0 — Baseline + forensics | pending | — | Gate — must finish first |
| 1 — CoT structure | pending | — | — |
| 2 — Tokenization handling | pending | — | — |
| 3 — Synthetic data generator | pending | — | — |
| 4 — SFT mode | pending | — | — |
| 5 — RL GRPO | pending | — | — |
| 6 — Internal verification CoT | pending | — | — |
| 7 — Distillation teacher | pending | — | API budget pending |
| Combination phase | pending | — | — |

## Queue

- `queue/pending/` — awaiting user approval
- `queue/approved/` — running or ready to run
- `queue/done/` — completed (result linked)
- `queue/rejected/` — with reason

## Eval

- `eval/held_out_real.csv` — 200–300 cipher problems from train.csv by id-hash
- `eval/synthetic_eval.csv` — 500 generated, 5 difficulty bins
- `eval/score.py` — \boxed{} extraction + Wilson CI scorer

## Data

- `data/generator.py` — synthetic substitution-cipher generator
- `data/verifier.py` — deterministic decoder (rule-based reward)
- `data/corpora/` — per-axis-variant generated training data

## Last updated

2026-05-15 — initiative kicked off.
