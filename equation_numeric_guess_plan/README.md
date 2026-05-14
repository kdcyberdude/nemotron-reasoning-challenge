# Equation Numeric (deduce + guess) Plan

Self-contained workstream lifting `equation_numeric_deduce` + `equation_numeric_guess` on the NVIDIA Nemotron Reasoning Challenge. All artifacts for this initiative live here in isolation from `cipher_plan/`, `cryptarithm_plan/`, and the SFT hyperparameter-search work in `docs/`.

**Goal:** A measured menu of techniques (CoT shape, synthetic data, teacher distillation, inference-time tricks, verifier-tool CoT, RL, multi-LoRA) that each lift accuracy on **Nemotron-3-Nano-4B**. No 30B transfer — the user composes the winning techniques into the final submission manually.

## Where things live

| Path | Purpose |
|---|---|
| [`spec.md`](spec.md) | Full design — goal, axis catalog, success metric, sub-agent dispatch model |
| [`plan.md`](plan.md) | Implementation plan (foundation tasks 1–11) — produced by writing-plans skill |
| [`EQNUM_LOG.md`](EQNUM_LOG.md) | Append-only rolling experiments log |
| `eqnum/` | Python package: grammar, solver, verifier, classify, synth, teacher, eval, score |
| `tests/` | Pytest tests (`uv run pytest equation_numeric_guess_plan/tests/`) |
| `scripts/` | Bash launchers (baseline runner, axis runners) |
| `data/` | `train_classified.parquet`, `synth_*.jsonl`, `teacher_traces_*.jsonl`, splits |
| `eval/` | Three eval CSVs + scorer |
| `axes/0X_<name>/` | Per-axis run artifacts and notes |
| `runs/` | Per-experiment run dirs (`<exp_id>/eval.json`, `manifest.json`) |
| `queue/` | GPU job manifests: `pending/` → `approved/` → `done/` (or `rejected/`) |

## Running things

Tests:

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run pytest equation_numeric_guess_plan/tests/ -v
```

Classifier (consumes `dataset/train.csv` from repo root):

```bash
cd equation_numeric_guess_plan
uv run python -m eqnum.classify \
  --train-csv ../dataset/train.csv \
  --out data/train_classified.parquet
```

Eval (HF backend on Mac; vLLM backend on home server):

```bash
cd equation_numeric_guess_plan
uv run python -m eqnum.eval \
  --split eval/holdout_real.csv \
  --out runs/<exp-id>/eval.json \
  --exp-id <exp-id> \
  --backend hf \
  --model nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8
```

Synth corpus:

```bash
uv run python -m eqnum.synth --n 5000 --seed 42 --out data/synth_v1.jsonl
```

## Current state (2026-05-15)

- Spec drafted and approved.
- Implementation plan: pending (writing-plans skill running next).
- Phase 0 (data grounding): not yet started.

## Axis catalog (10 axes — see `spec.md` §6)

| # | Axis | State |
|---|---|---|
| 00 | Baseline + forensics | pending |
| 01 | Data grounding | pending — Phase 0 gate |
| 02 | CoT structure | pending |
| 03 | Synthetic data | pending |
| 04 | Teacher distill | pending |
| 05 | Inference-time | pending |
| 06 | Verifier-tool CoT | pending |
| 07 | RL / GRPO | pending — gated on SFT plateau |
| 08 | Multi-LoRA / routing | pending |
| 09 | Combine | pending — Phase 5 only |

## Queue

- `queue/pending/` — awaiting user approval
- `queue/approved/` — approved, running or ready to run
- `queue/done/` — completed
- `queue/rejected/` — with reason

## Eval splits

- `eval/holdout_real.csv` — 150 real equation_numeric_* problems held out from train.csv by id-hash. Primary metric.
- `eval/synthetic_seen_operator.csv` — 500 synthetic in-distribution.
- `eval/synthetic_unseen_operator_family.csv` — 500 synthetic OOD (operator family withheld from training).

## Last updated

2026-05-15 — initiative kicked off, spec committed.
