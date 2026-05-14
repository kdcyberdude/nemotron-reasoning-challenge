# Bit-Manipulation Sub-Score Improvement — Initiative Tracker

**Goal**: raise bit_manipulation accuracy on the NVIDIA Nemotron-3-Nano Reasoning Challenge.
**Proxy**: Nemotron-3-Nano-4B-BF16 (all experiments; 30B trained separately on cloud by user).
**Submission constraint**: Pure LM only — no inference-time Python helpers.
**Baseline**: 30B-A3B + huikang `reasoning.py` = 87.77 % (1,406 / 1,602).
**Spec**: [spec.md](spec.md)
**Plan**: [plan.md](plan.md) *(written next via writing-plans skill)*
**Log**: [BITMAN_LOG.md](BITMAN_LOG.md)

## Axis status

| Axis | Status | Winner | Notes |
|---|---|---|---|
| 0 — Foundation (data, verifier, baselines, failures) | pending | — | Gate — must finish first |
| 1 — Inference-time techniques | pending | — | Cheap; parallel after axis 0 |
| 2 — CoT format | pending | — | Small SFT format probes |
| 3 — Synthetic data | pending | — | CPU; depends on axis 0.2 + 7.1 |
| 4 — SFT | pending | — | Main training axis |
| 5 — LoRA HP | pending | — | Sub-sweeps within axis 4 |
| 6 — RL / GRPO | pending | — | On top of axis 4 winner |
| 7 — Hybrid teacher / oracle (training-only) | pending | — | Solver feeds axes 3, 4, 6 |
| 8 — Combinations & final recipe | pending | — | Portfolio fusion |

## Queue

- `queue/pending/` — awaiting user approval (template at `queue/pending/JOB-TEMPLATE.md`)
- `queue/approved/` — running or ready
- `queue/rejected/` — with reason
- `queue/done/` — completed (results filled)

## Eval

- `eval/held_out_real.csv` — ~200 problems hash-split from train corpus (frozen)
- `eval/synthetic_eval.csv` — ~500 problems across L1–L4 tiers (with ground-truth DAGs)
- `eval/failures_eval.csv` — the 196 misses
- `eval/score.py` — Wilson CI scorer (reused from cipher_plan)

## Data

- `data/raw/` — synced from home server
- `data/splits/` — held-out / dev / train
- `data/synth/` — generated puzzles by tier
- `data/failure_clusters.json` — output of classify_failures.py

## Package

- `bitman/operators.py` — 8-bit op library
- `bitman/dag.py` — DAG types, sampler, canonicalizer
- `bitman/solver.py` — brute-force operator-DAG search (training-time oracle)
- `bitman/verifier.py` — DAG executor + reward fn
- `bitman/synth.py` — synthetic puzzle generator
- `bitman/trace.py` — CoT trace formatter (variants for axis 2)
- `bitman/classify_failures.py` — failure clustering
- `bitman/eval.py` — eval harness (HF + vLLM + Mock backends)
- `bitman/teacher.py` — Claude-Haiku/Sonnet sub-agent wrapper

## Last updated

2026-05-15 — initiative kicked off; scaffolding + spec landed.
