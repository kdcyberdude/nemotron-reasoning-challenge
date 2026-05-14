# Cryptarithm Plan

Self-contained workstream for the cryptarithm uplift initiative on the NVIDIA Nemotron Kaggle competition. All artifacts for this initiative live here in isolation from the existing SFT hyperparameter-search work and from the parallel `cipher_plan/` workstream.

**Goal:** Push held-out cryptarithm accuracy on a 4 B Nemotron dev proxy toward 95–100 %, then transfer the winning stack to Nemotron-3-Nano-30B for the actual Kaggle submission.

## Where things live

| Path | Purpose |
|---|---|
| [`spec.md`](spec.md) | Full design — goal, axis catalog, success metric, transfer plan |
| [`plan.md`](plan.md) | 11-task foundation implementation plan (TDD, bite-sized) |
| [`CRYPTARITHM_LOG.md`](CRYPTARITHM_LOG.md) | Append-only rolling experiments log |
| `crypta/` | Python package: grammar, grader, solver, eval, classify, synth |
| `tests/` | Pytest tests (run via `uv run pytest cryptarithm_plan/tests/`) |
| `scripts/` | Bash launchers (4B bootstrap, baseline runners, etc.) |
| `data/` | Data artifacts: `crypta_train_classified.parquet`, `synth_*.jsonl`, splits |
| `runs/` | Per-experiment run artifacts (`B1_4b_no_lora/eval.json`, etc.) |
| `queue/` | GPU job manifests mirroring `cipher_plan/queue/` (`pending/`, `approved/`, `done/`) |

## Running things

Tests:

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run pytest cryptarithm_plan/tests/ -v
```

Classifier (consumes `dataset/train.csv` from repo root, writes to `cryptarithm_plan/data/`):

```bash
cd cryptarithm_plan
uv run python -m crypta.classify \
  --train-csv ../dataset/train.csv \
  --out data/crypta_train_classified.parquet \
  --time-limit-ms 5000
```

Eval (HF backend on Mac; vLLM backend on home server):

```bash
cd cryptarithm_plan
uv run python -m crypta.eval \
  --split data/splits/holdout_unseen_family.parquet \
  --out runs/<exp-id>/eval.json \
  --exp-id <exp-id> \
  --backend hf \
  --model nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8
```

Synth puzzle generation:

```bash
cd cryptarithm_plan
uv run python -m crypta.synth --n 5000 --seed 42 --out data/synth_v1.jsonl
```

## Current state (2026-05-15)

| Foundation task | Status |
|---|---|
| 0. Scaffold | ✅ committed |
| 1. Operator grammar | ✅ 7/7 tests, 18 operators |
| 2. Kaggle grader | ✅ 9/9 tests, binary-string bug fixed |
| 3. Solver (3 modes) | ✅ 9/9 tests — bijection + operator-inference + Z3 non-bijective |
| 4. Eval harness | ✅ 2/2 tests, HF + vLLM + Mock backends |
| 5. Classifier (code) | ✅ 4/4 tests; full run on `dataset/train.csv` surfaced a coverage problem (see "Known issues") |
| 6. Rule-family splits | ⏸ pending |
| 7. Synth generator | ✅ 2/2 tests, 200-row smoke set in `data/synth_smoke.jsonl` |
| 8. 4B bootstrap | 🔄 background subagent running on home server |
| 9. B1 baseline | ⏸ depends on 6 + 8 |
| 10. B2 baseline | ⏸ depends on 6 + 8 |
| 11. Gate verification | ⏸ depends on all |

Total tests passing: **33/33** across the `cryptarithm_plan/tests/` suite.

## Known issues surfaced during foundation

1. **Solver coverage on real puzzles is low.** Full classifier run on the 1 555 real cryptarithm puzzles produced only 19 `deduce` (uniquely solvable) classifications, of which only 2 matched the gold answer (10.5 %). The remaining 1 527 fall into `guess` (UNKNOWN_OPERATOR) and 9 into `ambiguous`. Root cause: the operator grammar (18 ops) is much narrower than the real dataset's ~32-op vocabulary, AND many real puzzles use **mixed operators across examples** (e.g. `34/44 = 1`, `34|25 = 69`, `87\64 = 8853` — each example demonstrates a different operator symbol; the query asks about one). The current solver assumes one operator across all examples.

   **Implications:** The foundation gate "≥80 % solver-vs-gold on deduce subset" is technically failing at 10.5 %. The `guess` stratum is inflated (puzzles aren't truly OOD — the solver just can't read them). Spec §5 axis D (data mixture) and §5 axis S (CoT design) plus a Phase-2 solver expansion remain viable; what changes is that we can't use solver-classified `rule_signature` as the primary split key without first widening the grammar + adding multi-operator support.

   **Mitigation track (to plan as a Phase-1.5 follow-up):** expand the operator grammar to cover the operator-inference puzzles (the easy half) and add a multi-operator parser. Z3 mode is already in place for symbol-substitution puzzles; its uniqueness limitation is empirical.

2. **Synthetic generator currently emits only Template A.** Template B (non-bijective symbol substitution) has structural ambiguity that makes solver-verified generation impractical without a different uniqueness criterion. Tracked as future work.

3. **Background classifier output is now committed at `data/crypta_train_classified.parquet`** — the parquet is the only artifact, the classifier process was killed once it had finished writing.

## Sibling workstream

The repo also hosts a `cipher_plan/` directory owned by a parallel Claude Code session working on the cipher category. The two workstreams share `pyproject.toml` / `uv.lock` / `dataset/train.csv` / `dataset/test.csv` but otherwise live in isolated directories so neither steps on the other.
