# Cryptarithm GUESS Experiments Log

Append-only. One entry per experiment (Phase 0 foundation task OR Phase 1+ axis experiment).

Format: `## EXP-<id> — <one-line title> — <UTC timestamp>`

See [spec §9.3](spec.md#93-append-only-experiments-log) for the entry template.

---

## EXP-INIT — Initiative scaffold landed — 2026-05-15

**Why:** Stand up `cryptarithm_guess_plan/` as a focused, isolated workstream for the `cryptarithm_guess` subset (164 puzzles, baseline 6.71% on 30B). Mirrors the `cryptarithm_plan/` and `cipher_plan/` directory layout for cross-workstream consistency.

**What landed:**
- `spec.md` (full design — goal, 5-phase plan, axis catalogs, queue protocol, risks, glossary)
- `README.md` (entry point with quickstart + queue protocol)
- `CRYPTARITHM_GUESS_LOG.md` (this file)
- Scaffold directories: `cryptag/`, `tests/`, `scripts/`, `data/`, `runs/`, `queue/{pending,approved,done,rejected}/`, `docs/`

**Key decisions captured in spec:**
1. Scope: `cryptarithm_guess` only (164 rows, `category == cryptarithm_guess` in `dataset/train.csv`).
2. Strategy: solver-first (F2 solver is teacher for SFT CoT + verifier for RL).
3. Parallelism: hybrid — parallel CPU sub-agents, queued GPU.
4. Abstention disabled at submission (Kaggle uses plain accuracy with no abstention bonus).
5. Sampling-based Best-of-N disabled (temp=0.0 at submission); inference diversity is prompt-variation only.

**Verification:** None yet (no code committed). Phase 0 sub-agents will commit incrementally.

**Next:** Dispatch Phase 0 sub-agents per spec §4 in parallel (F0+F1 eval baselines, F2 solver, F3 op semantics, F6 splits start in parallel; F4 synth waits on F2; F5 eval waits on F2+F4).
