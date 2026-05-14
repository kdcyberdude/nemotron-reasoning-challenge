# Bit-Manipulation Initiative — Append-Only Experiment Log

Newest entries on top.

---

## 2026-05-15 — Foundation landed; baseline JOB-001 queued; byte-DAG mismatch with real distribution

- **Author**: kd + Claude (session 1)
- **What landed**:
  - Phase 0 foundation modules (operators, dag, verifier, solver, synth, trace ×5, splits, eval, prompt, classify_failures, inference) — **102 tests passing**.
  - Eval splits: `held_out_real.csv` (178), `failures_eval.csv` (196), `regression_slice.csv` (200), `synthetic_eval.csv` (500 with ground-truth DAGs).
  - Inference wrapper with self-consistency (`--n-samples N --vote majority`).
  - JOB-001 manifest (4B raw baseline on held-out + synth) queued in `queue/pending/`.
- **Pivot**: per user direction this initiative is **4B-only** — no 30B work, no JOB-002/003 measuring an existing 4B "huikang adapter" (none exists). The 87.77 % external number stays as a reference we aim to beat on 4B.
- **Discovery — real-puzzle distribution does NOT match our byte-DAG vocab**: started two CPU background jobs (depth-6 solver on the 196 failures and on the 178 held-out). Early progress was 0/20 and 1/10 — the natural rule space uses **per-bit-recipe families** (XOR/AND/OR/AND-NOT/XOR-NOT/OR-NOT, with strided primary/secondary source-bit indexing) per huikang's `reasoners/bit_manipulation.py`. My byte-DAG sampler can express these but only at depth 10+, beyond my solver budget.
  - Implication: synth corpora generated from my byte-DAG sampler will look *unnatural* to the model relative to the real puzzles, so SFT on this alone will under-perform.
  - Two clean fixes (decision pending user): (A) port huikang's `reasoning_bit_manipulation(problem)` to generate CoT traces for our 1,602 real puzzles directly; (B) add a per-bit-recipe primitive to `bitman/synth.py` so we can generate matching-distribution synthetic puzzles. Both can co-exist; (A) is faster, (B) is more flexible (lets us generate failure-pattern-matched data, axis 3.4).
- **State**: solver bg jobs killed (wasting CPU on the wrong abstraction). `axes/00_foundation/` is otherwise complete on the CPU side; JOB-001 awaits approval to measure the GPU baseline.
- **Next** (pending user input on (A) vs (B) vs both): execute the chosen approach for axis 3 (synthetic data) and axis 4 (SFT data prep); keep my byte-DAG solver only for axis 7 (training-time oracle on *my-style* synthetic puzzles, as a separate L1-L2 grounding corpus).

---

## 2026-05-15 — Initiative kicked off

- **Author**: kd + Claude (this session)
- **What landed**:
  - Directory scaffold `bit_manipulation_plan/` mirroring `cipher_plan/`.
  - Spec `bit_manipulation_plan/spec.md`.
  - README tracker.
  - Queue template (`queue/pending/JOB-TEMPLATE.md`).
  - `conftest.py` for pytest.
- **Baseline confirmed**: 30B-A3B + huikang `reasoning.py` = 87.77 % (1,406 / 1,602) across bit_manipulation in train corpus.
- **Target**: ≥ 95 % held-out Wilson CI lower bound on 4B (T2 stretch). T3 ceiling 98 %.
- **Constraint**: Pure-LM submission. Hybrid solver is training-time-only.
- **Next**: writing-plans skill to draft `plan.md`, then axis 0 foundation execution.
