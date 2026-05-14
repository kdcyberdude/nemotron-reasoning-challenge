# Bit-Manipulation Initiative — Append-Only Experiment Log

Newest entries on top.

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
