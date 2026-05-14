# Equation Numeric Plan — Rolling Experiment Log

Append-only. One entry per experiment. Newest at bottom (chronological), so the historical context reads top-to-bottom.

---

## 2026-05-15 — Initiative kicked off

- Spec drafted and committed: [`spec.md`](spec.md).
- Pattern mirrors `cipher_plan/` and `cryptarithm_plan/`.
- Teacher model decision: Qwen3-Next-80B-A3B-Thinking AWQ-4bit (primary), DeepSeek-R1-Distill-Qwen-32B AWQ-4bit (fallback).
- Plan shape: phased filter (broad in Phase 3, prune in Phase 4, deep on survivors).
- 4B-only research lab. No 30B transfer in scope.

## 2026-05-15 — Phase 0 prep

- train.csv categories confirmed: 596 `equation_numeric_deduce` + 136 `equation_numeric_guess` (732 total).
- Operator alphabet (preliminary, from eyeball): `+ - * / { } | \ ? @ !`. Phase 0 will finalise.
- Surface frame is constant: `In Alice's Wonderland, a secret set of transformation rules is applied to equations.`
- Notable quirk: standard-looking operators (`+`, `-`, `*`, `/`) are semantically redefined (e.g. `06+67 = 731`).
- Guess-answer convention: sometimes preserves the operator symbol in the answer (e.g. `*53`). Verifier must handle.

---

<!-- Future entries appended below. One per experiment: hypothesis, setup, result, conclusion. -->
