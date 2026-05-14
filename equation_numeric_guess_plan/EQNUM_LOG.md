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

## 2026-05-15 — Phase 0 audit results

**Classifier success:** 732/732 train.csv equation_numeric_* rows parsed cleanly (0 failures). Subtype split holds: 596 deduce + 136 guess. Every guess row's probe operator is unseen in its example block (confirms the structural test matches huikang's classification).

**Probe operator alphabet (26 single-character symbols):**

`-` (121), `+` (116), `*` (102), `/` (24), `$` (23), `"` (22), `!` (22), `[` (22), `@` (20), `^` (20), `` ` `` (19), `}` (19), `:` (19), `{` (19), `%` (17), `?` (16), `]` (15), `<` (15), `&` (15), `#` (14), `)` (14), `>` (13), `\` (13), `(` (13), `'` (12), `|` (7).

**Operator symbols are arbitrary per puzzle, NOT consistent across the dataset.** Per-symbol best-match-rate against any single candidate family caps at ~26 % (`-` → `sub`). Each puzzle defines its operator's meaning via its own example block.

**Per-puzzle family fit (50+ candidate library):** Only **12 / 732 puzzles (1.6 %) are fully explained** by any candidate. Top fitters: `concat` (4), `concat_int` (4), `reverse_concat` (4), `reverse_concat_int` (3), `abs_diff` (2), `mul` (1), `add` (1), `sum_concat` (1), `sub` (1), `pairwise_diff` (1), `signed_diff` (1).

**Implications (strategic update vs. spec.md):**

1. The real puzzle rule space is far richer than enumerable closed forms. Most puzzles use composite, position-aware, or multi-step rules.
2. **Synthetic gym** uses the 12–16 well-defined families to train the *meta-skill* of "induce rule from k examples." It will not match the real rule distribution. That's OK — the meta-skill is what transfers.
3. **Teacher distillation** is now higher-leverage than the spec implied: target **real train.csv puzzles** (rejection-sample on gold answer) to capture rules the synthetic gym cannot pre-bake. Axis 04 (teacher distill) becomes the main bridge between synthetic meta-skill and real-distribution rules.
4. **Eval strategy** unchanged: `holdout_real.csv` is the primary metric — model must transfer meta-skill to real rules.

Audit artifacts committed: `data/train_classified.parquet`, `data/grammar_seed.json`, `data/puzzle_family_audit.json`.

<!-- Future entries appended below. One per experiment: hypothesis, setup, result, conclusion. -->
