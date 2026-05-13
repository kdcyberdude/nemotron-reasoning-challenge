# Hard puzzle categories (Nemotron train set)

These are the six families where **base** Nemotron often scores low. Names match the repo (`train_categories.csv`).

---

## Cipher

**What it is:** Decode Wonderland text. You see ciphertext → plaintext pairs and must decrypt a new line.

**What you see:** Word puzzles with fake “Alice” wording; the rule is a substitution cipher (letters map to letters).

**Why it is hard:** Many letter mappings; long phrases; the model must track mappings without mixing words. Tokenizer can split words oddly.

**Intuition:** Like cracking a simple code from examples—each new word tests whether you remembered earlier mappings.

---

## Equation numeric (deduce)

**What it is:** Digit equations with a hidden operator pattern (not normal math). Examples look like `64-65 = 201`; you infer the rule and apply it to a new pair.

**What you see:** Two-digit numbers, odd symbols (`/`, `)`, `'`, etc.), results that are not ordinary sums.

**Why it is hard:** Many possible transforms (reverse digits, concat, mix operators). You must fit **all** examples before answering.

**Intuition:** “Fake calculator” — the minus sign might not mean subtract; the whole string is a pattern puzzle.

---

## Equation numeric (guess)

**Same setup as deduce**, but the **question uses an operator that never appeared** in the examples. You must guess a default rule (often something like absolute difference in write-ups).

**Why it is harder:** Less evidence; easy to pick the wrong default.

**Intuition:** Same fake calculator, but the last line has a new button you never saw in the tutorial.

---

## Bit manipulation

**What it is:** 8-bit binary strings in, 8-bit out. A hidden combo of shifts, XOR, NOT, rotate, etc.

**What you see:** Lines like `01010001 -> 11011101` and a final input to transform.

**Why it is hard:** Huge rule space; must reason per bit; traces get long; easy to slip one bit.

**Intuition:** A tiny assembly program applied to each byte—one wrong gate and the whole byte is wrong.

---

## Cryptarithm (deduce)

**What it is:** Like equation numeric, but with **symbols and punctuation** instead of digits. Still “equation-shaped” lines.

**What you see:** Short strings like `` `!*[{ = '"[` `` and a query such as `[[-!'`.

**Why it is hard:** Rules are opaque (concat vs real ops, symbol maps). Few human-readable anchors.

**Intuition:** Equation numeric’s evil cousin—same “infer a rule” idea, but the alphabet is noise symbols.

---

## Cryptarithm (guess)

**Same as cryptarithm deduce**, but the **query operator did not appear** in the examples—so the solver must assume something (often concatenation).

**Why it is hardest:** Weakest signal; many wrong stories still look consistent.

**Intuition:** Deduce, but the last line uses a symbol you never saw—pure guess risk.

---

## Rough base-model picture (train set, latest run)

These numbers are **before** LoRA fine-tuning—same Nemotron base used in `generation.jsonl` in the Progress Prize repo. They are **not** adapter scores.


| Category                | About how often latest answer was correct |
| ----------------------- | ----------------------------------------- |
| numeral                 | very high                                 |
| unit / gravity          | decent                                    |
| cipher                  | medium                                    |
| equation numeric deduce | medium–low                                |
| bit manipulation        | low                                       |
| equation numeric guess  | very low                                  |
| cryptarithm deduce      | almost never                              |
| cryptarithm guess       | almost never                              |


Use them only to see **where the base model struggles**, not as your training target quality bar.

---

## Perplexity prompts (one per category)

Paste each block into Perplexity as a single query. Ask it to **cite arXiv papers with links** and to separate **practical ideas** vs **theory**.

---

### Cipher (substitution / word-level decryption)

```
I am training a small LM on substitution-cipher puzzles: many ciphertext→plaintext word examples, then decrypt a new line. The model struggles with long mappings and tokenizer splits.

Please find and summarize:
1) Data & synthetic data: how to generate diverse ciphers, curriculum, dedup, and train/eval splits without leakage.
2) Supervised fine-tuning: LoRA/SFT on long CoT traces; tokenization-aware training; best practices from recent LLM reasoning papers.
3) Reinforcement learning: reward design when only final string is scored; RLHF vs outcome-only RL; credit assignment for long chains.
4) RL environments: existing RL gyms or env patterns for ciphers / ARC-style symbolic tasks; how people wrap LLMs as policies (OpenAI Gym, PettingZoo, custom step APIs).
5) Papers: list 8–12 relevant arXiv papers (last ~5 years) with one-line takeaway each—cipher reasoning, neuro-symbolic, program synthesis from I/O, or general “LLM + RL for reasoning.”

End with a short “recommended stack” for a weekend experiment vs a serious competition run.
```

---

### Equation numeric (deduce)

```
I am training a LM on “fake calculator” puzzles: several digit equations with a hidden operator/transform (e.g. concat, digit reverse, weird ops), then apply the inferred rule to a held-out equation. All operators in the query appeared in the examples (deduce setting).

Please find and summarize:
1) Synthetic data: how to sample rule families, balance difficulty, and verify consistency with a program checker before training.
2) SFT / LoRA: training on chain-of-thought that mirrors a solver; min-logprob or hard-example mining; avoiding memorization of train IDs.
3) RL: sparse rewards from exact match; process supervision vs outcome; GRPO / PPO / DPO-style setups used for math or code.
4) RL gym ideas: env that returns +1 only on exact answer vs shaped rewards for partial rule match; tool-use (Python exec) as action space.
5) arXiv: 8–12 papers on symbolic regression from examples, program induction, ARC-AGI, equation understanding, or RL for LLM reasoning—with links.

Prioritize methods that work at small scale (single GPU, LoRA rank ≤32).
```

---

### Equation numeric (guess)

```
Same puzzle family as “equation numeric deduce,” but the test equation can use an operator symbol that never appeared in the few-shot examples—so the model must use a default or meta-rule (e.g. fallback operator).

Please find and summarize:
1) Data: how to label or generate “guess” vs “deduce” splits; teaching calibrated uncertainty vs always guessing one default.
2) SFT: teaching explicit “if unseen op, assume X” in CoT; risks of wrong inductive bias.
3) RL: rewards when multiple hypotheses fit training examples; exploration vs exploitation; rejection sampling from a verifier.
4) Environments: multi-step “propose rule → verify on examples → answer” gym; optional Python tool step.
5) arXiv papers on few-shot rule learning with ambiguity, OOD generalization for LLMs, and RL with verifiers—8–12 with links.

Focus on methods that handle missing information, not only in-distribution pattern match.
```

---

### Bit manipulation (8-bit I/O rules)

```
I am training a LM on 8-bit binary input→output puzzles where the hidden rule is a composition of bitwise ops (shift, rotate, XOR, AND, OR, NOT, etc.). Reasoning traces are long and easy to get one bit wrong.

Please find and summarize:
1) Synthetic data: enumerating or sampling operator DAGs; canonicalization; difficulty tiers; verifying traces with a reference implementation.
2) SFT: long CoT for bit-wise simulation; curriculum from shallow to deep circuits; token budget tricks.
3) RL: reward for exact 8-bit string; intermediate rewards for per-bit correctness (risk of hackable shaping); RL with code execution as verifier.
4) RL gym: env state = (examples, query); action = final bitstring or structured “gate trace”; any public benchmarks similar to ARC / algorithmic reasoning gyms if they exist.
5) arXiv: 8–12 papers on circuit learning, boolean formula from examples, neuro-symbolic bit ops, LLM + RL for algorithmic tasks—with links.

Call out anything specific to Nemotron-scale models (30B class) and LoRA limits.
```

---

### Cryptarithm (deduce)

```
I am training a LM on short symbolic “equations”: five-character style lines with punctuation (not normal decimal math). Several I/O pairs define a hidden rule; the model must generalize and output a short symbolic answer.

Please find and summarize:
1) Synthetic data: generating solvable symbolic systems; using a solver to filter; balancing concat-only vs richer operators.
2) SFT: CoT that stays on distribution; avoiding hallucinated operators; length limits.
3) RL: verifier-based RL when a Python checker exists; partial credit pitfalls.
4) RL gym: episode = parse examples → emit answer; optional REPL tool; logging for debugging.
5) arXiv: papers on cryptarithms, verbal arithmetic, program synthesis from string I/O, ARC, “reasoning gym” LLM benchmarks—8–12 with links.

Emphasize small-data regimes (~few thousand puzzles) and overfitting risks.
```

---

### Cryptarithm (guess)

```
Same symbolic equation family as cryptarithm deduce, but the query can use an operator or pattern not seen in the demonstrations—strong OOD / default-rule behavior.

Please find and summarize:
1) Data: how to teach safe fallbacks without wrecking deduce cases; mixture-of-experts or gated heads at inference (if any literature).
2) SFT vs RL: when SFT plateaus and RL with verifiers helps; pessimistic / conservative decoding.
3) RL environments that expose “unknown operator” as part of obs; meta-learning references.
4) arXiv: OOD generalization for LLMs, RL with incomplete specs, option models—8–12 papers with links.

Keep suggestions actionable for a Kaggle-style competition (frozen base, LoRA adapter).
```

---

### Cross-category “one shot” (optional)

```
I have six LLM puzzle types: (1) word substitution ciphers, (2–3) digit equation rule inference with/without unseen operators, (4) 8-bit bitwise rule inference, (5–6) symbolic equation variants with/without unseen operators. I can generate gold answers and optional Python verifiers per task.

Give one unified reading list and method map:
- Column A: best SFT / LoRA / curriculum practices shared across tasks.
- Column B: best synthetic data + verification pipelines.
- Column C: RL (PPO, GRPO, DPO, outcome RLHF) and when each is worth the complexity.
- Column D: RL gym or env libraries used in recent LLM+RL papers (2023–2026).
- List 15–20 arXiv papers total (dedupe across categories) with links and “applies to which column.”

Assume 30B-class causal LM, LoRA rank ≤32, exact-match scoring, greedy eval at test time.
```

---

