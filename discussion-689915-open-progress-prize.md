# Open Progress Prize Publication: SFT to Maximize Minimum Logprob

**Competition:** [NVIDIA Nemotron Model Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge)  
**Source discussion:** [Kaggle discussion #689915](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/689915)  
**Author:** [Tong Hui Kang](https://www.kaggle.com/huikang) (Open Progress Prize winner)  
**Context:** Mid-competition write-up after the April 9, 2026 midpoint cut-off. Some predictions and leaderboard context are dated, but the CoT design, training loop, and adapter-conversion notes remain useful.

---

## At a glance

| Question | Answer |
|---|---|
| Target score | **0.877** (87.7% solve rate on training set) |
| Winning submission score | **0.85** (reported three times; **0.84** five times) |
| Training tokens (winning run) | **27,850,703** |
| Training tokens (total across experiments) | **598,958,637** |
| Spend (approx.) | **$212.48** Tinker credits, **~$60** Modal, **~$10** Kaggle / Colab subscription |
| Stated “secret” | Bit manipulation CoT, **SFT only**, deterministic CoT design, **min logprob** objective, **Tinker** for training |

**Code and dashboards**

- GitHub: [tonghuikang/nemotron](https://github.com/tonghuikang/nemotron)
- Training / trace inspection: [nemotron.huikang.dev](https://nemotron.huikang.dev/)

---

## What the author was betting on

### Core thesis

- Nemotron can act as a **simple computer** after LoRA training.

### Assumptions that held

- **Chain-of-thought (CoT) craft** could beat competitors. The main differentiator was **bit manipulation**, where a bespoke CoT solved many more problems.
- **LoRA fine-tuning** could be done correctly and efficiently. KhoA’s notebook reached [perfect scores](https://www.kaggle.com/code/llkh0a/nemotron-unsloth-sft-training-3-30-2) on `numeral`, `gravity`, and `unit_conversion` while the winning model still sometimes failed those categories.

### Bets against

- **Reinforcement learning** — when the optimal policy for solvable problems is known, the model only needs to follow it token by token.
- **Distilling larger models** — the optimal policy should be generated directly with code.

---

## Chain-of-thought design principles

### Design objectives

| Principle | Rationale |
|---|---|
| **Deterministic** | Leaderboard evaluation uses **temperature 0.0**; training maximizes the **minimum logprob** on chosen traces. |
| **Simple** | Each token should depend on as few sources as possible. Example: decompose division into subtraction and addition; iterate all 77 Wonderland words instead of picking among them. |
| **Coverage** | Rare operations must appear in training. Example: when matching Wonderland words, do not stop at the first match—continue through the full list. |
| **Within length limit** | Full CoT must stay under **7680 tokens** (competition cap). |
| **Tokenization awareness** | Letters and symbols may fuse across tokens; CoT should avoid tokenizer failure modes. |
| **Generalizable** | Train procedures, not answers—except where unavoidable (e.g. Wonderland vocabulary for cipher). Watch for memorization on the training set. |

### Non-goals

- **Diversity** — temperature-zero scoring rewards one correct trace, not varied completions.
- **Conciseness** — length is acceptable; longer CoT costs more to train.
- **Verification** — assume correct generation step by step; no explicit error recovery in the published approach.

CoT should also be **easy to iterate**: track, modify, train, and debug traces quickly.

---

## Solution approach by puzzle category

Categories are ordered by increasing difficulty in the original post.

### Numeral

- **Task:** Roman numeral → integer.
- **Target:** 100% (**1576 / 1576**).
- **Scope:** Training numerals are between **1** and **100**; all numerals enumerated with a step-by-step procedure.
- **Code:** [reasoners/numeral.py](https://github.com/tonghuikang/nemotron/blob/master/reasoners/numeral.py)  
- **Example trace:** [synthetic.html?problem=1deaf759](https://nemotron.huikang.dev/synthetic.html?problem=1deaf759)

### Unit conversion and gravity

- **Task:** Infer a scalar and apply multiplication/division to the question input.
- **Target:** 100% on unit conversion (**1594 / 1594**) and gravity (**1597 / 1597**).
- **Method:** Multiplication and division split into multiple steps to reduce arithmetic errors in training.
- **Code:** [unit_conversion.py](https://github.com/tonghuikang/nemotron/blob/master/reasoners/unit_conversion.py), [gravity.py](https://github.com/tonghuikang/nemotron/blob/master/reasoners/gravity.py)  
- **Examples:** [unit 0047365c](https://nemotron.huikang.dev/synthetic.html?problem=0047365c), [gravity 0040ff76](https://nemotron.huikang.dev/synthetic.html?problem=0040ff76)

### Cipher

- **Task:** Decrypt a substitution cipher from Wonderland-themed example sentences.
- **Target:** 100% (**1576 / 1576**).
- **Procedure:** (1) compute current character mapping, (2) collate unmapped characters, (3) assign unmapped characters.
- **Code:** [reasoners/cipher.py](https://github.com/tonghuikang/nemotron/blob/master/reasoners/cipher.py)  
- **Example:** [017a161b](https://nemotron.huikang.dev/synthetic.html?problem=017a161b)
- **Note:** Nemotron is weak at [spelling](https://nemotron.huikang.dev/training.html?logpath=04-10-04-33&category=spelling); strong spelling performance is treated as a medal baseline.

### Bit manipulation

- **Task:** Discover per-bit transformation rules from 8-bit binary input–output examples.
- **Target:** **85.1%** (**1364 / 1602**).
- **Deep dive:** [Discussion #690307](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/690307)

### Equation (numeric)

- **Task:** Infer the operator mapping two operands to a result (e.g. `64-65 = 201`).
- **Target:** **76.6%** (**561 / 732**).
- **Operand/result transforms** for `(AB, CD) → XY`:
  - Reversed operands and result: `(BA, DC) → YX`
  - Reversed operands only: `(BA, DC) → XY`
  - Reversed result only: `(AB, CD) → YX`
  - No transform: `(AB, CD) → XY`
- **Operators:** 32 total; match a popular set of **8** before a rarer set of **24**.
- **Code:** [reasoners/equation_numeric.py](https://github.com/tonghuikang/nemotron/blob/master/reasoners/equation_numeric.py)  
- **Example:** [04322d27](https://nemotron.huikang.dev/synthetic.html?problem=04322d27)
- **Heuristic:** Operators [not found](https://nemotron.huikang.dev/synthetic.html?logpath=04-10-04-33&category=equation_numeric_guess) in examples are assumed to be **absolute difference** (+**0.2%** target solve rate: 21 / 9500).

### Cryptarithm

- Related to [verbal arithmetic](https://en.wikipedia.org/wiki/Verbal_arithmetic). Full operator decoding (multiply, divide, absolute difference) was not turned into a working CoT.
- **Reduced task:** Detect **concatenation** vs **reverse concatenation**; if the operator is [not found](https://nemotron.huikang.dev/synthetic.html?logpath=04-10-04-33&category=cryptarithm_guess), assume concatenation (+**0.6%**: (54 + 11) / 9500).
- **Code:** [reasoners/cryptarithm.py](https://github.com/tonghuikang/nemotron/blob/master/reasoners/cryptarithm.py)  
- **Example:** [2c017f70](https://nemotron.huikang.dev/synthetic.html?problem=2c017f70)
- **Targets:** **7.9%** overall (**65 / 823**) — **8.2%** on `cryptarithm_deduce` (54 / 659), **6.7%** on `cryptarithm_guess` (11 / 164).
- **Note:** Weak at [splitting](https://nemotron.huikang.dev/training.html?logpath=04-10-04-33&category=splitting) and [concatenation](https://nemotron.huikang.dev/training.html?logpath=04-10-04-33&category=concatenation).

### Target solve rate (training set)

```
================================================================
Category                      Found  Total   Accuracy     Avg ms
----------------------------------------------------------------
bit_manipulation               1364   1602      85.1%        0.8
cipher                         1576   1576     100.0%        0.1
cryptarithm_deduce               54    659       8.2%        0.0
cryptarithm_guess                11    164       6.7%        0.0
equation_numeric_deduce         540    596      90.6%        0.6
equation_numeric_guess           21    136      15.4%        0.6
gravity                        1597   1597     100.0%        0.1
numeral                        1576   1576     100.0%        0.0
unit_conversion                1594   1594     100.0%        0.1
----------------------------------------------------------------
TOTAL                          8333   9500      87.7%        0.2
================================================================
```

If CoT and training align, the author expected **87–88%** on the leaderboard; the reported public result was **~85%**. Higher scores likely need new programmatic insights, not only better SFT.

---

## Training

### Platform

Winning runs used [Tinker](https://tinker-docs.thinkingmachines.ai/tinker/models/). Tinker adapters are **not** directly submission-compatible.

### Tinker vs submission format

| Area | Tinker | Submission |
|---|---|---|
| Key prefix | `model` | `backbone` |
| MoE experts | Fused `experts.w1`, `experts.w2` | Per-expert `experts.{i}.up_proj`, `experts.{i}.down_proj` |
| Mamba layers | Separate `gate_proj` and `x_proj` | Single `in_proj` |
| `lm_head` | LoRA trained | Not in reference adapter |

### Required conversions

1. **Unfuse** `experts.w1` / `experts.w2` into per-expert `up_proj` / `down_proj` by broadcasting shared LoRA across **128** experts.
2. **SVD** to merge `gate_proj` + `x_proj` → `in_proj` (rank **64** → **32**).
3. **Rename** prefix `base_model.model.model` → `base_model.model.backbone`.
4. **Keep** LoRA on `lm_head`.

SVD is **lossy** (~**75%** singular mass retained), causing **training–serving misalignment**:

- Failure to emit `\boxed{...}`
- Degenerate repetition
- Template drift (missing words)

### Remedies mentioned (not all applied to the winning submission)

| Approach | Outcome noted |
|---|---|
| Train rank **16** on Tinker, losslessly upscale to rank **32** | Scored [0.82](https://www.kaggle.com/code/huikang/tinker-submission-notebook/output?scriptVersionId=310271979); still made low-level mistakes absent in training. |
| End-to-end finetuning (own stack) | ~[0.81](https://nemotron.huikang.dev/metrics.html?logpath=04-06-00-22); **~50 s/step** vs **~8 s/step** on Tinker—similar cost, slower iteration. |
| Post-finetune to recover SVD loss | Not tried; refit tokens whose loss rose after SVD. |

**Tinker cost for winning run (author reply):** 27,850,703 tokens × **$0.40** ≈ **$11.14** for that submission alone.

---

## End-to-end iteration loop

1. **Edit trace generators** — CoT code with AI assistance; inspect outputs, reject hacky implementations. Entry: [reasoning.py](https://github.com/tonghuikang/nemotron/blob/master/reasoning.py).
2. **Regenerate traces** — Diff outputs before/after edits.
3. **SFT on Tinker** — [train_sft.py](https://github.com/tonghuikang/nemotron/blob/master/train_sft.py) (paid step).
4. **Inspect min logprob** — [metrics for 04-08-16-14](https://nemotron.huikang.dev/metrics.html?logpath=04-08-16-14); traces with min logprob **< 0.69** risk wrong tokens at inference.
5. **Inspect high-loss tokens** — e.g. [training view](https://nemotron.huikang.dev/training.html?logpath=04-08-16-14&problem=eda9e743); logprob **> 0.69** on hard tokens signals CoT fixes.
6. **Upload adapter** — [upload_adapter.py](https://github.com/tonghuikang/nemotron/blob/master/upload_adapter.py).
7. **Kaggle conversion + eval** — [tinker-submission-notebook](https://www.kaggle.com/code/huikang/tinker-submission-notebook); surfaces train/serve gaps on “easy” problems.
8. **Submit** for public leaderboard score.

Winning metrics: [04-08-16-14](https://nemotron.huikang.dev/metrics?logpath=04-08-16-14).

---

## Performance (version v20)

Computed similarly to the [adapter validation notebook](https://www.kaggle.com/code/huikang/adapter-validation-notebook).

| Metric | v20 | Target |
|---|---|---|
| Training tokens | 27,850,703 | — |
| Training metrics | [04-08-16-14](https://nemotron.huikang.dev/metrics.html?logpath=04-08-16-14) | — |
| Total solve rate (train) | **87.8%** (8340) | **87.7%** (8333 / 9500) |
| Leaderboard | 0.85 ×3, 0.84 ×5 | — |
| numeral | 100.0% (1576) | 100.0% (1576 / 1576) |
| unit_conversion | 99.7% (1590) | 100.0% (1594 / 1594) |
| gravity | 99.6% (1591) | 100.0% (1597 / 1597) |
| cipher | 99.3% (1565) | 100.0% (1576 / 1576) |
| bit_manipulation | 87.2% (1397) | 85.1% (1364 / 1602) |
| equation_numeric_deduce | 90.8% (541) | 90.6% (540 / 596) |
| equation_numeric_guess | 16.2% (22) | 15.4% (21 / 136) |
| cryptarithm_deduce | 7.1% (47) | 8.2% (54 / 659) |
| cryptarithm_guess | 6.7% (11) | 6.7% (11 / 164) |

**Caveats**

- Metrics are on **training data**, so solve rates can exceed leaderboard results.
- `cryptarithm_deduce` / `cryptarithm_guess` metrics are **misleading** after multi-epoch training: min logprob → 0 via memorization.

---

## Reflections

### Context

Time invested heavily from **March 31** (leave in Singapore); AIMO 3 did not validate at small scale, so effort shifted to Nemotron.

### Strengths

- **Competitive programming / LeetCode** — especially bit manipulation CoT; “complexity reduction” mattered more than half the gap vs [KhoA’s notebook](https://www.kaggle.com/code/llkh0a/nemotron-unsloth-sft-training-3-30-2).
- **Data-level debugging** — category loss, per-token loss, and **min logprob**, not only scalar curves.
- **Scope discipline** — skipped distillation and RL when optimal policies were known.
- **Personal finetuning dashboard** — built for fast inspection ([nemotron.huikang.dev](https://nemotron.huikang.dev/)).
- **Tinker** — ~**20 min** vs ~**4 h** per training iteration; also studied [compute/memory requirements](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/687961).
- **Local dev** — notebooks written locally, linted and typechecked before Kaggle upload.

### Gaps

- **Validation notebook** — easy-task failures (e.g. `numeral`) without calibrated frequency estimates.
- **Held-out validation** — procedural generators could reserve clean validation from generated problems.
- **AI on failure analysis** — manual search for very negative logprobs; should be scripted for CoT iteration.

---

## Suggested improvements toward 0.877

1. **Fix training–serving misalignment** — lossy SVD; post-finetune until easy tasks hit 100% at inference.
2. **Train on tokens, not text** — emit token IDs directly; render text only for sanity checks (reduces concatenation-style failures).
3. **Character / symbol handling** — base Nemotron still tokenizes poorly at submission time.
4. **Scale with synthetic problems** — on-demand problem generators plus a clean validation split.

---

## Competition predictions (from original post)

- **0.877** as a medal baseline; end-to-end training within Kaggle’s **30 h/week** notebook allowance is plausible; shared notebooks expected.
- **Bit manipulation** ceiling needs denser bit representations (e.g. base-64 tokens) for long ops like `(ROT(2) XOR NOT SHL(3)) OR SHR(1)` within the token budget.
- **Cryptarithm** needs **guessing** in the loop—not only deterministic CoT with min-logprob everywhere.
- **Problem taxonomy** — clarify which equation/cryptarithm instances are unsolvable without hurting solvable ones.

---

## Repository and reproduction notes

From discussion comments (author + community):

**Runnable after repo update**

```bash
uv run python3 reasoning.py
uv run python3 augmentation.py
uv run python3 corpus.py
```

**With environment and API keys**

```bash
uv run python3 train_sft.py
uv run modal run upload_adapter.py
```

**Release vs winning submission**

- Winning run included **rebalanced** data so traces with persistently low min logprob got extra training passes.
- **No synthetic problems** in the winning submission; synthetic tooling left in the repo to document spelling, concatenation, and splitting weaknesses.

Early clones missed modules (`trainer`, `loss_config`, `lr_schedule`, `train_common`); the author pointed to the commands above after updating the repo.

---

## Selected discussion threads

### Temperature in the metric notebook

A comment noted `temperature: float = 1.0` in the [competition metric notebook](https://www.kaggle.com/code/metric/nvidia-nemotron-metric). The author clarified defaults are overridden in practice — see [discussion #687798](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/687798#3436298). CoT design still assumes **temperature 0.0** at leaderboard scoring.

### Community replication (Ali, ~0.86)

A participant reported **0.74** on Tinker with **64K** rows and no CoT traces, then **0.86** twice and multiple **0.85** scores after hooking in this CoT/data. **0.86** was described as a bottleneck without cryptarithm progress; adapter conversion tweaks slightly beat the published SVD path.

### Author on 0.87 without cryptarithm breakthrough

The author argued **0.87** is achievable without solving cryptarithm fully; bit-manipulation CoT is hard for models (e.g. whitespace vs `y` for match position) — see [example trace](https://nemotron.huikang.dev/training.html?logpath=04-10-04-33&problem=76ab0575).

### Overfitting vs programmatic solvers (Murugesan N.)

Question: SFT on programmatic CoT with matching train/test distribution — overfitting vs needing Nemotron inference? The post’s intent is **procedure learning** under adapter constraints and hidden test shift; the author’s gap analysis (SVD, easy-task regressions) is the counterpoint to “same score ⇒ pure memorization.”

---

## Related links

| Resource | URL |
|---|---|
| Original discussion | https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/689915 |
| Bit manipulation follow-up | https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/690307 |
| Compute / memory thread | https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/687961 |
| Tinker submission notebook | https://www.kaggle.com/code/huikang/tinker-submission-notebook |
| Adapter validation notebook | https://www.kaggle.com/code/huikang/adapter-validation-notebook |
| KhoA Unsloth SFT (comparison) | https://www.kaggle.com/code/llkh0a/nemotron-unsloth-sft-training-3-30-2 |

---

*Archived from the Kaggle discussion for offline reading. Verify competition rules, metric defaults, and leaderboard state against current Kaggle pages before relying on predictions or spend figures.*
