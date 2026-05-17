# All-Hard-Categories Uplift — Experiments Log

Append-only. One entry per experiment.

Format: `## EXP-<axis>-<variant> — <one-line title> — <UTC timestamp>`

Entry template:

```markdown
## EXP-A1-50_50 — A1 data ratio 50% real / 50% synth — 2026-05-16T12:34:56Z

- **Hypothesis**: Real puzzles from train.csv help more than synth alone but not 100% real.
- **Job**: JOB-AHC-007 (approved 2026-05-16, ran on 5090:0, wall 3h12m)
- **Adapter**: all_hard_categories_plan/runs/A1_50_50/adapter/
- **Eval**: all_hard_categories_plan/runs/A1_50_50/eval.json
- **Result**: cipher +6.2% / bit_manip +4.8% / eq_num_d +5.1% / eq_num_g +3.4% / crypta_d +5.5% / crypta_g +2.9% — avg +4.65%
- **Gate**: ❌ FAIL synth (+5.1% real avg, +4.65% on weakest synth bin)
- **Decision**: Try A1_70_30 with skewed real-heavy mix; do not promote this variant.
- **Followups**: queue JOB-AHC-008 for A1_70_30
```

---

## EXP-F6-baseline_4b — Nemotron-3-Nano-4B no-LoRA baseline on real + synth holdouts — 2026-05-15T00:22:00Z

- **Hypothesis**: Establishes the AHC accuracy anchor for every Group A-D axis. No training; pure measurement.
- **Job**: JOB-AHC-001 (approved 2026-05-15, ran on 4090:3 with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3`, wall = 918s real + 363s synth = ~21m total). Initial launch picked the wrong physical GPU because vLLM uses `FASTEST_FIRST` ordering by default — fix: set `CUDA_DEVICE_ORDER=PCI_BUS_ID` before `CUDA_VISIBLE_DEVICES`.
- **Engine**: vLLM 0.20.2, model `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, greedy decode, `enable_thinking=True`, `\boxed{}` answer extraction.
- **Eval real**: `all_hard_categories_plan/runs/baseline_4b/eval_real.json` (864 prompts, one per hard category aggregated)
- **Eval synth**: `all_hard_categories_plan/runs/baseline_4b/eval_synth.json` (300 prompts, 50/category)

### Real holdout — overall 6.83% (59/864), Wilson 95% [5.33, 8.71]

| Category | Correct | Total | Accuracy | Wilson 95% |
|---|---:|---:|---:|---|
| cipher | 0 | 200 | **0.00%** | [0.00, 1.88] |
| bit_manipulation | 16 | 200 | 8.00% | [4.98, 12.60] |
| equation_numeric_deduce | 39 | 178 | 21.91% | [16.46, 28.54] |
| equation_numeric_guess | 3 | 40 | 7.50% | [2.58, 19.86] |
| cryptarithm_deduce | 1 | 197 | **0.51%** | [0.09, 2.82] |
| cryptarithm_guess | 0 | 49 | **0.00%** | [0.00, 7.27] |

### Synth holdout — overall 20.67% (62/300), Wilson 95% [16.47, 25.61]

| Category | Correct | Total | Accuracy | Wilson 95% | Real-vs-Synth gap |
|---|---:|---:|---:|---|---|
| cipher | 1 | 50 | 2.00% | [0.35, 10.50] | +2.00pp (both ~zero) |
| bit_manipulation | 15 | 50 | 30.00% | [19.10, 43.75] | **+22.00pp** (synth easier) |
| equation_numeric_deduce | 24 | 50 | 48.00% | [34.80, 61.49] | **+26.09pp** (synth easier) |
| equation_numeric_guess | 3 | 50 | 6.00% | [2.06, 16.22] | -1.50pp (essentially same) |
| cryptarithm_deduce | 12 | 50 | 24.00% | [14.30, 37.41] | **+23.49pp** (synth easier) |
| cryptarithm_guess | 7 | 50 | 14.00% | [6.95, 26.19] | +14.00pp |

### Findings

1. **Cipher is completely broken on real puzzles** (0/200). The 4B base model decodes ZERO real cipher problems. This is the highest-priority lift opportunity — even a small absolute lift moves the needle most.
2. **Cryptarithm is essentially zero on real** (0.51% deduce, 0.00% guess). Same priority as cipher.
3. **Synth-vs-real gap is +22 to +26pp on three categories** (bit_manip, eq_num_d, crypta_d). Our generators are far easier than real puzzles. Risk: axes that train on synth-only and clear the synth gate may not transfer to real. Mitigation: A1 (data-ratio axis) becomes critical; also re-examine generator difficulty distributions.
4. **The two `_guess` variants stand out as different failure modes**: they get a small but non-zero accuracy on both real and synth, and the real-vs-synth gap is small. The default abs-diff fallback is at least sometimes right by chance.
5. **Equation_numeric_deduce is the strongest real category** (21.91%) — likely because some example operators (like `+`, `-`) align with conventional arithmetic the base model already knows.

### Implications for axis design

- **Cipher (0% real)**: needs the most aggressive intervention. Likely candidates: structured CoT template (axis C3), tokenization handling, character-level decoding traces.
- **Cryptarithm (~0% real)**: same — needs structured trace template + bijection inference scaffolding.
- **Synth gap**: A1 (real-data inclusion) and a generator-difficulty rebalance need to land BEFORE Group B/C axes; otherwise we'll be optimising for synth and missing real.
- **Promotion gate is +5pp on each**: means cipher needs to clear ≥5% on real (doable from 0%) and ≥5% on synth (needs +3pp). Cryptarithm similar. The hardest categories have the most room.
- **Easy-anchor mix (axis A4)**: not measured here — I should add a "no regression" cell on the easy categories (gravity / numeral / unit_conversion) to the baseline, OR accept it as a per-axis check.

### Decision

- ✅ Baseline accepted as the anchor for Group A-C axes.
- 🔄 Next: write the Group A-C axis plan (and possibly insert a generator-difficulty rebalance task before A axes).
- ⚠ Open item: the synth gap is large enough that a synth-only axis might over-fit. Recommend the FIRST Group A axis to run is A1 (real-data inclusion ratio) so we can measure transfer before committing more compute to synth-only axes.

---

## EXP-A1-all3 — A1 real-data inclusion ratio (3 variants) — 2026-05-15T08:00:00Z — ❌ ALL FAIL

- **Hypothesis**: Three synth/real mix points (synth_only, 50_50, 30_70) train a multi-task LoRA that lifts hard-category accuracy ≥ +5pp vs F6 baseline on both real and synth holdouts.
- **Jobs**: JOB-AHC-A1-{synth_only, 50_50, 30_70} on GPU 2 + GPU 5 (started 2026-05-15T06:53Z). Trains succeeded; first eval pass died silently due to a vLLM gpu_memory_utilization=0.9 OOM that left no headroom for LoRA + KV-cache under 800-prompt batch on a 24 GiB 4090. **Patch**: `eval.py` now defaults to `gpu_memory_utilization=0.80` (commit 9c1eb12). All 3 evals re-ran successfully on GPU 2 with the patch.
- **Training settings**: rank=32 all-linear α=64, lr=2e-4 cosine, dropout=0.0, weight_decay=0.0, warmup_ratio=0.05, max_grad_norm=1.0, optim=adamw_torch, gradient_checkpointing=True (use_reentrant=False), bf16, max_seq=4096, 2 epochs, bs=2 ga=4. Training format: completion-only collator masking the prompt, assistant text = `\boxed{answer}` (NO CoT in training data).
- **Wall**: ~10 min train per variant (much faster than estimated 1.5h); ~12 min eval per phase; total ~50 min for all 3 variants on the recovery script.

### Results vs F6 baseline (real 6.83%, synth 20.67%)

| variant | real_acc | real_Δ | synth_acc | synth_Δ | gate |
|---|---:|---:|---:|---:|---|
| **A1_synth_only** | 6.02% | -0.81pp | 11.67% | -9.00pp | ❌ FAIL (0 / 0 cats ≥ +5pp) |
| **A1_50_50** | 5.44% | -1.39pp | 16.33% | -4.33pp | ❌ FAIL (0 / 1 cats ≥ +5pp) |
| **A1_30_70** | 5.09% | -1.74pp | 12.67% | -8.00pp | ❌ FAIL (0 / 0 cats ≥ +5pp) |

### Per-category real-holdout regression (highlights)

| Category | Baseline | synth_only | 50_50 | 30_70 |
|---|---:|---:|---:|---:|
| cipher | 0.00% | 0.00% | 0.00% | 0.00% |
| bit_manipulation | 8.00% | **+3.00pp** | **+4.00pp** | **+3.00pp** |
| equation_numeric_deduce | 21.91% | -6.74pp | **-10.11pp** | **-10.11pp** |
| equation_numeric_guess | 7.50% | +0.00pp | -2.50pp | -5.00pp |
| cryptarithm_deduce | 0.51% | -0.51pp | -0.51pp | -0.51pp |
| cryptarithm_guess | 0.00% | 0.00% | 0.00% | 0.00% |

### Output-length collapse (mean chars; smaller = less reasoning)

| Category | Baseline | A1_synth_only | A1_50_50 | A1_30_70 |
|---|---:|---:|---:|---:|
| cipher | 331 | **81** (0.2x) | 112 (0.3x) | 2438 (7.4x) |
| bit_manipulation | 1703 | **43** (0.0x) | 92 (0.1x) | 441 (0.3x) |
| equation_numeric_deduce | 8855 | **33** (0.0x) | 4420 (0.5x) | 5540 (0.6x) |
| equation_numeric_guess | 7512 | **32** (0.0x) | 2834 (0.4x) | 2167 (0.3x) |
| cryptarithm_deduce | 9578 | **22** (0.0x) | 1137 (0.1x) | 2143 (0.2x) |
| cryptarithm_guess | 12364 | **18** (0.0x) | 863 (0.1x) | 3005 (0.2x) |

### Root cause: classic "SFT eats reasoning" failure

Training on bare `prompt → \boxed{answer}` (no CoT in the assistant text) **destroyed the model's reasoning capability**. Three confirming pieces of evidence:

1. **Output length collapsed catastrophically** — A1_synth_only emits 18-43 chars per response (vs baseline 1700-12000). The model learned "skip thinking, emit answer immediately."
2. **The same wrong answers repeat**. Cipher example id `4a30dd44`: baseline emits "the hidden rabbit watches"; A1_50_50 emits THE SAME wrong answer. Training didn't fix the wrong reasoning, it just removed the reasoning.
3. **Strongest baseline category regressed the most**. `equation_numeric_deduce` was the only category baseline could partially solve (21.91%) — because it sometimes computed simple sums correctly via CoT (e.g., `23+49=72 → 31+36=67`). After SFT, the model skips this computation and guesses, dropping to 11.80%. Categories already at zero (cipher, cryptarithm) stayed at zero.

The one category that *improved* slightly on real (bit_manipulation +3-4pp) is the format-most-rigid case: 8-bit binary outputs. The LoRA learned to emit *well-formatted* 8-bit binary, even when wrong, which gives a luck-of-format lift. On synth (richer than real for bit_manip), even this category regressed by 10-14pp.

This is the same regression risk cipher_plan logged in commit 2b00107 ("cipher-SFT regression risk"). The user's existing cipher_plan workflow avoids it by training on **teacher-distilled CoTs** from a stronger model (DeepSeek-R1 / Qwen-32B). My A1 workflow trained on `prompt → answer` only, with no CoT, and got destroyed.

### Decision: A1 axis fails the promotion gate. PIVOT.

- ❌ A1 axis result: ALL THREE VARIANTS FAIL the +5pp/+5pp gate.
- ❌ Drop A2 (per-cat-then-merge), A3 (cold-start size), A4 (easy anchor) — they're variants of the same broken approach. No SFT recipe with `prompt → answer` only will help.
- ❌ Drop Group C (CoT trace shape) — irrelevant if there's no CoT in training data.
- ✅ **Pivot to RAFT-style self-distillation (axis B3)** as the next experiment:
  1. Use the **baseline** Nemotron-3-Nano-4B (which still has its reasoning) to generate K=8-16 samples per puzzle on a large pool (real + synth).
  2. Filter to KEEP only samples where the extracted answer matches gold (use F6 verifiers + answer comparators).
  3. Train SFT on the kept (prompt → full_CoT_response_with_correct_boxed_answer) pairs. Use the same completion-only collator but mask only the prompt (not the CoT).
  4. The model learns to reason AND commit correctly.
- The baseline gets ~7% right on real and ~21% on synth, so K=8 sampling could yield ~50% recovery rate per prompt (some of K=8 samples will hit by chance). Realistic positive yield from 5000 prompts × K=8 = ~3000 (prompt, correct CoT) training rows.
- Stretch: if RAFT plateau-s, surface the teacher-LLM API budget request to the user (DeepSeek-R1 distill, ~$50-200 per the spec).

### Followups

- Document this learning prominently in `docs/superpowers/specs/2026-05-15-all-hard-categories-design.md` "Findings" section so future axes account for the no-CoT trap.
- Write `2026-05-15-all-hard-categories-axes-B-raft.md` plan as the next implementation step.
- Move all 3 A1 manifests `approved/` → `done/` with FAIL gate noted.

---

## EXP-suffix-AB — Inference suffix injection: necessary, not sabotaging — 2026-05-15T15:01:00Z

- **Hypothesis (first-principles audit of A1 failure)**: chat template for Nemotron-3-Nano-4B under `enable_thinking=True + add_generation_prompt=True` ends with `<think>\n`; my `eval.py` then appends `Therefore, the final answer is \boxed{` *inside* the open `<think>` block. Suspected this forced premature commitment and sabotaged the F6 baseline + A1 lift measurements.
- **Test**: 90 prompts (15/category × 6 hard categories) sampled from `holdout_all.parquet`; run baseline 4B (no LoRA) twice on GPU 2 — once with suffix (current protocol), once without. Compare per-category accuracy.
- **Result**:

| mode | overall | bit_manip | cipher | crypta_d | crypta_g | eq_num_d | eq_num_g | mean_chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WITH suffix (F6 protocol) | **10.00%** | 20.0% | 0.0% | 0.0% | 0.0% | **33.3%** | 6.7% | 7319 |
| NO suffix | **0.00%** | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 12882 |
| Δ (no − with) | -10.00pp | -20pp | 0 | 0 | 0 | -33pp | -7pp | +5563 |

- **Conclusion**: the suffix injection is **necessary**, not sabotaging. Without it the model either (a) emits proper reasoning that runs into an infinite verification loop and never closes (cipher case: model began correctly building `ipc → the`, `pdbbcl → hidden`, then descended into `f->a from "alice"? No.` repeated 50+ times until max_tokens=7680 was exhausted with no `\boxed{}`), or (b) emits a correct-magnitude answer but with a format-mismatched prefix (eq_num_d case: model reasoned to `45*32 → \boxed{*13}` but gold was `13`).
- **What this means**:
  - The F6 baseline measurement and the A1 lift calculations are NOT affected by a suffix bug. A1 genuinely failed because no-CoT training destroyed reasoning.
  - The suffix is preventing two distinct failure modes (loops + format drift) at inference time.
  - Any future axis must KEEP the suffix protocol at inference.
- **Side observation**: without the suffix the model TRIES to reason (cipher case shows proper letter-alignment attempts). The capability isn't absent — it's collapsing into self-verification loops. This is consistent with the original baseline forensic finding that cryptarithm outputs hit max_tokens 8.6% of the time on F6.
- **Artifacts**: `all_hard_categories_plan/runs/suffix_ab/{with_suffix.json,no_suffix.json,run.log}`
- **Decision**: Suffix protocol confirmed correct. A1's failure analysis stands. Pivot to B3 self-RAFT remains the right next move; **add stop_strings + lower max_tokens** to the sampler to prevent runaway loops during the RAFT sampling pass.

### Sub-finding: per-category protocol preference (loose-extract re-analysis)

Re-scored both runs with a loose extractor (last `\boxed{...}` OR last line after `</think>`). Per-category preference splits cleanly:

| category | with-suffix loose | no-suffix loose | preferred |
|---|---:|---:|---|
| bit_manipulation | 20.0% | 0.0% | **with-suffix** |
| equation_numeric_deduce | 33.3% | 13.3% | **with-suffix** |
| equation_numeric_guess | 6.7% | 0.0% | **with-suffix** |
| cipher | 0.0% | **6.7%** | **no-suffix** |
| cryptarithm_deduce | 0.0% | 0.0% | either (both fail) |
| cryptarithm_guess | 0.0% | 0.0% | either (both fail) |

Cipher prefers no-suffix because the model genuinely needs thinking budget to build the letter mapping; the suffix's premature commit short-circuits that. The successful no-suffix cipher case (`5923f138`) emitted "teacher chases garden" matching gold. Other no-suffix cipher outputs were CLOSE (1-2 words off): "rabbit discovers the" vs "rabbit discovers garden", "the clever dragon runs" vs "the clever dragon draws", "moses creates puzzle" vs "mouse creates puzzle". The model is *almost* solving cipher when given thinking budget.

**But** Kaggle's inference is fixed (we control only the adapter); we can't switch protocols at test time. Two paths emerge:
1. Accept the with-suffix protocol → self-RAFT helps bit_manip + eq_num_* (medium-baseline cats); cipher/cryptarithm remain at 0% (zero positives to harvest).
2. Bridge the gap with **teacher distillation** on cipher + cryptarithm using one of the strong local models already on the rig: Qwen3-Next-80B-A3B-Thinking-FP8 (in use by eqnum_plan now), Nemotron-Cascade-2-30B-A3B (used by cipher_plan), or DeepSeek-R1-Distill-Qwen-32B-AWQ-4bit (used by eqnum_plan).

Plan: do path 1 first (self-RAFT with current protocol) — fast win for 3 cats. Queue path 2 (teacher for cipher + cryptarithm) as a follow-up once self-RAFT validates the training infrastructure end-to-end.

---

## EXP-B3-all-regression — RAFT B3* root-cause: doom-loop amplification — 2026-05-16T00:00:00Z

- **Hypothesis tested**: B3 RAFT variants (smoke, full, B3b, B3c) should lift accuracy by training on (prompt, full-CoT) pairs where the base model answered correctly on synth data. Instead all regressed vs baseline_v2 (7.06%).
- **Results (real holdout, 864 rows)**:

| exp | overall | no_boxed_rate | avg_len |
|---|---:|---:|---:|
| baseline_v2 (no LoRA, new protocol) | **7.06%** | 67.9% | 11,141 chars |
| B3_raft_smoke (2ep, r=32, max_seq=3072) | 4.05% | 80.2% | 18,726 chars |
| B3_raft_full (2ep, r=32, max_seq=2304) | 3.01% | 37.7% | 8,753 chars |
| B3b_raft_1ep (1ep, r=32, max_seq=2304) | 2.43% | 71.9% | 17,197 chars |

- **Root cause — doom-loop amplification**: All RAFT variants share the same failure mode as the **cipher_plan independently diagnosed**: the bottleneck is not reasoning quality but **commitment failure**.

  Of 864 real holdout rows, **693 (80.2%)** of B3_raft_smoke outputs have no `\boxed{...}` at all. Of the 171 that do commit, precision is 20.5% (vs baseline 22%). RAFT training doesn't improve precision — it only changes the loop/commit ratio. The model is taught to "reason through these puzzles" by imitating the RAFT positive CoT traces, but on hard real problems it loops forever because it cannot find an answer to commit to.

  Confirming evidence:
  1. **Output length explosion**: B3_raft_smoke avg 18,726 chars (vs baseline 11,141 chars). p50 = 20,305 chars; p99 = 37,491 chars.
  2. **No `</think>` in 692/693 no-boxed outputs**: model generates pure open-ended thinking with no termination signal.
  3. **Sample output tail**: `"Maybe output is XOR of input with its reverse, then take bits where result is 1 and rotate right 1 then rotate left 1? Not.\nMaybe..."` — repeating pattern with no boxed answer.

- **B3_raft_full anomaly**: lower no_boxed_rate (37.7%) because max_seq=2304 truncated many training sequences mid-completion → model learned shorter outputs. But precision collapsed (4.8% of committed outputs are correct vs 22% baseline). Shorter ≠ better.

- **Cipher-plan cross-validation**: Cipher plan independently found the same numbers: 78.3% no-boxed at 17,224 chars median, 34.9% precision when boxed. Cipher plan also found that CoT-bearing SFT variants (JOB-003…007) all regressed; only r=4 answer-only SFT (JOB-008) gave lift (+2.5pp, 7.58% vs 5.05%).

- **Decision: RAFT axis is closed.** Self-RAFT from the 4B base model cannot produce improvement because:
  (a) RAFT positives come from easy-synth problems; model can't solve hard real problems → loops.
  (b) Training on "generate long reasoning" amplifies the loop tendency already present in the base model.
  - ❌ Drop B3c_raft_noeq eval (low rank + low lr changes character but not the fundamental loop issue).
  - ✅ **Pivot to D1: minimal-supervision r=4 answer-only SFT** — cipher_plan validated recipe.

---

## EXP-D1-minimal_r4 — Minimal-supervision r=4 answer-only SFT on 3869 real rows — 2026-05-16T00:00:00Z

- **Hypothesis**: LoRA r=4 (vs r=32 in A1) is too small to distort the model's reasoning prior, but large enough to gently bias the model toward emitting `</think>\n\boxed{answer}` earlier. This lifts boxed-commit rate without destroying reasoning (the A1 failure mode) and without teaching the model to loop (the RAFT failure mode).
  - If boxed-commit rate goes from 32% → 50% while holding precision at ~22%, expected overall acc: 50% × 22% = 11% vs current 7%.
- **Training data**: `all_hard_categories_plan/data/splits/train_all_hard.parquet` — 3869 real hard-category rows (1402 bit_manip, 1376 cipher, 462 crypta_d, 418 eq_num_d, 115 crypta_g, 96 eq_num_g). No synth, no CoT traces. Assistant text = `\boxed{answer}` only.
- **Config**: `all_hard_categories_plan/runs/D1_minimal_r4/config.yaml` — r=4, α=8, 2ep, lr=2e-4, max_seq=4096, all-linear targets.
- **Launcher**: `all_hard_categories_plan/scripts/run_d1_minimal_r4.sh`
- **Gate**: ≥ +5pp real overall AND ≥ +5pp synth overall vs baseline_v2 (7.06% real) — OR — no_boxed rate drops below 55% while precision holds ≥20%.
- **Result**: PENDING (run with `CUDA_VISIBLE_DEVICES=4 bash all_hard_categories_plan/scripts/run_d1_minimal_r4.sh`)

---
