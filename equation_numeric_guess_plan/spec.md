# Equation Numeric (deduce + guess) Uplift on Nemotron-4B — Design Spec

**Author:** Claude (with Karandeep)
**Date:** 2026-05-15
**Status:** Draft → execution authorized
**Competition deadline:** 2026-06-15 (~4 weeks)

---

## 1. Goal

Build a **menu of validated techniques** that lift `equation_numeric_deduce` + `equation_numeric_guess` accuracy on **Nemotron-3-Nano-4B** (single model, 4B-only research lab). No 30B transfer — the user will manually compose the winning techniques into the final Kaggle submission later.

For every technique we test, we want:

- A measured uplift (Wilson 95 % CI lower bound) over a fixed 4B no-LoRA baseline.
- A per-operator breakdown so we catch "won on average, regressed on hard operators."
- A reproducible artifact (run dir, manifest, eval JSON) so any technique can be re-run cold.

The deliverable is `equation_numeric_guess_plan/runs/09_combine/menu.md` — a catalog ranking each technique by lift + interactions.

**Non-goals:**
- Beating huikang's overall LB number. Only the equation_numeric subset matters here.
- Transferring to Nemotron-3-Nano-30B. Pure 4B.
- Improving other categories (cipher, bit_manipulation, cryptarithm, etc.). Those live in their own plans.
- External API spend. All teacher work is local on the home rig.

---

## 2. What the puzzles look like (grounded in train.csv)

Every prompt opens with `In Alice's Wonderland, a secret set of transformation rules is applied to equations.` followed by 3–4 example equations and a probe line `Now, determine the result for: <probe>`.

### 2.1 Subtype split

| Subtype | train.csv count | Definition |
|---|---|---|
| `equation_numeric_deduce` | 596 | Probe operator appears in ≥1 example |
| `equation_numeric_guess` | 136 | Probe operator never appears in the example block |
| **Total** | **732** | |

### 2.2 Operator alphabet

Observed in train.csv probes/examples (non-exhaustive — Phase 0 will finalise this):

- **Standard-looking but semantically redefined**: `+`, `-`, `*`, `/`
- **Non-standard glyphs**: `{`, `}`, `|`, `\`, `?`, `@`, `!`

Critical: a `+` symbol does **not** mean addition. E.g. `06+67 = 731` (real sum = 73). The model must induce the operator's semantics from the example block, not from the symbol's conventional meaning.

### 2.3 Sample puzzles

**Deduce example (id `026106f5`):**

```
In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
52{43 = 9
31*15 = 46
37{26 = 11
17{92 = 24
Now, determine the result for: 75*97
```
Answer: `631`.

**Guess example (id `065f9dea`):**

```
In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
19}15 = 1464
74!78 = 7874
64!23 = 2364
Now, determine the result for: 43*96
```
Answer: `*53`.

Note the guess answer `*53` — preserves the operator symbol as a literal token. The model must reproduce this convention when it cannot deduce the operator.

### 2.4 Operand format

Two-digit operands, often zero-padded (`06`, `45`). The verifier must handle the zero-padded form.

---

## 3. Dev environment

| Item | Value |
|---|---|
| Dev model | `nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8` |
| Teacher (primary) | `cyankiwi/Qwen3-Next-80B-A3B-Thinking-AWQ-4bit` |
| Teacher (fallback) | `Valdemardi/DeepSeek-R1-Distill-Qwen-32B-AWQ` |
| Hardware | Home server `192.168.1.65`: 3× RTX 5090 (32 GB) + 3× RTX 4090 (24 GB) |
| Access | SSH + tmux from local machine; all GPU work uses tmux skill |
| Package manager | `uv` |
| Inference engine | vLLM (preferred) + HF generate (fallback) |
| LoRA rank | ≤ 32 by default (matches Kaggle submission constraint; we may experiment above) |

---

## 4. Architecture (eqnum/ package)

### 4.1 Components

```
eqnum/
├── grammar.py     # Operator taxonomy (mined + synthetic). Each op = (symbol, fn, family, complexity).
├── solver.py      # Symbolic solver: given examples + operator candidates → unique solution + signature.
├── verifier.py    # Deterministic answer checker (handles zero-padded, quirky-suffix answers).
├── classify.py    # Mines dataset/train.csv → data/train_classified.parquet.
├── synth.py       # Synthetic puzzle generator. Reproducible by seed.
├── teacher.py     # vLLM-driven CoT trace generator with the local teacher model.
├── eval.py        # Eval harness: vLLM or HF backend, n_samples, temperature, deterministic seeds.
└── score.py       # \boxed{} extraction + Wilson 95 % CI scoring.
```

### 4.2 Three eval splits (every variant evaluates on all three)

| Split | Source | Size (target) | Purpose |
|---|---|---|---|
| `eval/holdout_real.csv` | train.csv equation_numeric_*, id-hash held out | 150 (100 deduce + 50 guess) | Primary metric. Real distribution. |
| `eval/synthetic_seen_operator.csv` | synth.py, operators in training mix | 500 | Sanity check for gym fidelity. |
| `eval/synthetic_unseen_operator_family.csv` | synth.py, operator family withheld from training | 500 | OOD-guess rigour test. |

### 4.3 Statistics gate

- **Wilson 95 % CI lower bound** is the comparator. Never compare point estimates.
- A technique "passes" only if `wilson_lower(variant) > wilson_upper(baseline)` on holdout_real **and** doesn't regress more than 2 pp on either synthetic split.
- Per-operator breakdown is mandatory on every eval JSON.

---

## 5. Phase plan

| Phase | What | Wall | Gate |
|---|---|---|---|
| **0. Data grounding** | Mine train.csv → operator taxonomy → grammar.py | 1 day | ≥ 95 % of equation_numeric_* rows classified; ≥ 80 % of deduce rows have a unique solver-signature |
| **1. Gym + Teacher** | Build synth, verifier, solver, teacher, eval. Validate teacher on 100 train.csv puzzles. v1 synth corpus + v1 teacher traces. | 2–3 days | Teacher ≥ 85 % on validation sample; gym round-trip OK |
| **2. Baselines** | 4B no-LoRA across three splits | 1 day | Baseline numbers in `runs/00_baseline/eval.json` |
| **3. Broad axes (parallel)** | 1 exploratory variant per axis 02–08 (axis 01 is Phase 0) | 5–7 days | All exploratory eval.json files exist |
| **4. Kill-or-deepen gate** | Per-axis Wilson CI lift; kill axes that don't clear baseline+2 pp; deepen survivors with 3–5 variants | 1 day decision + 4–6 days deepen | 4–5 surviving axes with ranked variants |
| **5. Combine + report** | Greedy stack-combination of top-2 per surviving axis; produce menu.md | 2–3 days | `runs/09_combine/menu.md` |

Total: ~3.5 weeks, comfortably inside the 2026-06-15 deadline.

---

## 6. Axis catalog

Each axis is independent. Each has a hypothesis, an exploratory variant for Phase 3, and an expanded variant set for Phase 4 (only if it survives the gate).

**Two thresholds to keep separate:**
- **Hypothesis bar** (column "Hypothesis"): what we *aspire* to see if the technique works well. Used to rank survivors, not to kill.
- **Survival threshold** (uniform): Wilson 95 % CI lower bound clears baseline+2 pp on `holdout_real.csv` AND no regression > 2 pp on either synthetic split. Below this → axis is killed at the Phase-4 gate.

| # | Axis | Exploratory variant | Hypothesis (aspirational lift) | Survives Phase-4 gate iff | Phase-4 expanded variants |
|---|---|---|---|---|---|
| 00 | Baseline + forensics | 4B no-LoRA, greedy, T=0 | Establishes floor + per-op breakdown | n/a (always done) | — |
| 01 | Data grounding | Mine train.csv → publish observed taxonomy | Observed distribution differs from research-doc taxonomy | n/a (gates everything else) | — |
| 02 | CoT structure | Deterministic verify-each-example CoT, answer in `\boxed{}` | +15 pp over baseline | meets survival threshold vs baseline | DETERMINISTIC / PROPOSE-VERIFY-REFINE / SYMBOLIC-AIDED / SHORT-COT / LONG-COT / NO-COT |
| 03 | Synthetic data | 5 k synthetic-only SFT, rank 16 | +10 pp over baseline | meets survival threshold vs baseline | 5 k → 20 k → 50 k → 100 k scaling; operator-balanced vs natural; OOD-trigger fraction 0/15/30/50 % |
| 04 | Teacher distill | 2 k Qwen3-Next-80B traces, SFT-on-traces | +5 pp over matched-size synthetic | beats matched-size synthetic (Axis 03 exploratory) by survival threshold | 2 k → 5 k → 10 k traces; rejection-sample on verifier; STaR-style self-correction |
| 05 | Inference-time | Best-of-N=8, vote by `\boxed{}` consensus | +5 pp over greedy on same checkpoint | beats greedy on the *same* base ckpt by survival threshold | N ∈ {4,8,16}; G-NLL pessimistic; rule-extract-then-execute; test-time micro-LoRA |
| 06 | Verifier-tool CoT | Allow `<python>` exec; sandbox returns result | +10 pp deduce, +5 pp guess | meets survival threshold vs no-tool CoT on the same base ckpt | Tool-use frequency sweep; full-trace vs result-only feedback; multi-attempt budget; counterexample feedback |
| 07 | RL / GRPO | GRPO + binary verifier, 200 steps on best SFT | +3 pp over best SFT (low bar) | beats best SFT checkpoint by survival threshold | Set-valued reward (ambiguous); partial-credit (OOD); EEF expert-failure mining; VERL effective-rank bonus |
| 08 | Multi-LoRA / routing | 2 LoRAs (deduce + guess) + regex router | +5 pp over single LoRA | beats single LoRA by survival threshold | Router strategies (regex/classifier/model); adapter fusion; LoRA-MoE at inference |
| 09 | Combine | (Phase 5) Greedy top-2 stack of surviving axes | Each combine step ≥ +1 pp | n/a — Phase 5 final | — |

### 6.1 Non-obvious choices

- **Axis 06 (Verifier-tool) is high priority** even when RL is gated. Python-exec gives the model a deterministic rule checker — the single biggest known lever for arithmetic CoT.
- **Axis 04 (Teacher distill) runs *after* Axis 03's matched-size synthetic** so we measure trace quality vs. plain synthetic CoT, not "SFT vs. no-SFT."
- **No standalone architecture / rank-sweep axis** — rank only matters relative to data volume, so it's a sub-sweep inside Axis 03.
- **Class-imbalance correction**: train.csv has 4.4× more deduce than guess. Synthetic mixes oversample guess so the eval-side weighting matches `holdout_real.csv`.

---

## 7. Sub-agent dispatch model

Phase 3 is the parallelism payoff.

1. **Plan agent per axis** drafts the exploratory experiment and writes `queue/pending/JOB-NNN.md`.
2. **User approves** by moving the file to `queue/approved/` (or rejecting with reason in `queue/rejected/`).
3. **Execution agent per approved job** runs the experiment on the home rig via tmux+ssh, writes outputs to `runs/0X_<axis>/exploratory/`, moves the manifest to `queue/done/`.
4. **Synthesis pass** (one agent, end of Phase 3) reads every `runs/*/exploratory/eval.json`, computes Wilson CI lifts, produces a kill-or-deepen recommendation in `runs/03_synthesis.md`.

GPU allocation: axes that share a base checkpoint (05, 06) cluster on the same GPU sequentially; axes that need their own SFT (02, 03, 04) run on different GPUs concurrently. Rank-16 4B LoRA fits in ~12 GB; we can comfortably run 4–6 SFT jobs in parallel.

---

## 8. Queue / job-manifest format

Mirrors `cipher_plan/queue/`. Each `JOB-NNN.md`:

```yaml
---
id: JOB-NNN
axis: 0X_<axis_name>
variant: <variant_id>
hypothesis: "One-sentence hypothesis."
model: nemotron-3-nano-4B
gpus: "5090:0"            # or "4090:1,5090:2" for multi-GPU
estimated_wall: 4h
training_command: |
  uv run scripts/train_eqnum.py --axis NN --variant VARIANT ...
eval_command: |
  uv run equation_numeric_guess_plan/eqnum/eval.py --adapter <out_dir> --split all
success_criterion: "Wilson CI lower bound > baseline+5pp on holdout_real"
rollback: "rm -rf equation_numeric_guess_plan/runs/0X_<axis>/<variant>/run-<ts>"
---

# Notes
- Why this variant
- Links to prior runs / research
- Expected failure modes
```

When approved: I move the file to `queue/approved/`, dispatch an execution agent, and write the result back into the same file (under `# Result`) when done.

---

## 9. Risks & mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| Synthetic gym doesn't match real test distribution | High | Phase 0 mines real distribution first; per-operator eval breakdown catches drift |
| Qwen3-Next-80B vLLM compatibility issues (hybrid Mamba/MoE) | Medium | DeepSeek-R1-Distill-Qwen-32B AWQ-4bit is a documented fallback; teacher.py is interface-clean and swappable |
| RL / GRPO on 4B doesn't move the needle | Low-expected | Gated behind SFT plateau; kill threshold +3 pp |
| Confidence calibration teaches "always say LOW" | Medium | Symmetric calibration gates: over-hedge ≤ 5 % on deduce, over-confidence ≤ 5 % on guess |
| Two axes interfere on a shared GPU | Medium | Job manifest specifies exact GPU id; no two SFT jobs share a GPU |
| Phased filter prunes a slow-burn winner too early | Medium | Kill criterion is Wilson 95 % CI lower bound, not point estimate |
| `guess` subtype is small (136 rows in train.csv) | Medium | Heavy synthetic oversampling; held-out real eval weights guess proportional to its share |
| Answer-format quirks (`17/`, `*53`) break naive scorer | Medium | Scorer first tries `\boxed{}`, then exact string match against gold, including punctuation/suffix |

---

## 10. Open questions deferred to plan

1. Exact regex set for the operator alphabet (resolved in Phase 0 from train.csv).
2. Operator-family grouping in `grammar.py` (resolved in Phase 0).
3. The "default rule" for the guess subtype when the operator is genuinely novel (resolved in Phase 1 from observed guess answers in train.csv).
4. Per-axis variant ranking inside Phase 4 (depends on Phase 3 signals).

---

## 11. Initial implementation tasks (handed to writing-plans next)

1. `eqnum.score` — `\boxed{}` + raw-string scorer + Wilson CI (TDD).
2. `eqnum.classify` — train.csv prompt regex → DataFrame with op symbols, subtype, k_examples.
3. `eqnum.grammar` — operator taxonomy + lookup helpers (data-driven from Phase 0 output).
4. `eqnum.solver` — given examples + candidate ops → unique solve + signature.
5. `eqnum.verifier` — programmatic answer checker (handles zero-pad, quirky suffix).
6. `eqnum.synth` — synthetic puzzle generator (seedable, operator-quota controllable).
7. `eqnum.teacher` — vLLM-driven CoT generator with Qwen3-Next-80B-A3B-Thinking (+ fallback).
8. `eqnum.eval` — eval harness with vLLM + HF backends, deterministic seeds.
9. `eval/holdout_real.csv`, `synthetic_seen_operator.csv`, `synthetic_unseen_operator_family.csv` — splits.
10. `scripts/run_baseline.sh` — Phase 2 baseline launcher.
11. `axes/00_baseline/JOB-001.md` — first queue manifest, awaiting user approval.

These are sequenced in `plan.md` (produced next by the writing-plans skill).
