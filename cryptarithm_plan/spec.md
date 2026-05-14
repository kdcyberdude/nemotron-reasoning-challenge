# Cryptarithm Uplift on Nemotron — Design Spec

**Author:** Claude (with Karandeep)
**Date:** 2026-05-15
**Status:** Draft → execution authorized
**Competition deadline:** 2026-06-15 (~4 weeks)

---

## 1. Goal

Push the held-out accuracy of `cryptarithm_deduce` + `cryptarithm_guess` puzzles **toward 95–100%** for the NVIDIA Nemotron Model Reasoning Challenge. The submission target is NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 with a LoRA adapter of rank ≤ 32. All development happens on **NVIDIA-Nemotron-3-Nano-4B** (same family) at the home rig (3× RTX 5090 32 GB + 3× RTX 4090 24 GB at `192.168.1.65`); the winning stack is then transferred cold to the 30B model for the final submission.

**Non-goals for this spec:**
- Improving non-cryptarithm categories (numeral, gravity, unit_conversion, cipher, bit_manipulation, equation_numeric). Those are already at ≥85% LB under huikang's published recipe and out of scope here.
- Beating huikang's overall 0.85 LB — our goal is the cryptarithm sub-bucket specifically. We assume his pipeline covers the rest.
- Producing a Kaggle submission directly from 4B (4B is dev only).

## 2. Why cryptarithm is hard

A cryptarithm puzzle in this dataset is a **digit-substituted numeric equation with a hidden operator**, e.g.:

```
`!*[{ = '"[
\'*'> = ![@
\'-!` = \\
`!*\& = '@'{
Now, determine the result for: [[-!'
```

Two unknowns simultaneously: the digit↔symbol mapping AND the operator. The query in `cryptarithm_guess` uses an operator that **never appears in the examples**, forcing default-rule / OOD behavior.

Huikang (Open Progress Prize winner) explicitly conceded:

> "Cryptarithm — Related to verbal arithmetic. Full operator decoding (multiply, divide, absolute difference) was not turned into a working CoT."

So cryptarithm is the unsolved frontier of this competition. Train set has ~918 `rule_unknown` cryptarithms out of 9500 puzzles (per `train_categories.csv`). The space is small enough to be tractable but large enough that pure pattern-matching fails — we need genuine rule induction.

## 3. Dev environment

| Item | Value |
|---|---|
| Dev model | NVIDIA-Nemotron-3-Nano-4B (same tokenizer + arch family as 30B) |
| Target model | NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 |
| Hardware | Home server `192.168.1.65`: 3× RTX 5090 (32 GB) + 3× RTX 4090 (24 GB) |
| Access | SSH + tmux from local machine; all GPU work uses tmux skill |
| Package manager | `uv` per global skill preference |
| Inference engine | vLLM (Kaggle scoring) + HF generate (dev) |
| LoRA cap | rank ≤ 32 on 30B (submission constraint); 4B can experiment with higher ranks |
| Existing infra | `scripts/nemotron_sft_multigpu_balanced.py` (30B), winning HPs in `docs/SFT_HP_SEARCH_FINAL_RECOMMENDATION.md` |

## 4. Eval & data foundation (Phase 1)

This phase is the gate. No axis experiment dispatches until these artifacts exist and are committed.

### 4.1 Symbolic solver — `cryptarithm_plan/crypta/crypta_solver.py`

Z3-backed (with a Python-eval fast path for known operators). Given a list of example `(lhs, rhs)` pairs and a query LHS:

1. Enumerate the operator grammar (configurable, default: `[+, -, *, //, %, abs_diff, concat, reverse_concat, digit_xor, digit_or, digit_and, reverse_result]`).
2. For each candidate operator, solve for digit↔symbol mapping that satisfies **all** examples. Use Z3 finite-domain solver over the digit domain `{0..9}`.
3. If exactly one (operator, mapping) pair satisfies all examples → return `(answer_on_query, rule_signature, n_consistent=1, subtype='deduce')`.
4. If >1 → return `(None, signatures[], n_consistent=N, subtype='ambiguous')`.
5. If 0 and the query operator is novel → fall back to a default rule (configurable, e.g. `abs_diff`) and return `(answer_under_default, rule_signature='UNKNOWN_OPERATOR_default_abs_diff', subtype='guess')`.

Smoke test: ≥95% of huikang-classified `rule_found` cryptarithm puzzles in `train.csv` get a unique solve, ground-truth-matching.

### 4.2 Classifier — `cryptarithm_plan/crypta/crypta_classify.py`

Walks `dataset/train.csv`, filters cryptarithm puzzles via prompt regex, runs the solver, emits `cryptarithm_plan/data/crypta_train_classified.parquet`:

| Column | Type | Notes |
|---|---|---|
| id | str | from train.csv |
| prompt | str | from train.csv |
| answer | str | from train.csv |
| rule_signature | str | canonical e.g. `digit_xor+digit_sub_mod10` |
| n_consistent_rules | int | 0 / 1 / >1 |
| subtype | str | `deduce` / `guess` / `ambiguous` / `unsolvable` |
| query_operator | str | the operator symbol(s) in the query line |
| example_operators | str | comma-separated operators seen in examples |
| difficulty_tier | str | `easy` / `medium` / `hard` based on solver time + rule complexity |

This becomes the single source of truth for all splits.

### 4.3 Eval harness — `cryptarithm_plan/crypta/crypta_eval.py`

```
crypta_eval.py --model <hf_id_or_path> --adapter <path|none> --split <test|holdin|all> \
               --backend <vllm|hf> --n_samples <int> --temperature 0.0 --max_tokens 7680 \
               --out cryptarithm_plan/runs/<exp-id>/eval.json
```

Output JSON shape:

```json
{
  "exp_id": "S03",
  "split": "test",
  "n_total": 184,
  "overall_acc": 0.421,
  "per_rule_family_acc": {"digit_xor": 0.50, "abs_diff": 0.33, ...},
  "subtype_acc": {"deduce": 0.55, "guess": 0.18},
  "cot_length_distribution": {"p50": 412, "p95": 1804, "max": 4310},
  "hallucinated_op_rate": 0.04,
  "format_compliance_rate": 0.97,
  "samples": [{"id": "...", "predicted": "...", "gold": "...", "correct": true, "cot_len": 412}, ...]
}
```

Grader exactly mirrors Kaggle: prefer `\boxed{}` content, fall back to numeric heuristics, then last numeric value. Compare via exact string OR numeric tolerance (the competition's two valid match modes).

### 4.4 Rule-family holdout split — `cryptarithm_plan/crypta/crypta_splits.py`

1. Group puzzles by `rule_signature`.
2. Reserve **30% of distinct rule signatures** for `holdout_unseen_family`.
3. Within remaining 70%, do an 80/20 random split per signature into `train` / `holdout_seen_family_random`.
4. Within both holdouts, mark the `guess` subtype rows as a `holdout_guess` stratum (overlapping).

Splits are deterministic (seeded). Committed as `cryptarithm_plan/data/crypta_splits.json` (id lists per split, not the full prompts).

### 4.5 Synthetic puzzle generator — `cryptarithm_plan/crypta/crypta_synth.py`

Following the Reasoning-Gym pattern (per `docs/Cryptarithm_deduce_research.md` §1.1 and §4):

```
crypta_synth.py --n <count> --difficulty <easy|mixed|hard> --operator_quota '{"concat":0.20,...}' \
                --seed <int> --out cryptarithm_plan/data/synth_v<N>.jsonl
```

Each generated row:
- Sample operator from grammar weighted by quota
- Sample digit-symbol map (bijection from a small symbol pool to digits 0–9)
- Sample 4–8 example equations + 1 query equation
- Run solver to confirm uniqueness; reject if `n_consistent_rules != 1`
- Record difficulty (operator complexity, equation length, number of distinct symbols)

Output JSONL: `{id, prompt, answer, rule_signature, difficulty, ...metadata}`.

## 5. Axis catalog

Each row is one experiment with a clear hypothesis and pass criterion. Axes are independent; experiments within an axis are typically sequential.

### Baselines (B)

| ID | Hypothesis | Pass criterion |
|---|---|---|
| B1 | 4B no-LoRA cryptarithm test-split accuracy is < 0.05 | Just produce a number. Establishes floor. |
| B2 | 30B no-LoRA test-split accuracy is < 0.10 | Sanity check for 4B↔30B correlation. Run once. |

### SFT / CoT axis (S)

> **Note on "huikang style":** huikang's CoT *design principles* (deterministic / simple / coverage / within-length / tokenization-aware) — NOT his cryptarithm reasoner, which he explicitly conceded didn't work. We apply the principles to a new cryptarithm-specific CoT.

| ID | Hypothesis | Comparison |
|---|---|---|
| S1 | Answer-only SFT lifts +5pp over B1 | vs B1 |
| S2 | Deterministic verify-each-example CoT (huikang principles) lifts +20pp over S1 | vs S1 |
| S3 | IDEA-style propose→verify→refine CoT lifts +5pp over S2 | vs S2 |
| S4 | Symbolic-aided SymbCoT (Z3 reasoning in trace) lifts +5pp over best of S2/S3 | vs winner of S2/S3 |
| S5 | STaR rationalized CoT (rejection-sample teacher traces) lifts +5pp over best so far | vs winner |
| S6 | Constrained-vocabulary CoT (operator names in system prompt) reduces hallucinated-op rate by 50%, no accuracy regression | accuracy ≥ prev, halluc rate ↓50% |
| S7 | 4B HP mini-sweep (LR ∈ {1e-4, 2e-4, 5e-4} × rank ∈ {8, 16, 32}) finds a per-CoT optimum | best config wins ≥+2pp |

### Data mixture axis (D)

| ID | Hypothesis | Comparison |
|---|---|---|
| D1 | 5k synthetic-only SFT lifts +10pp over B1 | vs B1 |
| D2 | 50k synthetic-only SFT lifts +5pp over D1 (with diminishing returns expected) | vs D1 |
| D3 | Synthetic + train.csv mix (50/50) lifts +5pp over D2 | vs D2 |
| D4 | SEC bandit curriculum lifts +3pp over D3 with fewer steps | vs D3 |
| D5 | Operator-quota enforcement (≤25% concat) closes accuracy gap on rare operators by ≥20pp | per-op family delta |
| D6 | OOD-trigger fraction at 15% lifts `guess` subtype accuracy +10pp without regressing `deduce` | guess ↑, deduce ≥ |
| D7 | Augmentation (variable k examples + symbol shuffle) lifts +3pp on holdout_unseen_family | vs no-aug |

### RL/RLVR axis (R) — gated on SFT plateau

Only triggered when the SFT axis stops producing >+0.5pp lifts.

| ID | Hypothesis | Comparison |
|---|---|---|
| R1 | GRPO with binary verifier lifts +5pp over best SFT | vs best SFT |
| R2 | Force-mixed OOD groups (each group ≥1 OOD prompt) lifts guess subtype +5pp | vs R1 |
| R3 | Confidence-channel FISCORE asymmetric reward improves abstention F1 by ≥10% | abstention F1 |
| R4 | History-aware difficulty weighting (per-puzzle rolling solve rate) lifts +2pp | vs R1 |

### Inference-time axis (I)

| ID | Hypothesis | Comparison |
|---|---|---|
| I1 | Best-of-N (N=16) lifts +5pp over greedy | vs greedy |
| I2 | G-NLL pessimistic scoring lifts +3pp over majority vote | vs I1 |
| I3 | REPL-tool-assisted reasoning lifts +10pp on `deduce` (model calls solver) | vs greedy |
| I4 | Test-time adaptation (per-puzzle 5-step micro-LoRA) lifts +10pp | vs greedy |
| I5 | Contrastive search decoding lifts +2pp over greedy | vs greedy |
| I6 | Disagreement-based abstention reduces wrong-confident-answer rate by 30% | wrong-confident rate |

### Architectural axis (A)

| ID | Hypothesis | Comparison |
|---|---|---|
| A1 | LoRA rank sweep on 4B (4/8/16/32) finds the smallest rank within 2pp of r=32 | rank for ≥0.98×max |
| A2 | Target-module sweep finds the smallest module set within 2pp of all-linear | smallest module set |
| A3 | Multi-LoRA routing (deduce specialist + guess specialist + small router) lifts +5pp over single LoRA | vs single |
| A4 | Adapter fusion + rank compression preserves accuracy within 1pp at lower rank | accuracy retention |

### Combine + transfer (C)

| ID | Hypothesis | Comparison |
|---|---|---|
| C1 | Greedy combination of top-2 from each axis lifts ≥+5pp over best single-axis stack | vs best |
| C2 | Apply winning stack to 30B with re-tuned HPs, accuracy ≥ 4B accuracy | 30B acc ≥ 4B acc |
| C3 | Final 30B eval on full cryptarithm holdout — primary deliverable | report only |

## 6. Process

### 6.1 Rolling experiments log

`cryptarithm_plan/CRYPTARITHM_LOG.md` is append-only. One entry per experiment:

```markdown
## EXP-S03 — IDEA-style propose-verify-refine CoT — 2026-05-18 14:32 UTC

**Hypothesis:** PVR CoT lifts cryptarithm deduce by +5pp over S02.

**Setup:**
- Model: nvidia/Nemotron-3-Nano-4B
- LoRA: r=16 α=32 dropout=0.0, target_modules=all-linear
- Optimizer: AdamW-fp32, lr=2e-4 cosine, warmup=2%, wd=0.0
- Steps: 800, batch=4 (grad-accum 4 × bs=1)
- Data: 12k synthetic v2 (operator-balanced) + 800 train.csv held-in

**GPU:** 3×5090 sequential, 4h 12m wall-clock.

**Result:**
- holdout_unseen_family accuracy: 0.42 (vs S02 0.37, +5pp)
- holdout_seen_family_random: 0.71
- guess subtype: 0.18 (no change vs S02)
- CoT p95 length: 1840 tokens (under 7680 cap)
- Hallucinated-op rate: 0.06

**Decision:** Carry to combination. Tentative — S04 might invalidate.

**Artifacts:** cryptarithm_plan/runs/exp-s03/{adapter, config.json, train.log, metrics.csv, eval.json}

**Next:** Combine with S06 constrained vocab → exp-s03+s06.
```

### 6.2 Parallel dispatch

Within a phase, independent experiments are dispatched as concurrent sub-agents using the built-in `Agent` tool. Each sub-agent:
- Receives a self-contained prompt with the experiment's hypothesis, setup, dataset, success criterion, GPU budget
- Executes the experiment (writes code, runs training, runs eval)
- Appends a log entry
- Saves artifacts to `cryptarithm_plan/runs/<exp-id>/`
- Returns a one-paragraph summary

I (the orchestrator) read the summary, decide whether to dispatch combination experiments next.

### 6.3 Autonomous GPU usage

Per Karandeep's authorization (2026-05-15), no per-job approval gate. Conditions for proactive user notification:
- A job exceeds 8 GPU-hours
- A failure mode appears that I haven't seen documented (in this spec, the research docs, or prior runs)
- The rolling-log decision says "kill axis" or "needs user input"
- Hardware crash / OOM that I can't auto-recover from

Otherwise: log, continue.

## 7. Success metric & stop conditions

**Primary metric:** cryptarithm `holdout_unseen_family` accuracy on 4B, greedy decoding (temp 0.0), Kaggle-style `\boxed{}` extraction.

**Secondary metrics:**
- `holdout_guess` accuracy
- per-rule-family accuracy breakdown
- CoT length distribution (must stay under 7680 token cap)
- hallucinated-operator rate
- format compliance rate

**Stop conditions (project level):**
1. `holdout_unseen_family` ≥ 0.95 on 4B → declare success, transfer to 30B
2. All 7 axes exhausted with marginal lift < +0.5pp → declare diminishing returns, report current best
3. Wall-clock approaches competition deadline (2026-06-15) with diminishing returns → freeze, transfer best-so-far to 30B
4. Explicit user "stop"

**Stop conditions (per-axis):**
- Three consecutive experiments produce < +0.5pp lift → axis closed
- An experiment regresses by > -3pp vs prior best → investigate before continuing
- Hallucinated-op rate climbs > 0.20 → mandatory S6 constrained-vocab follow-up

## 8. 4B → 30B transfer

After C1 declares a winning 4B stack:

1. **Rank ≤32 re-validation on 4B** — Submission cap is r=32. If 4B winner used r=64 or 128 (allowed during exploration), re-run with r=32 to confirm accuracy holds. If it drops > 3pp, the winning recipe doesn't transfer cleanly.
2. **30B reproduction** — Apply the recipe to 30B using `scripts/nemotron_sft_multigpu_balanced.py` and the winning HP-search config (`docs/SFT_HP_SEARCH_FINAL_RECOMMENDATION.md`) as the starting point. Expect 4B accuracy as the floor.
3. **30B eval** — Run `crypta_eval.py` with `--backend vllm` on 30B + adapter. Inference parameters match Kaggle: temp 0.0, top_p 1.0, max_tokens 7680, max_model_len 8192.
4. **Debug if regress** — Top-3 known regression causes: tokenizer drift, prompt template drift, LoRA target-module mismatch. Check each before retraining.
5. **Adapter packaging** — Match the `submission.zip` contract (`adapter_config.json` + `adapter_model.safetensors` at zip root). Validate via `adapter-validation-notebook.ipynb` equivalent locally.

## 9. Risks & known failure modes

| Risk | Manifestation | Mitigation |
|---|---|---|
| 4B↔30B transfer breaks | Winning recipe regresses on 30B | B2 baseline gives early signal; re-run early not late |
| Rule-family memorization | High holdout_seen acc, low holdout_unseen acc | Always report unseen-family acc as primary, not random-split acc |
| Hallucinated operators in CoT | Model invents "modulo", "XOR" not in grammar | S6 constrained vocab + rejection sampling at training time |
| Reward hacking under RL | Plateau ~60-70% with nonsense rules | Binary 0/1 verifier only; no partial credit |
| GRPO signal collapse | Group reward variance → 0 | R4 history-aware difficulty + force-mixed groups (R2) |
| CoT exceeds 7680 cap at inference | Truncated mid-trace, no `\boxed{}` | Hard cap during training; reject training samples > 6500 tokens |
| OOM during 4B SFT | Sequence too long for given LoRA + batch | Existing infra already handles this via CCE + GC=hf |
| Synthetic data doesn't match train.csv style | Good synth acc, low train.csv-eval acc | D3 mix; report both holdouts |
| 30B HP doesn't match 4B winning HP | Different optimal LR/rank | Re-run a small HP sub-sweep on 30B before final |

## 10. Open questions deferred for execution

- Exact size of `holdout_unseen_family` test set after classification — set in Phase 1
- Operator grammar — initial 12-operator set above; may expand if classifier finds train.csv puzzles outside it
- Whether to include `huikang-upstream` reasoner code as a teacher for STaR — likely yes, decide in S5
- Whether 4B fits multi-LoRA routing in one GPU (yes per back-of-envelope, confirm in A3)

## 11. Glossary

- **Cryptarithm deduce:** All query operators appeared in the example equations. Pure rule induction.
- **Cryptarithm guess:** Query operator was NOT in the examples. OOD / default-rule territory.
- **Rule signature:** Canonical string identifying the (operator, transform) tuple, e.g. `digit_xor+result_reverse`.
- **Holdout-unseen-family:** Test puzzles whose rule_signature was held out from training. Measures true generalization.
- **CoT:** Chain-of-thought reasoning trace emitted before `\boxed{}`.
- **CCE:** Cut Cross Entropy — the fused lm_head + cross-entropy used in the existing SFT infra for memory savings.
- **RLVR:** Reinforcement Learning with Verifiable Rewards — RL where reward comes from a deterministic checker (here, the cryptarithm solver), not a learned reward model.
- **GRPO:** Group Relative Policy Optimization — DeepSeek-R1's RL algorithm using group-relative advantage estimates.
- **STaR:** Self-Taught Reasoner — iterative bootstrapping by training on rationales the model itself generates and the verifier confirms.
- **FISCORE:** Confidence-aware reward where the model emits "sure"/"unsure" tokens scored against actual correctness.
- **SEC:** Self-Evolving Curriculum — multi-armed bandit over difficulty tiers, using policy-gradient advantage as the reward proxy.
