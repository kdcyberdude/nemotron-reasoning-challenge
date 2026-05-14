# Bit-Manipulation Sub-Score Improvement — Design Spec

**Status**: Active (kicked off 2026-05-15).
**Scope**: bit_manipulation category only on the NVIDIA Nemotron-3-Nano Reasoning Challenge.
**Proxy model**: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (all experiments).
**Final 30B training**: NOT in scope. User trains 30B independently on cloud using the validated 4B recipe.
**Submission constraint**: Pure LM only — no Python solver, no external tool at Kaggle inference time.
**Baseline (today)**: 30B-A3B + huikang `reasoning.py` recipe scores **87.77 %** (1,406 / 1,602) on bit_manipulation across train.csv.

---

## 1. Goal

Discover the best 4B-validated recipe (data + training + inference) that pushes Nemotron-3-Nano-4B on bit_manipulation from its (currently unmeasured) raw baseline to **≥95 % Wilson-CI-lower-bound** on a frozen held-out split — in a form that ports cleanly to a 30B cloud training run.

### Success tiers (Wilson 95 % CI lower bound on held-out)

| Tier | Threshold | Meaning |
|------|-----------|---------|
| T1 (gate) | > 87.77 % | 4B alone beats the 30B+huikang ceiling. Proves training matters more than scale here. |
| T2 (stretch) | ≥ 95 % | Shipping-worthy recipe. |
| T3 (ceiling) | ≥ 98 % | 4B alone is submission-viable. |

### What "done" looks like

1. A documented final recipe (data corpus + prompt + LoRA hyperparameters + training schedule + optional GRPO step).
2. A trained 4B LoRA adapter that hits ≥ T2 on held-out.
3. An ablation table showing which axes contributed what marginal pp.
4. A clean `plan.md` task graph the user can hand off to a 30B cloud run.

---

## 2. Scope

### In scope

- bit_manipulation category exclusively (1,602 labeled examples in train corpus).
- Synthetic data generation from a deterministic Python reference verifier.
- SFT and (optionally) RL/GRPO on the 4B model on the home GPU rig (3× RTX 5090 + 3× RTX 4090, 192.168.1.65).
- Inference-time tricks compatible with pure-LM submission (self-consistency, prompt engineering, Nemotron thinking-budget tuning).
- Failure analysis of the 196 misses already collected.
- Teacher-traced CoTs via Claude sub-agents (Haiku → Sonnet escalation) for hard cases.

### Out of scope

- Other categories (numeral, gravity, unit_conversion, cipher, equation_numeric_deduce — owned by their own `*_plan/` directories or already solved).
- 30B fine-tuning (user-managed on cloud).
- Inference-time Python helpers / symbolic solvers in the final Kaggle submission (rules: pure LM only).
- Architecture changes to Nemotron itself.

### Explicit non-goals

- Maximizing benchmark scores outside bit_manipulation.
- Building a generic algorithmic-reasoning system.
- Generalizing beyond 8-bit input/output puzzles.

---

## 3. Problem analysis

Each bit_manipulation puzzle in the corpus has:
- A fixed prompt asserting "a secret bit manipulation rule transforms 8-bit binary numbers using operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions".
- 5–8 demonstration input/output pairs, both 8-bit binary strings.
- 1 query input → expected 8-bit binary output (exact-match).

### Why this is hard for a 30B model (and harder for 4B)

- The hidden rule is a small **operator DAG** (depth 1–8) over a fixed operator library.
- The model must (a) hypothesize a candidate rule, (b) mentally simulate it on each demo to confirm, (c) apply to the query.
- Step (b) is bit-level mental arithmetic — LMs are well-documented to be brittle at this without explicit CoT.
- The 4B model has weaker register-keeping than 30B; without a structured CoT it conflates bit positions.

### Why this is tractable

- The input space is **256 points exactly** (8-bit). Any candidate rule can be verified by truth-table enumeration in microseconds.
- The operator library is small (~10 ops). Operator DAGs up to depth K ≈ 6 are enumerable in seconds.
- Failures are already collected (196 known wrong cases). Failure-mode clustering is high-leverage.
- The competition's huikang baseline + our 30B already hit 87.77 % — there's headroom but the recipe space is mostly known.

### Key insight (drives axis 7)

A brute-force operator-DAG solver can recover the ground-truth rule for any synthetic puzzle, **and for most real puzzles** (depth ≤ 6 covers the vast majority). We use this solver as a training-time oracle to:
1. Generate gold-standard CoT traces for SFT.
2. Provide process rewards during GRPO.
3. Estimate a hard ceiling: "what fraction of held-out is even reachable by depth-K search?" If 99 % is reachable, then the model's job is to imitate the search procedure.

The solver itself never appears in the final submission.

---

## 4. Architecture / Directory layout

```
bit_manipulation_plan/
├── README.md                  Initiative tracker (axis status table)
├── spec.md                    This document
├── plan.md                    TDD task breakdown (written next via writing-plans skill)
├── BITMAN_LOG.md              Append-only experiment log
├── conftest.py                sys.path injection so `bit_manipulation_plan.*` resolves under pytest
├── bitman/                    Python package (TDD-developed; tests block dependent axes)
│   ├── __init__.py
│   ├── operators.py           8-bit op library: shl, shr, rol, ror, xor, and_, or_, not_, maj, choose, mask
│   ├── dag.py                 DAG types, sampler (Erdos-Rényi DAG + layered), canonicalizer, truth-table hash
│   ├── solver.py              Brute-force operator-DAG search up to depth K (axis 7 training-time oracle)
│   ├── verifier.py            Execute DAG on 8-bit inputs; binary exact-match reward fn
│   ├── synth.py               Synthetic puzzle generator (L1–L4 tiers)
│   ├── trace.py               CoT trace formatter — multiple format variants for axis 2
│   ├── classify_failures.py   Cluster the 196 misses by failure mode
│   ├── eval.py                Eval harness (HF + vLLM + Mock backends, mirroring cipher_plan/eval pattern)
│   └── teacher.py             Claude-Haiku/Sonnet sub-agent wrapper for teacher CoT generation
├── tests/                     Unit + integration tests, one file per bitman/ module
├── data/
│   ├── raw/                   Synced from home server: full train.csv + failed_predictions filtered to bit_manipulation
│   ├── splits/                held_out_real.parquet, dev.parquet, train_real.parquet (hash-split by id)
│   ├── synth/                 Generated synthetic puzzles by tier (parquet)
│   └── failure_clusters.json  Output of classify_failures.py
├── axes/
│   ├── 00_foundation/         baseline + failures + oracle solver setup
│   ├── 01_inference_time/     self-consistency, prompt eng, thinking-budget
│   ├── 02_cot_format/         structured gate-trace variants
│   ├── 03_synthetic_data/     L1–L4 data generation + failure-pattern-matched
│   ├── 04_sft/                curriculum SFT, STaR rationalization
│   ├── 05_lora_hp/            rank + module-target ablations
│   ├── 06_rl_grpo/            GRPO variants with verifier rewards
│   ├── 07_hybrid_teacher/     symbolic solver as training oracle (NOT inference)
│   └── 08_combinations/       portfolio fusion + final recipe
├── eval/
│   ├── held_out_real.csv      ~200 problems from train corpus by id-hash (frozen)
│   ├── synthetic_eval.csv     ~500 problems across L1–L4 tiers, with ground-truth DAGs
│   ├── failures_eval.csv      The 196 misses (filtered to bit_manipulation), as a separate slice
│   ├── regression_slice.csv   ~200 randomly sampled from the 1,406 currently-correct; recipes must not regress these
│   ├── score.py               Wilson CI scorer + \boxed{} extraction (reused from cipher_plan)
│   └── results/               Per-job JSON outputs
├── inference/
│   └── run_inference.py       vLLM wrapper (Kaggle-equivalent params; LoRA-aware)
├── queue/
│   ├── pending/               Awaiting user approval
│   ├── approved/              Approved & running or queued
│   ├── rejected/              With reason
│   └── done/                  Completed (result filled in)
└── scripts/                   Adapters around shared /scripts/ trainers
```

### Reused from cipher_plan / shared scripts

- `cipher_plan/eval/score.py` — Wilson CI scorer (will be imported, not duplicated).
- `/scripts/nemotron_sft_notebook_multigpu.py` — Multi-GPU SFT trainer.
- `/scripts/nemotron_sft_zero3.py` — DeepSpeed ZeRO-3 trainer.
- `/scripts/sft_30b_single_4090.py` — Single-GPU 30B SFT (for reference, not used; we're 4B-only).
- `/scripts/run_sft_3x5090.sh`, `/scripts/run_sft_all6.sh` — Multi-GPU launchers.
- `cipher_plan/inference/run_inference.py` — vLLM wrapper (we adapt: same Kaggle params, swap eval set).
- HP recommendation: `r=64, α=128, lr=5e-4, const, max_seq=16k, gradient_checkpointing=on` (from `docs/SFT_HP_SEARCH_FINAL_RECOMMENDATION.md`).

---

## 5. Axis catalog

Each axis is a self-contained experiment family. Each **variant** within an axis is a queued job (or batch of jobs) with a single hypothesis tested against the held-out + failures eval. Variants that don't beat the baseline's upper bound get archived in `done/` with the negative result; only winners promote into axis 8.

### Axis 0 — Foundation (blocks everything)

| Variant | Hypothesis | GPU? | Sub-agent OK? |
|---------|-----------|------|---------------|
| 0.1 Sync data from home server | Pull full train.csv (9,500 rows) + failed_predictions.jsonl, filter to bit_manipulation. | No | Yes |
| 0.2 Build Python reference verifier (TDD) | 10 operators + DAG executor + truth-table hash. Tests verify against the 1,406 known-correct examples. | No | Yes |
| 0.3 Build held-out split + synthetic eval bins | 200 held_out_real by id-hash; 500 synthetic across L1–L4. | No | Yes |
| 0.4 Failure analysis (CPU) | Cluster the 196 misses by: operator-type signature, depth, # demos, presence of NOT, etc. | No | Yes |
| 0.5 Solver-vs-failures audit | For each of the 196, run solver up to depth 6. How many are actually reachable? Sets ceiling. | No | Yes |
| 0.6 4B raw baseline inference | Measure 4B with no recipe — single GPU, ~30 min. | Yes (1×4090) | No (queue job) |
| 0.7 4B + huikang reasoning.py | Same model, huikang's reasoning function. Confirms huikang lifts 4B (or doesn't). | Yes (1×4090) | No (queue job) |
| 0.8 30B + huikang local reproduction | Sanity that local eval matches 87.77 % within seed variance. | Yes (3×4090 home-inference) | No (queue job) |

**Gate**: axes 1–8 cannot start until 0.1–0.5 are done (CPU work, sub-agents). Axis 0 GPU jobs (0.6–0.8) run in parallel with 1.x and 2.x once approved.

### Axis 1 — Inference-time techniques (no training)

All variants tested against the same held-out + failures, using the 4B model only.

| Variant | Hypothesis |
|---------|-----------|
| 1.1 Self-consistency vote | Sample N at T=0.7, majority vote. Sweep N ∈ {8, 16, 32}. |
| 1.2 Best-of-N + verifier (DIAGNOSTIC ONLY — not in final submission) | Model proposes K candidate rules with reasoning, Python verifies which satisfy all demos; returns first match. Measures the *ceiling* if verification were allowed at submission time. |
| 1.3 Prompt engineering sweep | V1 vanilla CoT; V2 step-by-step per-demo; V3 huikang's exact prompt; V4 "hypothesize → verify → apply". |
| 1.4 Nemotron thinking-budget sweep | Reasoning ON, sweep budget ∈ {256, 1024, 4096, 8192}. Find sweet spot per L tier. |
| 1.5 Demo-augmentation suffix | Append "Verify your rule against every demo before answering." Test prompt-suffix sensitivity. |

**Success criterion**: Wilson lower bound improvement of ≥ +2 pp over 4B+huikang baseline.

### Axis 2 — Structured CoT format (small-scale SFT)

Each variant trains a tiny rank-16 LoRA on ~200 synthetic L1–L2 examples for 1 epoch (~30 min) to test format effectiveness. Cheap and fast.

| Variant | Hypothesis |
|---------|-----------|
| 2.1 Step-labeled gates | `Step 1: w1 = input AND 0xF0 => 0b10110000 (0xB0)` — research-doc format. |
| 2.2 Truth-table-first | Tabulate all demos, then deduce rule. |
| 2.3 Demo-by-demo verification | After each step, verify against demo[0], demo[1], ... |
| 2.4 Hex + binary dual everywhere | Force both representations to prevent bit-counting errors. |
| 2.5 Pseudo-Python expression | Write the rule as a Python expression in the trace. |

**Success criterion**: format must beat the others on held_out_real at the same compute budget.

### Axis 3 — Synthetic data generation (CPU, depends on 0.2 verifier)

| Variant | Hypothesis |
|---------|-----------|
| 3.1 L1 exhaustive | All single-op DAGs (~50 puzzles after dedup). |
| 3.2 L2–L3 sampled | ~2,000 puzzles, dedup by truth-table hash. |
| 3.3 L4+ deep | ~500 puzzles with operator variety, length 7+. |
| 3.4 Failure-pattern-matched | From axis 0.4 clusters, generate ~200 puzzles per failure mode. |
| 3.5 Teacher-traced CoTs | For hard cases (≥L3) — dispatch Claude-Haiku sub-agent to generate CoT given (demos, query, ground-truth rule). Escalate to Sonnet on Haiku failure. Budget cap: $20 total. |

**Success criterion**: data is valid (verifier passes all generated examples) and diverse (no >1 % truth-table collision).

### Axis 4 — SFT (GPU-bound, queue + approval)

| Variant | Hypothesis |
|---------|-----------|
| 4.1 L1+L2 proof-of-life | Rank 16, 1 epoch, ~30 min — does any SFT signal lift held-out? |
| 4.2 Curriculum SFT | L1 → L2 → L3 → L4, rank 64. Multi-phase. |
| 4.3 STaR on the 196 failures | Model proposes traces, verifier filters valid ones, retrain. Iterative (2–3 rounds). |
| 4.4 STaR + teacher fallback | Where STaR can't produce a valid trace within K attempts, Claude rationalizes. |
| 4.5 Best-format-SFT | Use winning axis-2 format + winning axis-3 data + winning axis-5 LoRA hp. |

**Success criterion**: ≥ +3 pp over 4B raw on held_out_real; no regression on the 1,406 currently-correct slice.

### Axis 5 — LoRA hyperparameters (sub-sweeps within axis 4 setup)

| Variant | Hypothesis |
|---------|-----------|
| 5.1 r=16/α=32 | Smallest viable adapter. |
| 5.2 r=32/α=64 | Medium. |
| 5.3 r=64/α=128 | HP-search recommendation; default for axis 4. |
| 5.4 r=128/α=256 | Deeper; may overfit. |
| 5.5 Module target ablation | All 6 vs attention-only vs fc1-only vs Mamba-in_proj-out_proj-only. |

**Success criterion**: identify the rank/module combo that maximizes held-out per minute of training.

### Axis 6 — RL / GRPO (GPU-heavy, on top of best SFT)

| Variant | Hypothesis |
|---------|-----------|
| 6.1 GRPO binary exact-match | Cleanest reward signal. No shaping. |
| 6.2 GRPO + wire-state PRM | Python verifier parses model's trace, rewards each intermediate-wire-correct step. Mitigates against bit-counting shortcuts. |
| 6.3 GRPO + DLER length penalty | Prevents reasoning length runaway under shaped rewards. |
| 6.4 GRPO + teacher-distilled value baseline | Claude-Haiku likelihood as the value baseline. (Stretch; gated on 6.1 working.) |

**Success criterion**: ≥ +2 pp over the best axis-4 SFT recipe on held_out_real.

### Axis 7 — Hybrid teacher / training oracle (CPU, NOT inference)

This axis is a **support axis** — its output feeds axes 3, 4, 6. It never appears in submission.

| Variant | Hypothesis |
|---------|-----------|
| 7.1 Brute-force operator-DAG solver, depth ≤ 6 | Build it. TDD. Verify it can recover all 1,406 currently-correct ground-truth rules. |
| 7.2 Solver-traced CoTs | For each solved puzzle, emit a step-by-step trace explaining the solver's discovery process — gold-standard SFT data. |
| 7.3 Solver-ceiling estimate | What % of held_out_real does depth-6 solve? That's our oracle ceiling. |
| 7.4 Solver-as-judge for RL | During GRPO, parse model's emitted trace, check each step against the ground-truth DAG path; provide PRM signal. |

**Success criterion**: solver recovers ≥ 95 % of currently-correct rules at depth ≤ 6.

### Axis 8 — Combinations & final recipe

| Variant | Hypothesis |
|---------|-----------|
| 8.1 Best-inference + best-SFT (no RL) | Composes winners from 1, 2, 3, 4, 5. |
| 8.2 + GRPO | Adds the axis-6 winner on top. |
| 8.3 Per-difficulty decomposition | Where do we still lose? L4? Specific operators? |
| 8.4 Final 4B recipe document | The hand-off doc for the 30B cloud training run. |

**Success criterion**: T2 (≥ 95 % held-out Wilson lower bound) at minimum. T3 desired.

---

## 6. Dependency graph & parallelism

```
0.1, 0.2, 0.3, 0.4, 0.5         # CPU, parallel sub-agents
       │
       ├── 0.6, 0.7, 0.8         # GPU baselines (queued, approval gated)
       │
       ├── 1.x                   # Inference-time (GPU, but cheap)
       │
       ├── 2.x                   # Small SFT format probes (GPU, cheap)
       │
       └── 7.1                   # Build solver (CPU, TDD)
              │
              ├── 7.2, 7.3, 7.4
              │
              └── 3.x            # Synthetic data (CPU, depends on solver + verifier)
                     │
                     └── 4.x     # Real SFT (GPU, queue + approval)
                            │
                            ├── 5.x  # LoRA HP sweeps (GPU, queue)
                            │
                            └── 6.x  # GRPO (GPU, queue + approval)
                                   │
                                   └── 8.x  # Final combinations
```

### Concurrency model

- **Sub-agents in parallel**: up to ~5 concurrent. Used for: data sync, classification, synth, teacher-trace generation, eval-result parsing.
- **GPU jobs**: serialized on the home rig by user-controlled queue. Each job lists exact GPU(s) it needs (e.g., `5090:0` or `4090:5`).
- **Mixed-architecture inference**: when the 30B is needed (axis 0.8), use the cipher_plan/cryptarithm_plan `nemotron_inference_home.py` dual-shard pattern (3×4090 + 3×5090 as two PP=3 shards).

---

## 7. Queue & approval protocol

Identical to `cipher_plan/queue/`.

### Job lifecycle

`pending/` → user approves → `approved/` → run → user moves to `done/` (with results filled in) or `rejected/` (with reason).

### JOB-NNN.md frontmatter

```yaml
---
id: JOB-NNN
axis: 0X_axis_name
variant: variant_id
hypothesis: "One-sentence hypothesis the experiment tests."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "4090:5"                  # Exact GPU; respect cipher/cryptarithm convention.
estimated_wall: 30m
training_command: |
  uv run scripts/train_bitman.py --axis NN --variant VARIANT ...
eval_command: |
  uv run bit_manipulation_plan/inference/run_inference.py \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter <out_dir> \
    --eval-set bit_manipulation_plan/eval/held_out_real.csv \
    --output bit_manipulation_plan/eval/results/<job>.json
success_criterion: "Wilson CI lower bound > baseline on held_out_real (>= +N pp)"
rollback: "rm -rf bit_manipulation_plan/axes/0X_axis_name/variant_id/run-<ts>"
---
# Notes
# Result (filled when moved to done/)
```

### What requires user approval

| Operation | Approval? |
|-----------|-----------|
| Any GPU training (SFT, GRPO) | YES — queue + manifest |
| Any multi-hour inference (e.g., full 30B eval) | YES — queue |
| Short 4B inference (≤ 30 min, single GPU) | Notify; proceed if user gives blanket approval per session |
| CPU data generation / classification / synth | NO (autonomous) |
| Test development / spec / plan writing | NO (autonomous) |
| Claude teacher sub-agent dispatch (Haiku) | NO until total spend approaches budget cap |
| Claude teacher sub-agent dispatch (Sonnet) | Notify per batch over 50 puzzles |

---

## 8. Eval methodology

### Splits

- **held_out_real.csv** (~200 problems): id-hash split from train corpus; frozen. Never trained on.
- **synthetic_eval.csv** (~500 problems): L1/L2/L3/L4 bins (~125 each); has ground-truth DAGs.
- **failures_eval.csv** (≤ 196 problems): the misses from the 30B+huikang run, filtered to bit_manipulation.
- **regression slice**: a random 200-sample of the 1,406 currently-correct cases. Recipes must NOT break this slice (regression ≤ 2 pp).

### Scoring

- Binary exact-match on the 8-bit output.
- **Headline number**: Wilson 95 % CI lower bound on held_out_real.
- **Diagnostics**: per-bin accuracy on synthetic_eval, recovery rate on failures_eval, regression delta on the 1,406-correct slice.
- **Variance**: 3 seeds for any experiment with reported accuracy near a tier boundary.

### Inference parameters (Kaggle-equivalent, fixed)

- T = 0.0, top_p = 1.0, max_tokens = 7680, max_model_len = 8192.
- (Exception: axis 1.1 self-consistency runs at T = 0.7 — but only as a measurement; submission would use T=0 with majority vote disabled or replaced.)

### Reproducibility

- All Python utilities are TDD-developed (pytest gate before downstream axes).
- All runs save (model, prompt, params, eval set, predictions, accuracy, Wilson CI, wall time) into `eval/results/<job-id>.json`.
- Append to `BITMAN_LOG.md` after each job completes.

---

## 9. Risk register

| ID | Risk | Likelihood | Mitigation |
|----|------|------------|------------|
| R1 | 4B too weak for deep DAGs even after SFT | Med | Axis 7.3 solver ceiling tells us upper bound; if 4B ceiling is < 95 %, document that and stop. |
| R2 | Synthetic data distribution ≠ Kaggle test | Med | Axis 3.4 failure-pattern-matched generation. Truth-table-hash dedup against held-out. |
| R3 | SFT overfits 196 failures, regresses 1,406 correct | High | Always evaluate the regression slice. Mix real + synthetic. Early stop on regression. |
| R4 | Reward hacking under shaped GRPO | Med | Wire-state PRM only (no Hamming partial credit). Delta clip per research doc §3. |
| R5 | Long CoT eats inference budget | Med | Axis 1.4 thinking-budget sweep. LCPO if needed. |
| R6 | Claude teacher cost balloons | Low | Haiku-first; Sonnet only on Haiku failure. $20 cap. |
| R7 | Held-out leakage via synthetic generation | Med | Dedup by truth-table hash against held-out before any SFT. |
| R8 | Mamba LoRA merge fails | Low | Per research doc §6: convert to HF format pre-merge; known workaround. |
| R9 | vLLM + LoRA + Mamba compatibility regression | Low | First inference job tests adapter loading explicitly; gate before downstream axes. |
| R10 | Sub-agent context pollution | Low | Teacher CoTs dispatched in isolated sub-agents with self-contained prompts; main conversation stays clean. |

---

## 10. Open decisions (deferred to plan.md)

- Exact prompt format for each axis-1 variant (will be data-driven by axis 1 itself).
- Exact synthetic puzzle count per tier (depends on axis 3.1 dedup yield).
- Whether to run GRPO on top of axis-4 winner or branch from earlier SFT phase (decided after axis 4 completes).
- Teacher escalation threshold (Haiku → Sonnet) — likely 3 failed attempts, but data-driven.

---

## 11. Out-of-scope but flagged for the user

- **30B port**: User trains 30B on cloud with the recipe in axis 8.4. We will *not* run any 30B SFT here.
- **Other categories** (`equation_numeric_deduce` is also borderline at 90.77 %): not in this plan, but the recipe-discovery framework here is reusable.
- **Architectural alternatives** (e.g., DSL fine-tuning, retrieval): explicitly out — pure LM only.

---

## 12. Glossary

| Term | Definition |
|------|------------|
| **L1–L4** | Difficulty tiers by DAG depth — L1: 1 op; L2: 2–3; L3: 4–6; L4: 7+. |
| **DAG** | Directed acyclic graph of bitwise operators that constitutes a candidate rule. |
| **Truth-table hash** | The 256-bit signature obtained by running a rule on all 256 8-bit inputs; canonical key for functional equivalence. |
| **Wire-state PRM** | Process-reward model that scores correctness of each intermediate wire value in a model's CoT trace. |
| **STaR** | Self-Taught Reasoner: model generates traces, verifier filters valid ones, retrain on the kept set. |
| **DLER** | Doing Length Penalty Right — a length-penalty technique for RL on reasoning. |
| **Wilson CI** | Wilson confidence interval; preferred over normal approximation for proportions near 0/1. |
| **Pure LM submission** | Final Kaggle submission runs only the model — no Python helper or symbolic component. |
