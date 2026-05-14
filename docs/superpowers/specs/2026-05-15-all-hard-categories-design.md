# All-Hard-Categories Uplift — Parallel Multi-Axis Plan (Design)

**Date**: 2026-05-15
**Competition**: NVIDIA Nemotron-3-Nano-30B Reasoning Challenge
**Deadline**: 2026-06-15 (final), ~30 days remaining
**Scope**: Lift accuracy on **all six hard categories** simultaneously — `cipher`, `bit_manipulation`, `equation_numeric_deduce`, `equation_numeric_guess`, `cryptarithm_deduce`, `cryptarithm_guess`. Submission target is one multi-task LoRA on the 30B.
**Proxy**: Nemotron-3-Nano-4B (same tokenizer family as the 30B target)
**Hardware**: home 6-GPU rig (3×RTX 5090 32 GB + 3×RTX 4090 24 GB) at 192.168.1.65 for **4B experiments only**. Final 30B combined training runs on cloud GPUs (budget TBD, surfaced when 4B winner is ready).
**Submission**: One LoRA adapter, rank ≤ 32, applied to all test problems (we cannot route by category at inference time).
**Stance toward sibling plans**: This initiative runs **independently and in parallel** with `cipher_plan/` and `cryptarithm_plan/`. We own copies of every generator/verifier we need so we have no runtime dependency on those dirs. Final winners across all three workstreams get consolidated by the user before the 30B transfer.

## Goals

- Lift average exact-match accuracy across the 6 hard categories on the 4B proxy by **≥ +15 percentage points** vs the 4B-no-LoRA baseline, on a real-puzzle held-out slice.
- Run **~14 independent axis experiments** (one hypothesis each) sequentially-or-in-parallel through a queue, gated on +5%/+5% real+synth lift.
- Build a **single multi-task LoRA on 4B** (rank=32, all-linear targets) that combines axis winners and beats the baseline on every category.
- Produce a transferable training recipe (data mix, hyperparameters, prompt format) that the user can hand off to a 30B cloud run.
- Every component is testable: foundation modules have pytest coverage; every axis writes a queue manifest, a `runs/<exp-id>/eval.json`, and an append-only log entry.

## Non-goals

- No optimization of the three "easy" categories (`gravity`, `numeral`, `unit_conversion`) **beyond not regressing them**. We add a small easy-anchor mix to training data as the regression guard.
- No coordination with `cipher_plan/` or `cryptarithm_plan/` — they may converge on similar techniques; that's fine. The user consolidates winners.
- No reward-model RLHF (verifier-as-reward only, via RAFT or GRPO if escalated).
- No teacher-LLM API distillation in v1 (gated on a separate budget approval the user has not granted yet).
- No cloud GPU spend until 4B winner clears the gate.

## Inference-time constraints (immutable, mirrors cipher_plan)

| Parameter | Value | Implication |
|---|---|---|
| LoRA rank | **32** (locked by user) | Final adapter is `r=32, α=64`, all-linear targets. |
| LoRA targets | **all linear** (locked by user) | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`. Maximizes trainable params under the rank cap. |
| Temperature | 0.0 | No external best-of-N or sampling-based self-consistency. Everything is baked into greedy emission. |
| `top_p` | 1.0 | Same. |
| `max_tokens` | 7680 | Long CoT (≤ ~6000 tokens) fine. |
| `max_model_len` | 8192 | Prompt + CoT must fit. |
| Engine | vLLM | Submission is adapter-only; no custom inference code. |
| Answer format | `\boxed{<answer>}` | Mirrors `nemotron_inference_home.py:172` matcher (numeric tolerance OR lowercase string match). |

## Repo layout

```
all_hard_categories_plan/
├── README.md                  # entry point — current state, axis status, run commands
├── spec.md                    # symlink or copy of this design doc
├── plan.md                    # foundation implementation plan (writing-plans output)
├── HARD_CATEGORIES_LOG.md     # append-only experiments log
├── ahc/                       # Python package
│   ├── __init__.py
│   ├── categories.py          # 6-hard-category enum + prompt heuristics
│   ├── verifiers/             # one Python verifier per category
│   │   ├── __init__.py
│   │   ├── cipher.py
│   │   ├── bit_manip.py
│   │   ├── eq_numeric.py
│   │   └── cryptarithm.py
│   ├── generators/            # one synth generator per category
│   │   ├── __init__.py
│   │   ├── cipher.py
│   │   ├── bit_manip.py
│   │   ├── eq_numeric.py
│   │   └── cryptarithm.py
│   ├── classify.py            # per-row category tagger; reconciles with train_categories.csv
│   ├── splits.py              # deterministic id-hash real-holdout splitter
│   ├── eval.py                # multi-category eval harness (HF + vLLM + Mock backends)
│   ├── score.py               # \boxed{} extractor + Wilson 95% CI scorer
│   ├── train_sft.py           # TRL SFTTrainer wrapper, single YAML config
│   ├── star.py                # STaR rejection-sampling loop runner
│   └── raft.py                # RAFT (K-sample positives-only) helper
├── tests/                     # pytest suite — gates everything
│   ├── __init__.py
│   ├── test_categories.py
│   ├── test_verifiers.py
│   ├── test_generators.py
│   ├── test_splits.py
│   ├── test_eval.py
│   └── test_train_sft.py     # uses Mock backend, no GPU
├── data/
│   ├── splits/                # holdout JSON / parquet per category
│   ├── synth/                 # per-axis-variant synth corpora
│   └── classified/            # train.csv tagged with our classifier
├── runs/                      # per-experiment artifacts: <exp-id>/{config.yaml,train.log,eval.json,adapter/}
├── queue/{pending,approved,done,rejected}/
│   └── JOB-TEMPLATE.md
└── scripts/                   # bash launchers (4B baseline, single-axis runner, combo runner)
```

## Foundation phase (must finish before any axis runs)

| F# | Task | Test gate | GPU? | Pre-authorized? |
|---|---|---|---|---|
| F0 | Scaffold package + add deps to root `pyproject.toml` (peft, trl, accelerate, z3-solver if needed) + queue dirs + log file + JOB-TEMPLATE | `uv run pytest all_hard_categories_plan/tests/ -v` exits 0 (empty suite OK) | No | Yes |
| F1 | `categories.py` — 6-hard-category enum + prompt heuristics + reconciliation against `dataset/train_categories.csv` | pytest: ≥ 99% agreement with `train_categories.csv` on the 9501 labeled rows | No | Yes |
| F2 | `splits.py` — id-hash splitter, deterministic, per-category 100-300 real holdout from `dataset/train.csv`, leak-checked vs synth seeds | pytest: idempotent, no train↔holdout overlap, holdout size matches spec | No | Yes |
| F3 | `verifiers/` — Python deterministic verifier per category | pytest: each verifier round-trips ≥10 known-correct examples + rejects ≥10 known-wrong | No | Yes |
| F4 | `generators/` — synth generator per category (parameterized by difficulty + seed) | pytest: every generated row passes its own verifier; 5 difficulty bins distinct | No | Yes |
| F5 | `eval.py` + `score.py` — multi-category eval harness, HF + vLLM + Mock backends, `\boxed{}` extractor, Wilson 95% CI scorer | pytest: matches Kaggle scorer on hand-curated cases (numeric, string, mixed) | No | Yes |
| F6 | **4B baseline** — Nemotron-3-Nano-4B no-LoRA inference on the 6 real holdouts; this is `runs/baseline_4b/` | result table written; per-category accuracy + Wilson CI logged | **Yes (queued)** | No — `JOB-AHC-001` |
| F7 | `train_sft.py` — TRL SFTTrainer wrapper, single YAML config drives one run, supports rank=32 + all-linear by default | pytest with Mock backend: produces adapter dir | No | Yes |
| F8 | `star.py` + `raft.py` — rejection-sampling helpers; STaR loop = generate → verify → keep positives → fine-tune; RAFT = K-sample → keep positives | pytest: K-sample loop produces correct positives count on synthetic toy data | No | Yes |

F0-F5, F7-F8 are CPU/web-only and pre-authorized. F6 is the only GPU job in foundation; surfaced as `JOB-AHC-001`.

## Axis catalog — 14 independent experiments

Each axis = one hypothesis, one training run, one eval, one log entry. Each axis is dispatched as one sub-agent task. Each axis ships:
1. A queue manifest in `queue/pending/JOB-AHC-NNN.md`
2. After approval and run: `runs/<exp-id>/{config.yaml, train.log, eval.json, adapter/}`
3. Append-only entry in `HARD_CATEGORIES_LOG.md`

**Promotion gate**: ≥ +5% absolute exact-match lift on real holdout AND ≥ +5% on synth holdout vs F6 baseline. Wilson 95% CI lower bound > baseline upper bound flags a confident lift.

### Group A — SFT data composition (4 axes)

| Axis | Hypothesis | Variants |
|---|---|---|
| **A1**: Real-data inclusion ratio | Real puzzles from `train.csv` (~6k hard) help more than synth alone, but too many overfit | synth-only \| 70% synth + 30% real \| 30% synth + 70% real |
| **A2**: Per-category-then-merge vs joint | Specialist LoRAs trained per-category and TIES-merged beat joint multi-task on average | joint mix vs 6 specialists + TIES merge |
| **A3**: Cold-start size | More synth examples per category gives more lift up to a knee point | 200 \| 1k \| 5k \| 15k per category |
| **A4**: Easy-anchor mix | Mixing easy-category examples prevents regression on `gravity, numeral, unit_conversion` | 0% \| 10% \| 20% \| 30% easy mix |

### Group B — Synthetic data strategy (4 axes)

| Axis | Hypothesis | Variants |
|---|---|---|
| **B1**: Random vs curriculum synth | Difficulty-sorted curriculum beats random sampling | random \| sorted easy→hard \| AdaRFT-style adaptive proxy |
| **B2**: STaR self-distill | 4B's own correct CoTs (verifier-filtered) added to SFT mix outperforms raw synth | baseline mix \| baseline + STaR positives |
| **B3**: RAFT (rejection sampling K-best) | K=8 sampling over synth + real, train only on positives, beats SFT on raw mix | K=1 (control) \| K=4 \| K=8 \| K=16 |
| **B4**: Evol-Instruct on rules/operators | Asking the 4B to evolve operator definitions into harder variants improves OOD lift | baseline synth \| Evol-Instruct synth |

### Group C — Reasoning trace shape (4 axes)

| Axis | Hypothesis | Variants |
|---|---|---|
| **C1**: No-CoT (control) | Direct `\boxed{answer}` baseline — establishes whether CoT helps at all | direct-only |
| **C2**: Free-form CoT | Model reasons naturally then `\boxed{}` | free-form |
| **C3**: Structured CoT template | Per-category template (cipher: build table → apply; bit_manip: parse bits → apply ops; eq: identify operator → apply) | per-category template |
| **C4**: Self-verify CoT | Model emits answer, then verifies it against the examples, then commits final `\boxed{}` | self-verify suffix |

### Group D — Stretch (gated on Group A-C plateau)

| Axis | Hypothesis | Trigger |
|---|---|---|
| **D1**: GRPO via TRL on plateaued category | RL with verifier-as-reward unsticks a category where SFT axes saturate | At least one category in Group A-C combo fails the +5%/+5% gate |
| **D2**: Test-time k-sample + verifier rerank | At inference, sample k=4-8 then pick verifier-passing candidate (LEGAL ONLY IF Kaggle adapter can carry inference-time Python — investigate during foundation) | Investigation result; otherwise skip |

## Combination phase

After Group A-C finish:
1. **Pick winners** — top variant from each axis (e.g., A1=50/50, A2=joint, A3=5k, A4=20%, B1=curriculum, B2=STaR, B3=K=8, C3=structured)
2. **Combo train** — single multi-task LoRA on full hard-category mix using winner config (rank=32, all-linear, plus all selected data/format choices)
3. **Ablation** — drop each winner one at a time, retrain, eval. Confirms each contribution survives combination.
4. **Final 4B held-out report** — table of per-category and average lift vs F6 baseline.
5. **Decision gate**: if average ≥ +15% AND no category regressed below baseline → queue 30B cloud transfer (with explicit budget request to user); else → triage and decide on RL escalation (D1) or call it.

## Queue protocol

Mirrors existing `cipher_plan/queue/` pattern exactly:
- `queue/pending/` — drafted manifest awaiting user approve/reject
- `queue/approved/` — running or ready to run; sub-agent picks up via tmux on home rig
- `queue/done/` — completed, links to `runs/<exp-id>/`
- `queue/rejected/` — with reason, what to change

Manifest schema (YAML frontmatter, body in markdown) — same fields as `cipher_plan/queue/JOB-001.md`:

```yaml
---
id: JOB-AHC-NNN
axis: <group_axis e.g. A1_data_ratio>
variant: <variant_id>
hypothesis: "..."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "<which: e.g. 5090:0 or 4090:5>"
estimated_wall: <e.g. 4h>
training_command: |
  uv run python all_hard_categories_plan/ahc/train_sft.py --config all_hard_categories_plan/runs/<exp-id>/config.yaml
eval_command: |
  uv run python -m all_hard_categories_plan.ahc.eval --adapter <out_dir> --eval-set real+synth --output <eval.json>
success_criterion: "Wilson CI lower bound > baseline upper bound on real holdout AND synth holdout (>= +5pp each)"
rollback: "rm -rf all_hard_categories_plan/runs/<exp-id>/"
---
```

**Approval loop**:
1. Sub-agent or main thread writes `pending/JOB-AHC-NNN.md`, summarizes in chat with the ID.
2. User replies `approve JOB-AHC-NNN` or `reject JOB-AHC-NNN: <reason>`.
3. On approval: `git mv` to `approved/` and launch in a tmux pane on `192.168.1.65`.
4. On rejection: `git mv` to `rejected/` with the reason inline.
5. On completion: `git mv` to `done/` and add `result:` field with artifact path + key numbers.

All approval/rejection state changes are git-committed.

## Sub-agent dispatch model

| Phase | Concurrency | Sub-agent count | Bottleneck |
|---|---|---|---|
| Foundation F0-F5, F7-F8 (CPU) | Parallel across independent subsystems (verifiers, generators, splits/eval/score) | 3 sub-agents | None (CPU only) |
| Foundation F6 (baseline GPU) | Single | 1 | Queue approval |
| Group A axes (4 axes) | Up to 4 sub-agents drafting manifests in parallel | 4 | GPU availability — runs serialize across the 6 GPUs |
| Group B axes (4 axes) | Up to 4 parallel | 4 | Same |
| Group C axes (4 axes) | Up to 4 parallel | 4 | Same |
| Combination + ablation | Serial | 1 | GPU |

GPU is the bottleneck — even with 4 parallel sub-agents drafting manifests, the actual training runs serialize on the home rig's 6 GPUs (typical 4B SFT job with rank=32 + all-linear takes one 5090 for ~2-4h).

## Success exit criteria

Initiative wraps when **any** of:
- **Win**: combination LoRA on 4B clears +15% average lift across 6 hard categories on real holdouts, no category regresses → queue 30B cloud transfer manifest with explicit budget request.
- **Plateau**: ≥ 3 axes from Group A-C + ≥ 1 from Group D fail their gate → triage in `HARD_CATEGORIES_LOG.md`, decide whether to escalate to RL (D1) or stop and ship best-so-far.
- **Time**: 28 days elapsed since F0 commit → ship best-so-far adapter, write postmortem in `HARD_CATEGORIES_LOG.md`.

## Open items / risks

1. **D2 viability** — Kaggle's adapter-only submission may not carry inference-time Python. Investigate during F0-F1; if no, drop D2.
2. **Cloud GPU budget for 30B transfer** — not approved yet. Surfaced in a separate manifest only when 4B win condition triggers.
3. **Teacher-LLM API budget** — not approved. STaR (B2) self-distills from Nemotron-3-Nano-4B itself. If self-distillation underperforms, resurface a teacher-API ask with concrete budget.
4. **Sibling-plan overlap** — `cipher_plan/` and `cryptarithm_plan/` may converge on the same winners. That's fine; the user consolidates. We don't read or depend on their code at runtime; we may reference their findings in our log if useful.
5. **Easy-category regression** — single multi-task LoRA risks degrading easy categories. A4's easy-anchor mix is the explicit guard; if it doesn't hold, we add a regression-test suite to the eval harness.
6. **Verifier coverage gap on real puzzles** — `cryptarithm_plan/README.md` notes their solver hit only 2/19 deduce coverage on the real cryptarithm slice. Our verifiers may have the same problem; F3's pytest gate is necessary but not sufficient. Mitigation: verifier coverage is computed on the real holdout in F6 and logged; axes that depend on Python verification (B2, B3, D1) only train on rows the verifier covers.
7. **Tokenizer behavior on cipher / bit_manip** — long letter sequences and binary strings BPE-merge unexpectedly. Foundation F4 cipher generator should produce data both with and without space-separation so axes can compare.

## What we're NOT testing in v1 (deliberate YAGNI)

- LoRA rank sweep (locked at 32 by user)
- LoRA target-module sweep (locked at all-linear by user)
- DPO / preference-pair training (no reward model needed; verifier suffices)
- Reward-model RLHF (verifier suffices)
- vLLM batch tuning, GPU memory tuning beyond defaults — orthogonal to the accuracy question
- Tokenizer or vocabulary changes — incompatible with the locked Nemotron base
