# Cipher Sub-Score Improvement — Axes-Parallel Plan (Design)

**Date**: 2026-05-15
**Competition**: NVIDIA Nemotron-3-Nano-30B Reasoning Challenge
**Deadline**: 2026-06-15 (final), ~30 days remaining
**Scope**: Improve the model's accuracy on the `cipher` category only; no regression guard.
**Proxy**: Nemotron-3-Nano-4B (same tokenizer family as the 30B target)
**Hardware**: home 6-GPU rig (3×RTX 5090 32 GB + 3×RTX 4090 24 GB) **for 4B experiments only**. Final 30B combined training runs on cloud GPUs.
**Submission**: One LoRA adapter, rank ≤ 32, evaluated by Kaggle inference (vLLM, temp=0.0)

## Goals

- Raise cipher-subset accuracy from current (low; exact number TBD) toward 98–100%.
- Run 8 independent experimental tracks ("axes") in parallel.
- Every experiment is testable: clear hypothesis, success criterion, reproducible artifact.
- 4B-proxy validates a technique before any 30B GPU-hours are spent.
- Final stage combines axis winners and submits the top 2–3 candidates.

## Non-goals

- No optimization of the other 5 hard categories during this initiative (deferred follow-up).
- No regression guard on the overall leaderboard score (explicitly waived by user; risk noted).
- No changes to Kaggle's inference pipeline (impossible — submission is adapter-only).

## Inference-time constraints (immutable)

| Parameter | Value | Implication |
|---|---|---|
| LoRA rank | ≤ 32 | Final adapter is r=32 α=64; HP search winner r=64 is research-only. |
| Temperature | 0.0 | No external best-of-N or sampling-based self-consistency. Everything must be baked into the adapter's greedy emission. |
| `top_p` | 1.0 | Same as above. |
| `max_tokens` | 7680 | Long CoT (≤ ~6000 tokens) is fine. |
| `max_model_len` | 8192 | Prompt + CoT must fit. Long ciphertexts (rare) can squeeze CoT. |
| Engine | vLLM | Must work without custom inference code. |

## Repo layout

```
cipher_plan/
├── README.md                         # state, axis status, last-updated date
├── eval/
│   ├── held_out_real.csv             # 200–300 real cipher problems by id-hash
│   ├── synthetic_eval.csv            # 500 generated, stratified by difficulty
│   ├── score.py                      # \boxed{} extraction + Wilson CI scorer
│   └── results/                      # one JSON per (model, adapter, eval_set)
├── data/
│   ├── generator.py                  # programmatic substitution-cipher generator
│   ├── verifier.py                   # deterministic decoder = rule-based reward
│   └── corpora/                      # per-axis-variant generated training data
├── axes/
│   ├── 00_baseline/
│   ├── 01_cot_structure/
│   ├── 02_tokenization/
│   ├── 03_synthetic_data/
│   ├── 04_sft_mode/
│   ├── 05_rl_grpo/
│   ├── 06_internal_verification/
│   └── 07_distill_teacher/
└── queue/
    ├── pending/JOB-NNN.md            # awaiting user approval
    ├── approved/                     # ready / running
    ├── done/                         # completed (link to artifacts)
    └── rejected/                     # with reason in the file
```

## Queue protocol

Every GPU job is a markdown file `cipher_plan/queue/pending/JOB-NNN.md` with this schema:

```yaml
---
id: JOB-NNN
axis: 02_tokenization
variant: in_cot_space_out
hypothesis: "Teaching the adapter to internally space-out cipher chars eliminates BPE-merge blindness on long words"
model: nemotron-3-nano-4B
gpus: 1                              # number AND which (e.g., "5090:0")
estimated_wall: 4h
training_command: |
  uv run scripts/train_cipher.py --axis 02 --variant in_cot_space_out ...
eval_command: |
  uv run cipher_plan/eval/score.py --adapter ... --eval-set both
success_criterion: "Wilson CI lower bound > baseline on held_out_real (≥ +5 pp)"
rollback: "rm -rf cipher_plan/axes/02_tokenization/in_cot_space_out/run-<ts>"
---
# Notes
- Links to relevant prior runs
- Expected failure modes
- Variance estimate (if seed-sensitive)
```

**Approval loop**:

1. Sub-agent or main thread writes `pending/JOB-NNN.md`, summarizes in chat with the ID.
2. User replies `approve JOB-NNN` or `reject JOB-NNN: <reason>`.
3. On approval: `git mv` to `approved/` and launch in a tmux pane.
4. On rejection: `git mv` to `rejected/` and record the reason inline.
5. On completion: `git mv` to `done/` and add a `result:` field with the artifact path + key numbers.

All approvals/rejections are git-committed so the audit trail is intact.

## Eval harness

Two eval sets, scored by the same `\boxed{}` extractor Kaggle uses:

1. **`held_out_real.csv`** — 200–300 cipher problems from `train_categories.csv` where `category=cipher`, selected by deterministic id-hash (last 2 hex chars → ~12% slice). Frozen for the project. Mirrors real distribution.
2. **`synthetic_eval.csv`** — 500 generated cipher problems stratified across 5 difficulty bins:
   - Bin 1: short ciphertext (≤ 2 words), few unique letters (≤ 10), many demos (≥ 5).
   - Bin 2: medium ciphertext, ~15 unique letters, 5 demos.
   - Bin 3: long ciphertext, 20+ unique letters, 5 demos.
   - Bin 4: medium ciphertext but uncommon Wonderland vocab, 3 demos.
   - Bin 5: long ciphertext, all 26 letters touched, 3 demos.

**Training/eval split discipline**: All axes use `held_out_real.csv` as the eval set. Training data for any axis is drawn from (a) `train.csv` cipher problems minus `held_out_real.csv` ids, and/or (b) the Axis 3 synthetic generator. **No training corpus ever contains a `held_out_real.csv` id, and no SFT/RL run reads `held_out_real.csv` during training.** This is enforced in `score.py` by failing loudly if any training-data id overlaps the eval set.

**Scorer** (`cipher_plan/eval/score.py`):
- Extracts `\boxed{…}` content from each generated string; falls back to last quoted phrase if absent.
- Compares against ground truth with exact-match (string).
- Returns: accuracy, per-bin accuracy, Wilson 95% CI, list of failure ids.

**Significance bar**: A variant **wins** iff `wilson_lower(variant) > accuracy(baseline)`. On 200 problems this is roughly +5–7 pp absolute. Prevents reading noise as signal.

**Cost per eval**: ~5 min on one 4B GPU for 300 problems. Cheap enough to run after every experiment.

**Regression observability** (not a gate): each `done/JOB-*.md` records the overall full-train accuracy if available from a prior multi-category inference run, as a soft signal.

## Axis catalogue

### Axis 0 — Baseline + Failure Forensics (GATE)

**Hypothesis**: We can't attribute wins without ground truth.

**Outputs**:

- 4B base accuracy on `held_out_real.csv` and `synthetic_eval.csv` (per-bin).
- ~~30B base accuracy on the same~~ — dropped from home experimentation. 30B anchor (if needed) comes from a single Kaggle submission of the un-adapted base model.
- Existing adapter (if any) accuracy on the same.
- `failure_taxonomy.md` — classify each failure on a sample of 100 errors into:
  - (a) wrong letter mapping (consistent but off)
  - (b) inconsistent mapping within one query
  - (c) skipped or duplicated letter
  - (d) output format wrong (no `\boxed{}` or wrong quoting)
  - (e) ran out of tokens
  - (f) other (free-text)
- Variance estimate: run the same 4B + same prompt twice; at temp=0.0 should be byte-identical. If not, document why.

**Success criterion**: Artifacts delivered. No accuracy target — this axis is measurement.

**Compute**: ~2 GPU-hours on the 4B; ~6 GPU-hours on the 30B (the existing 6-GPU sequential pipeline used once).

**Outputs feed**: every downstream axis interprets its delta relative to these numbers.

### Axis 1 — CoT structure

**Hypothesis**: The structure of the trace dominates accuracy more than its content (per arXiv:2502.07374). The cipher-solving strategy the model emits matters.

**Variants** (each is a different SFT corpus of ~3k traces):

- `1a` **mapping-first**: explicitly construct σ table from demos, then apply.
- `1b` **letter-by-letter**: for each query letter, search demos for occurrences and infer mapping.
- `1c` **frequency-analysis**: count letter frequencies in ciphertext, hypothesize from English-letter frequency, refine with demos.
- `1d` **two-pass**: rough decrypt, check demos, fix and re-emit.
- `1e` **hypothesize-verify**: propose full σ, verify every demo encrypts correctly, then answer.

**Success criterion**: Wilson CI lower bound > 4B baseline accuracy on `held_out_real`. The **single highest-accuracy variant** is the axis winner that advances to Axis 4 input; the runner-up is recorded for ablation in the combination phase.

**Compute**: 4 GPU-hours per variant (1 GPU × 4h). 5 variants × 4 h = 20 GPU-hours; with 5 parallel GPUs = wall time 4 h.

**Inputs**: Axis 7 distillation output (teacher-produced traces). If Axis 7 not done yet, bootstrap with self-distillation from a strong API model (default DeepSeek-R1).

### Axis 2 — Tokenization handling

**Hypothesis**: Adapter teaches model to internally space-out cipher chars before solving — bypassing BPE merge problems for long words. Per cipher_category_research.md, space-separation is the most reproducible tokenization fix.

**Variants** (SFT corpora; each pairs a structure with a tokenization treatment):

- `2a` **in-CoT space-out** of both demos and query (`"c i p h e r t e x t"`).
- `2b` **in-CoT bracket-tokens** (`"[c][i][p][h][e][r][t][e][x][t]"`) — alternative if space-out gets merged by Nemotron's tokenizer.
- `2c` **in-CoT positional listing** (`"pos 0: c, pos 1: i, …"`).
- `2d` **minimal**: only spread the query, not the demos (cost-of-tokens-aware).

**Critical Axis 0 sub-task** (precondition): tokenize 10 sample cipher prompts with Nemotron tokenizer, count tokens per ciphertext word, identify when merges happen. Decides which variants are even useful.

**Success criterion**: Wilson CI lower bound > axis 1 winner on `held_out_real`. Additional ablation: improvement should be concentrated on Bins 3 and 5 (long ciphertext / many letters).

**Compute**: 1 GPU × 4 h per variant. 4 variants × 4 h = 16 GPU-hours; parallel wall time = 4 h.

### Axis 3 — Synthetic data generator

**Hypothesis**: We can generate arbitrarily many cipher training examples that match the real surface form, then scale difficulty.

**Generator** (`cipher_plan/data/generator.py`):

- Sample bijection σ: a-z → a-z uniformly at random.
- Sample plaintext from a Wonderland-themed vocabulary (extracted from real `cipher` train problems).
- Pick a number of demo pairs (3–5).
- Render in exact `train.csv` cipher-prompt format ("In Alice's Wonderland…").

**Variants** (each is a different generator config; downstream axes train on them):

- `3a` **uniform**: random key + Wonderland-vocab plaintext (mirror train surface).
- `3b` **difficulty-graded**: explicit difficulty parameter controlling key-reuse %, length, vocab rarity.
- `3c` **adversarial**: rejection-sampled — keep only ciphers the 4B base model fails on (after Axis 0). Higher-signal training data.
- `3d` **hybrid**: 50/30/20 mix of 3a/3b/3c.

**Generator quality test** (no training, CPU only):

- KL divergence between the generated distribution of plaintext-vocab and real cipher train.
- Edit-distance histogram between generated and real prompts (should overlap substantially).
- Manual eyeball-test: 10 sampled generated problems vs 10 real ones — can a human distinguish?

**Success criterion**: SFT on Axis 3 winner's corpus beats SFT on a corpus drawn only from real cipher train (held-out split) by Wilson CI margin. Variants ranked by accuracy when fed to a fixed Axis 4 recipe.

**Compute**: CPU only for generator. Downstream SFT cost is counted in Axis 4.

### Axis 4 — SFT mode

**Hypothesis**: LoRA r=32 α=64 with the right data and CoT structure beats the existing HP-search recipe.

**Variants**:

- `4a` **baseline recipe** at r=32: existing winner config dropped from r=64 to r=32 (the submission cap).
- `4b` **rank ablation**: r=8, r=16, r=32, r=64 (r=64 is research-only; can't submit but informs scaling).
- `4c` **alpha ablation**: r=32 × α ∈ {32, 64, 96, 128}.
- `4d` **dropout 0 vs 0.1**: per cipher_category_research.md, no dropout for reasoning fine-tunes.
- `4e` **packing on/off**: sequence packing can speed throughput but may hurt boundary tokens.
- `4f` **long-corpus** (10k examples) vs **short-corpus** (3k): does scale help here?

**Inputs**: Axes 1, 2, 3, 7 winners (CoT structure, tokenization handling, data generator, teacher).

**Success criterion**: Wilson CI lower bound > axis-1-best on `held_out_real`. Variant ranking on `synthetic_eval` per-bin to identify difficulty robustness.

**Compute**: 1 GPU × 6 h per variant. 6 variants × 6 h = 36 GPU-hours; parallel wall time ≈ 6 h.

**Submission constraint**: only r ≤ 32 variants can be submitted. r=64 runs are diagnostic.

### Axis 5 — RL with verifier reward (GRPO)

**Hypothesis**: Cold-start from Axis 4 + GRPO with a rule-based exact-match reward (the cipher is deterministically verifiable — gold standard for RLVR) closes the remaining gap.

**Variants** (all cold-start from Axis 4 winner):

- `5a` **GRPO + exact-match only**: simplest setup.
- `5b` **GRPO + exact-match + format reward** (`0.1` for correctly emitting `\boxed{}`).
- `5c` **GRPO + curriculum**: early steps use char-level edit-distance partial credit; transition to exact-match after step N.
- `5d` **GRPO-λ** (arXiv:2510.00194) — token-level credit assignment via λ-return eligibility traces.

**Precondition** (Axis 5 setup, week 1): Verify TRL `GRPOTrainer` works on Nemotron-3-Nano-H (hybrid Mamba + transformer). If not, fall back to verl or implement a minimal custom GRPO loop.

**Success criterion**: Wilson CI lower bound > Axis 4 winner. Per-bin difficulty profile should improve on hard bins (3, 5).

**Compute**: 1–2 GPUs × 12 h per variant. 4 variants × 12 h = 48 GPU-hours; parallel wall time ≈ 12 h.

**Risk**: longer compute, higher fragility (RL instability). May warrant only the top 2 variants if compute pressured.

### Axis 6 — Internal verification CoT

**Hypothesis**: The adapter can teach the model to decrypt, then re-encrypt back to check, then fix mistakes — all within one greedy generation. This is the "self-consistency" pattern, baked into the adapter, no external sampling.

**Variants** (SFT corpora; each shows a different verification pattern in the trace):

- `6a` **decrypt-then-re-encrypt**: model decrypts the query, then re-applies σ⁻¹ to verify ("Re-encrypting my answer 'cat imagines book' gives 'trb wzrswvog hffk' — match ✓").
- `6b` **demo-consistency**: model applies the inferred σ to each demo plaintext and verifies it matches the demo ciphertext before answering the query.
- `6c` **two-pass**: model produces a first attempt, then re-reads its own attempt and fixes errors.

**Success criterion**: Wilson CI lower bound > Axis 1 winner on `held_out_real`. Strongest expected gain on Bin 5 (high-letter-count) where consistency checks matter most.

**Compute**: 1 GPU × 4 h per variant. 3 variants × 4 h = 12 GPU-hours; parallel wall time = 4 h.

### Axis 7 — Distillation teacher

**Hypothesis**: Different teachers produce different CoT quality; the cipher domain favors specific traits (precise letter-tracking, no hand-waving).

**Variants** (4 teachers, ~5k traces each on synthetic_easy + 1k on synthetic_hard, all rejection-sampled for correctness):

- `7a` **DeepSeek-R1** (open / API)
- `7b` **Qwen2.5-32B-Instruct** (open; can run locally if needed)
- `7c` **Claude Opus 4.6 or 4.7** (API)
- `7d` **GPT-4o** (API)

**Generation flow per teacher**:

1. Sample 10k cipher problems from Axis 3 generator (uniform).
2. Prompt teacher with a fixed "show your work step by step" template.
3. Verify final answer with our verifier; keep only correct.
4. Compute quality features: trace length, # of revisions, # of explicit σ statements.
5. Cap at ~6k correct traces per teacher (5k easy + 1k hard).

**Success criterion**: Best teacher's traces, when used as SFT corpus in a fixed Axis 1 recipe, yield highest accuracy on `held_out_real`.

**Compute**: API cost only (no local GPU). Estimate:

- ~10k problems × ~3k tokens output × 4 teachers × ~$0.005/1k tokens median ≈ ~$600 worst case (back-of-envelope; will refine).
- Phased: do `7a` first (~$150), inspect, then expand if useful.

**Budget request**: I'll ask for explicit approval on API budget before kicking off teachers other than `7a`.

## 4B (home) → 30B (cloud) workflow

**Strategic split** (per user direction):

- **Home rig**: all 4B experiments — every axis variant, every combination test, every eval run. The home GPUs are reserved for fast 4B iteration.
- **Cloud**: a small number (1–3) of 30B training runs only, after axis insights are combined into a final recipe. The 30B is *not* trained per-axis or per-variant.

**The promotion criterion is therefore not "advance to 30B confirmation"; it is "include this axis insight in the final combined 4B recipe"**:

1. **Statistical**: Wilson CI lower bound > current best 4B recipe on `held_out_real`.
2. **Magnitude**: ≥ +3 pp absolute over the current best 4B combination.
3. **Difficulty profile**: improvement is not concentrated only on easy bins — must show win in at least one of Bins 3, 4, 5.

**Combined recipe handoff to cloud**: after the 4B combination phase produces a top-2 or top-3 recipe set, we (a) document the exact training recipe, (b) generate the full synthetic SFT/RL corpus locally, (c) push to cloud for the 30B run. Each cloud run is a discrete queue-manifest approval (separate from the home queue).

**30B budget on cloud**: ~1–3 runs total. We treat cloud 30B runs as *production submissions*, not experiments.

## Combination phase

Once at least 3 axis winners exist (typically Axis 1 + 2 + 6, then plus Axis 4 + 5), we run:

- A **2² or 2³ factorial** over the most promising axis winners (e.g., `{1-on, 1-off} × {2-on, 2-off} × {6-on, 6-off}`).
- Each combination is one SFT (or SFT→RL) run with the union of training data + the union of CoT format conventions.
- Combination winners advance to 30B confirmation.

**Submission selection**:

We submit 2–3 adapters chosen for:

1. **Highest Wilson lower bound** on `held_out_real`.
2. **Most diverse error profile** (Hamming distance over failure id-vectors) — avoids correlated bets.
3. **Trace stability** (does the adapter emit usable CoT consistently, not random tokens).

## Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| 4B → 30B transfer fails | Medium | High | Mandatory 30B confirmation before submission; record both deltas |
| TRL GRPO incompatible with Nemotron-H | Medium | Medium | Axis 5 setup is its own sub-agent week 1; fallback = verl or custom rollout |
| Axis 7 API cost runaway | Low | Low | Phased budget; user approves before each teacher beyond 7a |
| Cipher adapter regresses other categories | Unknown (no guard) | Medium | Observability in `done/` manifests; flag if regression observable |
| Generator distribution drifts from real | Low | Medium | Generator quality test in Axis 3; SFT-on-generator vs SFT-on-real held-out compare |
| Kaggle inference notebook injects system prompt | Unknown | Variable | Axis 0 sub-task inspects `nemotron-inference.ipynb` and the Kaggle inference docs |
| Adapter file size or rank check on submission | Low | Critical | Validate adapter passes `ADAPTER_VALIDATE_SUBMIT.md` checks before any submission |

## Open questions resolved as Axis 0 sub-tasks

1. Does Kaggle's inference pipeline prepend a system prompt? Inspect `nemotron-inference.ipynb`.
2. Is `nvidia/Nemotron-3-Nano-4B` (or equivalent name) downloadable from HF? If not, find the closest small Nemotron checkpoint.
3. How does the Nemotron tokenizer encode cipher words? Token counts per ciphertext word — informs Axis 2.
4. Does TRL GRPO work on Nemotron-H? Read modeling code; if not, plan verl or custom path.

## Sub-agent dispatch plan (for the implementation plan, summarized)

The implementation plan (next step, via writing-plans skill) will define:

- One sub-agent per axis to scope and bootstrap (write the first JOB manifest).
- Sub-agents for Axis 0 sub-tasks (tokenizer probe, system-prompt check, model availability, GRPO compatibility).
- Web/research sub-agents for: TIPA implementation status, Enigmata code, GRPO-λ reference implementation, vLLM LoRA serving notes.
- Repo-clone sub-agents for any reference implementation we'll borrow from (TRL, verl, GEM).

## Stop conditions / when to ask the user

The plan runs autonomously except for these checkpoints:

1. **Approving each GPU job manifest** (file in `queue/pending/`).
2. **API budget for Axis 7** beyond the first teacher (`7a` = DeepSeek-R1 default).
3. **30B confirmation runs** (each is one approval).
4. **Final submission decisions** (which 2–3 adapters to submit).
5. **Unresolvable ambiguity** that no amount of code/web research clears up.

For everything else: continue.
