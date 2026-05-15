# All-Hard-Categories Axis B3 — Self-RAFT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a multi-task LoRA on baseline-generated correct CoTs (RAFT self-distillation). Replaces A1's broken `prompt → \boxed{answer}` direct training with `prompt+suffix → full_correct_continuation_with_thinking`, preserving Nemotron-3-Nano-4B's reasoning capability.

**Architecture:** Three stages, each with its own GPU-bounded job. (1) **Sample**: baseline 4B emits K=8 completions per prompt on a ~5400-prompt pool (mix of synth + real). (2) **Filter**: keep only completions where the extracted `\boxed{}` answer matches gold; flatten to a training parquet with `(id, prompt, answer, completion)` rows. (3) **Train**: SFT-with-completion-only-mask on the filtered corpus using the cipher_plan-validated stack (rank=32, all-linear, α=64, lr=2e-4 cosine, max_grad_norm=1.0, use_mamba_kernels=False).

**Tech stack:** Same as foundation: `vllm` (sampling + eval), `transformers + peft` (train), `pandas + pyarrow` (data), `pytest`, tmux on the home rig.

**Reference spec:** [docs/superpowers/specs/2026-05-15-all-hard-categories-design.md](../specs/2026-05-15-all-hard-categories-design.md)
**Reference baseline:** F6 EXP entry in HARD_CATEGORIES_LOG (real 6.83% / synth 20.67%).
**Reference failure:** A1 EXP-A1-all3 (no-CoT training collapsed outputs 2-100x; -1.4pp to -9pp).
**Reference protocol audit:** EXP-suffix-AB — with-suffix is correct for bit_manip + eq_num_*; no-suffix is correct for cipher; we accept the with-suffix loss for cipher/cryptarithm here and defer those to teacher-distillation in a follow-up.

**Out of scope for this plan:** teacher distillation for cipher + cryptarithm (deferred to B3b plan, written after B3 lands). Group C (CoT trace shape) and Group D (RL / test-time rerank) remain deferred.

---

## Task 1: Sample baseline K=8 on the smoke pool (validate pipeline)

**Files:**
- Reuse: `all_hard_categories_plan/data/raft/pool_smoke.parquet` (600 prompts × 6 cats × 100/cat — already built and committed)
- Output: `all_hard_categories_plan/runs/raft_smoke/samples.jsonl`

- [ ] **Step 1: Wait for GPU 2 or 5 to free** (≥ 14 GiB free, ≤ 20% util)

```bash
ssh 192.168.1.65 'nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader'
```

- [ ] **Step 2: Launch sampling**

```bash
ssh 192.168.1.65 "cd /home/kd/Desktop/proj/kaggle/nemotron && nohup bash -c \
  'CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   .venv/bin/python -m all_hard_categories_plan.ahc.sample \
     --split all_hard_categories_plan/data/raft/pool_smoke.parquet \
     --output all_hard_categories_plan/runs/raft_smoke/samples.jsonl \
     --k 8 --temperature 0.7 --max-tokens 2048 --gpu-memory-utilization 0.80' \
  > /tmp/ahc-raft-smoke.log 2>&1 &"
```

Expected wall: 15-25 min on a 4090 (600 prompts × K=8 via vLLM batched n-sampling).

- [ ] **Step 3: Verify per-category positive rates**

After sampling, rsync the output and inspect:

```bash
rsync -a 192.168.1.65:~/Desktop/proj/kaggle/nemotron/all_hard_categories_plan/runs/raft_smoke/ all_hard_categories_plan/runs/raft_smoke/
uv run python -m all_hard_categories_plan.ahc.filter_positives \
  --input all_hard_categories_plan/runs/raft_smoke/samples.jsonl \
  --output all_hard_categories_plan/runs/raft_smoke/train.parquet
```

Expected positive rates per category (rough projection from F6 baseline):
- bit_manipulation: ~80% prompt-level recall@K=8 (8% per-sample × 8 samples)
- equation_numeric_deduce: ~95%
- equation_numeric_guess: ~45%
- cipher: ~0-5%
- cryptarithm_deduce: ~3-8% (synth easier than real)
- cryptarithm_guess: ~0%

Decision gate: if per-category recall is roughly within ±20% of projection, proceed to Task 2. If it's wildly different (e.g., bit_manipulation is < 20% recall), debug the sampler before scaling.

- [ ] **Step 4: Commit smoke results**

```bash
git add all_hard_categories_plan/runs/raft_smoke/
git commit --only all_hard_categories_plan/runs/raft_smoke/samples.jsonl all_hard_categories_plan/runs/raft_smoke/samples.summary.json all_hard_categories_plan/runs/raft_smoke/train.parquet -m "ahc: B3 smoke sampling validates RAFT pipeline yields ..."
```

---

## Task 2: Full RAFT sampling on the 5411-prompt pool

**Files:**
- Reuse: `all_hard_categories_plan/data/raft/pool_full.parquet` (5411 prompts)
- Output: `all_hard_categories_plan/runs/raft_full/samples.jsonl`, `train.parquet`

- [ ] **Step 1: Queue GPU job** (assumes Task 1 validated yields)

```yaml
# all_hard_categories_plan/queue/pending/JOB-AHC-B3-sample.md
id: JOB-AHC-B3-sample
axis: B3_raft_self_distill
variant: full_pool_sample
hypothesis: "Baseline 4B sampling K=8 at temp=0.7 on 5411 puzzles yields ~3000-5000 positive (prompt, correct CoT) pairs across the 4 categories where baseline is non-zero (bit_manip, eq_num_d/g, cryptarithm_d). Cipher and crypta_g remain at ~0% recall; deferred to teacher-distill (B3b)."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "<idx — PCI_BUS_ID ordering required>"
estimated_wall: "~1.5-2.5h (5411 prompts × K=8 = 43288 generations via vLLM batched n-sampling; ~150 toks/s effective)"
training_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.sample \
    --split all_hard_categories_plan/data/raft/pool_full.parquet \
    --output all_hard_categories_plan/runs/raft_full/samples.jsonl \
    --k 8 --temperature 0.7 --max-tokens 2048 --gpu-memory-utilization 0.80
eval_command: |
  uv run python -m all_hard_categories_plan.ahc.filter_positives \
    --input all_hard_categories_plan/runs/raft_full/samples.jsonl \
    --output all_hard_categories_plan/runs/raft_full/train.parquet \
    --keep-top-k-per-prompt 2
success_criterion: "samples.jsonl + train.parquet exist; per-category recall@K reported in samples.summary.json; train.parquet has >= 2000 rows (rough floor for adapter training to be meaningful)"
rollback: "rm -rf all_hard_categories_plan/runs/raft_full/"
```

- [ ] **Step 2: Run, monitor, filter**

Run analogous to smoke; expect ~2h wall. After completion, run `filter_positives` to materialise `train.parquet`.

---

## Task 3: Train the RAFT adapter

**Files:**
- Create: `all_hard_categories_plan/runs/B3_raft_full/config.yaml`
- Use: `all_hard_categories_plan/data/raft/pool_full.parquet`'s downstream `train.parquet`

- [ ] **Step 1: Write the config**

```yaml
exp_id: B3_raft_full
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
data: all_hard_categories_plan/runs/raft_full/train.parquet
output_dir: all_hard_categories_plan/runs/B3_raft_full
lora:
  r: 32
  alpha: 64
  dropout: 0.0
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
training:
  num_train_epochs: 2
  per_device_train_batch_size: 1     # max_seq is now larger (CoT-included); reduce to fit
  gradient_accumulation_steps: 8
  learning_rate: 0.0002
  lr_scheduler_type: cosine
  warmup_ratio: 0.05
  weight_decay: 0.0
  max_grad_norm: 1.0
  logging_steps: 10
  save_steps: 500
  seed: 42
  bf16: true
  max_seq_length: 6144   # was 4096 in A1; need more for CoT
  optim: adamw_torch
  gradient_checkpointing: true
```

- [ ] **Step 2: Queue and launch JOB-AHC-B3-train manifest**

```yaml
id: JOB-AHC-B3-train
axis: B3_raft_self_distill
variant: full_train
hypothesis: "Training on baseline-sampled correct CoTs (filtered positives) lifts the 4 non-zero categories (bit_manip, eq_num_d/g, cryptarithm_d) by ≥ +5pp each on real and synth holdouts vs F6 baseline, WITHOUT the catastrophic output collapse A1 showed."
estimated_wall: "~30-60 min train (depends on filtered corpus size, expected ~2k-5k rows) + ~25 min eval real + ~10 min eval synth = ~1-2h total"
training_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.train_sft \
    --config all_hard_categories_plan/runs/B3_raft_full/config.yaml
eval_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/splits/holdout_all.parquet \
    --backend vllm \
    --adapter all_hard_categories_plan/runs/B3_raft_full/adapter \
    --output all_hard_categories_plan/runs/B3_raft_full/eval_real.json \
    --exp-id B3_raft_full_real \
    --store-per-row
followup_eval_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/synth/baseline_holdout.parquet \
    --backend vllm \
    --adapter all_hard_categories_plan/runs/B3_raft_full/adapter \
    --output all_hard_categories_plan/runs/B3_raft_full/eval_synth.json \
    --exp-id B3_raft_full_synth \
    --store-per-row
success_criterion: "≥ +5pp absolute lift on at least 3 of 6 categories on real AND on synth; no category regresses below baseline by more than 2pp (sanity guard)."
rollback: "rm -rf all_hard_categories_plan/runs/B3_raft_full/"
```

- [ ] **Step 3: Compute lifts vs baseline + log entry**

After eval, compute per-category lifts vs F6, write `EXP-B3-raft` entry in HARD_CATEGORIES_LOG, evaluate gate.

---

## Task 4: If RAFT plateaus on cipher / cryptarithm → write B3b teacher-distill plan

**Files:**
- Create: `docs/superpowers/plans/2026-05-15-all-hard-categories-axes-B3b-teacher.md`

Conditional on EXP-B3-raft showing cipher / crypta_g still at 0% (expected). The teacher-distill plan uses one of the rig-local strong models:
- **Qwen3-Next-80B-A3B-Thinking-FP8** (currently active in eqnum_plan's pipeline; strongest reasoning model on rig)
- Nemotron-Cascade-2-30B-A3B (used by cipher_plan)
- DeepSeek-R1-Distill-Qwen-32B-AWQ-4bit (used by eqnum_plan)

Same pipeline as B3: sample (with the teacher), filter via verifier+gold, train on (prompt → teacher CoT). Specifically scope to cipher + cryptarithm_deduce/guess.

(Plan details fleshed out only after B3 results land — placeholder here.)

---

## Self-Review

- **Spec coverage**: This plan implements the B3 self-RAFT axis explicitly mentioned as the pivot in EXP-A1-all3. Cipher + cryptarithm_guess handled by deferred B3b teacher track.
- **Placeholder scan**: `<idx>` in manifests = user-filled at approval, mirrors existing pattern. Per-category projection ranges are rough; precise yields measured at Task 1 smoke run.
- **Type consistency**: `train_sft.format_row` supports `completion` field; tests cover it (test_filter_positives.test_train_sft_format_uses_completion_when_present). `load_rows` picks up completion column transparently.
- **Cross-axis consistency**: Inference protocol (chat template + `Therefore, the final answer is \boxed{` suffix) IDENTICAL to F6 baseline and A1 — so lift calculations are apples-to-apples.

## Execution Handoff

Plan saved. Execution path:

**Recommended — inline**: I run Task 1 (smoke sample) the moment GPU 2 or 5 frees; on success, I queue Task 2 (full sample) and Task 3 (train+eval). All on GPU 2/5 (already approved). No additional approvals needed unless B3 plateaus and teacher-distill becomes necessary.

**Alternative — sub-agent dispatch**: dispatch a fresh sub-agent per task. Slower turnaround on tight feedback loop; only useful if I'm context-pressured.
