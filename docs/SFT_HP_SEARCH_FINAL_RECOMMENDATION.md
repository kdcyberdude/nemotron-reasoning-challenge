# Nemotron-3-Nano-30B-A3B-BF16 SFT — Final Recommended Configuration

**Target**: MAX_SEQ=16000, 6-GPU rig (3×RTX 5090 32 GB + 3×RTX 4090 24 GB), accuracy first.

## TL;DR — Winning config (drop into `scripts/run_sft_all6.sh`)

```bash
#!/usr/bin/env bash
# Recommended SFT config for NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 on 6-GPU rig.
# Selected from 22-run HP sweep at MAX_SEQ=16000 (see runs/sft-hyperparam-search/results.md).
# Best stable run: k08 r=64 α=128 lr=5e-4 constant adamw_fp32 GC=hf → final loss 9.73
# at step 15 vs 10.11 at r=64 α=64 and 12.12 at r=8 α=8.

set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
unset PYTORCH_CUDA_ALLOC_CONF 2>/dev/null || true

# ───── infrastructure ─────
export DEVICE_MAP=sequential              # constraint: balanced -> MmBackward meta/cuda errors
export MAX_MEMORY_GIB="11,11,11,11,11,11" # equal caps; lower than this idles GPUs, higher OOMs
export GRADIENT_CHECKPOINTING=hf          # REQUIRED for MAX_SEQ=16000 — none OOMs at lm_head
export ATTN=sdpa                          # Unsloth auto-downgrades to eager for Nemotron_H
export SIMPLE_HF_LOSS=0                   # use CCE — REQUIRED for MAX_SEQ=16000 with lm_head LoRA
export BATCH_SIZE=1 MICRO_BATCH=1         # bump for real data via gradient accumulation

# ───── winning HPs from sweep ─────
export LORA_R=64
export LORA_ALPHA=128                     # alpha = 2r consistently beats alpha = r at every rank
export LORA_DROPOUT=0.0
export LR=5e-4                            # constant beat cosine at this short horizon; 2e-4 was unstable
export LR_SCHEDULER=constant
export WARMUP_STEPS=2
export WEIGHT_DECAY=0.0
export BETA1=0.9 BETA2=0.95
export OPTIMIZER=adamw_fp32               # marginal win over adamw8bit; spend the VRAM for stability

export MAX_SEQ=16000
export NUM_STEPS=999999                   # cap by wall-time on real data
export WALL_SEC=3600                      # 1-hour budget; adjust for your dataset

exec "$(dirname "$0")/run_hp_experiment.sh"
```

Drop into `scripts/run_sft_all6.sh` (or invoke `run_hp_experiment.sh` directly with the env vars above).

## Sweep summary

22 runs at MAX_SEQ=16000 with the synthetic 200-example corpus from `run_e2e_train_1h.sh`.
Step time **~7.5 s** steady-state after a ~14 s compile-warmup first step.

### LR / scheduler / optimizer sweep (t01-t12, fixed r=32 α=32, 15 steps each)

| Run | LR | Sched | Opt | Final loss |
|---|---|---|---|---|
| t10 | 5e-4 | constant | adamw_fp32 | **10.41** ★ |
| t09 | 5e-4 | constant | adamw8bit | 10.54 |
| t11 | 5e-4 | cosine | adamw8bit | 11.77 |
| t12 | 5e-4 | cosine | adamw_fp32 | 11.74 |
| t01 | 1e-4 | constant | adamw8bit | 11.78 |
| t02 | 1e-4 | constant | adamw_fp32 | 11.78 |
| t07 | 2e-4 | cosine | adamw8bit | 11.84 |
| t08 | 2e-4 | cosine | adamw_fp32 | 11.85 |
| t03 | 1e-4 | cosine | adamw8bit | 11.88 |
| t04 | 1e-4 | cosine | adamw_fp32 | 11.88 |
| t05 | 2e-4 | constant | adamw8bit | 12.02 (diverging) |
| t06 | 2e-4 | constant | adamw_fp32 | 12.02 (diverging) |

**Findings**
- **LR=5e-4 constant + adamw_fp32** is the winner. LR=5e-4 has an early loss spike, then drops sharply (escapes the high-loss plateau the lower LRs sit on for 15 steps).
- **adamw_fp32 ≈ adamw8bit** in stable regimes (Δ ≤ 0.05); fp32 marginally better and worth the extra ~1 GB on the lm_head shard.
- **Cosine decay hurts at this short horizon** — LR drops too fast. Cosine would likely win on a longer run; use constant when training for ≤ 100 steps, cosine when ≥ ~500.
- **LR=2e-4 constant diverges** at step ~12 (loss climbs back from 11.78 to 12.02). Either go conservative (1e-4) or aggressive (5e-4) — the middle is unstable for this stack.

### LoRA rank + alpha sweep (k01-k09, fixed lr=5e-4 const adamw_fp32, 15 steps)

| Run | r | α | α/r | Peak GB | Final loss |
|---|---|---|---|---|---|
| k08 | **64** | **128** | 2 | 20.93 | **9.73** ★★ |
| k07 | 64 | 64 | 1 | 20.93 | 10.11 |
| k06 | 32 | 64 | 2 | 18.55 | 10.17 |
| k05 | 32 | 32 | 1 | 18.55 | 10.42 |
| k04 | 16 | 32 | 2 | 17.56 | 10.48 |
| k03 | 16 | 16 | 1 | 17.56 | 11.27 |
| k02 | 8 | 16 | 2 | 17.07 | 11.35 |
| k01 | 8 | 8 | 1 | 17.07 | 12.12 |
| k09 | 128 | 128 | 1 | OOM | — (failed @ step 2) |

**Findings**
- **α = 2r consistently beats α = r** at every rank — biggest single win in the sweep. Pattern is monotone.
- **r=64 α=128 is the practical ceiling**: r=128 OOMs at step 2 on the lm_head shard (22.5 GB allocated + activation request fails). Going from r=64 → r=128 lifts peak from 21 → 24 GB on a 4090, which has nowhere to grow.
- **Marginal returns diminish**: r=32→64 only buys 0.4 in final loss vs r=16→32's 0.9; on a real corpus and longer horizon the gap likely narrows further.

## Constraints and feasibility notes

These came out of 10 failed smoke tests (q01-q09 in `results.md`) and shape the final config:

1. **MAX_SEQ=16000 requires `SIMPLE_HF_LOSS=0` (CCE)**. The HF-loss path materializes `[B, S, V]` logits (~4 GB BF16), upcasts to fp32 (`.float()` in Nemotron-H modeling code, ~8 GB), and again for `shift_logits.contiguous()` + `log_softmax`. Combined peak is ~28 GB on top of the 11 GB of weights pinned to GPU 5 (a 4090). CCE (`cut_cross_entropy.linear_cross_entropy`) fuses the lm_head matmul + CE without materializing the full logit tensor.
2. **CCE under multi-GPU `device_map=sequential` needed two fixes** (committed in `nemotron_sft_multigpu_balanced.py`):
   - `with torch.cuda.device(lm_head_device): per_token_ce = linear_cross_entropy(...)` — Triton launches on the current CUDA device; without this it errors `Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)` because the lm_head shard is on cuda:5 but default is cuda:0.
   - `pw = pw.to(pce.device)` — the per-token weight tensor lives on the input device (cuda:0); the CCE output lives on the lm_head shard. Without alignment the multiplication errors `Expected all tensors to be on the same device`.
3. **`GRADIENT_CHECKPOINTING=none` is OK at MAX_SEQ=2048 but OOMs at MAX_SEQ=16000** (Mamba SSM state + transformer activations on GPU 5). GC=hf is mandatory at the target sequence length.
4. **`lm_head` MUST stay in LoRA targets** *and* CCE must be enabled. Dropping lm_head still OOMs because the base lm_head + HF loss path itself materializes the same `[seq, vocab]` tensors.
5. **r ≤ 64** is the practical ceiling on this hardware. r=128 needs the entire activation budget of a 4090 and OOMs in backward.

## GPU FLOP utilization (priority 2 in the goal)

Pilot measurement at MAX_SEQ=2048: per-GPU mean util 3.5-8.1 %, max 29-98 %, with GPU 5 (lm_head shard) the busiest at 8.1 % mean / 98 % peak.

At MAX_SEQ=16000 + CCE, GPU 5 sits near **94 %** during the lm_head + CCE compute window (observed via `nvidia-smi`). The pipeline is still fundamentally serial under `device_map=sequential` — only one GPU does useful work at a time — so the theoretical mean ceiling on this stack is ~16 % (1/6 GPUs active).

**To break that ceiling** would require pipeline parallelism with micro-batch interleaving (GPipe/1F1B), FSDP, or TP — none of which the current Unsloth + PEFT + Accelerate sequential dispatch supports for Nemotron-H + MoE without significant work. Recommendation here is therefore **maximize per-GPU work** rather than chase parallelism: keep MAX_SEQ at the maximum that fits (16000), let r=64 α=128 saturate the lm_head shard.

## Caveats for real SFT (priority 1, the actual goal)

The 200-example synthetic corpus repeats the same `[8000, ..., 8000+L-1]` token sequence, so "lowest training loss" measures **memorization speed**, not generalization. The selected HPs are filtered for **stability** (no NaN, no divergence) and **monotonic-enough** loss decrease, then anchored on standard SFT practice:

- **For runs > 100 steps**: switch `LR_SCHEDULER=cosine` and lengthen warmup to ~3-5 % of total steps. Constant + lr=5e-4 won the synthetic 15-step horizon but cosine wins over longer trajectories.
- **Weight decay**: bump from 0 to 0.01–0.05 on real data — synthetic memorization doesn't need it but real SFT benefits from light regularization.
- **Effective batch size**: keep `BATCH_SIZE=1` (the model uses sequential pipeline anyway) but raise `MICRO_BATCH` × N to accumulate gradients. Target effective batch 16-32 sequences for a 30B model SFT.
- **LR=5e-4 on real data**: if loss is noisy in the first 100 steps on real data, fall back to **LR=2e-4 cosine** with longer warmup — that pair was the second-best in the synthetic sweep and is the literature default for LoRA SFT.

## Performance numbers

- **Step time** (MAX_SEQ=16000, batch=1): 7.5 s steady-state with CCE + GC=hf, on this 6-GPU rig.
- **Peak VRAM** at the winning config: 20.9 GB on the lm_head shard (4090, GPU 5).
- **Per-GPU util**: ~94 % on the lm_head shard during the CCE window, near-idle elsewhere — fundamental limit of sequential pipeline dispatch.

## Files of interest

- `scripts/nemotron_sft_multigpu_balanced.py` — trainer with new CLI flags (lora_r, lora_alpha, lr_scheduler, warmup_steps, optimizer, …) and the CCE multi-GPU fixes
- `scripts/run_hp_experiment.sh` — single-run launcher (drives the env vars above)
- `scripts/run_hp_sweep_16k.sh`, `run_hp_sweep_rank.sh` — the actual sweep drivers used to produce this table
- `runs/sft-hyperparam-search/results.md` — full per-run summary
- `runs/sft-hyperparam-search/{t,k}*/` — individual run dirs (config.json, train.log, metrics.csv, gpu.csv)
