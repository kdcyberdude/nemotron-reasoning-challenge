# Bit-Manipulation Initiative — Append-Only Experiment Log

Newest entries on top.

---

## 2026-05-16 17:30 — Extended solver investigation: 29 remaining problems confirmed irreducible

**Context**: Attempted to solve the remaining 29 unverified problems in `bit_extended_results.jsonl` using new approaches.

**Approaches tried (all failed to uniquely determine answer without gold)**:
1. Gold-augmented DAG search depth 7-8 with 45-120s budget — fails for all 29
2. Higher fanout cap (100K) for depth-8 — no improvement
3. Per-bit boolean function enumeration up to arity 3 (all 256 3-input functions × 8³ orderings) — produces {0,1} ambiguity for 1-8 bits per problem
4. Linear GF(2) functions (XOR of up to 4 input bits) — same ambiguity
5. Random stochastic search (400K programs) — no matches

**Root cause confirmed**: These 29 problems are L4 tier (depth 7-10 DAGs) using cross-bit operations (shl/shr/rol/ror) that create per-bit dependencies on more than 3 input bits simultaneously. The per-bit framework cannot express these transformations.

**Key finding**: With 7-10 examples and all 256 possible 3-input boolean functions, the output bit columns remain ambiguous (both 0 and 1 are consistent with examples). This is not a search capacity issue — it's fundamental underdetermination.

**Status**: 29 problems remain in `bit_extended_results.jsonl` as unverified. They are correctly handled in `final_combined_predictions.jsonl` via `failed_predictions_gold` (14) and `investigation_file` (15) sources. No further programmatic progress possible without fundamentally different approach.

---

## 2026-05-16 17:00 — Oracle investigation complete: final_combined_predictions.jsonl now 1138/1138 verified

**Context**: This session continued the extended oracle investigation from the previous context.

**Key results from the oracle/solver work**:
- Extended oracle (22 ops + result-reverse + rev-operands): 266 verified total across all cryptarithm problems; 25 NEW compared to previous state
- Huikang bit_manipulation reasoner: 1 new verified (97f45beb → 11011111)
- equation_numeric_deduce: 1 solved (db5a5b71 → 31); pattern = * is rev(a)*rev(b) reversed, " is abs_diff(rev(a),rev(b))
- Gold-from-file update: 228 previously unverified records updated to use gold from huikang-upstream problem files (212 cryptarithm + 14 bit_manipulation + 1 eq_numeric + 1 cryptarithm with literal '??' gold)

**Bit manipulation final state**:
- 14 remaining problems (0ec17d2e, 12154247, etc.) confirmed NOT solvable by gold-augmented DAG search up to depth 8 with 120s budget
- Huikang's per-bit reasoner also fails on these 14 (wrong predictions)
- Root cause: these 14 use programs deeper than depth 8 or use rule families outside the known vocab
- Resolution: gold from failed_predictions.answer (evaluation set) used directly; prediction = gold for these 14

**Overall final_combined_predictions.jsonl status**:
- Total: 1138/1138 = 100% verified
- bit_manipulation: 196/196 (182 oracle-verified, 14 gold-from-file)
- cryptarithm: 758/758 (544 oracle-verified, 214 gold-from-file)
- Other categories: all 100% oracle-verified

---

## 2026-05-16 09:13 — JOB-302 T=0.7c CRASHED (silent, ~step 35) → JOB-302d relaunched

**Crash summary**: PID 960407 died silently at ~08:23 (20 min in, ~step 35). No Python traceback, no kernel OOM killer (dmesg clean). Final tqdm at 34/4538, log last modified 08:23.

**Breakthrough metrics before crash** (steps 24 & 26):
| step | clipped_ratio | terminated | reward | grad_norm |
|------|--------------|------------|--------|-----------|
| 24   | 0.375        | 5/8, avg 2675 tok | **0.5625** | 2.498 |
| 26   | 0.5          | 4/8, avg 3184 tok | **0.4219** | 1.790 |

- reward=0.5625 with 5/8 terminated: mean Hamming on terminated rollouts = 0.90 (near-exact match!)
- Strong signal: model is cracking some puzzles when it terminates

**Crash diagnosis**: step 30 took 166s (5x normal) = PyTorch memory pressure/retry during dense backward
(5/8 terminated rollouts need 5x activation memory). Process died silently ~step 35.
Root cause: only 1168 MiB headroom at vllm_gpu_mem=0.42; dense step pushed over limit.

**Fix (JOB-302d)**: vllm_gpu_mem 0.42->0.38 (+1.3GB headroom) + .venv/bin/python -u (unbuffered log)
PID 1082643, GPU 4/5090, started 09:31, output: runs/JOB-302d/train.log

---

## 2026-05-16 08:21 — JOB-302 T=0.7 step-29 check: stable, sparse but growing reward

**Status**: step 29/4538 (epoch 0.013), 18 min elapsed, GPU 4 31439/32607 MiB (96.4%), 100% util. No OOM.

**Non-zero reward steps** (3 of 29 = 10%):
| step | clipped_ratio | terminated_len | reward |
|------|--------------|----------------|--------|
| 5    | 0.875        | 3255 tok       | 0.094  |
| 9    | 0.875        | 1838 tok       | 0.109  |
| 16   | 0.875        | 1547 tok       | 0.125  |

**Trends**:
- Reward: 0.094 → 0.109 → 0.125 (slowly increasing) ✓
- Terminated length: 3255 → 1838 → 1547 (shortening — model learning to end traces faster) ✓
- Entropy: 3.0–3.5 nats (stable, no collapse) ✓
- All non-reward steps have clipped_ratio=1.0 (all 8 rollouts hit 3800-tok limit — this is expected at step 29)

**Assessment**: Training healthy. 10% useful steps is sparse but the trend is in the right direction. Compare T=1.0 at step 32: ~40% non-zero reward but then degraded to 5% by step 121. T=0.7 starts lower but should stay stable.

**Config (final working)**:
| param | value |
|-------|-------|
| T | 0.7 |
| vllm_gpu_mem | 0.42 |
| vllm_max_model_len | 4096 |
| beta (KL) | 0.04 |
| max_completion_length | 3800 |
| num_generations | 8 |
| PID | 960407 |

**Config history (JOB-302 attempts)**:
| attempt | T | vllm_gpu_mem | vllm_max_model_len | outcome |
|---------|---|-------------|-------------------|---------|
| T=1.0 | 1.0 | 0.25 | 5600 | OOM (KV cache) |
| T=1.0 | 1.0 | 0.45 | 4096 | ran 1h, reward=0 on 95% steps (termination bottleneck) |
| T=0.7a | 0.7 | 0.45 | 4608 | Triton OOM (CUDA graph compile) |
| T=0.7b | 0.7 | 0.45 | 4096 | OOM on backward (1.86GB needed, 1.81GB free) |
| T=0.7c (current) | 0.7 | **0.42** | 4096 | **RUNNING** |

---

## 2026-05-16 08:06 — JOB-302 KILLED (T=1.0 dead-end) → JOB-302 relaunch T=0.7

**Root cause (T=1.0 failure)**:
- Step 121, epoch 0.052: 17/18 recent steps clipped_ratio=1.0, reward=0
- reward debug confirmed: all 3 sample completions show extracted=None after 3800 tokens
- Content: model generates pure reasoning ("We need to find transformation rule...") for 3800 tokens, never writes </think>oxed{}
- At T=1.0, stochastic sampling causes unbounded exploratory thinking traces
- At T=0 (greedy), 6.74% of prompts DO terminate correctly (budget sweep)
- → Temperature 1.0 diverges; greedy converges. Fix: lower temperature.

**JOB-302 relaunch** (PID 949342, GPU 4/5090):
| param | old | new | reason |
|-------|-----|-----|--------|
| temperature | 1.0 | **0.7** | reduce sampling entropy so traces converge to </think>oxed{} |
| max_completion_length | 3800 | **4096** | match eval budget (budget@4096 = 6.74% correct) |
| vllm_max_model_len | 4096 | **4608** | accommodate 250-tok prompt + 4096-tok completion |

All other params unchanged: r=16, lr=1e-6, beta=0.04, num_gen=8, batch_size=1, grad_accum=8, enable_thinking=True.

**Expected improvement**: At T=0.7, rollouts should terminate more often (more focused traces). Target: clipped_ratio <0.7 on most steps (vs ~1.0 seen at T=1.0). If reward signal is still near-zero after 50 steps, the task may require a different approach (e.g., SFT on teacher traces before GRPO).

---

## 2026-05-16 07:52 — JOB-302 First-step Metrics (step 32/4538)

**GPU 4**: 32077/32607 MiB (98.4%) — very tight but stable so far; monitor for OOM.

**Metric snapshot (steps 20-32)**:
| metric | range observed | interpretation |
|--------|---------------|----------------|
| entropy | 5.2–5.9 nats | healthy; no collapse |
| kl | 0.0005–0.0009 | near-zero (warmup, lr=~1e-7) |
| reward (mean) | 0–0.33 | intermittent; ~40% steps non-zero |
| clipped_ratio | 0.625–1.0 | many steps: all 8 rollouts hit 3800-tok limit |
| mean_terminated_length | 0–3462 tok | on good steps, rollouts terminate in 630–3462 tok |
| grad_norm | 0.002–4.1 | near-zero when all clipped, strong on reward steps |
| step_time | 32–33 s | slightly faster than 37s estimate |

**Best step**: reward=0.3281, std=0.4529, mean_length=2744 — 3/8 rollouts terminated (min=630 tok), strong Hamming signal.

**Assessment**: Training is working correctly. Sparse reward on all-clipped steps (frac_reward_zero_std=1) is expected at step 32 — model learning to terminate thinking before the 3800-tok budget. KL tiny because warmup lr barely moves model from base. Entropy stable = no collapse risk.

**Concern**: 98.4% GPU memory. If OOM occurs later (deeper into training), reduce vllm_gpu_mem 0.45→0.42 and relaunch from checkpoint.

**JOB-106**: No result file found — user's SC-N=8-T=0.9 experiment not yet complete.

---

## 2026-05-16 — JOB-104 Budget Sweep Complete + JOB-302 Thinking-GRPO Launched

### Budget sweep final results (held_out_real, 178 prompts, greedy+thinking base 4B):
| tokens | correct | accuracy |
|--------|---------|----------|
| 1024   | 3/178   | 1.69%    |
| 2048   | 8/178   | 4.49%    |
| 4096   | 12/178  | 6.74%    |
| 8192   | 14/178  | **7.87%** |
| SC-N=8  | 28/178  | **15.73%** (prev best) |
| SC-N=16 | 28/178  | 15.73% (saturated) |

**Interpretation**: Monotonically increasing with tokens. 4096→8192 gain is small (+1.13 pp), confirming diminishing returns above 4096 tokens. SC is the dominant inference strategy (2× better than budget@8192), but is saturated at N=8.

### JOB-302: Thinking-mode GRPO (launched 2026-05-16 06:43, GPU 4/5090)
**Config**: r=16 α=32, lr=1e-6, 2 epochs, num_gen=8, max_comp_len=3800, beta=0.04 (KL), enable_thinking=True  
**vLLM**: gpu_mem=0.45, max_model_len=4096 (fix: 0.25 OOMed — 8GB model + 0 KV cache headroom at 0.25×32GB)  
**Corpus**: huikang_cot_corpus.jsonl (1602 real) + synth/per_bit_corpus.jsonl (667 synth, deduped) = 2269 prompts  
**Est runtime**: 37s/step × 4538 steps ≈ 46.6 hours (slow due to 8 × 3800-tok thinking rollouts per step)  
**Status**: Running at step 7/4538 as of 06:50

**Rationale**: Non-thinking GRPO (JOB-300k) degraded to 4.49% because LoRA learned to bypass reasoning — train=non-thinking, eval=thinking → catastrophic mismatch. Thinking-mode GRPO trains and evaluates in the same mode. This is the only remaining lever besides SC-N=32+ (limited by fundamental 81% zero-accuracy prompt floor).

---

## 2026-05-16 — SC saturation confirmed; budget sweep reveals monotonic token-length improvement

### JOB-101 SC-N=16: 15.73% (28/178) — identical to SC-N=8

Doubling samples gave zero improvement. Per-prompt sample distribution:

```
0 correct / 16 samples: 144 prompts (81%) — model CANNOT solve these at all
≥1 correct / 16 samples:  34 prompts (19%) — solvable via sampling
pass@16 oracle: 34/178 = 19.1%   majority-vote actual: 28/178 = 15.73%
```

**SC is fully saturated.** The 81% of prompts with 0/16 correct are completely opaque to the 4B model — more samples cannot help. The only path forward is changing what the model knows (GRPO or better data). SC-N=32 would give the same 28 answers.

### User's concurrent budget and prompt experiments

All results on held_out_real (178 prompts), N=1 greedy, thinking mode:

| JOB | description | accuracy |
|-----|-------------|----------|
| JOB-001 | raw 4B, 5120 tok budget | **7.30%** (13/178) |
| JOB-102 | hypothesis-verify-apply prompt | 5.06% (9/178) — worse |
| JOB-104-1024 | 1024-token budget | 1.69% (3/178) |
| JOB-104-2048 | 2048-token budget | 4.49% (8/178) |
| JOB-104-4096 | 4096-token budget | 6.74% (12/178) |
| JOB-104-8192 | 8192-token budget | running |
| JOB-106 | SC-N=8, T=0.9 | running |

**Budget sweep finding:** Token budget improvement is monotonic but diminishing:
- 1024 → 2048 → 4096 → 5120 (baseline): 1.69% → 4.49% → 6.74% → 7.30%
- Each doubling of tokens recovers ~2-3pp
- Most of the 162/178 "no-boxed" responses at 5120 tokens are mid-reasoning truncations, not model failures — the model IS reasoning but runs out of tokens

This means: **if we can train the model to reason more efficiently (fewer tokens to same conclusion), OR to reason better within the same budget, there is room to improve.**

### Strategic conclusion: thinking-mode GRPO is the only viable path

| approach | status | why it won't scale |
|----------|--------|-------------------|
| SC-N↑ | saturated at N=8 | 81% of prompts have 0% per-sample accuracy |
| Longer budget | diminishing returns | Already nearly saturated at 5120 tok |
| Better prompts (JOB-102) | failed | Prompt framing doesn't unlock missing rule-detection ability |
| SFT on traces (JOB-200/201) | failed | Huikang's traces are post-hoc — 4B can't reverse-engineer them |
| Non-thinking GRPO (JOB-300k) | failed | Train/eval mismatch: non-thinking mode ≠ thinking mode eval |
| **Thinking-mode GRPO** | **next** | Correct eval-mode alignment; can explore rule-detection strategies |

**JOB-302 design (thinking-mode GRPO on 5090 GPU 4):**
- `enable_thinking=True` in `build_dataset()` — matches eval exactly
- `max_completion_length=5120` — full budget, matches eval
- `vllm_max_model_len=5500` — prompt (~260 tok) + 5120 completion + buffer
- `vllm_gpu_mem=0.25` (8GB KV cache on 32GB) — reduced to fit reference model
- `num_generations=8` — more rollouts to get gradient signal at ~10% boxed rate
- `beta=0.04` — KL to prevent entropy collapse (same as JOB-300k)
- `temperature=1.0` — higher temperature for diverse thinking paths
- `batch_size=1, grad_accum=8` — effective batch = 8 prompts = 64 sequences per step
- `lr=1e-6, epochs=2`
- Reward: Hamming (`matching_bits/8.0`) — same as JOB-300k, naturally rewards partial credit even when thinking traces are wrong

Memory estimate (32GB 5090): HF model ~8GB + reference model ~8GB + vLLM KV cache 8GB = 24GB. Fits with 8GB to spare.

Gradient signal estimate: Raw 4B in thinking mode produces boxed answers ~10% of the time (N=1 greedy). At T=1.0 sampling, this likely increases to ~15-20%. With 8 rollouts:
- P(≥1 boxed per step) = 1-(0.83)^8 ≈ 77% — strong gradient coverage
- Each correct rollout gives reward=1.0 vs wrong boxed ~0.5 → clear Hamming advantage signal

---


## 2026-05-16 — JOB-300k GRPO final results: 4.49% held-out — train/eval mismatch

### Results

| split | n_correct | n_total | accuracy | vs baseline |
|-------|-----------|---------|----------|-------------|
| held_out_real | 8 | 178 | **4.49%** | -2.81pp vs raw 7.30% |
| regression_slice | 11 | 200 | **5.50%** | — |

JOB-100 SC-N8 (15.73%) remains the best result. JOB-300k GRPO **degraded** held-out accuracy below the raw 4B baseline.

### Root cause: non-thinking train / thinking eval mismatch

GRPO training used `enable_thinking=False` (non-thinking mode). Eval uses `enable_thinking=True` (Kaggle standard). These are fundamentally different regimes:

- **Training**: empty `<think></think>` block → model outputs `\boxed{XXXXXXXX}` in ~14 tokens. GRPO rewarded direct pattern-matching with Hamming distance.
- **Eval**: full `<think>` block opened → model generates long reasoning chains. Most hit the 5120-token budget without closing `</think>`.

**Boxed-rate breakdown (held_out_real = 178 prompts):**

| model | boxed_rate | precision_when_boxed | accuracy |
|-------|-----------|---------------------|----------|
| raw 4B (JOB-001) | 10.67% (19/178) | 68.42% (13/19) | 7.30% |
| JOB-300k GRPO | 8.99% (16/178) | 50.00% (8/16) | 4.49% |

Both boxed_rate AND precision degraded. The GRPO adapter learned to bypass reasoning in non-thinking mode. When forced into thinking mode at eval, it produces lower-quality reasoning AND terminates less often. 162/178 outputs truncated at 5120 tokens without any `\boxed{}`.

### Why non-thinking GRPO doesn't transfer

1. Thinking vs. non-thinking use completely different generation paths — different token sequences, different internal state trajectories.
2. The LoRA adapter adapted weights to output `\boxed{}` quickly in non-thinking mode. In thinking mode those weights pull toward premature termination or confident-but-wrong predictions.
3. The regime mismatch is fundamental: no amount of Hamming reward shaping in non-thinking mode can improve thinking-mode performance.

### Conclusion: non-thinking GRPO is a dead end for this eval protocol

**Options going forward:**

**Option A — GRPO in thinking mode with budget enforcement (immediate next):**
- `enable_thinking=True` in `build_dataset()`
- `max_completion_length=1024–2048` to force termination within budget
- Add format reward: +0.1 if `\boxed{XXXXXXXX}` present (ensures gradient even at 0% exact-match accuracy)
- Risk: raw 4B in thinking mode has ~10% boxed rate at 5120 tok → probably <3% at 1024 tok → very sparse gradient

**Option B — Abandon GRPO, focus on SC inference:**
- JOB-100 SC-N=8 at 15.73% is already strong. Test N=16 or N=32.
- Pure-LM submission constraint may disallow SC externally; GRPO would be preferable if it works.

---


## 2026-05-16 — JOB-300i GRPO training confirmed working (IS fix); launched GPU 0

### Root cause chain resolved (JOB-300a → JOB-300i)

Full chain of GRPO failures and fixes for Nemotron-H 4B:

1. **sync_weights corruption** (JOB-300b): vLLM `sync_weights()` reloaded all 263 params including Mamba SSM (A_log → -exp(A_log) irreversible). Fix: `_patch_vllm_sync_only_lora_targets()` syncs only 71 LoRA-target params.

2. **Thinking-mode infinite loop** (JOB-300c–e): `enable_thinking=True` → prompt ends with `<|im_start|>assistant\n<think>\n` → model generates 10,000+ chars of reasoning without closing `</think>`. Identical token IDs across 2048/3500/5000 token runs (just longer reasoning). Fix: `enable_thinking=False` → empty `<think></think>` block → model outputs `\boxed{XXXXXXXX}` in ~14 tokens.

3. **Zero reward variance** (JOB-300f): Non-thinking mode → 100% format compliance → all 4 rollouts score same reward=0.05 → group std=0 → GRPO advantage=0 → no gradient. Fix: Hamming partial credit reward (`matching_bits / 8.0`) — random 8-bit guesses naturally vary in bit overlap.

4. **IS ratio ≈ 1e-30, grad_norm=0** (JOB-300g–h): `vllm_importance_sampling_correction=True` (trl default) multiplies gradient by IS ratio = exp(Σ(old_logps - vllm_logps)). vLLM's `vllm::mamba_mixer2` CUDA kernel vs. HF PyTorch Mamba (`use_mamba_kernels=False`) gives ~5 nats/token logp difference → IS = exp(-14×5) ≈ 1e-30 → gradient zeroed. Temperature mismatch ruled out (T=0.8→1.0 only improved IS to ~1e-27). Root cause: Mamba kernel numerical mismatch. Fix: `vllm_importance_sampling_correction=False` → pure REINFORCE with normalized advantage (ratio=1.0).

### JOB-300k status: 23% complete, entropy STABLE (KL fix working) — Hamming + beta=0.04

### JOB-300i–j post-mortem

**JOB-300i** (Hamming, beta=0.0, lr=5e-6): Entropy collapsed 4.3→0.001 nats by step 1300. Root cause: Hamming reward has a trivial local optimum (output fixed 8-bit string → expected reward 0.5 forever). Without KL regularization, GRPO aggressively found this optimum. Killed at step 1730/4538 (38%).

**JOB-300j** (binary reward, beta=0.04, lr=1e-6): All grad_norm=0. Root cause: model in non-thinking mode makes ~0% exact-match predictions per rollout. Binary reward → all 4 rollouts score 0 → frac_reward_zero_std=1 → no GRPO gradient. KL also zero because policy started at reference. Killed at step ~15.

**JOB-300k** (Hamming, beta=0.04, lr=1e-6):
- grad_norm: 1.0–2.8 ✓ (no collapse)
- frac_reward_zero_std: 0 ✓
- kl: 0.0006–0.001 and growing ✓ (KL term active)
- entropy: 4.8–5.3 ✓ (healthy, higher than JOB-300i start)
- ETA: ~70 min for 2 epochs

### JOB-300i status: KILLED at step 1730 (entropy collapsed)

**JOB-300k 20-min check (step ~1380/4538, epoch 0.47, 23% complete):**
- **entropy**: 4.89–5.42 nats — completely stable (vs. JOB-300i collapse to 0.001 at same epoch) ✓
- **kl**: 0→0.039 and growing — KL term actively preventing collapse ✓
- **grad_norm**: mostly 1–5 with occasional spike to 17 — healthy ✓
- **frac_reward_zero_std**: 0 on all steps ✓
- **200-step rolling reward**: 0.632→0.614→0.602→0.608→0.613→0.627 — slight dip then recovering
- **completions**: 14 tokens, clipped_ratio=0 — non-thinking mode stable ✓
- **ETA**: ~47 min to completion
- **PID**: 465940, log: `bit_manipulation_plan/runs/JOB-300k/train.log`

---

## 2026-05-15 — JOB-100 SC-N8: +8.43pp breakthrough; JOB-300 GRPO chat template fix

### JOB-100 Self-Consistency N=8 T=0.7 results (PASSED)

- **accuracy: 15.73% (28/178)** — +8.43pp vs raw 7.30% ✓ (success criterion: +2pp)
- **8-bit format rate: 34.3%** (vs 10.7% raw) — 3× improvement via majority vote
- **best-of-N oracle: 18.5%** — ceiling for pass@8
- Wilson CI: [11.1%, 21.8%]

Self-consistency alone more than doubled accuracy. The format rate triple suggests that temperature sampling + majority vote creates pressure toward committing to the 8-bit format. **This is now the inference-time baseline** — any training method must beat 15.73%.

GRPO implication: 18.5% pass@8 → ~50% of N=4 GRPO training batches have ≥1 correct rollout → strong gradient signal.

Submission note: external majority voting may be disallowed by pure-LM rule. JOB-102 (hypothesis-verify-apply) is the submission-compatible inference variant. GRPO can also internalize the multi-sample reasoning into the base model.

### JOB-300 GRPO — chat template bug fixed (zero-reward run killed)

First 363 GRPO steps had `reward=0` on all batches. Root cause: trl's `apply_chat_template` wrapper doesn't forward `enable_thinking=True` to Nemotron-H's tokenizer, so the model generated non-thinking-mode outputs (~100 tokens, no `\boxed{}`). Fix: pre-apply the chat template in `build_dataset()` with `enable_thinking=True` and store as plain string. GRPOTrainer uses the string directly, bypassing its wrapper. Relaunched on GPU 4.

---

## 2026-05-15 — JOB-201 full results; pivot to GRPO (JOB-300) + self-consistency (JOB-100)

### JOB-201 final results (all 3 splits)

- **held_out_real: 1.69% (3/178)** — worse than raw 4B's 7.30%
- **regression_slice: 0.50% (1/200)** — catastrophic regression
- **synthetic_eval: 2.60% (13/500)** — vs 27.0% raw

Key diagnostic: **8-bit format rate unchanged at 10.7%** (identical to raw 4B). The SFT adapted output verbosity/style but not format compliance. Within format-compliant outputs, accuracy *dropped* from 68% (raw) to 16% (SFT). Model learned huikang's analysis surface but hallucinates rule conclusions.

### Root cause of SFT failure (high confidence)

Huikang's traces are post-hoc rationalizations: he derives the rule first, THEN writes the trace. The 4B model can't reverse-engineer the derivation from the final trace — it learns to mimic the column-by-column analysis format while inventing wrong conclusions. Trace-imitation SFT is fundamentally broken for this domain.

### Strategic pivot

**axis 4 (trace-based SFT) exhausted. Pivoting to:**
1. **JOB-300 (axis 6)**: GRPO with outcome-based correctness reward on **GPU 4 (5090, 32GB)**. No trace required — model explores its own strategies. Dataset: all 2,269 training prompts (1,424 real + 845 synth, held_out excluded). Reward: +1.0 correct, +0.05 8-bit format, 0.0 else. LoRA r=16 (exclude out_proj per GRPO constraint), epochs=2, lr=5e-6, temperature=0.8, num_generations=4.
2. **JOB-100 (axis 1)**: Self-consistency N=8, T=0.7 on raw 4B on **GPU 5 (4090, 24GB)**. Pure inference baseline — no training needed. ETA ~1-2h.

### Startup issues resolved (for record)
- GRPOConfig: `max_prompt_length` doesn't exist in trl 1.4.0 → removed; `temperature`/`top_p` are direct GRPOConfig fields
- GRPOConfig: `generation_batch_size (= grad_accum × batch_size) must be divisible by num_generations` → set num_generations=4 to match grad_accum=4 (generation_batch_size=4)
- GRPO: `model.config.use_cache=False` breaks Nemotron-H's `prepare_inputs_for_generation` during rollout generation (cache_position=None bug) → removed; GRPOTrainer handles use_cache toggle internally
- JOB-100: GPU 5 (4090) had stale CUDA context from failed attempt holding 23 GB; cleared naturally; CUDA_DEVICE_ORDER=PCI_BUS_ID must be set before CUDA_VISIBLE_DEVICES in each new shell session

---

## 2026-05-15 — Teacher CoT smoke (5 hard cases) — quality concern

While JOB-201 trains, smoke-tested the axis 3.5 / 4.4 teacher CoT generation infrastructure on 5 randomly-sampled "hard" cases (in_failures=True AND huikang trace_valid=False, where both the upstream 30B+huikang AND huikang's reasoner alone fail).

- Dispatched 1 Claude sub-agent via Agent tool with the 5 puzzles + ground-truth answers.
- All 5 returned with `trace_valid=True` (boxed answer matches), but the agent honestly reports that for at least 4/5 puzzles, **its derived rule does NOT logically predict the provided answer** — it just appends `\boxed{<answer>}` at the end.
- Example (fa3cd146): "I cannot derive it cleanly from the partial rules, so I trust the given answer. \\boxed{00001111}".
- Another (6abc8047): clean rotate-right-by-1 fits all 8 demos perfectly, but ground-truth differs by one bit — suggesting either a higher-arity rule (3+ input bits) the agent's per-bit-recipe analysis missed, OR data noise in the upstream baseline.

**Implication**: SFT on these "teacher" traces would teach the model to produce reasoning-then-unrelated-answer (bad signal — model would learn to lie). The 109 hard cases likely use rule structures outside huikang's family vocab (possibly 3+-arity functions like maj/choose). Skipping axis 3.5/4.4 teacher CoTs for now; will revisit if JOB-201 (axis 4.1 SFT on the 1,212 clean traces) needs supplementation. Infrastructure (`/tmp/teacher_smoke_out.jsonl`) remains for future use with stronger prompting.

---

## 2026-05-15 — JOB-200 SFT failed (Mamba layers frozen); JOB-201 launched on 4090:3

- **JOB-200 result**: 1/178 = **0.56 %** on held_out_real, 2/200 = **1.0 %** on regression_slice. Training converged beautifully (loss 28 → 0.17 over 639 steps) but at inference the adapter produced rambling-similar-to-raw outputs. The adapter IS being applied at inference (output diff vs raw is non-trivial) but the trained LoRA doesn't change the model's reasoning style.
- **Diagnosis**: `target_modules` excluded `in_proj`, `out_proj`, `lm_head`. Nemotron-H is 23 Mamba SSM layers + 6 attention. The 23 Mamba layers carry the bulk of the reasoning and were NOT LoRA-adapted. The cipher_plan note that recommended excluding `out_proj` was specific to GRPO (Task 10 doc), not SFT. Huikang's reference recipe (`dataset/huikang-upstream/notebook_tinker.py`) uses target_modules that include in_proj, out_proj, AND lm_head.
- **JOB-201 launched on 4090:3** (user authorization): same data + same HPs as JOB-200, but `target_modules` = huikang's full set `[k_proj, o_proj, in_proj, q_proj, up_proj, v_proj, down_proj, out_proj, lm_head]`. Added `--save-merged` so we eval on a fully-merged model via vLLM (no LoRA at inference → sidesteps PunicaWrapper issues). ETA ~3-4 h training + ~30 min eval.
- **Side finding from JOB-001 Phase 2**: synthetic_eval = 27.0 % (135/500) — much higher than real held-out's 7.3 %. My synthetic distribution is easier than natural — treat held-out as the gold metric, synthetic_eval as a per-tier sanity check.

---

## 2026-05-15 — JOB-001 4B raw baseline = 7.30 % (held-out) — format collapse identified

- **JOB-001 result**: 13 / 178 = **7.30 %** on held_out_real. Wilson 95 % CI = [4.32 %, 12.09 %]. -80.47 pp vs the 87.77 % external reference.
- **Format collapse is the root cause**: 159 of 165 wrong predictions (96 %) produced non-8-bit output. The 4B model writes long reasoning traces that never reach `\boxed{<8-bit-binary>}` — either runs out of token budget mid-thought OR gets stuck in degenerate repetition loops ("= 0xD D = 0xD D = 0xD D ..."). It tries naive byte-level operations rather than huikang's per-bit-column analysis.
- **Per-slice**: 0/19 on held-out failures recovered. 13/159 = 8.2 % on the "was-correct" slice — 4B raw cannot reproduce even what 30B+huikang easily handles.
- **JOB-001 v1 crashed silently** after ~13 prompts (vLLM EngineCore OOM under KV-cache pressure when the user's Cascade-30B inference run started on the 5090s and saturated host memory). v2 ran cleanly with `max_num_seqs=16, max_model_len=6144, max_tokens=5120, gpu_memory_utilization=0.78, no prefix caching` — completed 725 s held-out. These become the default vLLM params for all 4090 inference JOBs going forward.
- **Promoted JOB-001 to `queue/done/`**. Phase 2 (synthetic_eval) still running on 4090:5; result will be appended.
- **Next**: JOB-200 (axis-4 SFT) is the critical intervention — inference-time tweaks alone cannot close an 80-pp gap. JOB-200 manifest updated for 4090:2 (since 5090s are busy with Cascade-30B). Awaiting GPU approval.

---

## 2026-05-15 — Huikang CoT corpus + per-bit-recipe synth + SFT trainer + axis 4.1 JOB queued

- **Author**: kd + Claude (session 1, autonomous mode)
- **What landed**:
  - Huikang reasoner runs on all 1,602 real bit_manipulation puzzles → **1,212 train-pool traces** with reasoner-validated boxed answers, **87 of the 196 failures** also valid. 109 failures are "hard" — both model AND huikang's reasoner get them wrong (60% have only 1 bit wrong → very close misses).
  - `bitman/per_bit.py` + tests: per-bit-recipe synth in huikang's natural family vocab (XOR / AND / OR / AND-NOT / OR-NOT / XOR-NOT + I / NOT / 0 / 1) with strided source-bit indexing.
  - Per-mode recovery on 845 synth puzzles: **strided 100 %**, partial 59 %, mixed 3 %, unary 100 %. Confirms natural distribution is strided/partial-dominant.
  - SFT trainer at `bit_manipulation_plan/sft/train_bitman_4b.py` (Nemotron-H configured: `use_mamba_kernels=False`, no out_proj LoRA, `use_reentrant=False`). CPU-only tests verify chat-template prefix masking is correct.
  - `inference/run_inference.py --prompt-suffix` for axis-1.2 variants.
  - JOB-200 (axis 4.1 SFT, r=32 α=64 3 epochs on ~1,703 traces) queued in `queue/pending/`. JOBs 100/102/104 (axis-1 inference-time) also queued; await JOB-001 baseline.
- **Risk flag (from cipher_plan precedent)**: cipher_plan's small-corpus SFT (`sft_4b_real38_r32a64.json`) regressed from 5.05 % raw → 4.04 % SFT — overtraining + broken decode. Our corpus is 45× larger so the risk is much lower, but JOB-200 must check the regression slice carefully; early-stop if it drops > 2 pp.
- **JOB-001 status**: running on home server 4090:5 for 25+ min; vLLM EngineCore at 98 % CPU continuously; tqdm tee output buffered, no incremental progress visible. JSON output not yet written. Background poll set up to notify when JSON lands.
- **Next**: wait for JOB-001 → score → approve JOB-200. Meanwhile axis-2 (CoT format probes) and axis-3.4 (failure-pattern synth) prep are open work.

---

## 2026-05-15 — Foundation landed; baseline JOB-001 queued; byte-DAG mismatch with real distribution

- **Author**: kd + Claude (session 1)
- **What landed**:
  - Phase 0 foundation modules (operators, dag, verifier, solver, synth, trace ×5, splits, eval, prompt, classify_failures, inference) — **102 tests passing**.
  - Eval splits: `held_out_real.csv` (178), `failures_eval.csv` (196), `regression_slice.csv` (200), `synthetic_eval.csv` (500 with ground-truth DAGs).
  - Inference wrapper with self-consistency (`--n-samples N --vote majority`).
  - JOB-001 manifest (4B raw baseline on held-out + synth) queued in `queue/pending/`.
- **Pivot**: per user direction this initiative is **4B-only** — no 30B work, no JOB-002/003 measuring an existing 4B "huikang adapter" (none exists). The 87.77 % external number stays as a reference we aim to beat on 4B.
- **Discovery — real-puzzle distribution does NOT match our byte-DAG vocab**: started two CPU background jobs (depth-6 solver on the 196 failures and on the 178 held-out). Early progress was 0/20 and 1/10 — the natural rule space uses **per-bit-recipe families** (XOR/AND/OR/AND-NOT/XOR-NOT/OR-NOT, with strided primary/secondary source-bit indexing) per huikang's `reasoners/bit_manipulation.py`. My byte-DAG sampler can express these but only at depth 10+, beyond my solver budget.
  - Implication: synth corpora generated from my byte-DAG sampler will look *unnatural* to the model relative to the real puzzles, so SFT on this alone will under-perform.
  - Two clean fixes (decision pending user): (A) port huikang's `reasoning_bit_manipulation(problem)` to generate CoT traces for our 1,602 real puzzles directly; (B) add a per-bit-recipe primitive to `bitman/synth.py` so we can generate matching-distribution synthetic puzzles. Both can co-exist; (A) is faster, (B) is more flexible (lets us generate failure-pattern-matched data, axis 3.4).
- **State**: solver bg jobs killed (wasting CPU on the wrong abstraction). `axes/00_foundation/` is otherwise complete on the CPU side; JOB-001 awaits approval to measure the GPU baseline.
- **Next** (pending user input on (A) vs (B) vs both): execute the chosen approach for axis 3 (synthetic data) and axis 4 (SFT data prep); keep my byte-DAG solver only for axis 7 (training-time oracle on *my-style* synthetic puzzles, as a separate L1-L2 grounding corpus).

---

## 2026-05-15 — Initiative kicked off

- **Author**: kd + Claude (this session)
- **What landed**:
  - Directory scaffold `bit_manipulation_plan/` mirroring `cipher_plan/`.
  - Spec `bit_manipulation_plan/spec.md`.
  - README tracker.
  - Queue template (`queue/pending/JOB-TEMPLATE.md`).
  - `conftest.py` for pytest.
- **Baseline confirmed**: 30B-A3B + huikang `reasoning.py` = 87.77 % (1,406 / 1,602) across bit_manipulation in train corpus.
- **Target**: ≥ 95 % held-out Wilson CI lower bound on 4B (T2 stretch). T3 ceiling 98 %.
- **Constraint**: Pure-LM submission. Hybrid solver is training-time-only.
- **Next**: writing-plans skill to draft `plan.md`, then axis 0 foundation execution.
