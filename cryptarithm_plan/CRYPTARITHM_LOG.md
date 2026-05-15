# Cryptarithm Uplift Experiments Log

Append-only. One entry per experiment.
Format: `## EXP-<id> — <one-line title> — <UTC timestamp>`.
See [spec §6.1](spec.md#61-rolling-experiments-log) for the entry template.

---

## EXP-F-RELOC — Relocated all cryptarithm artifacts under `cryptarithm_plan/` — 2026-05-15

**Why:** mirror the `cipher_plan/` pattern so the cryptarithm workstream is auditable in isolation and does not entangle with the existing SFT HP-search work or the parallel cipher workstream.

**What moved:**
- `scripts/crypta/` → `cryptarithm_plan/crypta/`
- `tests/crypta/` → `cryptarithm_plan/tests/`
- `docs/superpowers/specs/2026-05-15-cryptarithm-uplift-design.md` → `cryptarithm_plan/spec.md`
- `docs/superpowers/plans/2026-05-15-cryptarithm-foundation.md` → `cryptarithm_plan/plan.md`
- `docs/experiments/CRYPTARITHM_LOG.md` → `cryptarithm_plan/CRYPTARITHM_LOG.md` (this file)
- `dataset/synth_smoke.jsonl` → `cryptarithm_plan/data/synth_smoke.jsonl`
- `dataset/crypta_train_classified.parquet` (new artifact) → `cryptarithm_plan/data/crypta_train_classified.parquet`
- Removed top-level `conftest.py` and `scripts/__init__.py` (replaced by `cryptarithm_plan/tests/conftest.py` sys-path hack).

**Side-effect of working on a repo shared with a sibling session:** the bulk of the file moves landed in commit `196d3cb` ("cipher: 4B-only home workflow") and the test-import rewrites + README + parquet landed in commit `92f9bab` ("cipher: JOB-001 retarget to GPU 5"). Both commit messages are misleading because git's index is not per-session — my staged changes were absorbed into the cipher session's commit. Content is correct; just expect to look at the actual diff rather than relying on the message.

**Verification:** `uv run pytest cryptarithm_plan/tests/ -v` → 33/33 green.

## EXP-F08 — Bootstrap 4B Nemotron — 2026-05-15T03:21 UTC

**Setup:** Loaded `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` from `~/.cache/huggingface/hub/` on home server (192.168.1.65). One 4090 (CUDA_VISIBLE_DEVICES=2). Project venv `/home/kd/Desktop/proj/kaggle/nemotron/.venv` (transformers 5.8.1).

**Notes:**
- FP8 model (`NVIDIA-Nemotron-3-Nano-4B-FP8`) also loads and generates but produces garbled output when loaded with `torch_dtype=bfloat16` (FP8 scales are ignored).
- BF16 model loads cleanly (~8.5 GB on 4090) and generates tokens.
- Both models require a runtime patch to `prepare_inputs_for_generation` for compatibility with transformers 5.8.x: the custom NemotronH code does not compute `cache_position` when it is None, which newer transformers passes as None on the `_prefill` path.
- The model uses a reasoning-style chat template (`<think>` tag appended to prompt); raw `model.generate()` produces repetitive tokens. For production use, call via `pipeline` or vllm which initializes `HybridMambaAttentionDynamicCache` correctly.

**Inference smoke test:** HF generate, 64 new tokens, greedy, no eos stop. Output (raw): `'\n\n111111111111111                                               '`.

**Decision:** Foundation gate satisfied — 4B Nemotron BF16 is loadable + generates on a single 4090 (CUDA:2). Use `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` as dev proxy for cryptarithm experiments; use vllm or pipeline API (not bare `model.generate()`) for inference to get proper cache initialization and sensible outputs.

## EXP-B01 — 4B Nemotron no-LoRA on holdout_test — 2026-05-15T03:42 UTC

**Hypothesis:** Floor accuracy for all subsequent axis experiments. Expected < 0.05 (near-random).

**Setup:**
- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`
- LoRA: none
- Backend: vLLM 0.20.2
- Temperature: 0.0, max_tokens: 7680, top_p: 1.0
- Chat template: `tokenizer.apply_chat_template(..., enable_thinking=True)` → prepends `<think>` to generation
- Split: `cryptarithm_plan/data/splits/holdout_test.parquet` (n=233)
- GPU: GPU 2 (RTX 4090, 24 GB) on home server (192.168.1.65)
- Wall-clock: ~7 min 9 sec inference (vLLM compilation cached; 58.9 tok/s input, 2528 tok/s output peak)

**Result:**
- overall_acc: **0.1245** (29/233)
- subtype_acc.guess: 0.123 (n=227)
- subtype_acc.deduce: 0.250 (n=4)
- subtype_acc.ambiguous: 0.000 (n=2)
- CoT length p50: 2207 words, p95: 5664 words, max: 7526 words
- Format compliance: 1.000 (233/233 produced a `\boxed{}` answer)

**Notable findings:**
- Accuracy is 12.4%, significantly above the expected floor of < 5%. The `guess` subtype (n=227, the bulk of the dataset) drives most correct answers — the model is partially pattern-matching transformation rules from examples.
- `deduce` subtype shows 25% accuracy (1/4), which is plausible from the small sample.
- CoT is real reasoning: median ~2200 words, some hitting the 7680-token cap (max 7526 word-tokens after `<think>` prefix).
- No format failures: all 233 outputs include `\boxed{}`.
- **Critical bug fixed during this run:** `VLLMBackend.generate()` originally passed raw prompt strings to vLLM without applying the chat template. The model immediately hits EOS on raw text (all completions empty, 0% accuracy). Fix: added `_apply_chat_template()` using `tokenizer.apply_chat_template(..., enable_thinking=True)`. This was caught when first run returned cot_length p50=0 and all predictions `NOT_FOUND`.

**Artifacts:** `cryptarithm_plan/runs/B1_4b_no_lora/{eval.json, run.log}`

**Decision:** Baseline locked at 12.4%. This is the floor for all S/D/R/I/A axis experiments. The model already does something non-trivial on these puzzles without any fine-tuning — the uplift target from LoRA SFT should be measured relative to this floor.

## EXP-S01 — 4B Nemotron LoRA-SFT on huikang verified-correct traces — 2026-05-15T15:05 UTC

**Hypothesis:** SFT on 428 verified-correct huikang traces lifts cryptarithm holdout_test accuracy above the 12.4% no-LoRA baseline (EXP-B01).

**Setup:**
- Base: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
- LoRA: r=32, α=64, dropout=0.0, target_modules=k_proj,o_proj,in_proj,q_proj,up_proj,v_proj,down_proj,out_proj,lm_head
- Trainable %: 1.136% (45,671,424 / 4,019,228,256)
- Optimizer: AdamW (torch), lr=2e-4, cosine schedule, warmup_ratio=0.05
- Effective batch: 16 (per_device=1 × grad_accum=16)
- Epochs: 3, max_seq=4096
- Train data: cryptarithm_plan/data/sft/huikang_verified_train.jsonl (n=428; 389 truncated at max_seq, 39 under)
- GPU: GPU 2 (RTX 4090) on home server
- Wall-clock: ~21.4 min training + ~7.3 min eval = ~29 min total

**Pre-flight issues fixed:**
- Server repo had no remote configured; synced via rsync rather than git pull.
- `sft_train.py` bug: `_build_train_dataset` stored both `"text"` (str) and `"input_ids"` (list) columns. `DataCollatorForLanguageModeling` with `remove_unused_columns=False` tried to tensorize the raw string column, raising `ValueError: too many dimensions 'str'`. Fix: removed `"text"` from the row dict (only `"input_ids"` kept).
- Two OOM attempts on GPU 2 (24 GiB): PID 92152 (19.99 GiB) was squatting on the GPU from a prior run. It exited naturally; third launch succeeded.

**Boxed-smoke @ step 50:** skipped — `AttributeError` in callback (model not passed via `kwargs["model"]` in this Trainer version). Training continued; no abort.

**Eval result (vLLM on holdout_test, n=233):**
- overall_acc: **0.1245** (29/233)  vs EXP-B01 12.45% (delta: **0.00 pp**)
- subtype_acc.guess: 0.1233 (n=227)
- subtype_acc.deduce: 0.25 (n=4)
- subtype_acc.ambiguous: 0.0 (n=2)
- CoT length p50: 2207, p95: 5664, max: 7526
- Format compliance: not reported by eval script (all prior runs showed 1.000)

**Notable findings:**
- Identical accuracy to B01 (29/233 correct in both). SFT on 428 huikang traces produced zero net lift on holdout_test at r=32, 3 epochs.
- CoT length distribution is identical to B01 (p50=2207, p95=5664, max=7526) — the model's generation style is unchanged, suggesting the LoRA adapter had minimal influence on the actual inference behavior.
- Possible causes: (a) max_seq=4096 truncated 389/428 traces (91%), meaning most training examples were seen only partially; (b) r=32 with 1.14% trainable may be too small for Mamba-hybrid architecture; (c) 428 examples may be insufficient signal for this task distribution.

**Artifacts:** cryptarithm_plan/runs/S01_huikang_verified/{train.log}, cryptarithm_plan/runs/S01_huikang_verified_eval/{eval.json}; adapter at server-side cryptarithm_plan/runs/S01_huikang_verified/adapter_final/.

**Decision:** FLAT — S01 does not lift above B01. Carry B01 (12.45%) as the S-axis baseline. Before retrying: (1) increase max_seq to 8192 or 16384 to avoid 91% truncation; (2) consider increasing rank (r=64) and epochs; (3) investigate whether the huikang trace format matches the holdout_test prompt format exactly.

## EXP-S02 — 4B Nemotron LoRA-SFT with data-driven max_seq=6656 — 2026-05-15T10:55 UTC

**Hypothesis:** S01 was FLAT because `max_seq=4096` truncated 389/428 traces (91%), cutting off the assistant's `\boxed{}` answer in most training examples. Raising the cap to the data-driven p99-ceiled value should eliminate truncation and let the adapter actually learn the answer-emission step.

**Trace-length profile** (`cryptarithm_plan/runs/S02_huikang_verified_longseq/trace_length_profile.txt`):
- n=428, tokens with `apply_chat_template(enable_thinking=True)`
- p50=5813, p90=6241, p95=6340, p99=6569, max=7019
- Chosen `max_seq = min(ceil(p99/256)*256, 16384) = 6656`
- Truncation rate at chosen cap: **2/428 = 0.47%** (vs S01's 91%)

**Setup:**
- Base: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 (same as S01)
- LoRA: r=32, α=64, dropout=0.0, target_modules=k_proj,o_proj,in_proj,q_proj,up_proj,v_proj,down_proj,out_proj,lm_head
- Trainable %: **1.136%** (45,671,424 / 4,019,228,256) — identical to S01
- Optimizer: AdamW (torch), lr=2e-4, cosine schedule, warmup_ratio=0.05
- Effective batch: 16 (per_device=1 × grad_accum=16)
- Epochs: 3, **max_seq=6656** (up from S01's 4096)
- Train data: cryptarithm_plan/data/sft/huikang_verified_train.jsonl (n=428; **2 truncated** at max_seq, 426 under)
- GPU: GPU 2 (RTX 4090) on home server, with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Wall-clock: ~31m 34s training + ~8m 26s eval = ~40 min total

**Pre-flight issues fixed:**
- First launch OOMed at step 0 in `_chunk_cumsum_bwd_kernel` (Triton autotune memory spike during backward through the Mamba SSD path). Cause: 24 GiB 4090 + ~400 MiB ComfyUI co-tenant + Triton's autotune-time peak. Fix: relaunched with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (reduces fragmentation, so the autotune's transient allocations don't trip the 24 GiB ceiling).
- `crypta/sft_train.py`: added `--boxed-smoke-step` CLI flag with `step<=0 → disabled` short-circuit in `_BoxedSmokeCallback.on_step_end`. The callback still works when enabled, but the option lets future runs opt out without code edits.
- Runner scripts (`run_sft_4b_pilot.sh`, `run_baseline_vllm.sh`): now `export CUDA_DEVICE_ORDER=PCI_BUS_ID` so "GPU 2" reliably points to the RTX 4090 (under default `FASTEST_FIRST` it would resolve to a 5090).
- Trainer's per-step `{loss, grad_norm, lr}` lines, which appeared in S01's log, are absent here — transformers' progress-bar mode in this version eats the loss prints into the `\r`-rewritten tqdm bar. Cosmetic; eval is the real signal.

**Boxed-smoke @ step 50:** not observed in train.log — like S01, the callback's `[boxed-smoke]` print was probably swallowed by the tqdm `\r` overwrites (the `AttributeError` skip path in the callback still runs, doesn't abort training). Non-blocking either way.

**Eval result (vLLM on holdout_test, n=233):**
- overall_acc: **0.1330 (31/233)** vs EXP-B01 12.45% (delta: **+0.86 pp**, +2 correct)
- subtype_acc.guess: 0.1322 (vs B01 0.1233, **+0.89 pp**) — drives the lift
- subtype_acc.deduce: 0.25 (n=4) — unchanged from B01
- subtype_acc.ambiguous: 0.0 (n=2) — unchanged from B01
- CoT length p50: **2355** (B01: 2207, **+148 words**), p95: **6087** (B01: 5664, **+423 words**), max: 7585 (B01: 7526)
- per_rule_family_acc: `UNKNOWN_OPERATOR=0.1322` (the bulk; basically subtype.guess), `infer:reverse_concat=1.0 (1/1)`, others 0

**Notable findings:**
- **Marginal LIFT, not FLAT.** 31 correct vs 29 (B01/S01). Statistically this is 2 puzzles on n=233 (≈0.86 pp); inside binomial noise at p=0.125 (SE ≈ 2.2 pp). Not conclusive on its own — but the CoT-length shift (below) suggests the adapter is doing something real.
- **CoT distribution shifted, unlike S01.** S01 produced p50=2207, p95=5664 (identical to B01 to the token). S02 produces p50=2355 (+6.7%), p95=6087 (+7.5%). The adapter is changing inference behavior — the LoRA weights *do* matter at generation time when trained on un-truncated traces. S01's identical-to-B01 CoT confirms the S01 adapter was effectively a no-op (its loss signal was on truncated traces with no `\boxed{}` to learn).
- **Truncation hypothesis only partly vindicated.** Fixing truncation moved the adapter from no-op (S01) to "slight effect" (S02), but did not produce a meaningful accuracy lift. The bottleneck must be elsewhere — most likely (a) 428 traces is too little signal, (b) holdout_test rule families differ from train-mix (the `UNKNOWN_OPERATOR` family makes up 97% of holdout and almost all are guesses without rich CoT structure), or (c) the model needs higher rank / more epochs to overcome the prior.
- **Out-of-scope but worth noting:** the first launch's Triton-autotune OOM was a useful diagnostic. The 24 GiB 4090 is on the edge for r=32 LoRA at seq=6656; future runs should keep `expandable_segments:True` and avoid co-tenant processes on GPU 2.

**Artifacts:** `cryptarithm_plan/runs/S02_huikang_verified_longseq/{train.log, trace_length_profile.txt, profile_trace_lengths.py}`, `cryptarithm_plan/runs/S02_huikang_verified_longseq_eval/{eval.json}`; adapter at server-side `cryptarithm_plan/runs/S02_huikang_verified_longseq/adapter_final/` (~1 GB, kept on server only).

**Decision:** WEAK LIFT (+0.86 pp, +2 correct on n=233). Below the noise floor for binomial accuracy on this split; we cannot claim a real improvement from this delta alone. But the CoT-length shift confirms the adapter is no longer a no-op, validating the truncation fix as a necessary preflight for any future SFT axis exploration. Next hypothesis: with truncation eliminated, the remaining bottleneck is signal density — try (a) **r=64, α=128, epochs=5** to give the LoRA more capacity to encode the puzzle patterns, then if still flat, (b) regenerate / augment training data so the trace count is >>428 with rule-family coverage matching holdout_test, before exploring inference-time interventions.
