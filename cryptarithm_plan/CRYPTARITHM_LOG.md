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
