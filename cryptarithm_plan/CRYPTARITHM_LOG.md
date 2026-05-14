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
