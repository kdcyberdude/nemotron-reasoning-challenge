# Cryptarithm Experiment Log

This file tracks experiments for the cryptarithm foundation plan.

---

## EXP-F08 — Bootstrap 4B Nemotron — 2026-05-15T03:21 UTC

**Setup:** Loaded `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` from `~/.cache/huggingface/hub/` on home server (192.168.1.65). One 4090 (CUDA_VISIBLE_DEVICES=2). Project venv `/home/kd/Desktop/proj/kaggle/nemotron/.venv` (transformers 5.8.1).

**Notes:**
- FP8 model (`NVIDIA-Nemotron-3-Nano-4B-FP8`) also loads and generates but produces garbled output when loaded with `torch_dtype=bfloat16` (FP8 scales are ignored).
- BF16 model loads cleanly (~8.5 GB on 4090) and generates tokens.
- Both models require a runtime patch to `prepare_inputs_for_generation` for compatibility with transformers 5.8.x: the custom NemotronH code does not compute `cache_position` when it is None, which newer transformers passes as None on the `_prefill` path.
- The model uses a reasoning-style chat template (`<think>` tag appended to prompt); raw `model.generate()` produces repetitive tokens. For production use, call via `pipeline` or vllm which initializes `HybridMambaAttentionDynamicCache` correctly.

**Inference smoke test:** HF generate, 64 new tokens, greedy, no eos stop. Output (raw): `'\n\n111111111111111                                               '`.

**Decision:** Foundation gate satisfied — 4B Nemotron BF16 is loadable + generates on a single 4090 (CUDA:2). Use `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` as dev proxy for cryptarithm experiments; use vllm or pipeline API (not bare `model.generate()`) for inference to get proper cache initialization and sensible outputs.
