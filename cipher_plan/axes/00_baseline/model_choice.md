# Axis 0 — Model Choice: 4B Proxy

## Chosen proxy model

**`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`**

This is the smallest publicly-available member of the Nemotron-3-Nano family
and shares the same tokenizer and model architecture family as the 30B target.

## Model family overview

All Nemotron-3-Nano models share these invariants:

| Property | Value |
|---|---|
| Architecture | `NemotronHForCausalLM` (nemotron_h) |
| Tokenizer format | Hugging Face `tokenizer.json` (17.1 MB, BPE-based) |
| Vocab size | 131,072 |
| Model max length | 262,144 tokens |
| Tokenizer class | `TokenizersBackend` |
| Special tokens | `<unk>`, `<s>`, `</s>`, `[INST]`, `[/INST]`, `<think>`, `</think>` … |

Both the 4B and 30B models have `vocab_size: 131072` and `model_type: nemotron_h`
in their `config.json`. The tokenizer file sizes are identical (17.1 MB). This
confirms the tokenizer is the same across the family.

## Candidates investigated

| Model ID | Total params | Active params | Format | Available | Notes |
|---|---|---|---|---|---|
| `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | ~4B | ~4B (dense) | BF16 | Yes | Chosen proxy |
| `nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8` | ~4B | ~4B | FP8 | Yes | FP8 quant |
| `nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF` | ~4B | ~4B | GGUF | Yes | Various quant levels |
| `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | 30B | 3B active (MoE) | BF16 | Yes | Target model |
| `nvidia/Nemotron-3-Nano-4B` | — | — | — | Not found | Wrong capitalization |
| `nvidia/Nemotron-3-Nano-4B-Base` | — | — | — | Not found | No base variant |

The 4B model was **pruned and distilled from `nvidia/NVIDIA-Nemotron-Nano-9B-v2`**
using the Nemotron Elastic framework, so there is no separate 4B-Base — only the
instruct/chat variant exists.

## Architecture

The 4B uses a **Hybrid Mamba-2 + Transformer** architecture (42 layers total):
- 21 Mamba-2 layers
- 4 Attention layers
- 17 MLP layers
- Embedding dim: 3,136
- FFN intermediate dim: 12,544
- Mamba heads: 96
- Context window: up to 262K tokens

This is the same `nemotron_h` architecture as the 30B (which adds MoE routing
on top of the same hybrid backbone).

## VRAM estimate

At BF16 with `max_model_len=8192`:

- Weight storage: ~8 GB (4B params × 2 bytes)
- KV cache at 8K context with 4 attention layers, batch=1: ~0.3 GB
- Framework overhead: ~1 GB
- **Estimated total: ~9–10 GB**

A single RTX 4090 (24 GB) can run BF16 inference comfortably. The 30B target
at 3B active params (MoE) needs ~60 GB total weight storage (BF16), requiring
the multi-GPU setup on the home server.

## Recommendation

Use `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` for all development iterations:
- Same tokenizer -> cipher data findings transfer directly to 30B
- Same `nemotron_h` architecture and custom modeling code
- Fits on a single 4090 (24 GB) or 5090 (32 GB)
- Fast iteration on prompt format, CoT structure, SFT data quality

Switch to `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` for final evaluation
runs once the pipeline is validated on the 4B proxy.
