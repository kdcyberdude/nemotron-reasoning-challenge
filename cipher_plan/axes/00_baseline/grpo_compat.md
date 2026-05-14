# GRPO + Nemotron-H Compatibility Assessment

**Date**: 2026-05-15
**Author**: Axis 0 research task (cipher initiative)
**Scope**: Axis 5 pre-flight — can TRL `GRPOTrainer` train Nemotron-3-Nano-30B-A3B-BF16 out of the box?

---

## Verdict

**Medium confidence** TRL GRPOTrainer works for Nemotron-3-Nano with a small number of known patches,
but **not out-of-the-box**. The hybrid architecture introduces three specific failure modes that
can each be addressed. The primary evidence that this is tractable is that:

1. NVIDIA itself trained Nemotron-3-Nano with GRPO (using NeMo-RL, not TRL).
2. TRL recently (2026) added a Nemotron-3-Nano SFT example to its official repo (PR #5272),
   and a TRL maintainer (Ben Burtenshaw) publicly announced Nemotron fine-tuning support in TRL.
3. The SFT scripts in *this* repo already work, and GRPOTrainer is architecturally very similar to
   SFTTrainer on the backward path.

**Recommended path**: Attempt TRL GRPOTrainer with the same patches that make SFT work. Expect 2–3
debugging days. If blocked at GRPOTrainer, NeMo-RL (NVIDIA's own framework) is the canonical
fallback since NVIDIA uses it for Nemotron-3-Nano RL training. A custom minimal GRPO loop is the
last resort but requires only ~200 lines on top of a working forward pass.

---

## TRL GRPOTrainer

- **Latest version**: TRL main (v0.24+, as of May 2026). GRPOTrainer was introduced in TRL v0.17.0.
- **Tested/supported model families** (from docs): Gemma4, GLM-4-MoE, GPT-OSS, Llama 3.1/3.2,
  Qwen2.5, Qwen3, Qwen3-VL, Qwen3.5, Qwen3.6. **No Mamba, Jamba, or SSM-hybrid model is listed**.
- **Architecture assumptions**: GRPOTrainer uses standard HF `generate()`, `use_cache`, KV-cache
  semantics, `logits_to_keep` kwarg detection, and accesses `model.lm_head` during init. These are
  transformer conventions but not transformer-exclusive — they map to Nemotron's HF API as long as
  the model is loaded correctly.
- **Key constraint**: "Compatibility with all LLMs is not guaranteed. If you believe a model should
  be supported, open an issue or submit a PR." (from TRL docs). This is a soft boundary; it does not
  indicate a hard architectural block.
- **NeMo Gym integration in TRL** (v0.24+): TRL ships a NeMo Gym integration that calls
  `GRPOTrainer` with vLLM server mode. This integration was specifically developed in collaboration
  with NVIDIA for Nemotron training environments, implying the TRL team has some level of Nemotron
  compatibility in view.

---

## Nemotron-3-Nano-30B-A3B-BF16 Specifics

- **Architecture**: Hybrid Mamba-2 + Grouped-Query Attention + Sparse MoE.
  - 52 total layers: **23 Mamba-2 layers**, **6 Attention (GQA) layers**, **23 MoE layers**
    (128 routed experts + 1 shared, 6 activated per token).
  - 30B total parameters, ~3.5B active per token.
  - Model type on HF: `NemotronH` / "Nemotron Hybrid MoE". Requires `trust_remote_code=True`.
- **Training history**: NVIDIA trained this exact model with synchronous GRPO + masked importance
  sampling via **NeMo-RL + NeMo Gym + vLLM**, across 10+ RL environments with 900k+ tasks.
  GRPO on this architecture has been proven to work — just not via TRL.
- **SFT compatibility in this repo**: Confirmed working via:
  - `scripts/nemotron_sft_zero3.py` — TRL `SFTTrainer` + DeepSpeed ZeRO-3, 6 GPUs.
  - `scripts/nemotron_sft_notebook_multigpu.py` — Unsloth + custom training loop, 3–6 GPUs.
  - `scripts/sft_30b_single_4090.py` — 4-bit QLoRA on single 4090.

---

## Patches Existing in Repo SFT Scripts (Direct Risk Signal for GRPO)

These patches will almost certainly need to be replicated for GRPOTrainer:

### 1. `use_mamba_kernels=False` during load (ZeRO-3 only)
`nemotron_sft_zero3.py` line 67–73:
```python
model = AutoModelForCausalLM.from_pretrained(
    ..., use_mamba_kernels=False,  # ZeRO-3 uses meta device; mamba-ssm CUDA kernels crash on meta tensors
)
```
For GRPOTrainer under ZeRO-3 this is mandatory. Under non-ZeRO paths (device_map=sequential or
single-GPU), this is optional but still safer.

### 2. Exclude `out_proj` from LoRA targets (Mamba CUDA scan kernel safety)
`nemotron_sft_zero3.py` lines 86–92:
```python
# out_proj excluded: Mamba custom kernel reads weight directly as raw pointer
target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj", "in_proj"]
```
If GRPO wraps the model in a LoRA PEFT adapter, `out_proj` **must** be excluded or the Mamba
custom CUDA scan kernel will produce wrong results or segfault.

### 3. `gradient_checkpointing_kwargs={"use_reentrant": False}` (ZeRO-3 only)
`nemotron_sft_zero3.py` line 110:
```python
gradient_checkpointing_kwargs={"use_reentrant": False},  # reentrant breaks ZeRO-3 hooks
```
GRPOTrainer defaults `gradient_checkpointing=True`. Must set `use_reentrant=False` when running
under ZeRO-3.

### 4. `is_fast_path_available = True` monkey-patch (Unsloth path only)
`nemotron_sft_notebook_multigpu.py` lines 203–212:
```python
nemotron_mod.is_fast_path_available = True
```
Enables Mamba CUDA kernels for Unsloth-loaded models. Only needed when not using ZeRO-3 (single-
GPU or device_map=sequential). GRPOTrainer in Unsloth mode would need the same patch.

### 5. CCE forward patch + custom training loop (notebook multi-GPU script)
The `nemotron_sft_notebook_multigpu.py` replaces the CausalLM forward entirely with a custom
function that calls `linear_cross_entropy` from `cut_cross_entropy`. This bypasses TRL's loss
computation entirely. **GRPOTrainer does NOT use the CausalLM loss** — it computes log-probabilities
directly. This patch is therefore irrelevant for GRPO (and may not be needed for the ZeRO-3 path
either).

### 6. MoE weight tying (Unsloth notebook path only)
`nemotron_sft_notebook_multigpu.py` lines 272–306: ties expert LoRA params. This is a training
stability/convergence technique, not a correctness requirement. GRPOTrainer can start without it.

---

## Known Gotchas

1. **Falcon-H1 precedent** (closest public analogue): Unsloth issue #3387 reports that
   `GRPOTrainer` with Falcon-H1 (also a hybrid Mamba+transformer) crashes during loss calculation
   with a `TorchRuntimeError` from the Mamba custom kernel (matrix size mismatch in logits path).
   The workaround is `TRITON_JIT_DISABLE_OPT=1` + `pip install mamba-ssm --no-build-isolation`.
   This issue is unresolved as of 2026-05 and indicates the Mamba custom CUDA kernels interact badly
   with TRL/Unsloth's GRPO training path. **Mitigation for Nemotron**: use `use_mamba_kernels=False`
   during load (fallback to PyTorch reference Mamba impl), which avoids the custom CUDA scan kernel
   entirely. This costs ~30% throughput on Mamba layers but is functionally correct.

2. **Unsloth GRPO + Nemotron**: Unsloth issue #4711 (opened 2026-03-31) asks "Is GRPO training
   supported for NVIDIA-Nemotron-3-Nano-30B-A3B?" and is labelled "feature request pending on
   roadmap" with no response yet. **Inference**: Unsloth GRPO for Nemotron is not yet supported
   and may not work. TRL's own GRPO (without Unsloth) is a separate path and more likely to work.

3. **verl explicitly warns** for non-transformer models: "If you want to implement a non-transformer
   model, please contact us in advance." Its FSDP+Ulysses backend requires monkey-patching and its
   MCore backend "Supporting new models is difficult." verl is not a drop-in option for Nemotron-H.

4. **TRL's `GRPOTrainer` + PEFT/LoRA**: GRPO holds a frozen reference model for KL computation.
   For a PEFT-wrapped Nemotron, TRL makes a deep copy of the base model. This works with HF PEFT
   but requires `out_proj` exclusion (patch #2 above) to avoid the Mamba raw-pointer crash.

5. **vLLM generation in GRPO**: TRL's recommended generation acceleration path for GRPO is via
   vLLM. vLLM supports Nemotron-3-Nano (confirmed via SGLang benchmark issue #20541 and NeMo docs).
   Using vLLM for rollouts while running gradient updates with ZeRO-3 is the most operationally
   proven configuration for large models and maps well to the existing 3×5090 setup.

---

## Recommended Fallback if TRL Fails

**Tier 1 (preferred fallback): NeMo-RL**
- NVIDIA's own RL framework. Used by NVIDIA to train Nemotron-3-Nano with GRPO.
- Supports GRPO natively, Nemotron-H architecture natively, vLLM for rollouts.
- Downside: Megatron-Core backend, which requires NeMo format model weights (checkpoint conversion).
  Setup is ~2–3 days of environment work. The NVIDIA NeMo/Nemotron GitHub has training recipes.

**Tier 2 (last resort): Minimal custom GRPO loop**
The algorithm is simple and the forward/backward pass on Nemotron-H works (SFT proven). A minimal
custom GRPO loop needs:
1. A prompt dataset + cipher verifier (deterministic reward = exact-match).
2. `model.generate()` in a loop (G=4–8 completions per prompt).
3. Group-normalized advantage: `(r_i - mean(r)) / std(r)`.
4. Policy gradient step: `loss = -sum(log_prob * advantage) / N`.
5. Optional KL penalty against frozen reference logprobs.

~200 lines of Python. Can reuse the training loop structure from `nemotron_sft_notebook_multigpu.py`.
For the 4B proxy this runs on a single 5090.

---

## Estimated Effort to Bring Up GRPO on This Stack

| Scenario | Estimated Days | Notes |
|---|---|---|
| **Best case**: TRL GRPOTrainer works with patches 1–3 | 1–2 person-days | Apply known patches, run smoke test on 4B proxy, scale to 30B under ZeRO-3 |
| **Medium case**: Mamba kernel interactions need debugging | 2–4 person-days | Likely needs `use_mamba_kernels=False` + Falcon-H1-style TRITON flags; may hit log-prob computation bugs |
| **Fallback (NeMo-RL)**: checkpoint conversion + NeMo setup | 3–5 person-days | HF→NeMo conversion is documented; NeMo-RL env is complex |
| **Last resort (custom loop)**: minimal GRPO from scratch | 2–3 person-days | More predictable but loses TRL ecosystem features (e.g., logging, vLLM integration) |

---

## Recommendation for Axis 5 Sequencing

1. **Week 1 (days 1–2)**: Attempt TRL GRPOTrainer on **Nemotron-3-Nano-4B** (proxy) with:
   - `use_mamba_kernels=False` at load.
   - `out_proj` excluded from LoRA.
   - `gradient_checkpointing_kwargs={"use_reentrant": False}`.
   - Standard TRL `GRPOConfig` with `beta=0.0`, `loss_type="dr_grpo"`.
   - Use exact-match cipher reward function (trivial to implement).

2. **Go/no-go gate at day 2**: If a training step completes without error on the 4B proxy → proceed
   with TRL. If not → switch to custom GRPO loop (fastest fallback; NeMo-RL is overkill for the
   30-day deadline).

3. **30B scale-up**: Only attempt after 4B proof. Use ZeRO-3 (`nemotron_sft_zero3.py` config) with
   `use_mamba_kernels=False`. Budget an extra day for memory tuning.

4. **Do not attempt verl**: Documentation explicitly flags non-transformer architectures as
   requiring engineering contact. Not worth the risk in a 30-day window.

5. **Unsloth GRPO**: Treat as blocked until Unsloth issue #4711 is resolved. Use TRL directly.

---

## Sources Consulted

- TRL GRPOTrainer docs: `https://huggingface.co/docs/trl/main/en/grpo_trainer`
- TRL NeMo Gym integration: `https://huggingface.co/docs/trl/main/en/nemo_gym`
- TRL PR #5272 (Nemotron-3 SFT example added): `https://github.com/huggingface/trl/pull/5272`
- Unsloth issue #4711 (GRPO + Nemotron-Nano-30B): `https://github.com/unslothai/unsloth/issues/4711`
- Unsloth issue #3387 (GRPOTrainer + Falcon-H1 hybrid Mamba bug): `https://github.com/unslothai/unsloth/issues/3387`
- verl model engine docs: `https://verl.readthedocs.io/en/latest/workers/model_engine.html`
- NVIDIA Nemotron-3-Nano model card: `https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`
- NVIDIA Nemotron-3-Nano HF blog: `https://huggingface.co/blog/nvidia/nemotron-3-nano-efficient-open-intelligent-models`
- NVIDIA Nemotron Super RL docs: `https://docs.nvidia.com/nemotron/nightly/nemotron/super3/rl/index.html`
- NeMo-RL GitHub: `https://github.com/NVIDIA-NeMo/RL`
- Repo SFT scripts: `scripts/nemotron_sft_zero3.py`, `scripts/nemotron_sft_notebook_multigpu.py`, `scripts/sft_30b_single_4090.py`
