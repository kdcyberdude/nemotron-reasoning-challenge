# Nemotron Kaggle Playbook

Practical guide for the [NVIDIA Nemotron Model Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge) on Kaggle. It synthesizes the local copies under `community_code_notebooks/`, `overview.md`, `Dataset.md`, and the sample CSVs in `dataset/`.

Use this as a map of **what to do on Kaggle**, **what format the competition expects**, and **where community notebooks agree or disagree**.

---

## 1. What you are building

| Item | Requirement |
|---|---|
| Deliverable | `submission.zip` containing a **LoRA adapter** for **NVIDIA Nemotron-3-Nano-30B** |
| Rank cap | `max_lora_rank <= 32` |
| Required file | `adapter_config.json` at the **root** of the zip |
| Hidden scoring | vLLM inference on a private test set (hundreds of rows) |
| Public metric | Accuracy on extracted final answers |

Official constraints and inference defaults are summarized in `overview.md`. The sample data contract is in `Dataset.md`.

**Prize eligibility:** a public Kaggle notebook plus a write-up documenting methods, data, and techniques.

---

## 2. Data format and puzzle landscape

### 2.1 Files

| File | Columns | Notes |
|---|---|---|
| `train.csv` | `id`, `prompt`, `answer` | Full labeled set for local training and proxy eval |
| `test.csv` | `id`, `prompt` | Small public sample; scoring replaces this with a larger hidden set |

On Kaggle, competition data is usually mounted at:

`/kaggle/input/competitions/nvidia-nemotron-model-reasoning-challenge/`

Some older notebooks use alternate mount names such as `nvidia-nemotron-3-reasoning-challenge`. Always resolve paths from the competition data panel instead of hard-coding a stale slug.

### 2.2 Prompt shape

Each row is a self-contained reasoning puzzle: a narrative setup, several input→output examples, and a final instance to solve. Answers are short strings: binary strings, ciphertext, numbers, unit conversions, and similar.

### 2.3 Puzzle families seen in community EDA

Community notebooks consistently bucket prompts into overlapping families:

| Family | Typical cue in `prompt` | Answer style |
|---|---|---|
| Bit manipulation | “bit manipulation”, 8-bit binary strings | Fixed-width binary |
| Text decryption / encryption | “secret encryption rules”, cipher examples | Letters / words |
| Gravity / physics | “gravitational constant”, `d = 0.5*g*t²` | Numeric |
| Unit conversion | “unit conversion” | Numeric with units stripped |
| Numeral system | “numeral system” | Alphanumeric in a custom base |
| Symbol transform | Symbolic arithmetic with custom operators | Encoded symbol string |
| Numeric equation | Numeric expressions with hidden operators | Integer / numeric |

Primary EDA references:

- `all-6-puzzle-types-decoded-sft-training-data.ipynb`
- `nemotron-6-puzzle-types-decoded-rule-solvers.ipynb`
- `synthetic-data-generation.ipynb`
- `alice-in-nvidia-wonderland.ipynb`

**Caveat:** category counts are imbalanced. Several training notebooks deliberately oversample hard or rare families (`symbol_transform`, `numeric_equation`) and undersample easier ones. That helps local validation but can overfit heuristics if traces are too template-like.

---

## 3. Answer format and grading alignment

### 3.1 What the scorer expects

Competition grading (see `overview.md`):

1. Prefer content inside `\boxed{...}`.
2. Fall back to heuristic answer patterns.
3. Fall back to the last numeric value in the completion.
4. Compare to ground truth by exact string match or numeric tolerance.

Community eval notebooks mirror this with `extract_final_answer()` and `verify()` helpers. Example implementations appear in:

- `nemotron-baseline-evaluation.ipynb`
- `nemotron-unsloth-sft-training-3-30-2.ipynb`
- `adapter-validation-notebook.ipynb`

### 3.2 Prompt suffix used in training and eval

A recurring pattern appends boxed instructions to the user message:

```text
Please put your final answer inside `\boxed{}`. For example: `\boxed{your answer}`
```

Training targets are usually either:

- minimal: `\boxed{answer}`
- reasoning-heavy: `<think> ... </think>\n\n\boxed{answer}`

See `nemotron-unsloth-sft-training-3-30-2.ipynb`, `nvidia-nemotron-sfttrainer-training.ipynb`, and `full-pipeline-nvidia-nemotron-3-reasoning.ipynb`.

### 3.3 Train/eval mismatch pitfalls

| Pitfall | Why it hurts | Mitigation |
|---|---|---|
| Training without the boxed suffix | Model never learns the scored output convention | Copy the metric suffix into every training user turn |
| Teaching free-form “Final answer:” only | Scorer may still work, but `\boxed{}` is the primary path | Weight or supervise boxed tails (`BOXED_LOSS_WEIGHT` in Unsloth notebooks) |
| Long CoT without boxed tail | Heuristic extraction becomes brittle | Always end assistant turns with `\boxed{answer}` |
| Different chat template at eval | vLLM generations drift from SFT distribution | Use the same tokenizer chat template as training; validate with vLLM locally |
| Bit answers treated as floats | Case/format matters for binary strings | Several notebooks special-case bit manipulation as string equality |

---

## 4. Kaggle environment essentials

### 4.1 Accelerator choice

| Workload | Typical accelerator in notebooks | Notes |
|---|---|---|
| EDA / synthetic data / write-ups | CPU, internet on | Cheap exploration |
| 30B LoRA training | `nvidiaRtxPro6000` | Community training notebooks assume Blackwell-class VRAM |
| Adapter-only validation / packaging | `nvidiaRtxPro6000` or T4 | vLLM + LoRA load is memory-heavy |
| Outside-trained adapter upload | CPU or GPU | `nvidia-nemotron-trained-models-submission.ipynb`, `nemotron-tinker-adapter-repro.py` |

**Tradeoff:** CPU notebooks are easier to iterate, but they do not reproduce training-time memory behavior. A notebook that trains on a 96 GB GPU may fail on smaller hardware even if the LoRA rank is identical.

### 4.2 Internet on vs off

| Setting | When notebooks use it |
|---|---|
| Internet **on** | EDA, dataset generation, first-time pip experiments (`nvidia-nemotron-training.ipynb`, `synthetic-data-generation.ipynb`) |
| Internet **off** | Competition-grade training and scoring (`nemotron-unsloth-sft-training-3-30-2.ipynb`, `nvidia-nemotron-sfttrainer-training.ipynb`, `nemotron-baseline-evaluation.ipynb`) |

**Rule of thumb:** treat internet-off plus pinned offline wheel datasets as the reproducible path. Internet-on runs are fragile once Kaggle images change.

### 4.3 Standard inputs to attach

Most serious notebooks attach:

1. Competition data
2. Base model `metric/nemotron-3-nano-30b-a3b-bf16/transformers/default`
3. Offline dependency bundle, commonly `nvidia-nemotron-offline-packages`
4. Utility script for Blackwell Triton/ptxas, commonly `ryanholbrook/nvidia-utility-script`
5. Optional community datasets: CoT traces, distilled splits, prebuilt adapters, extra packages

`full-pipeline-nvidia-nemotron-3-reasoning.ipynb` documents this stack explicitly.

### 4.4 Path conventions

| Purpose | Common path pattern |
|---|---|
| Competition CSVs | `/kaggle/input/competitions/nvidia-nemotron-model-reasoning-challenge/` |
| Base model via Kaggle Models | `kagglehub.model_download("metric/nemotron-3-nano-30b-a3b-bf16/transformers/default")` |
| Base model via mounted model input | `/kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/...` |
| Working outputs | `/kaggle/working/` |
| Saved adapter before zipping | `/kaggle/working/` or a subfolder such as `nemotron-lora-adapter/` |
| Another notebook’s output | `/kaggle/input/notebooks/<owner>/<slug>/...` |
| Published model / dataset artifacts | `/kaggle/input/models/...`, `/kaggle/input/datasets/...` |

### 4.5 Blackwell / Nemotron-H bootstrap (do this before model load)

Recurring fixes across training and eval notebooks:

1. **RMSNorm Triton bypass** for Mamba blocks on Blackwell
2. **Copy and chmod `ptxas-blackwell`** from the NVIDIA utility script into `/tmp`
3. **Set `TRITON_PTXAS_PATH` / `TRITON_PTXAS_BLACKWELL_PATH`**
4. **Stub or patch `mamba_ssm` / cutlass imports** when extensions are unavailable
5. **Avoid reinstalling the image’s patched `torch`, `triton`, `transformers`, `peft`**; only add missing packages such as `datasets` and `trl` from offline wheels

Canonical write-up: `full-pipeline-nvidia-nemotron-3-reasoning.ipynb`, `nvidia-nemotron-sfttrainer-training.ipynb`, `nemotron-baseline-evaluation.ipynb`.

**Tradeoff:** these hacks are environment-specific. A notebook that runs on a fresh local A100 stack will not need all of them; a Kaggle Blackwell notebook often fails without them.

---

## 5. End-to-end workflow on Kaggle

```mermaid
flowchart LR
  A[Attach competition data + model + offline deps] --> B[EDA / puzzle typing]
  B --> C[Build SFT or RL dataset]
  C --> D[Train LoRA rank <= 32]
  D --> E[Local vLLM eval with metric helpers]
  E --> F[Save adapter + zip submission]
  F --> G[Competition submit + public notebook]
```

### 5.1 Explore and classify

Start on CPU with:

- `nvidia-nemotron-model-reasoning-challenge.ipynb`
- `nemotron-6-puzzle-types-decoded-rule-solvers.ipynb`
- `all-6-puzzle-types-decoded-sft-training-data.ipynb`

Goal: understand family frequencies, answer formats, and which rows are solver-friendly.

### 5.2 Build training data

Community patterns:

| Pattern | Representative notebooks | Tradeoff |
|---|---|---|
| Gold answer only | `nvidia-nemotron-submission-demo.ipynb`, parts of `nvidia-nemotron-sfttrainer-training.ipynb` | Fast, but weak reasoning prior |
| Hand-built or solver-built traces | `nemotron-unsloth-sft-training-3-30-2.ipynb`, `all-6-puzzle-types-decoded-sft-training-data.ipynb` | Better local scores if traces match true rules |
| External / distilled CSVs | `nemotron-sft-reasoning-trajectories-dataset.ipynb`, `end-to-end-finetuning-for-lb-0-85.ipynb` | Strong starting point; risk of stale IDs or mismatched prompts |
| Synthetic generators | `synthetic-data-generation.ipynb` | Cheap scale; may not match hidden test quirks |
| Solver-verified cryptarithm fixes | `solver-verified-cryptarithm-cot-v2-dataset.ipynb` | High value on a small slice; documents **negative results** where bad CoT hurt more than it helped |

### 5.3 Train a LoRA adapter

Common stacks:

| Stack | Notebooks | Notes |
|---|---|---|
| PEFT + TRL `SFTTrainer` | `nvidia-nemotron-sfttrainer-training.ipynb`, `nvidia-nemotron-soft-balanced-sampling-sft.ipynb`, `lb-training.ipynb` | Close to Hugging Face defaults |
| Unsloth + TRL | `nemotron-unsloth-sft-training-3-30-2.ipynb`, `unsloth-sft-full-data-training.ipynb`, `training-with-unsloth-to-achieve-0-85-lb.ipynb` | Faster iterations; extra env patching |
| SFT then GRPO | `full-pipeline-nvidia-nemotron-3-reasoning.ipynb`, `nvidia-nemotron-sft-grpo-colab-faster.ipynb` | Better format compliance potential; costly and unstable |
| Train outside Kaggle, upload adapter | `nvidia-nemotron-trained-models-submission.ipynb`, `nemotron-tinker-adapter-repro.py` | Uses external compute; zip packaging still must satisfy Kaggle |

Typical LoRA settings in high-performing notebooks:

- `r = 32`, `lora_alpha = 16` or `32`
- `target_modules = .*\.(in_proj|out_proj|up_proj|down_proj)$`
- `lora_dropout` between `0.0` and `0.1`
- bf16 training on GPU, often with gradient checkpointing

**Tradeoffs:**

- Higher rank uses the full budget but increases overfit and submission size.
- Longer `max_seq_len` improves hard puzzles but can blow memory budgets on 30B models.
- Category-balanced sampling stabilizes rare families but reduces steps on easy ones.
- Continuing from a public adapter is fast; incompatible `adapter_config.json` breaks vLLM load.

### 5.4 Evaluate before submitting

Use a metric-aligned notebook:

- `nemotron-baseline-evaluation.ipynb` for base vs LoRA scoring
- `adapter-validation-notebook.ipynb` to score an existing `submission.zip`
- `tinker-submission-notebook.ipynb` for adapter/config alignment checks
- `nemotron-unsloth-sft-training-3-30-2.ipynb` for embedded vLLM validation

Official-ish inference defaults from `overview.md`:

| Parameter | Competition default |
|---|---|
| `max_lora_rank` | 32 |
| `max_tokens` | 7680 |
| `top_p` | 1.0 |
| `temperature` | 0.0 |
| `max_num_seqs` | 64 |
| `gpu_memory_utilization` | 0.85 |
| `max_model_len` | 8192 |

**Important caveats from notebooks:**

- `nemotron-baseline-evaluation.ipynb` uses different local debug params in places (`temperature=1.0`, shorter `max_tokens`, shorter `max_model_len`). Use it to compare adapters, not as a literal public LB simulator.
- Public `test.csv` is tiny. Proxy eval on `train.csv` or a held-out split is standard, but it is not a guarantee on the hidden set.
- vLLM startup often needs a clean GPU after training (`gc.collect()`, `torch.cuda.empty_cache()`).

### 5.5 Package and submit

Minimum contract:

1. `save_pretrained()` the adapter to a directory containing `adapter_config.json` and weight shards.
2. Zip **the adapter root contents**, not an extra parent folder.
3. Upload `submission.zip` to the competition.

Common packaging patterns:

```bash
cd /kaggle/working/<adapter_dir>
zip -r /kaggle/working/submission.zip .
```

or Python `ZIP_STORED` for large safetensors blobs (`nemotron-tinker-adapter-repro.py`).

Reference flows:

- `nvidia-nemotron-submission-demo.ipynb` — minimal untrained adapter zip
- `nvidia-nemotron-trained-models-submission.ipynb` — outside-trained adapters
- `9-1-f.ipynb`, `lora-adapter-fusion-and-rank-compression-pipeline.ipynb`, `think-twice-self-correcting-reasoning.ipynb` — Tinker / fused adapter workflows

**Submission pitfalls**

| Failure mode | Symptom |
|---|---|
| Missing root `adapter_config.json` | Submission rejected or scored as broken |
| Nested directory inside zip | Loader cannot find adapter config |
| Rank > 32 | Rule violation |
| Dtype / module mismatch vs base | vLLM load errors in validation notebooks |
| Enormous uncompressed zip | Session timeout during save or upload |

---

## 6. Community notebook map

Grouped by job-to-be-done. Filenames refer to `community_code_notebooks/`.

### 6.1 Orientation and EDA

| Notebook | Role |
|---|---|
| `nvidia-nemotron-model-reasoning-challenge.ipynb` | Styled competition overview |
| `alice-in-nvidia-wonderland.ipynb` | Dataset intro / citation-oriented EDA |
| `nemotron-6-puzzle-types-decoded-rule-solvers.ipynb` | Puzzle typing plus strategy notes |
| `all-6-puzzle-types-decoded-sft-training-data.ipynb` | Deep dive plus SFT data prep ideas |

### 6.2 Synthetic and curated data

| Notebook | Role |
|---|---|
| `synthetic-data-generation.ipynb` | Generators for all major puzzle families |
| `solver-verified-cryptarithm-cot-v2-dataset.ipynb` | Fixed cryptarithm CoT dataset; documents failed approaches |
| `nemotron-sft-reasoning-trajectories-dataset.ipynb` | Training with external trajectory datasets |

### 6.3 Training baselines

| Notebook | Role |
|---|---|
| `nvidia-nemotron-submission-demo.ipynb` | Minimal create-LoRA-and-zip demo |
| `nvidia-nemotron-training.ipynb` | Early “get training working” path |
| `nvidia-nemotron-training-cot-labels.ipynb` | Offline deps plus CoT label training |
| `nvidia-nemotron-training-copy-run-instantly.ipynb` | Copy-ready training notebook |
| `nvidia-nemotron-sfttrainer-training.ipynb` | Straightforward TRL SFTTrainer |
| `nvidia-nemotron-soft-balanced-sampling-sft.ipynb` | Balanced sampling variant |
| `nemotron-sft-lora-with-cot.ipynb` | CoT-selected data |
| `lb-training.ipynb` | Mode switch: train on Kaggle vs load pretrained |
| `nemotron-3-nano-blackwell-optimized-reasoning.ipynb` | Blackwell-oriented training tweaks |

### 6.4 Higher-throughput or leaderboard-oriented runs

| Notebook | Role |
|---|---|
| `nemotron-unsloth-sft-training-3-30-2.ipynb` | Large Unsloth notebook with traces, weighted boxed loss, vLLM validation |
| `unsloth-sft-full-data-training.ipynb` | Full-data Unsloth SFT |
| `training-with-unsloth-to-achieve-0-85-lb.ipynb` | Unsloth pipeline targeting strong public LB |
| `end-to-end-finetuning-for-lb-0-85.ipynb` | End-to-end pipeline with external artifacts |
| `end-to-end-finetuning-for-lb-0-82-csv-custom.ipynb` | Variant using custom CSV inputs |
| `full-pipeline-nvidia-nemotron-3-reasoning.ipynb` | SFT + GRPO multi-phase reference |
| `nvidia-nemotron-sft-grpo-colab-faster.ipynb` | Colab/Kaggle hybrid SFT→GRPO |

### 6.5 Evaluation, adapter surgery, and alternative stacks

| Notebook | Role |
|---|---|
| `nemotron-baseline-evaluation.ipynb` | Metric utility plus vLLM baseline/LoRA eval |
| `adapter-validation-notebook.ipynb` | Validate a `submission.zip` locally |
| `tinker-submission-notebook.ipynb` | Compare, align, and repack adapters |
| `9-1-f.ipynb` | Tinker fusion / rank-32 submission |
| `lora-adapter-fusion-and-rank-compression-pipeline.ipynb` | Adapter fusion and compression |
| `think-twice-self-correcting-reasoning.ipynb` | Self-correction style inference/training experiment |
| `nemotron-tinker-adapter-repro.py` | Minimal zip repackaging script |

### 6.6 Submit without training on Kaggle

| Notebook | Role |
|---|---|
| `nvidia-nemotron-trained-models-submission.ipynb` | Package externally trained adapters |

---

## 7. Method tradeoffs observed in community work

### 7.1 Supervised fine-tuning vs RL

| Approach | Upside | Downside |
|---|---|---|
| SFT on gold answers | Stable, cheaper, easy to debug | Limited reasoning unless traces are good |
| SFT on solver traces | Teaches intermediate reasoning | Templates can be wrong on edge cases; see cryptarithm notebook |
| GRPO / reward shaping | Can enforce `\boxed{}` and answer match | Expensive, sensitive hyperparameters, easy to destabilize |

`nvidia-nemotron-sft-grpo-colab-faster.ipynb` notes higher **training** temperature for exploration even though **evaluation** is greedy.

### 7.2 Trace quality beats trace quantity

`solver-verified-cryptarithm-cot-v2-dataset.ipynb` is explicit that a popular baseline CoT for cryptarithm rows was wrong whenever the hidden operator was not pure concatenation. Fixing labels helped; generic synthetic CoT without solver verification did not.

### 7.3 Sampling and curriculum

`nemotron-unsloth-sft-training-3-30-2.ipynb` and `nvidia-nemotron-soft-balanced-sampling-sft.ipynb` oversample rare families. That is useful when local validation is category-stratified, but it can undertrain the majority distribution if pushed too far.

### 7.4 Continue training vs train from scratch

Many notebooks support:

- **Mode A:** train on Kaggle
- **Mode B:** load a public adapter and only validate or lightly fine-tune

This is fast, but adapter metadata must remain compatible with the base model and vLLM LoRA loader.

### 7.5 Local notebook scores vs leaderboard

Notebook titles such as `end-to-end-finetuning-for-lb-0-85.ipynb` and `training-with-unsloth-to-achieve-0-85-lb.ipynb` reflect public LB targets at the time they were written. Treat them as **pipelines**, not guarantees. Hidden test composition, seed variance, and adapter packaging all move the real score.

---

## 8. Recommended starter paths

### Path A — First submission today

1. Fork `nvidia-nemotron-submission-demo.ipynb`.
2. Attach competition data and the metric base model.
3. Run the demo LoRA init and zip step to learn packaging.
4. Swap in real training from `nvidia-nemotron-sfttrainer-training.ipynb` or `nemotron-unsloth-sft-training-3-30-2.ipynb`.

### Path B — Understand the data before training

1. Run `all-6-puzzle-types-decoded-sft-training-data.ipynb`.
2. Read `synthetic-data-generation.ipynb` for rule generators.
3. Build a small family-stratified validation split before any large training run.

### Path C — Train seriously on Kaggle GPU

1. Use `nvidiaRtxPro6000`, internet off.
2. Attach offline packages and `ryanholbrook/nvidia-utility-script`.
3. Apply the Blackwell bootstrap cells before loading Nemotron.
4. Train with `nemotron-unsloth-sft-training-3-30-2.ipynb` or `nvidia-nemotron-sfttrainer-training.ipynb`.
5. Validate with `adapter-validation-notebook.ipynb` or `nemotron-baseline-evaluation.ipynb`.
6. Submit `submission.zip` and publish the notebook for prize eligibility.

### Path D — Train outside Kaggle

1. Train locally or on cloud GPUs.
2. Repackage with `nemotron-tinker-adapter-repro.py` or `nvidia-nemotron-trained-models-submission.ipynb`.
3. Validate on Kaggle GPU before burning daily submission slots.

---

## 9. Checklists

### Before training

- [ ] Competition data attached and readable from `/kaggle/input/...`
- [ ] Base model resolves through `kagglehub` or model input mount
- [ ] Offline wheels attached if internet is off
- [ ] Utility script attached on Blackwell images
- [ ] Bootstrap / Triton fixes executed before `from_pretrained`
- [ ] LoRA `r <= 32` and target modules match the base architecture

### Before zipping

- [ ] `adapter_config.json` sits beside weight files in the directory you zip
- [ ] Rank and target modules in config match training
- [ ] Validation notebook loads the adapter with vLLM
- [ ] Sample generations end with parseable `\boxed{...}` on hard rows

### Before claiming a leaderboard result

- [ ] Evaluated with metric-aligned extraction, not hand-checked snippets only
- [ ] Tested packaging from the same directory layout used for upload
- [ ] Public notebook and write-up prepared if shooting for prizes

---

## 10. Local repo pointers

| File | Purpose |
|---|---|
| `overview.md` | Official competition rules, inference defaults, timeline |
| `Dataset.md` | CSV schema and submission contract |
| `dataset/train.csv` | Sample labeled data |
| `dataset/test.csv` | Sample unlabeled data |
| `community_code_notebooks/` | Local mirrors of public Kaggle notebooks |

---

## 11. Glossary

| Term | Meaning here |
|---|---|
| Adapter | LoRA weight set plus `adapter_config.json` |
| Metric notebook | Community name for NVIDIA/Kaggle scoring utilities around vLLM |
| Trace / CoT | Intermediate reasoning text before the boxed final answer |
| Proxy eval | Scoring `train.csv` or a holdout split because hidden tests are unavailable |
| Utility script | Kaggle notebook dependency that supplies Blackwell `ptxas` and related tooling |

---

*Generated from the notebook corpus and project docs in this repository. Re-verify competition rules and Kaggle mount paths on the live competition page before submitting.*
