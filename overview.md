# NVIDIA Nemotron Model Reasoning Challenge

## Overview

Develop techniques that improve reasoning accuracy using NVIDIA Nemotron open models on a novel reasoning benchmark developed by NVIDIA Research.

**Baseline model:** NVIDIA Nemotron-3-Nano-30B
**Task:** Produce a LoRA adapter that improves reasoning performance on a proprietary benchmark
**Platform:** Kaggle

---

## What Participants Will Do

- Experiment with prompting, data pipelines, and lightweight fine-tuning
- Evaluate approaches on a new reasoning benchmark by NVIDIA Research
- Submit a LoRA adapter (rank ≤ 32) for the Nemotron-3-Nano-30B base model

### Allowed Approaches

- Prompting strategies
- Data filtering and curation
- Synthetic data generation
- Reinforcement learning
- Lightweight fine-tuning
- Other approaches (participant's choice)

### Tooling Freedom

- Any training framework, library, or ecosystem (Hugging Face, Unsloth, Axolotl, TRL, etc.)
- NVIDIA-provided recipes are optional starting points

---

## Submission Requirements

| Requirement | Detail |
|---|---|
| Format | `submission.zip` containing the LoRA adapter |
| Adapter rank | At most 32 (`max_lora_rank: 32`) |
| Required file | `adapter_config.json` must be included |
| Base model | NVIDIA Nemotron-3-Nano-30B |
| Inference engine | vLLM |

---

## Evaluation

### Metric

**Accuracy** — proportion of correctly answered questions on the test set.

### Inference Parameters

| Parameter | Value |
|---|---|
| `max_lora_rank` | 32 |
| `max_tokens` | 7680 |
| `top_p` | 1.0 |
| `temperature` | 0.0 |
| `max_num_seqs` | 64 |
| `gpu_memory_utilization` | 0.85 |
| `max_model_len` | 8192 |

### Grading Logic

1. Model is prompted to place its final answer within a `\boxed{}` LaTeX command
2. The metric extracts the answer, prioritizing `\boxed{}` content, then falling back to heuristic patterns or the last numeric value
3. A prediction is correct if it matches ground truth:
   - Exactly as a string, **OR**
   - Within a relative numerical tolerance

---

## Timeline

| Date | Event |
|---|---|
| March 16, 2026 | Start Date |
| April 9, 2026 | **Midpoint Cut-off** (Open Progress Prize) |
| April 16, 2026 | Methodology submissions cut-off (Open Progress Prize) |
| April 22-24, 2026 | Open Progress Prize winners announced at Cloud NEXT |
| June 8, 2026 | Entry Deadline + Team Merger Deadline |
| June 15, 2026 | **Competition End & Final Submission Deadline** |

> All deadlines at 11:59 PM UTC unless otherwise noted.

---

## Prizes

### Final Leaderboard

| Place | Cash | DGX Sparks |
|---|---|---|
| 1st | $25,000 | 5 units |
| 2nd | $15,000 | 2 units |
| 3rd | $5,000 | 1 unit |

### Open Progress Prize (Midpoint — April 9, 2026)

- **$5,000 + 1 DGX Spark**
- Awarded to the team with the highest leaderboard score at the midpoint cut-off
- Requires qualifying public documentation submitted by April 16, 2026

### Open Contribution Awards (3 categories)

| Category | Prize | Eligibility |
|---|---|---|
| Best Data / Synthetic Data Method | 1 DGX Spark | Top 10% of leaderboard |
| Best RL Method | 1 DGX Spark | Top 10% of leaderboard |
| Best Fine-tuning Method | 1 DGX Spark | Top 10% of leaderboard |

> Entries submitted via a dedicated form with a link to the notebook.

### Prize Eligibility

- **Required:** Public Kaggle notebook + solution write-up documenting methods, datasets, and techniques
- Submissions without qualifying public documentation may be deemed ineligible
- Each eligible participant may receive no more than one (1) DGX Spark
- Hardware cascades to next highest-ranked eligible teams if restrictions apply

---

## Compute

- **Google Cloud G4 VMs** powered by NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs
- Provided as the compute backbone for the challenge
- Suitable for both fine-tuning and high-throughput inference

---

## Key Constraints to Remember

1. **LoRA adapter rank ≤ 32** — this is a hard limit
2. **`adapter_config.json` is required** in the submission
3. **Temperature = 0.0** — inference is deterministic
4. **Max output tokens = 7680** — plan prompt + response length accordingly
5. **`\boxed{}` answer format** — train the model to output answers in this format
6. **Public notebook + write-up required** for prize eligibility