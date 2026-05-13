# Adapter validate and submit guide

Use this when you already have a LoRA adapter and need to confirm it is competition-ready before spending a submission slot. For training choices, data prep, and notebook maps, see `KAGGLE_PLAYBOOK.md`.

## What you are submitting

The competition does not take a CSV of answers. You submit one file:

- `submission.zip`
- Root of the zip must contain `adapter_config.json` and adapter weights (usually `adapter_model.safetensors`)
- Adapter must target **NVIDIA Nemotron-3-Nano-30B** with **LoRA rank at most 32**
- Kaggle scores the zip with **vLLM** on a hidden test set

Official limits and inference defaults are in `overview.md`.

## Two common paths

| Path | When to use | Local references |
|---|---|---|
| Train on Kaggle | You fine-tune inside a GPU notebook and save an adapter directory | `nvidia-nemotron-sfttrainer-training.ipynb`, `nemotron-unsloth-sft-training-3-30-2.ipynb`, `end-to-end-finetuning-for-lb-0-85.ipynb` |
| Repackage a public or external adapter | Smoke test, baseline, or adapter trained outside Kaggle | `nemotron-0-86-tinker-adapter-guide.ipynb`, `0-86-adapter-packaging-workflow.ipynb`, `nvidia-nemotron-trained-models-submission.ipynb`, `nemotron-tinker-adapter-repro.py` |

If the adapter was trained on **Tinker**, it is not submission-ready until converted to the Kaggle/vLLM layout. Use `tinker-submission-notebook.ipynb` and the conversion notes in `discussion-689915-open-progress-prize.md`.

## After training: what should exist on disk

Your adapter directory should look like this:

```text
trained_adapter/
  adapter_config.json
  adapter_model.safetensors
```

Optional tokenizer files are fine, but the zip contract only requires the config plus weights at the root.

## Pre-zip validation checklist

Run these checks before zipping.

### Config checks

- `peft_type` is `LORA`
- `r` is **32 or less**
- `base_model_name_or_path` points at Nemotron-3-Nano-30B
- `target_modules` matches the module family you intended to train
- `inference_mode` is `true` for packaging-only runs

Example from the first smoke-test public adapter in this repo: rank **32**, alpha **32**, dropout **0.0**, nine target modules.

### Weight checks

- `adapter_model.safetensors` exists and is non-empty
- Safetensors header tensor names match the config target modules
- You did not accidentally zip a checkpoint folder, tokenizer-only export, or CSV

### Training and scoring alignment

- Training user turns include the boxed-answer suffix used at eval time
- Assistant targets end with `\boxed{answer}` when you want the primary scorer path
- Local eval uses competition-like settings when possible: `temperature=0.0`, `top_p=1.0`, `max_tokens=7680`, `max_model_len=8192`, `max_lora_rank=32`

## Local validation before submit

Prefer metric-aligned notebooks over guessing from loss curves.

| Goal | Notebook |
|---|---|
| Score base vs LoRA on train or sample data | `nemotron-baseline-evaluation.ipynb` |
| Validate an existing `submission.zip` | `adapter-validation-notebook.ipynb` |
| Compare or convert adapters before packaging | `tinker-submission-notebook.ipynb` |
| Embedded vLLM check inside an Unsloth run | `nemotron-unsloth-sft-training-3-30-2.ipynb` |

Treat local scores as a sanity check only. Public `test.csv` is tiny; hidden scoring can still move the result.

## Package `submission.zip`

Rule: zip the **contents** of the adapter directory, not an extra parent folder.

### On Kaggle

```bash
cd /kaggle/working/trained_adapter
zip -r /kaggle/working/submission.zip adapter_config.json adapter_model.safetensors
```

For multi-gigabyte safetensors blobs, `ZIP_STORED` is often faster than heavy compression. See `nemotron-tinker-adapter-repro.py`.

### Off Kaggle

```bash
python3 - <<'PY'
import zipfile
from pathlib import Path

adapter_dir = Path("submissions/<run-name>/adapter")
out = Path("submissions/<run-name>/submission.zip")
required = ["adapter_config.json", "adapter_model.safetensors"]

for name in required:
    if not (adapter_dir / name).exists():
        raise FileNotFoundError(adapter_dir / name)

if out.exists():
    out.unlink()

with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
    for name in required:
        zf.write(adapter_dir / name, arcname=name)

with zipfile.ZipFile(out) as zf:
    names = zf.namelist()
    if any("/" in n.strip("/") for n in names):
        raise RuntimeError(f"nested zip paths: {names}")
    missing = [n for n in required if n not in names]
    if missing:
        raise RuntimeError(f"missing from zip root: {missing}")

print("ready:", out)
PY
```

### Zip checks that catch most failures

- `adapter_config.json` is at the zip root
- `adapter_model.safetensors` is at the zip root
- No nested directory such as `trained_adapter/adapter_config.json`
- Rank in config is 32 or less

## Submit

### From your machine with Kaggle CLI

```bash
kaggle competitions submit \
  -c nvidia-nemotron-model-reasoning-challenge \
  -f /absolute/path/to/submission.zip \
  -m "short description of this adapter run"
```

Check status:

```bash
kaggle competitions submissions -c nvidia-nemotron-model-reasoning-challenge
```

### From the Kaggle website

Competition page -> Submit Predictions -> upload `submission.zip`.

## How to read the result

| Status | Meaning |
|---|---|
| `PENDING` | Upload accepted; scoring not finished yet |
| Public score appears | End-to-end path worked; record score and adapter provenance |
| Error / no score | Usually packaging, config, rank, or vLLM load mismatch |

Record for every submission:

- Submission ref
- Adapter source or training notebook
- Rank, alpha, target modules
- Zip path used
- Validation notebook run, if any
- Final status and public score

## First smoke test in this repo

These artifacts document the working baseline path:

- Adapter source: `kienngx/nemotron-nano-30b-trained/Triton/tinker-adapter/1`
- Local adapter copy: `submissions/first-smoke-test/adapter/`
- Packaged zip: `submissions/first-smoke-test/submission.zip`
- Competition submission ref: `52578824`

That run was only to prove packaging and upload. It is not a custom trained adapter.

## Common failure modes

| Failure | Symptom | Fix |
|---|---|---|
| Missing root config | Reject or broken score | Put `adapter_config.json` at zip root |
| Nested folder in zip | Loader cannot find adapter | Re-zip only the two root files |
| Rank above 32 | Rule violation | Retrain or down-rank before submit |
| Wrong base model in config | vLLM load errors | Set `base_model_name_or_path` to Nemotron-3-Nano-30B |
| Unconverted Tinker adapter | Bad or low score after conversion loss | Run `tinker-submission-notebook.ipynb` conversion flow |
| Local eval settings differ from competition | Good notebook score, bad leaderboard | Match `overview.md` inference defaults in validation |

## Before you burn a daily submission slot

1. Adapter directory has config plus safetensors.
2. Config rank is 32 or less and base model is Nemotron-3-Nano-30B.
3. Zip root contains only the required adapter files, not an extra folder.
4. At least one validation notebook ran cleanly, or you are explicitly doing a packaging-only smoke test.
5. Submission message names the adapter source or training run.
6. You logged the submission ref immediately after upload.

## Related files

- `KAGGLE_PLAYBOOK.md` — broader train, eval, and notebook map
- `overview.md` — official submission and inference defaults
- `Dataset.md` — CSV schema only; not the submission artifact
- `community_code_notebooks/nemotron-0-86-tinker-adapter-guide.ipynb` — packaging-only reference
- `discussion-689915-open-progress-prize.md` — Tinker train and convert notes
