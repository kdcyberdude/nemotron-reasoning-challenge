"""Run Nemotron + LoRA inference on the full public train split on Kaggle."""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path

import kagglehub
import pandas as pd

BOXED_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)
REQUIRED_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
WORKING = Path("/kaggle/working")
DATA_PATH = Path("/kaggle/input/competitions/nvidia-nemotron-model-reasoning-challenge")
RESULTS_PATH = WORKING / "predictions.jsonl"
SUMMARY_PATH = WORKING / "summary.json"
CSV_PATH = WORKING / "predictions.csv"
BATCH_SIZE = 32


def assert_blackwell_gpu() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this kernel must run on a GPU session")
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    if major < 9:
        raise RuntimeError(
            f"Wrong GPU {name} (sm_{major}{minor}); need RTX PRO 6000 Blackwell (sm_120+)"
        )
    print(f"Using GPU {name} (sm_{major}{minor})")


def bootstrap_blackwell() -> None:
    import shutil
    import stat
    import subprocess
    import sys

    os.environ["TRANSFORMERS_NO_TF"] = "1"
    os.environ["TRANSFORMERS_NO_FLAX"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    metric_roots = (
        Path("/kaggle/usr/lib/nvidia-metric-utility-script"),
        Path("/kaggle/usr/lib/notebooks/metric/nvidia_metric_utility_script"),
        Path("/kaggle/usr/lib/notebooks/ryanholbrook/nvidia-utility-script"),
        Path("/kaggle/usr/lib/notebooks/ryanholbrook/nvidia_utility_script"),
    )
    metric_root = next((path for path in metric_roots if path.exists()), None)
    if metric_root is not None:
        commands = [
            "uv pip uninstall torch torchvision torchaudio",
            f"tar -cf - -C {metric_root} . | tar -xf - -C /tmp",
            "chmod +x /tmp/triton/backends/nvidia/bin/ptxas",
            "chmod +x /tmp/triton/backends/nvidia/bin/ptxas-blackwell",
        ]
        for cmd in commands:
            print(f"Running: {cmd}")
            subprocess.run(cmd, shell=True, check=True)
        sys.path.insert(0, "/tmp")
        os.environ["TRITON_PTXAS_PATH"] = "/tmp/triton/backends/nvidia/bin/ptxas"
        os.environ["TRITON_PTXAS_BLACKWELL_PATH"] = (
            "/tmp/triton/backends/nvidia/bin/ptxas-blackwell"
        )
        print(f"Blackwell bootstrap ready from {metric_root}")
        return

    ptxas_blackwell = next(
        (candidate for candidate in Path("/kaggle").rglob("ptxas-blackwell") if candidate.is_file()),
        None,
    )
    if ptxas_blackwell is None:
        raise FileNotFoundError(
            "No Blackwell utility found. Attach metric/nvidia-metric-utility-script "
            "or ryanholbrook/nvidia-utility-script as a Utility script input."
        )

    dst = Path("/tmp/ptxas-blackwell")
    if dst.exists():
        dst.unlink()
    shutil.copy2(ptxas_blackwell, dst)
    dst.chmod(dst.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    os.environ["TRITON_PTXAS_PATH"] = str(dst)
    os.environ["TRITON_PTXAS_BLACKWELL_PATH"] = str(dst)
    print(f"Blackwell bootstrap ready from {ptxas_blackwell}")


def extract_final_answer(text: str | None) -> str:
    if text is None:
        return "NOT_FOUND"

    # Find the LAST \boxed{ and take everything on that same line up to the
    # LAST '}' on that line. This correctly handles answers that start with '}'
    # (equation_numeric_deduce uses '}' as a unary-minus prefix), AND avoids
    # grabbing post-closing content like the '$' in '\boxed{22}$'.
    needle = r"\boxed{"
    idx = text.rfind(needle)
    if idx != -1:
        line = text[idx + len(needle):].split('\n', 1)[0]
        close = line.rfind('}')
        return line[:close].strip() if close != -1 else line.strip()

    patterns = [
        r"The final answer is:\s*([^\n]+)",
        r"Final answer is:\s*([^\n]+)",
        r"Final answer\s*[:：]\s*([^\n]+)",
        r"final answer\s*[:：]\s*([^\n]+)",
    ]
    for pattern in patterns:
        found = re.findall(pattern, text, re.IGNORECASE)
        if found:
            return found[-1].strip()

    matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    if matches:
        return matches[-1]

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "NOT_FOUND"


def verify(stored_answer: str, predicted: str) -> bool:
    stored_answer = stored_answer.strip()
    predicted = predicted.strip()
    try:
        stored_num = float(stored_answer)
        predicted_num = float(predicted)
        return math.isclose(stored_num, predicted_num, rel_tol=1e-2, abs_tol=1e-5)
    except Exception:
        return predicted.lower() == stored_answer.lower()


def find_adapter_dir() -> Path:
    candidates: list[tuple[Path, int]] = []
    for config_path in Path("/kaggle/input").rglob("adapter_config.json"):
        adapter_dir = config_path.parent
        if all((adapter_dir / name).exists() for name in REQUIRED_ADAPTER_FILES):
            size = (adapter_dir / "adapter_model.safetensors").stat().st_size
            candidates.append((adapter_dir, size))
    if not candidates:
        raise FileNotFoundError("No adapter directory found under /kaggle/input")
    candidates.sort(key=lambda item: ("tinker" not in str(item[0]).lower(), -item[1]))
    adapter_dir = candidates[0][0]
    print(f"Selected adapter: {adapter_dir}")
    return adapter_dir


def load_completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done.add(str(row["id"]))
    return done


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_prompts(df: pd.DataFrame, tokenizer) -> list[str]:
    prompts: list[str] = []
    for prompt in df["prompt"].tolist():
        user_content = prompt + BOXED_SUFFIX
        try:
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        except Exception:
            prompt_text = user_content
        prompts.append(prompt_text)
    return prompts


def write_summary(
    *,
    adapter_dir: Path,
    model_path: str,
    total_rows: int,
    correct_total: int,
    elapsed_seconds: float,
) -> None:
    summary = {
        "adapter": str(adapter_dir),
        "model": model_path,
        "rows_total": total_rows,
        "correct_total": correct_total,
        "accuracy_total": correct_total / total_rows if total_rows else 0.0,
        "elapsed_seconds": elapsed_seconds,
        "max_lora_rank": 32,
        "max_tokens": 7680,
        "top_p": 1.0,
        "temperature": 0.0,
        "max_num_seqs": 64,
        "gpu_memory_utilization": 0.85,
        "max_model_len": 8192,
        "batch_size": BATCH_SIZE,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    bootstrap_blackwell()
    assert_blackwell_gpu()

    adapter_dir = find_adapter_dir()
    model_path = kagglehub.model_download(
        "metric/nemotron-3-nano-30b-a3b-bf16/transformers/default"
    )
    print(f"Model path: {model_path}")

    train_df = pd.read_csv(DATA_PATH / "train.csv")
    completed = load_completed_ids(RESULTS_PATH)
    if completed:
        train_df = train_df[~train_df["id"].astype(str).isin(completed)].reset_index(drop=True)
        print(f"Resuming with {len(completed)} completed rows; {len(train_df)} remaining")
    else:
        print(f"Running {len(train_df)} train rows")

    if train_df.empty:
        print("Nothing left to run.")
        return

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=str(model_path),
        tensor_parallel_size=1,
        max_num_seqs=64,
        gpu_memory_utilization=0.85,
        dtype="auto",
        max_model_len=8192,
        trust_remote_code=True,
        enable_lora=True,
        max_lora_rank=32,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=7680,
    )
    tokenizer = llm.get_tokenizer()
    lora_req = LoRARequest("adapter", 1, str(adapter_dir))

    run_started = time.time()
    processed_this_run = 0

    for start in range(0, len(train_df), BATCH_SIZE):
        batch_df = train_df.iloc[start : start + BATCH_SIZE].reset_index(drop=True)
        prompts = build_prompts(batch_df, tokenizer)
        batch_started = time.time()
        outputs = llm.generate(
            prompts,
            sampling_params=sampling_params,
            lora_request=lora_req,
        )
        batch_elapsed = time.time() - batch_started

        for row, output in zip(batch_df.itertuples(index=False), outputs):
            raw_text = output.outputs[0].text
            pred = extract_final_answer(raw_text)
            ok = verify(str(row.answer), pred)
            append_jsonl(
                RESULTS_PATH,
                {
                    "id": str(row.id),
                    "answer": str(row.answer),
                    "prediction": pred,
                    "correct": ok,
                    "raw_output": raw_text,
                },
            )

        processed_this_run += len(batch_df)
        done_total = len(completed) + processed_this_run
        print(
            f"Batch {start // BATCH_SIZE + 1}: rows {done_total}/{len(completed) + len(train_df)} "
            f"batch_seconds={batch_elapsed:.1f}"
        )

    all_records: list[dict] = []
    with RESULTS_PATH.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                all_records.append(json.loads(line))

    pd.DataFrame(all_records).to_csv(CSV_PATH, index=False)
    correct_total = sum(int(row.get("correct", False)) for row in all_records)
    write_summary(
        adapter_dir=adapter_dir,
        model_path=str(model_path),
        total_rows=len(all_records),
        correct_total=correct_total,
        elapsed_seconds=time.time() - run_started,
    )
    print(f"Wrote {RESULTS_PATH}, {CSV_PATH}, and {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
