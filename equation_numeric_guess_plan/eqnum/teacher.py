"""Generate CoT traces with a local teacher model (vLLM-backed).

Defaults to Qwen3-Next-80B-A3B-Thinking AWQ-4bit (best math reasoning that
fits on the home rig at TP=2 on 5090s). DeepSeek-R1-Distill-Qwen-32B AWQ-4bit
is the documented fallback if vLLM hybrid-Mamba support is flaky.

Targets real train.csv puzzles by default (rejection-sample on gold answer).
Synthetic puzzles can also be passed; the interface is the same.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .score import extract_boxed
from .verifier import is_correct


_DEFAULT_TEACHER_MODEL = "cyankiwi/Qwen3-Next-80B-A3B-Thinking-AWQ-4bit"
_FALLBACK_TEACHER_MODEL = "Valdemardi/DeepSeek-R1-Distill-Qwen-32B-AWQ"


@dataclass
class TeacherConfig:
    max_new_tokens: int = 2048
    temperature: float = 0.6
    top_p: float = 0.95
    reject_wrong: bool = True


def vllm_teacher_backend(
    model_id: str = _DEFAULT_TEACHER_MODEL,
    tensor_parallel_size: int = 2,
    gpu_memory_utilization: float = 0.92,
    max_model_len: int | None = 4096,
    max_num_seqs: int = 16,
):
    """Construct a vLLM-backed teacher generator.

    Defaults tuned for a single 24 GB 4090 with a 32 B INT4 model:
    - 0.92 utilisation leaves a small safety margin after ~18 GB weights;
    - max_model_len 4096 caps KV cache at <2 GB on 32B (puzzles are short);
    - max_num_seqs 16 keeps concurrent generation contained.
    """
    from vllm import LLM, SamplingParams

    kwargs = {
        "model": model_id,
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
        "trust_remote_code": True,
        "max_num_seqs": max_num_seqs,
    }
    if max_model_len:
        kwargs["max_model_len"] = max_model_len
    llm = LLM(**kwargs)

    def _call(prompts, max_new_tokens=2048, temperature=0.6, top_p=0.95):
        sp = SamplingParams(max_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
        outs = llm.generate(prompts, sp)
        return [o.outputs[0].text for o in outs]
    return _call


def generate_traces(
    puzzles: Iterable[dict],
    out_path: str,
    backend_fn: Callable[..., list[str]],
    cfg: TeacherConfig = TeacherConfig(),
) -> dict:
    """Run the teacher on each puzzle, optionally reject-sample on gold."""
    puzzles = list(puzzles)
    completions = backend_fn(
        [p["prompt"] for p in puzzles],
        max_new_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
    )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    n_accepted = 0
    with open(out_path, "w") as f:
        for puzzle, completion in zip(puzzles, completions):
            boxed = extract_boxed(completion) or ""
            ok = is_correct(boxed, puzzle["answer"])
            if cfg.reject_wrong and not ok:
                continue
            f.write(json.dumps({
                "id": puzzle["id"],
                "prompt": puzzle["prompt"],
                "gold": puzzle["answer"],
                "trace": completion,
                "pred": boxed,
                "correct": ok,
            }) + "\n")
            n_accepted += 1
    return {"n_total": len(puzzles), "n_accepted": n_accepted}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", required=True, help="JSONL with id/prompt/answer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=_DEFAULT_TEACHER_MODEL)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--no-reject", action="store_true",
                    help="Keep all traces (do NOT filter by correctness).")
    args = ap.parse_args()

    puzzles = [json.loads(line) for line in open(args.puzzles)]
    backend = vllm_teacher_backend(
        model_id=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
    )
    cfg = TeacherConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        reject_wrong=not args.no_reject,
    )
    stats = generate_traces(puzzles, args.out, backend, cfg)
    print(f"teacher traces: accepted {stats['n_accepted']} / {stats['n_total']} → {args.out}")


if __name__ == "__main__":
    main()
