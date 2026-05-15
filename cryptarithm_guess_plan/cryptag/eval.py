"""Cryptarithm_guess eval harness.

Loads a list of (id, prompt, answer) rows, runs a backend, scores with the
Kaggle grader, emits per-operator + per-rule-family + Wilson-CI metrics.

Backends:
  - MockBackend: dict lookup for tests
  - VLLMBackend: real inference (lazy imported)
  - HFBackend: HF generate (lazy imported)
"""
from __future__ import annotations
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .grader import extract_answer, verify
from .parse import OP_CHARS
from .prompt import TEMPLATES, render


class Backend(Protocol):
    def generate(self, prompts: list[tuple[str, str]], max_tokens: int, temperature: float) -> list[str]: ...


@dataclass
class MockBackend:
    completions: dict[str, str]

    def generate(self, prompts, max_tokens, temperature):
        out = []
        for sys_text, user_text in prompts:
            key = user_text.split("\n\nPlease put")[0]
            if key.endswith("\n\n"):
                key = key[:-2]
            out.append(self.completions.get(key, ""))
        return out


@dataclass
class EvalConfig:
    out_path: Path
    prompt_template: str = "plain"
    max_tokens: int = 7680
    temperature: float = 0.0


def _wilson_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _extract_query_op(prompt: str) -> str | None:
    if "Now, determine the result for:" not in prompt:
        return None
    q = prompt.split("Now, determine the result for:")[1].strip().splitlines()[0]
    ops = [c for c in q if c in OP_CHARS]
    return ops[0] if ops else None


def _count_hallucinated_ops(completion: str, puzzle_prompt: str) -> int:
    HALLUC_WORDS = [
        "modulo", "XOR", "OR-gate", "AND-gate", "bitshift", "shift_left",
        "shift_right", "right shift", "left shift", "concat", "bitwise",
    ]
    puzzle_lower = puzzle_prompt.lower()
    count = 0
    for w in HALLUC_WORDS:
        if w.lower() in completion.lower() and w.lower() not in puzzle_lower:
            count += 1
    return count


def run_eval(rows: list[dict], backend, cfg: EvalConfig) -> dict:
    template = TEMPLATES.get(cfg.prompt_template, TEMPLATES["plain"])
    prompts = [render(template, r["prompt"]) for r in rows]
    completions = backend.generate(prompts, max_tokens=cfg.max_tokens, temperature=cfg.temperature)

    per_op_total: dict[str, int] = {}
    per_op_correct: dict[str, int] = {}
    samples = []
    n_correct = 0
    n_format_ok = 0
    n_halluc = 0

    for row, comp in zip(rows, completions):
        pred = extract_answer(comp)
        ok = verify(str(row["answer"]), pred)
        op = _extract_query_op(row["prompt"]) or "?"
        per_op_total[op] = per_op_total.get(op, 0) + 1
        if ok:
            per_op_correct[op] = per_op_correct.get(op, 0) + 1
            n_correct += 1
        if "\\boxed{" in comp:
            n_format_ok += 1
        if _count_hallucinated_ops(comp, row["prompt"]) > 0:
            n_halluc += 1
        samples.append({
            "id": row["id"],
            "query_op": op,
            "gold": str(row["answer"]),
            "pred": pred,
            "correct": ok,
            "cot_len": len(comp),
        })

    n = len(rows)
    acc = n_correct / n if n else 0.0
    lo, hi = _wilson_ci(acc, n)
    out = {
        "overall_acc": acc,
        "wilson_ci_95": [lo, hi],
        "n_total": n,
        "n_correct": n_correct,
        "format_compliance_rate": n_format_ok / n if n else 0.0,
        "hallucinated_op_rate": n_halluc / n if n else 0.0,
        "per_op_acc": {op: per_op_correct.get(op, 0) / per_op_total[op] for op in per_op_total},
        "per_op_total": per_op_total,
        "samples": samples,
        "config": {
            "prompt_template": cfg.prompt_template,
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
        },
    }
    cfg.out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.out_path.write_text(json.dumps(out, indent=2))
    return out


def _load_vllm_backend(model_id: str, adapter_path: str | None, max_tokens: int, tensor_parallel: int = 1):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    class VLLMBackend:
        def __init__(self):
            self.llm = LLM(
                model=model_id,
                enable_lora=adapter_path is not None,
                max_lora_rank=32,
                max_model_len=8192,
                gpu_memory_utilization=0.85,
                max_num_seqs=64,
                tensor_parallel_size=tensor_parallel,
            )
            self.lora = LoRARequest("a", 1, adapter_path) if adapter_path else None

        def generate(self, prompts, max_tokens, temperature):
            sps = SamplingParams(temperature=temperature, top_p=1.0, max_tokens=max_tokens)
            chat = [
                [{"role": "system", "content": s}, {"role": "user", "content": u}] if s
                else [{"role": "user", "content": u}]
                for (s, u) in prompts
            ]
            outs = self.llm.chat(chat, sampling_params=sps, lora_request=self.lora)
            return [o.outputs[0].text for o in outs]

    return VLLMBackend()


def _load_hf_backend(model_id: str, adapter_path: str | None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    import torch

    class HFBackend:
        def __init__(self):
            self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
            )
            if adapter_path:
                self.model = PeftModel.from_pretrained(self.model, adapter_path)
            self.model.eval()

        def generate(self, prompts, max_tokens, temperature):
            outs = []
            for sys_text, user_text in prompts:
                msgs = (
                    ([{"role": "system", "content": sys_text}] if sys_text else [])
                    + [{"role": "user", "content": user_text}]
                )
                inp = self.tok.apply_chat_template(
                    msgs, return_tensors="pt", add_generation_prompt=True
                ).to(self.model.device)
                with torch.no_grad():
                    o = self.model.generate(
                        inp,
                        max_new_tokens=max_tokens,
                        do_sample=temperature > 0,
                        temperature=temperature if temperature > 0 else 1.0,
                        top_p=1.0,
                    )
                outs.append(self.tok.decode(o[0][inp.shape[-1]:], skip_special_tokens=True))
            return outs

    return HFBackend()


def _cli():
    import argparse
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="guess_train | guess_val | guess_test | _all_guess_")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--backend", choices=["vllm", "hf", "mock"], default="vllm")
    ap.add_argument("--prompt-template", default="plain", choices=list(TEMPLATES))
    ap.add_argument("--max-tokens", type=int, default=7680)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--tensor-parallel", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent.parent
    splits = json.loads((repo / "cryptarithm_guess_plan/data/splits/guess_splits.json").read_text())
    train = pd.read_csv(repo / "dataset/train.csv")
    cats = pd.read_csv(repo / "dataset/train_categories.csv")
    m = train.merge(cats[["id", "category"]], on="id", how="left")
    if args.split == "_all_guess_":
        rows_df = m[m["category"] == "cryptarithm_guess"]
    else:
        rows_df = train[train["id"].isin(splits[args.split])]
    rows = rows_df.to_dict("records")

    if args.backend == "vllm":
        backend = _load_vllm_backend(args.model, args.adapter, args.max_tokens, args.tensor_parallel)
    elif args.backend == "hf":
        backend = _load_hf_backend(args.model, args.adapter)
    else:
        raise ValueError("Use a real backend at the CLI; mock is for tests")

    cfg = EvalConfig(
        out_path=Path(args.out),
        prompt_template=args.prompt_template,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    result = run_eval(rows=rows, backend=backend, cfg=cfg)
    print(
        f"Overall acc: {result['overall_acc']:.4f} (Wilson 95% CI: "
        f"{result['wilson_ci_95'][0]:.3f}–{result['wilson_ci_95'][1]:.3f})"
    )
    print(f"Per-op acc: {result['per_op_acc']}")


if __name__ == "__main__":
    _cli()
