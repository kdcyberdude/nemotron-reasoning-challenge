"""Cryptarithm eval harness.

Runs a model (HF generate or vLLM) on a parquet split, extracts answers
via grader.extract_answer, computes accuracy + breakdowns, writes eval.json.

Backends:
  * MockBackend — for unit tests; deterministic dict lookup, suffix-stripping
  * HFBackend   — transformers + peft for 4B dev iteration (lazy import)
  * VLLMBackend — vllm for 30B and final scoring (lazy import)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import pandas as pd

from .grader import extract_answer, verify


class Backend(Protocol):
    def generate(self, prompts: list[str], max_tokens: int, temperature: float) -> list[str]: ...


@dataclass
class MockBackend:
    """Deterministic backend for tests: looks up prompt -> completion in a dict.

    Strips the boxed-suffix appended by run_eval before lookup so test fixtures
    can use clean prompts as keys.
    """

    completions: dict[str, str]
    _suffix_marker: str = "\n\nPlease put"

    def generate(self, prompts: list[str], max_tokens: int, temperature: float) -> list[str]:
        out = []
        for p in prompts:
            # Strip the suffix that run_eval appends before dict lookup
            key = p.split(self._suffix_marker)[0]
            out.append(self.completions.get(key, ""))
        return out


@dataclass
class EvalConfig:
    split_path: Path
    out_path: Path
    exp_id: str
    max_tokens: int = 7680
    temperature: float = 0.0
    boxed_suffix: str = (
        "\n\nPlease put your final answer inside `\\boxed{}`. "
        "For example: `\\boxed{your answer}`"
    )


def _percentile(xs: list[int], p: float) -> int:
    if not xs:
        return 0
    sorted_xs = sorted(xs)
    # Use floor((n-1)*p) so p50 of [1, 501] returns 1, not 501
    idx = int((len(sorted_xs) - 1) * p)
    return sorted_xs[idx]


def run_eval(cfg: EvalConfig, backend: Backend) -> dict:
    df = pd.read_parquet(cfg.split_path)
    required = {"id", "prompt", "answer"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"split parquet missing columns: {missing}")

    prompts = [p + cfg.boxed_suffix for p in df["prompt"].astype(str).tolist()]
    completions = backend.generate(prompts, cfg.max_tokens, cfg.temperature)

    samples = []
    cot_lengths: list[int] = []
    for i, (_, row) in enumerate(df.iterrows()):
        comp = completions[i]
        predicted = extract_answer(comp)
        gold = str(row["answer"])
        correct = verify(gold, predicted)
        cot_lengths.append(len(comp.split()))
        samples.append(
            {
                "id": str(row["id"]),
                "predicted": predicted,
                "gold": gold,
                "correct": bool(correct),
                "cot_word_len": cot_lengths[-1],
                "rule_signature": str(row.get("rule_signature", "")),
                "subtype": str(row.get("subtype", "")),
                "raw_completion_preview": comp[:300],
            }
        )

    n_total = len(samples)
    n_correct = sum(1 for s in samples if s["correct"])

    per_rule: dict[str, dict[str, int]] = {}
    per_subtype: dict[str, dict[str, int]] = {}
    for s in samples:
        rule_bucket = per_rule.setdefault(s["rule_signature"] or "unknown", {"n": 0, "ok": 0})
        rule_bucket["n"] += 1
        rule_bucket["ok"] += int(s["correct"])
        st_bucket = per_subtype.setdefault(s["subtype"] or "unknown", {"n": 0, "ok": 0})
        st_bucket["n"] += 1
        st_bucket["ok"] += int(s["correct"])

    result = {
        "exp_id": cfg.exp_id,
        "split": str(cfg.split_path),
        "n_total": n_total,
        "n_correct": n_correct,
        "overall_acc": n_correct / n_total if n_total else 0.0,
        "per_rule_family_acc": {k: v["ok"] / v["n"] for k, v in per_rule.items()},
        "per_rule_family_n": {k: v["n"] for k, v in per_rule.items()},
        "subtype_acc": {k: v["ok"] / v["n"] for k, v in per_subtype.items()},
        "subtype_n": {k: v["n"] for k, v in per_subtype.items()},
        "cot_length_distribution": {
            "p50": _percentile(cot_lengths, 0.50),
            "p95": _percentile(cot_lengths, 0.95),
            "max": max(cot_lengths) if cot_lengths else 0,
        },
        "samples": samples,
    }
    cfg.out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.out_path.write_text(json.dumps(result, indent=2, default=str))
    return result


# ----- Real backends (lazy imports so the test suite doesn't need torch/vllm) -----


@dataclass
class HFBackend:
    """HuggingFace generate backend for 4B dev iteration (fast startup)."""

    model_name_or_path: str
    adapter_path: str | None = None
    device: str = "auto"
    dtype: str = "bfloat16"
    _model: object = field(default=None, init=False, repr=False)
    _tokenizer: object = field(default=None, init=False, repr=False)

    def _load(self):
        if self._model is not None:
            return
        import torch  # lazy
        from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=dtype_map[self.dtype],
            device_map=self.device,
            trust_remote_code=True,
        )
        if self.adapter_path:
            from peft import PeftModel  # lazy

            self._model = PeftModel.from_pretrained(self._model, self.adapter_path)
        self._model.eval()

    def generate(self, prompts: list[str], max_tokens: int, temperature: float) -> list[str]:
        import torch  # lazy

        self._load()
        outputs: list[str] = []
        for p in prompts:
            messages = [{"role": "user", "content": p}]
            inputs = self._tokenizer.apply_chat_template(
                messages, return_tensors="pt", add_generation_prompt=True
            ).to(self._model.device)
            with torch.no_grad():
                out = self._model.generate(
                    inputs,
                    max_new_tokens=max_tokens,
                    do_sample=(temperature > 0),
                    temperature=max(temperature, 1e-6),
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            decoded = self._tokenizer.decode(
                out[0][inputs.shape[-1] :], skip_special_tokens=True
            )
            outputs.append(decoded)
        return outputs


@dataclass
class VLLMBackend:
    """vLLM backend for 30B and final Kaggle scoring (matches competition exactly)."""

    model_name_or_path: str
    adapter_path: str | None = None
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 8192
    max_lora_rank: int = 32
    _engine: object = field(default=None, init=False, repr=False)
    _lora_request: object = field(default=None, init=False, repr=False)

    def _load(self):
        if self._engine is not None:
            return
        from vllm import LLM  # lazy
        from vllm.lora.request import LoRARequest  # lazy

        self._engine = LLM(
            model=self.model_name_or_path,
            enable_lora=self.adapter_path is not None,
            max_lora_rank=self.max_lora_rank if self.adapter_path else None,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=self.max_model_len,
            dtype="bfloat16",
            trust_remote_code=True,
        )
        if self.adapter_path:
            self._lora_request = LoRARequest("crypta_adapter", 1, self.adapter_path)

    def _apply_chat_template(self, prompts: list[str]) -> list[str]:
        """Wrap raw prompts in Nemotron chat template (with thinking enabled)."""
        tokenizer = self._engine.get_tokenizer()
        result = []
        for p in prompts:
            try:
                formatted = tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
            except Exception:
                # Fallback if tokenizer doesn't support enable_thinking
                try:
                    formatted = tokenizer.apply_chat_template(
                        [{"role": "user", "content": p}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except Exception:
                    formatted = p
            result.append(formatted)
        return result

    def generate(self, prompts: list[str], max_tokens: int, temperature: float) -> list[str]:
        from vllm import SamplingParams  # lazy

        self._load()
        formatted_prompts = self._apply_chat_template(prompts)
        params = SamplingParams(temperature=temperature, top_p=1.0, max_tokens=max_tokens)
        outs = self._engine.generate(formatted_prompts, params, lora_request=self._lora_request)
        return [o.outputs[0].text for o in outs]


def _cli():
    import argparse

    ap = argparse.ArgumentParser(description="Cryptarithm eval harness")
    ap.add_argument("--split", required=True, type=Path, help="Path to parquet split")
    ap.add_argument("--out", required=True, type=Path, help="Output eval.json path")
    ap.add_argument("--exp-id", required=True, help="Experiment identifier")
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf", help="Inference backend")
    ap.add_argument("--model", required=True, help="Model name or path")
    ap.add_argument("--adapter", default=None, help="LoRA adapter path (optional)")
    ap.add_argument("--max-tokens", type=int, default=7680)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    cfg = EvalConfig(
        split_path=args.split,
        out_path=args.out,
        exp_id=args.exp_id,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    if args.backend == "hf":
        backend: Backend = HFBackend(
            model_name_or_path=args.model, adapter_path=args.adapter
        )
    else:
        backend = VLLMBackend(
            model_name_or_path=args.model, adapter_path=args.adapter
        )
    result = run_eval(cfg, backend)
    print(json.dumps({"overall_acc": result["overall_acc"], "n_total": result["n_total"]}, indent=2))


if __name__ == "__main__":
    _cli()
