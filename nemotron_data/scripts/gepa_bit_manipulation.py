#!/usr/bin/env python3
"""GEPA prompt optimization for bit_manipulation using a local vLLM OpenAI API.

Data: dataset/reasoning_bit_manipulation.jsonl
  - prompt: user message with I/O examples
  - reasoning_trace: gold CoT (used as GEPA feedback on failures)
  - answer: 8-bit binary string

Requires vLLM served with OpenAI-compatible /v1 (default http://localhost:8000).
Auth: VLLM_API_KEY (or --api-key).

LoRA: same Kiên Tinker adapter as offline inference
(``submissions/kaggle-tinker-adapter/``, see ``inference/nemotron_inference_3x5090_main.py``).
Start vLLM with ``--enable-lora --lora-modules tinker-adapter=$ADAPTER_DIR`` (``~/.zshrc`` ``vllm_server``).
Then pass ``--use-lora`` or set ``VLLM_LORA_MODEL=tinker-adapter``. Adapter dir must exist before server start.

vLLM note: DSPy's default JSONAdapter sends ``response_format: json_object``, which triggers
xgrammar FSM errors (token 19227 = ``{\"``) on Nemotron and returns HTTP 500. This script
uses ``VllmSafeJSONAdapter`` to parse JSON without server-side grammar constraints.

Examples:
  uv run python nemotron_data/scripts/gepa_bit_manipulation.py --test

  # With LoRA registered as tinker-adapter on the vLLM server:
  uv run python nemotron_data/scripts/gepa_bit_manipulation.py --test --use-lora

  uv run python nemotron_data/scripts/gepa_bit_manipulation.py \\
    --auto light --train-size 40 --val-size 20 --num-threads 4

  uv run python nemotron_data/scripts/gepa_bit_manipulation.py --eval-baseline

  # Full 1602-example post-run eval is opt-in (slow); GEPA val is capped by default:
  uv run python nemotron_data/scripts/gepa_bit_manipulation.py --eval-full --eval-full-max-samples 200
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# This script targets local vLLM only; suppress LiteLLM Bedrock/SageMaker preload noise on import.
if os.environ.get("LITELLM_LOG") is None:
    os.environ["LITELLM_LOG"] = "ERROR"

import dspy
from dspy import GEPA
from dspy.adapters.json_adapter import JSONAdapter
from dspy.adapters.utils import parse_value
from dspy.signatures.signature import Signature
from dspy.utils.exceptions import AdapterParseError

REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(_SCRIPT_DIR))
from gepa_score import compare, extract_prediction_answer  # noqa: E402

DEFAULT_DATA = REPO_ROOT / "dataset" / "reasoning_bit_manipulation.jsonl"
# Same path as nemotron_inference_3x5090_main.py / resume-inference-5090 (full train eval).
DEFAULT_ADAPTER_DIR = REPO_ROOT / "submissions" / "kaggle-tinker-adapter"
DEFAULT_LORA_MODEL = os.environ.get("VLLM_LORA_MODEL", "tinker-adapter")
DEFAULT_BASE_MODEL = os.environ.get(
    "VLLM_MODEL",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
)
BOXED_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{10110100}`"
)

REFLECTION_TRACE_MAX_CHARS = 20_000

# Nemotron often returns huikang-style CoT + \\boxed{...} instead of JSON, or bare ``{10110100}``.
_RESCUE_BOXED = re.compile(r"\\boxed\{([01]{8})\}")
_RESCUE_BRACED_BITS = re.compile(r"\{+([01]{8})\}+")
_RESCUE_PLAIN_BITS = re.compile(r"\b([01]{8})\b")


def _empty_signature_fields(signature: type[Signature]) -> dict:
    return {
        k: parse_value("", signature.output_fields[k].annotation)
        for k in signature.output_fields
    }


def _extract_final_eight_bits(text: str) -> str | None:
    """Prefer the last \\boxed{8 bits}; avoid matching example I/O lines in long CoT."""
    boxed = list(_RESCUE_BOXED.finditer(text))
    if boxed:
        return boxed[-1].group(1)
    braced = list(_RESCUE_BRACED_BITS.finditer(text))
    if braced:
        return braced[-1].group(1)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        m = _RESCUE_PLAIN_BITS.search(lines[-1])
        if m:
            return m.group(1)
    return None


def _rescue_bit_manip_json(completion: str, signature: type[Signature]) -> dict | None:
    """Build {reasoning, answer} when the LM did not return valid JSON."""
    text = (completion or "").strip()
    if not text:
        return None

    bits = _extract_final_eight_bits(text)
    if not bits:
        return None

    if _RESCUE_BOXED.search(text):
        reasoning = text[: text.rfind(r"\boxed{")].strip()
    else:
        reasoning = text

    raw: dict[str, str] = {}
    for name in signature.output_fields:
        if name == "answer":
            raw[name] = f"\\boxed{{{bits}}}"
        elif name == "reasoning":
            raw[name] = reasoning
        else:
            raw[name] = bits
    return {
        k: parse_value(raw[k], signature.output_fields[k].annotation)
        for k in signature.output_fields
    }


def format_eval_score(score: float) -> str:
    """``dspy.Evaluate`` returns score on a 0–100 scale, not a 0–1 fraction."""
    return f"{score:.2f}%"


class GepaProposalTruncateFilter(logging.Filter):
    """GEPA logs full evolved instructions at INFO; truncate before they hit the terminal."""

    _PROPOSAL_MARKER = "Proposed new text for "

    def __init__(self, *, preview_chars: int = 160) -> None:
        super().__init__()
        self._preview_chars = preview_chars

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if self._PROPOSAL_MARKER in msg:
            prefix, rest = msg.split(self._PROPOSAL_MARKER, 1)
            colon = rest.find(": ")
            if colon >= 0:
                pname, body = rest[:colon], rest[colon + 2 :]
            else:
                pname, body = rest, ""
            preview = " ".join(body[: self._preview_chars].split())
            record.msg = (
                f"{prefix}{self._PROPOSAL_MARKER}{pname}: "
                f"<{len(body)} chars, preview> {preview}…"
            )
            record.args = ()
        elif len(msg) > 800:
            preview = " ".join(msg[:400].split())
            record.msg = f"{preview}… [{len(msg)} chars total]"
            record.args = ()
        return True


_GEPA_TRUNCATE_FILTER: GepaProposalTruncateFilter | None = None


def configure_run_logging(*, quiet_gepa: bool, quiet_litellm: bool) -> None:
    """Tune noisy third-party loggers (call at start of main before any LM use)."""
    global _GEPA_TRUNCATE_FILTER

    if quiet_litellm:
        os.environ.setdefault("LITELLM_LOG", "ERROR")
        for name in ("LiteLLM", "litellm", "LiteLLM.utils", "LiteLLM.litellm_core_utils"):
            logging.getLogger(name).setLevel(logging.ERROR)

    level = logging.WARNING if quiet_gepa else logging.INFO
    gepa_loggers = (
        "dspy.teleprompt.gepa",
        "dspy.teleprompt.gepa.gepa",
        "dspy.evaluate",
        "gepa",
    )
    for name in gepa_loggers:
        log = logging.getLogger(name)
        log.setLevel(level)
        if quiet_gepa:
            continue
        if _GEPA_TRUNCATE_FILTER is None:
            _GEPA_TRUNCATE_FILTER = GepaProposalTruncateFilter()
        if _GEPA_TRUNCATE_FILTER not in log.filters:
            log.addFilter(_GEPA_TRUNCATE_FILTER)

    # Shutdown races log huge Example reprs; keep only real failures visible.
    logging.getLogger("dspy.utils.parallelizer").setLevel(logging.CRITICAL)


def _load_gepa_checkpoint(log_dir: Path) -> dict | None:
    state_path = log_dir / "gepa_state.bin"
    if not state_path.is_file() or state_path.stat().st_size == 0:
        return None
    import cloudpickle

    with state_path.open("rb") as f:
        return cloudpickle.load(f)


def _candidate_val_averages(subscores: list) -> list[float]:
    avgs: list[float] = []
    for prog_scores in subscores:
        if not prog_scores:
            avgs.append(float("-inf"))
        else:
            avgs.append(sum(prog_scores.values()) / len(prog_scores))
    return avgs


def collect_gepa_run_stats(
    log_dir: Path,
    *,
    max_metric_calls: int | None,
    patience: int,
) -> dict:
    """Structured stop reason + GEPA-internal val scores from checkpoint."""
    data = _load_gepa_checkpoint(log_dir)
    if data is None:
        return {"stop_reason": "unknown", "detail": "no checkpoint found"}

    total = int(data.get("total_num_evals", 0))
    iteration = int(data.get("i", 0))
    subscores = data.get("prog_candidate_val_subscores") or []
    val_avgs = _candidate_val_averages(subscores)
    best_idx = max(range(len(val_avgs)), key=lambda i: val_avgs[i]) if val_avgs else None
    best_internal = val_avgs[best_idx] if best_idx is not None else float("nan")
    num_candidates = len(data.get("program_candidates") or [])

    if max_metric_calls is not None and total >= max_metric_calls:
        stop_reason = "budget"
        detail = f"metric budget reached ({total}/{max_metric_calls} calls)"
    elif patience > 0:
        stop_reason = "patience"
        detail = (
            f"no val improvement for {patience} iterations "
            f"({total}/{max_metric_calls or '?'} metric calls used)"
        )
    else:
        stop_reason = "other"
        detail = f"stopped after {total} metric calls"

    return {
        "stop_reason": stop_reason,
        "detail": detail,
        "total_metric_calls": total,
        "max_metric_calls": max_metric_calls,
        "iteration": iteration,
        "num_candidates": num_candidates,
        "best_candidate_idx": best_idx,
        "best_internal_val_avg": None if best_internal != best_internal else best_internal,
        "candidate_val_avgs": val_avgs,
    }


def get_program_instructions(program: dspy.Module) -> dict[str, str]:
    return {name: pred.signature.instructions for name, pred in program.named_predictors()}


def print_run_summary(
    *,
    run_dir: Path,
    output_path: Path,
    log_dir: Path,
    gepa_stats: dict,
    baseline_val_pct: float,
    final_val_pct: float,
    instructions: dict[str, str],
    patience: int,
    instruction_preview_chars: int = 600,
) -> dict:
    """Print and persist a human-readable end-of-run summary."""
    sep = "=" * 72
    internal = gepa_stats.get("best_internal_val_avg")
    internal_pct = (
        f"{100.0 * internal:.2f}%"
        if internal is not None and internal == internal and internal != float("-inf")
        else "n/a"
    )

    reason = gepa_stats.get("stop_reason", "unknown")
    if reason == "budget":
        stop_line = "Stop reason: metric budget exhausted (--max-metric-calls)."
    elif reason == "patience":
        stop_line = (
            f"Stop reason: early stop (--patience {patience}, no improvement on "
            f"GEPA's tracked val score for {patience} iterations)."
        )
    else:
        stop_line = f"Stop reason: {gepa_stats.get('detail', 'unknown')}."

    print(f"\n{sep}\nGEPA RUN SUMMARY\n{sep}")
    print(stop_line)
    print(
        f"Metric calls: {gepa_stats.get('total_metric_calls', '?')}"
        f"/{gepa_stats.get('max_metric_calls', '?')}  |  "
        f"GEPA iteration: {gepa_stats.get('iteration', '?')}  |  "
        f"Candidates explored: {gepa_stats.get('num_candidates', '?')}"
    )
    print(
        f"Val accuracy (100-example holdout, exact match): "
        f"baseline {format_eval_score(baseline_val_pct)} → "
        f"final {format_eval_score(final_val_pct)}"
    )
    print(
        f"GEPA internal best candidate (#{gepa_stats.get('best_candidate_idx', '?')}): "
        f"avg val score {internal_pct} (per-example 0/1 mean during search; "
        f"may differ slightly from final re-eval above)"
    )
    print(f"Artifacts: program → {output_path}")
    print(f"           checkpoint → {log_dir / 'gepa_state.bin'}")

    for name, text in instructions.items():
        preview = " ".join((text or "")[:instruction_preview_chars].split())
        print(f"\n--- Optimized instruction ({name}, {len(text or '')} chars) ---")
        print(preview + ("…" if len(text or "") > instruction_preview_chars else ""))
        print(f"(full text in {output_path} → signature.instructions)")

    if reason == "patience" and gepa_stats.get("max_metric_calls"):
        used = gepa_stats.get("total_metric_calls", 0)
        cap = gepa_stats["max_metric_calls"]
        if used < cap * 0.9:
            print(
                f"\nTip: Used only {used}/{cap} metric calls. "
                f"Resume with --patience 0 to spend the full budget, or raise --patience "
                f"(e.g. 48) if you want early stop but less aggressive than {patience}."
            )
    print(sep + "\n")

    summary = {
        "stop_reason": reason,
        "detail": gepa_stats.get("detail"),
        "total_metric_calls": gepa_stats.get("total_metric_calls"),
        "max_metric_calls": gepa_stats.get("max_metric_calls"),
        "iteration": gepa_stats.get("iteration"),
        "num_candidates": gepa_stats.get("num_candidates"),
        "best_candidate_idx": gepa_stats.get("best_candidate_idx"),
        "best_internal_val_avg": internal,
        "baseline_val_accuracy_pct": baseline_val_pct,
        "final_val_accuracy_pct": final_val_pct,
        "candidate_val_avgs": gepa_stats.get("candidate_val_avgs"),
        "instructions": instructions,
        "program_path": str(output_path),
        "checkpoint_path": str(log_dir / "gepa_state.bin"),
    }
    summary_path = run_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Summary JSON → {summary_path}")
    return summary


class VllmSafeJSONAdapter(JSONAdapter):
    """Parse JSON output fields without OpenAI ``response_format``.

    DSPy's default JSONAdapter sets ``response_format: {type: json_object}`` when the
    LM lacks native JSON schema support. vLLM's xgrammar backend then rejects the
    Nemotron token for ``{\"`` (id 19227) and returns HTTP 500. We keep JSON *parsing*
    in DSPy but let the model emit JSON in free text (no server-side grammar).
    """

    def _json_adapter_call_common(self, lm, lm_kwargs, signature, demos, inputs, call_fn):
        lm_kwargs.pop("response_format", None)
        return call_fn(lm, lm_kwargs, signature, demos, inputs)

    def parse(self, signature: type[Signature], completion: str) -> dict:
        try:
            fields = super().parse(signature, completion)
            if fields.keys() == signature.output_fields.keys():
                return fields
        except AdapterParseError:
            pass

        rescued = _rescue_bit_manip_json(completion, signature)
        if rescued is not None:
            return rescued

        # Off-topic / no parseable answer (e.g. "Americanize the following instruction…"):
        # return empty fields so the metric scores 0 instead of aborting GEPA.
        return _empty_signature_fields(signature)


class BitManipSignature(dspy.Signature):
    """Infer the hidden 8-bit binary rule from I/O examples; reason per output bit, then answer."""

    prompt: str = dspy.InputField()
    reasoning: str = dspy.OutputField(
        desc="Step-by-step bit analysis: test Identity/NOT/AND/OR/XOR rules per output bit, then apply to the question."
    )
    answer: str = dspy.OutputField(
        desc="Exactly 8 characters (0/1 only), wrapped in \\boxed{}, e.g. \\boxed{10110100}"
    )


def _repo_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def resolve_active_model(*, base_model: str, lora_model: str, use_lora: bool) -> str:
    return lora_model if use_lora else base_model


def list_vllm_model_ids(api_base: str, api_key: str) -> list[str]:
    url = api_base.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"vLLM /models failed ({exc.code}): {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"Cannot reach vLLM at {api_base}: {exc}") from exc
    return [m["id"] for m in data.get("data", [])]


def verify_vllm_model(api_base: str, api_key: str, model: str) -> None:
    ids = list_vllm_model_ids(api_base, api_key)
    if model not in ids:
        hint = ""
        if model == DEFAULT_LORA_MODEL and not DEFAULT_ADAPTER_DIR.is_dir():
            hint = f" Missing adapter dir {DEFAULT_ADAPTER_DIR}."
        elif model == DEFAULT_LORA_MODEL:
            hint = (
                f" Adapter dir OK ({DEFAULT_ADAPTER_DIR}); restart vllm_server "
                "so --lora-modules picks it up."
            )
        raise SystemExit(
            f"Model {model!r} is not registered on vLLM. Available: {ids}.{hint} "
            "Pass --use-lora after vllm_server registers tinker-adapter."
        )


def make_lm(
    model: str,
    api_base: str,
    api_key: str,
    *,
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
) -> dspy.LM:
    return dspy.LM(
        f"openai/{model}",
        api_base=api_base.rstrip("/"),
        api_key=api_key,
        max_tokens=max_tokens,
        temperature=temperature,
        cache=False,
        num_retries=5,
        extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
    )


def test_vllm_connection(lm: dspy.LM) -> str:
    out = lm("Reply with exactly: OK", temperature=0.0, max_tokens=64)
    if isinstance(out, list) and out:
        item = out[0]
        if isinstance(item, dict):
            text = (
                item.get("text")
                or item.get("content")
                or item.get("reasoning")
                or ""
            )
        else:
            text = str(item)
    else:
        text = str(out)
    return (text or "").strip()


def load_bit_manipulation(
    data_path: Path,
    *,
    max_samples: int | None = None,
    seed: int = 0,
) -> list[dspy.Example]:
    rows: list[dict] = []
    with data_path.open() as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("category") != "bit_manipulation":
                continue
            rows.append(rec)

    if max_samples is not None and len(rows) > max_samples:
        rng = random.Random(seed)
        rows = rng.sample(rows, max_samples)

    examples: list[dspy.Example] = []
    for rec in rows:
        prompt = rec["prompt"].rstrip()
        if "\\boxed{" not in prompt:
            prompt += BOXED_SUFFIX
        ex = dspy.Example(
            {
                "prompt": prompt,
                "answer": str(rec["answer"]).strip(),
                "reasoning_trace": rec.get("reasoning_trace", ""),
                "id": rec.get("id", ""),
            }
        ).with_inputs("prompt")
        examples.append(ex)
    return examples


def split_train_val(
    examples: list[dspy.Example],
    *,
    train_size: int | None,
    val_size: int | None,
    val_fraction: float,
    seed: int,
) -> tuple[list[dspy.Example], list[dspy.Example]]:
    rng = random.Random(seed)
    shuffled = list(examples)
    rng.shuffle(shuffled)

    n = len(shuffled)
    if train_size is not None or val_size is not None:
        n_train = train_size if train_size is not None else n - (val_size or 0)
        n_val = val_size if val_size is not None else n - n_train
        n_train = min(n_train, n)
        n_val = min(n_val, n - n_train)
        return shuffled[:n_train], shuffled[n_train : n_train + n_val]

    n_val = max(1, int(n * val_fraction))
    return shuffled[:-n_val], shuffled[-n_val:]


def cap_eval_set(
    examples: list[dspy.Example],
    max_size: int | None,
    *,
    seed: int,
    label: str,
) -> list[dspy.Example]:
    """Subsample an eval set so baseline/GEPA/final scoring stay tractable."""
    if max_size is None or len(examples) <= max_size:
        return examples
    rng = random.Random(seed)
    capped = rng.sample(examples, max_size)
    print(f"Capped {label}: {len(examples)} → {len(capped)} (max_size={max_size})")
    return capped


def metric_with_feedback(
    example: dspy.Example,
    prediction: dspy.Prediction,
    trace=None,
    pred_name=None,
    pred_trace=None,
):
    gold = str(example.answer).strip()
    extracted = extract_prediction_answer(prediction)

    if not extracted or len(extracted) != 8 or any(c not in "01" for c in extracted):
        feedback = (
            "Your response must include a final 8-bit binary answer (only 0 and 1) inside "
            f"`\\boxed{{...}}`. The correct answer is `{gold}`."
        )
        trace_hint = example.get("reasoning_trace") or ""
        if trace_hint:
            feedback += (
                f"\n\nReference reasoning trace (gold CoT):\n"
                f"{trace_hint[:REFLECTION_TRACE_MAX_CHARS]}"
            )
        return dspy.Prediction(score=0, feedback=feedback)

    ok = compare(extracted, gold)
    score = int(ok)
    if ok:
        feedback = f"Correct. The answer is `{gold}`."
    else:
        feedback = (
            f"Incorrect. You answered `{extracted}` but the correct answer is `{gold}`."
        )

    trace_hint = example.get("reasoning_trace") or ""
    if trace_hint and not ok:
        feedback += (
            f"\n\nReference reasoning trace (gold CoT):\n"
            f"{trace_hint[:REFLECTION_TRACE_MAX_CHARS]}\n\n"
            "Study how it deduces per-bit rules from the examples, then applies them "
            "to the question binary string."
        )
    return dspy.Prediction(score=score, feedback=feedback)


def make_program() -> dspy.Module:
    # Use Predict (not ChainOfThought): GEPA checkpoints pickle the program;
    # ChainOfThought's internal StringSignature breaks cloudpickle.
    return dspy.Predict(BitManipSignature)


def run_test_forward(lm: dspy.LM, example: dspy.Example) -> None:
    dspy.configure(lm=lm)
    pred = make_program()(prompt=example.prompt)
    extracted = extract_prediction_answer(pred)
    gold = example.answer
    print("--- test forward ---")
    print(f"id: {example.get('id', '?')}")
    print(f"gold: {gold}")
    print(f"model answer field: {getattr(pred, 'answer', '')!r}")
    print(f"extracted: {extracted}")
    print(f"match: {compare(extracted, gold)}")


def _drain_litellm_executor(*, timeout: float = 120.0, grace: float = 2.0) -> None:
    """Wait for LiteLLM's global logging executor to finish pending work.

    DSPy's ParallelExecutor shuts down its pool with wait=False while worker threads
    may still be inside litellm.completion(). When those calls return, LiteLLM submits
    success_handler to a process-wide ThreadPoolExecutor. If the main thread has already
    moved on or the interpreter is exiting, that pool can be shut down →
    RuntimeError: cannot schedule new futures after shutdown.
    """
    try:
        from litellm.litellm_core_utils.thread_pool_executor import executor
    except ImportError:
        return
    if getattr(executor, "_shutdown", False):
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if getattr(executor, "_shutdown", False):
            return
        queue = getattr(executor, "_work_queue", None)
        if queue is None or queue.qsize() == 0:
            time.sleep(grace)
            if getattr(executor, "_shutdown", False):
                return
            queue = getattr(executor, "_work_queue", None)
            if queue is None or queue.qsize() == 0:
                return
        time.sleep(0.25)


def evaluate_program(
    program: dspy.Module,
    dataset: list[dspy.Example],
    *,
    num_threads: int,
) -> float:
    evaluator = dspy.Evaluate(
        devset=dataset,
        metric=lambda ex, pred, trace=None: metric_with_feedback(ex, pred).score,
        num_threads=num_threads,
        display_progress=True,
        max_errors=9999,
        failure_score=0.0,
    )
    result = evaluator(program)
    _drain_litellm_executor()
    return float(result.score)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--api-base", default=os.environ.get("VLLM_API_BASE", "http://localhost:8000/v1"))
    p.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""))
    p.add_argument(
        "--model",
        default=DEFAULT_BASE_MODEL,
        help="Base model id on vLLM (default: Nano-30B BF16, same as inference_3x5090). "
        "Ignored for LM calls when --use-lora.",
    )
    p.add_argument(
        "--lora-model",
        default=DEFAULT_LORA_MODEL,
        help="LoRA module name from vLLM --lora-modules (default: tinker-adapter or VLLM_LORA_MODEL).",
    )
    p.add_argument(
        "--use-lora",
        action="store_true",
        default=os.environ.get("VLLM_USE_LORA", "").lower() in ("1", "true", "yes"),
        help="Route all LM calls to --lora-model instead of --model.",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=32000,
        help="Max COMPLETION tokens per LM call (not total context). Capped to "
        "context_len minus prompt reserve. 32000 avoids vLLM truncation on long CoT.",
    )
    p.add_argument(
        "--context-len",
        type=int,
        default=int(os.environ.get("VLLM_MAX_MODEL_LEN", "128000")),
        help="vLLM max_model_len; completion is capped so prompt_tokens + max_tokens <= this.",
    )
    p.add_argument(
        "--prompt-token-reserve",
        type=int,
        default=4096,
        help="Headroom reserved for the input prompt + DSPy overhead when capping max_tokens.",
    )
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Use Nemotron thinking chat template (slower; may break DSPy JSON parsing on long traces).",
    )
    p.add_argument("--auto", default=None, choices=("light", "medium", "heavy"))
    p.add_argument(
        "--budget-multiple",
        type=int,
        default=25,
        help="If no --auto/--max-metric-calls/--max-full-evals: budget = this × len(val). "
        "GEPA FAQ suggests 15–30× valset to explore ~15 candidates (default 25).",
    )
    p.add_argument(
        "--max-metric-calls",
        type=int,
        default=None,
        help="Explicit GEPA metric-call ceiling (overrides --budget-multiple and --auto).",
    )
    p.add_argument(
        "--max-full-evals",
        type=int,
        default=None,
        help="Budget = this × (train+val) full scoring passes (e.g. 5 ≈ 5× dataset).",
    )
    p.add_argument(
        "--patience",
        type=int,
        default=48,
        help="Stop if GEPA's tracked val score does not improve for this many iterations. "
        "0 = disabled (run until --max-metric-calls). Low values (e.g. 16) often stop early "
        "when val is noisy; default 48 is a moderate compromise.",
    )
    p.add_argument(
        "--quiet-gepa",
        action="store_true",
        help="Hide GEPA iteration INFO lines (progress bar only). Default: truncate long proposals.",
    )
    p.add_argument(
        "--quiet-litellm",
        action="store_true",
        help="Suppress LiteLLM WARNING spam (e.g. missing botocore).",
    )
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument(
        "--eval-threads",
        type=int,
        default=None,
        help="Threads for baseline/post-GEPA Evaluate only (default min(--num-threads, 8)). "
        "High values (e.g. 48) race DSPy shutdown vs LiteLLM background logging.",
    )
    p.add_argument("--reflection-minibatch-size", type=int, default=5)
    p.add_argument("--train-size", type=int, default=None)
    p.add_argument("--val-size", type=int, default=None)
    p.add_argument(
        "--val-fraction",
        type=float,
        default=0.20,
        help="Hold-out fraction for scoring/selection (GEPA recommends 20%% when N>200).",
    )
    p.add_argument(
        "--no-holdout",
        action="store_true",
        help="Train on all examples; val is a random subset (see --max-val-size). "
        "Not identical train=val unless --max-val-size is unset and dataset is small.",
    )
    p.add_argument(
        "--max-val-size",
        type=int,
        default=320,
        help="Max examples for GEPA val scoring and post-run val eval (default 320). "
        "Set 0 to disable capping. Each forward is one LM call — full 1602 val is very slow.",
    )
    p.add_argument(
        "--eval-full",
        action="store_true",
        help="After GEPA, score on the full loaded dataset (off by default; can take hours).",
    )
    p.add_argument(
        "--eval-full-max-samples",
        type=int,
        default=None,
        help="When --eval-full, optionally subsample the full eval to this many rows.",
    )
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=REPO_ROOT / "runs" / "gepa_bit_manipulation" / "program.json")
    p.add_argument("--log-dir", type=Path, default=REPO_ROOT / "runs" / "gepa_bit_manipulation" / "gepa_logs")
    p.add_argument(
        "--fresh-gepa",
        action="store_true",
        help="Delete gepa_state.bin in --log-dir before compile (fixes EOFError from interrupted runs).",
    )
    p.add_argument("--test", action="store_true", help="Ping vLLM and run one CoT example; no GEPA.")
    p.add_argument("--eval-baseline", action="store_true", help="Evaluate unoptimized CoT on val set only.")
    p.add_argument("--skip-optimize", action="store_true", help="Load --output and evaluate only.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_run_logging(quiet_gepa=args.quiet_gepa, quiet_litellm=args.quiet_litellm)
    if not args.quiet_gepa:
        logging.getLogger("gepa_bit_manipulation").info(
            "GEPA proposal logs truncated (full text in program.json after run)"
        )

    data_path = _repo_path(args.data)
    if not data_path.is_file():
        raise SystemExit(f"Dataset not found: {data_path}")

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise SystemExit("Set VLLM_API_KEY (or pass --api-key) for this vLLM server.")

    if args.enable_thinking:
        print(
            "WARNING: --enable-thinking often leaves content=null and breaks DSPy JSON parsing. "
            "Prefer default (non-thinking) for GEPA; gold reasoning_trace is still used in metrics."
        )

    # LiteLLM rejects when prompt_tokens + max_tokens > max_model_len.
    completion_cap = min(args.max_tokens, args.context_len - args.prompt_token_reserve)
    reflection_cap = completion_cap
    if completion_cap < 1024:
        raise SystemExit(
            f"max_tokens cap too low ({completion_cap}): increase --context-len or lower --prompt-token-reserve"
        )
    print(f"Completion cap: {completion_cap} (context_len={args.context_len}, reserve={args.prompt_token_reserve})")

    active_model = resolve_active_model(
        base_model=args.model,
        lora_model=args.lora_model,
        use_lora=args.use_lora,
    )
    registered = list_vllm_model_ids(args.api_base, api_key)
    print(f"vLLM registered models: {registered}")
    verify_vllm_model(args.api_base, api_key, active_model)

    lm = make_lm(
        active_model,
        args.api_base,
        api_key,
        max_tokens=completion_cap,
        temperature=args.temperature,
        enable_thinking=args.enable_thinking,
    )
    reflection_lm = make_lm(
        active_model,
        args.api_base,
        api_key,
        max_tokens=reflection_cap,
        temperature=args.temperature,
        enable_thinking=args.enable_thinking,
    )

    print(f"API base: {args.api_base}")
    print(f"Base model: {args.model}")
    print(f"Active model: {active_model}" + (" (LoRA)" if args.use_lora else ""))
    print(f"enable_thinking: {args.enable_thinking}")
    ping = test_vllm_connection(
        make_lm(
            active_model,
            args.api_base,
            api_key,
            max_tokens=64,
            temperature=0.0,
            enable_thinking=False,
        )
    )
    print(f"vLLM ping: {ping[:80]!r}")

    examples = load_bit_manipulation(data_path, max_samples=args.max_samples, seed=args.seed)
    max_val = None if args.max_val_size == 0 else args.max_val_size

    if args.no_holdout:
        rng = random.Random(args.seed)
        train_set = list(examples)
        rng.shuffle(train_set)
        val_pool = train_set
        print(
            f"--no-holdout: train on all {len(train_set)} examples; "
            "val is a subsample for scoring only (see --max-val-size)."
        )
    else:
        train_set, val_pool = split_train_val(
            examples,
            train_size=args.train_size,
            val_size=args.val_size,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )

    val_set = cap_eval_set(val_pool, max_val, seed=args.seed, label="val")
    print(
        f"Loaded {len(examples)} bit_manipulation examples → "
        f"train={len(train_set)} val={len(val_set)}"
    )

    dspy.configure(lm=lm, max_errors=9999, adapter=VllmSafeJSONAdapter())
    print("DSPy adapter: VllmSafeJSONAdapter (no response_format / vLLM xgrammar)")

    eval_threads = (
        args.eval_threads
        if args.eval_threads is not None
        else min(args.num_threads, 8)
    )
    if eval_threads != args.num_threads:
        print(
            f"Evaluate (baseline/post-GEPA) uses eval_threads={eval_threads}; "
            f"GEPA keeps num_threads={args.num_threads}"
        )

    if args.test:
        run_test_forward(lm, train_set[0])
        return

    program = make_program()

    if args.skip_optimize:
        out_path = _repo_path(args.output)
        if not out_path.is_file():
            raise SystemExit(f"--skip-optimize but missing {out_path}")
        program = program.load(str(out_path))
        print(f"Loaded program from {out_path}")
        score = evaluate_program(program, val_set, num_threads=eval_threads)
        print(f"Val accuracy: {format_eval_score(score)}")
        return

    if args.eval_baseline:
        base_score = evaluate_program(program, val_set, num_threads=eval_threads)
        print(f"Baseline val accuracy: {format_eval_score(base_score)}")
        return

    base_score = evaluate_program(program, val_set, num_threads=eval_threads)
    print(f"Baseline val accuracy: {format_eval_score(base_score)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    if sum(x is not None for x in (args.auto, args.max_metric_calls, args.max_full_evals)) > 1:
        raise SystemExit("Set only one of --auto, --max-metric-calls, --max-full-evals")

    budget_kw: dict = {}
    if args.max_metric_calls is not None:
        budget_kw["max_metric_calls"] = args.max_metric_calls
    elif args.max_full_evals is not None:
        budget_kw["max_full_evals"] = args.max_full_evals
    elif args.auto:
        budget_kw["auto"] = args.auto
    else:
        # GEPA FAQ: https://gepa-ai.github.io/gepa/guides/faq/ — at least 15–30× len(valset)
        recommended = args.budget_multiple * len(val_set)
        budget_kw["max_metric_calls"] = recommended
        print(
            f"Budget: max_metric_calls={recommended} ({args.budget_multiple}× val size {len(val_set)}; "
            f"GEPA docs suggest 15–30× val)"
        )

    # GEPA saves program_candidates (DSPy Predict + StringSignature) each iteration.
    # stdlib pickle fails on StringSignature; cloudpickle is required for resume.
    # Do not pass "logger" here — dspy.teleprompt.gepa.gepa already passes logger= to optimize().
    gepa_kwargs: dict = {"use_cloudpickle": True}
    if args.patience > 0:
        from gepa.utils.stop_condition import NoImprovementStopper

        gepa_kwargs["stop_callbacks"] = [
            NoImprovementStopper(max_iterations_without_improvement=args.patience),
        ]
        print(
            f"Early stop: NoImprovementStopper(patience={args.patience} iterations). "
            f"Use --patience 0 to run until --max-metric-calls."
        )

    run_config = {
        "model": active_model,
        "base_model": args.model,
        "use_lora": args.use_lora,
        "lora_model": args.lora_model if args.use_lora else None,
        "api_base": args.api_base,
        "max_tokens_completion": completion_cap,
        "max_tokens_reflection": reflection_cap,
        "temperature": args.temperature,
        "enable_thinking": args.enable_thinking,
        "num_threads": args.num_threads,
        "reflection_minibatch_size": args.reflection_minibatch_size,
        "no_holdout": args.no_holdout,
        "train_size": len(train_set),
        "val_size": len(val_set),
        "max_val_size": args.max_val_size,
        "eval_full": args.eval_full,
        "baseline_val_accuracy": base_score,
        **budget_kw,
    }
    config_path = _repo_path(args.output).parent / "run_config.json"
    config_path.write_text(json.dumps(run_config, indent=2) + "\n")
    print(f"Run config → {config_path}")

    optimizer = GEPA(
        metric=metric_with_feedback,
        num_threads=args.num_threads,
        track_stats=True,
        track_best_outputs=True,
        reflection_minibatch_size=args.reflection_minibatch_size,
        reflection_lm=reflection_lm,
        log_dir=str(args.log_dir),
        failure_score=0.0,
        gepa_kwargs=gepa_kwargs,
        **budget_kw,
    )

    gepa_state = _repo_path(args.log_dir) / "gepa_state.bin"
    if gepa_state.is_file() and gepa_state.stat().st_size == 0:
        gepa_state.unlink()
        print(f"Removed empty/corrupt GEPA checkpoint (failed save): {gepa_state}")
    if args.fresh_gepa and gepa_state.is_file():
        gepa_state.unlink()
        print(f"Removed stale GEPA checkpoint: {gepa_state}")
    elif gepa_state.is_file():
        print(
            f"Resuming GEPA from {gepa_state} (pass --fresh-gepa after a crash to discard it)"
        )

    print("Starting GEPA compile …", budget_kw)
    try:
        optimized = optimizer.compile(program, trainset=train_set, valset=val_set)
    finally:
        _drain_litellm_executor()
    max_calls = budget_kw.get("max_metric_calls")
    log_dir = _repo_path(args.log_dir)
    output_path = _repo_path(args.output)
    run_dir = output_path.parent
    gepa_stats = collect_gepa_run_stats(
        log_dir, max_metric_calls=max_calls, patience=args.patience
    )
    optimized.save(str(output_path))
    print(f"Saved optimized program → {args.output}")

    opt_score = evaluate_program(optimized, val_set, num_threads=eval_threads)
    instructions = get_program_instructions(optimized)
    print_run_summary(
        run_dir=run_dir,
        output_path=output_path,
        log_dir=log_dir,
        gepa_stats=gepa_stats,
        baseline_val_pct=base_score,
        final_val_pct=opt_score,
        instructions=instructions,
        patience=args.patience,
    )

    if args.eval_full:
        full_eval_set = examples
        if args.eval_full_max_samples is not None:
            full_eval_set = cap_eval_set(
                examples,
                args.eval_full_max_samples,
                seed=args.seed + 1,
                label="full eval",
            )
        full_score = evaluate_program(optimized, full_eval_set, num_threads=eval_threads)
        print(f"Optimized full eval accuracy ({len(full_eval_set)}): {format_eval_score(full_score)}")
    else:
        print(
            "Skipped full-dataset eval (pass --eval-full to score all loaded examples; "
            "use --eval-full-max-samples to cap)."
        )


if __name__ == "__main__":
    main()
