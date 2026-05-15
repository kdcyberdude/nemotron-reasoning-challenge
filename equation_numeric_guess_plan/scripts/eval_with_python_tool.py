"""Verifier-tool evaluator: model emits <python> blocks, sandbox executes them.

Flow per puzzle:
1. Prepend tool_prompt to puzzle, generate completion.
2. Extract <python>...</python> block.
3. Run sandbox: test apply_rule against every example in the puzzle.
4. If all examples pass: call apply_rule(probe_a, probe_b) for the final answer.
5. If any example fails (and --max-tool-rounds > 1): re-prompt with counterexample feedback.
6. If no python block or final sandbox failure: fall back to the model's `\\boxed{}` output.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

_PLAN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLAN_ROOT))

from eqnum.classify import parse_prompt
from eqnum.score import extract_boxed, score_split
from eqnum.verifier import is_correct

from python_tool_sandbox import run_user_code

_PYTHON_BLOCK_RE = re.compile(r"<python>(.*?)</python>", re.DOTALL)


def extract_python(text: str) -> str | None:
    m = _PYTHON_BLOCK_RE.search(text or "")
    return m.group(1) if m else None


def evaluate_with_tool(
    prompt: str,
    completion: str,
    examples: list[tuple[str, str, str]],
    probe: tuple[str, str],
    timeout_s: float = 5.0,
) -> dict:
    """Try the model's python block; return per-puzzle result dict."""
    code = extract_python(completion)
    if code is None:
        return {
            "had_python": False,
            "examples_pass_rate": 0.0,
            "all_examples_pass": False,
            "tool_answer": None,
            "fallback_used": True,
        }

    # Run sandbox on examples first
    eval_tuples = [(a, b) for a, b, _ in examples]
    eval_tuples.append(probe)
    sandbox_out = run_user_code(code, eval_tuples, timeout_s=timeout_s)
    if not sandbox_out.get("ok"):
        return {
            "had_python": True,
            "sandbox_error": sandbox_out.get("err"),
            "examples_pass_rate": 0.0,
            "all_examples_pass": False,
            "tool_answer": None,
            "fallback_used": True,
        }

    evals = sandbox_out["evaluations"]
    n_match = 0
    for a, b, rhs in examples:
        if evals.get(f"{a}|{b}") == rhs:
            n_match += 1
    all_pass = (n_match == len(examples))
    tool_answer = evals.get(f"{probe[0]}|{probe[1]}") if all_pass else None
    return {
        "had_python": True,
        "examples_pass_rate": n_match / max(len(examples), 1),
        "all_examples_pass": all_pass,
        "tool_answer": tool_answer,
        "fallback_used": (not all_pass) or (tool_answer is None),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8")
    ap.add_argument("--tool-prefix-file", required=True)
    ap.add_argument("--max-tool-rounds", type=int, default=1,
                    help="1 = single-shot. >1 = multi-round with counterexample feedback (not yet implemented).")
    ap.add_argument("--tool-timeout-s", type=float, default=5.0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()

    if args.max_tool_rounds > 1:
        raise NotImplementedError("multi-round counterexample feedback not yet implemented")

    prefix = Path(args.tool_prefix_file).read_text()

    with open(args.split) as f:
        rows = list(csv.DictReader(f))

    prompts = [prefix + "\n\n" + r["prompt"] for r in rows]

    from vllm import LLM, SamplingParams
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    sp = SamplingParams(temperature=args.temperature, max_tokens=args.max_new_tokens)
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    wall_s = time.time() - t0

    preds: list[dict] = []
    for r, o in zip(rows, outs):
        completion = o.outputs[0].text
        # Parse the original puzzle to get examples + probe operands
        parsed = parse_prompt(r["prompt"])
        examples = [(ex["operands"][0], ex["operands"][1], ex["rhs"]) for ex in parsed["examples"]]
        probe = (parsed["probe_operands"][0], parsed["probe_operands"][1])
        tool_result = evaluate_with_tool(
            prompt=r["prompt"], completion=completion,
            examples=examples, probe=probe, timeout_s=args.tool_timeout_s,
        )

        if tool_result["tool_answer"] is not None and not tool_result["fallback_used"]:
            pred = tool_result["tool_answer"]
        else:
            pred = extract_boxed(completion) or ""

        preds.append({
            "id": r["id"],
            "pred": pred,
            "gold": r["answer"],
            "operator": r.get("probe_operator", r.get("operator_family", "<unknown>")),
            "subtype": r.get("subtype", "<unknown>"),
            "completion": completion,
            "tool_had_python": tool_result["had_python"],
            "tool_examples_pass_rate": tool_result["examples_pass_rate"],
            "tool_all_examples_pass": tool_result["all_examples_pass"],
            "tool_answer": tool_result["tool_answer"],
            "fallback_used": tool_result["fallback_used"],
            "correct": is_correct(pred, r["gold"] if "gold" in r else r["answer"]),
        })

    summary = score_split(preds)
    summary.update({
        "exp_id": args.exp_id,
        "split_csv": args.split,
        "wall_seconds": wall_s,
        "tool_use_rate": sum(1 for p in preds if p["tool_had_python"]) / max(len(preds), 1),
        "tool_all_pass_rate": sum(1 for p in preds if p["tool_all_examples_pass"]) / max(len(preds), 1),
        "fallback_rate": sum(1 for p in preds if p["fallback_used"]) / max(len(preds), 1),
        "preds": preds,
    })

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print(
        f"{args.exp_id}: acc={summary['accuracy']:.4f} "
        f"[wilson lo={summary['wilson_low']:.4f}, hi={summary['wilson_high']:.4f}] "
        f"tool_use={summary['tool_use_rate']:.2%} "
        f"all_pass={summary['tool_all_pass_rate']:.2%} "
        f"fallback={summary['fallback_rate']:.2%} "
        f"wall={wall_s:.1f}s"
    )


if __name__ == "__main__":
    main()
