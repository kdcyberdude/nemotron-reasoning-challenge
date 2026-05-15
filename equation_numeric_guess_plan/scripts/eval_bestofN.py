"""Best-of-N evaluation: sample N completions per prompt, aggregate, score.

Aggregators:
- "majority" (default): pick the most common boxed answer across samples
  (ties broken by first-seen order).
- "first": just use sample 0 (sanity baseline; should match greedy at T=0).

Output JSON shape matches eqnum.eval.run_eval, with extra fields:
- per-prediction: `samples` (list of N boxed answers) and `agreement` (frac matching the chosen pred)
- aggregate: `mean_agreement`
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

_PLAN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLAN_ROOT))

from eqnum.score import extract_boxed, score_split
from eqnum.verifier import is_correct


def _load_split(path: str) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def aggregate(samples: list[str | None], aggregator: str) -> tuple[str, float]:
    """Return (chosen_answer, agreement_fraction)."""
    boxed = [extract_boxed(s) or "" for s in samples]
    if aggregator == "first":
        return boxed[0], 1.0 / len(boxed)
    # majority
    counts = Counter(b for b in boxed if b)
    if not counts:
        return "", 0.0
    top, n = counts.most_common(1)[0]
    return top, n / len(boxed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8")
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--aggregator", choices=["majority", "first"], default="majority")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()

    rows = _load_split(args.split)
    prompts = [r["prompt"] for r in rows]

    # Use vLLM directly so we get true N-sample batching (much faster than N separate runs).
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    sp = SamplingParams(
        n=args.n_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
    )

    t0 = time.time()
    outs = llm.generate(prompts, sp)
    wall_s = time.time() - t0
    assert len(outs) == len(prompts)

    preds: list[dict] = []
    for r, o in zip(rows, outs):
        samples = [c.text for c in o.outputs]
        chosen, agreement = aggregate(samples, args.aggregator)
        preds.append({
            "id": r["id"],
            "pred": chosen,
            "gold": r["answer"],
            "operator": r.get("probe_operator", r.get("operator_family", "<unknown>")),
            "subtype": r.get("subtype", "<unknown>"),
            "samples": [extract_boxed(s) or "" for s in samples],
            "agreement": agreement,
            "correct": is_correct(chosen, r["answer"]),
        })

    summary = score_split(preds)
    summary.update({
        "exp_id": args.exp_id,
        "split_csv": args.split,
        "wall_seconds": wall_s,
        "n_samples": args.n_samples,
        "temperature": args.temperature,
        "aggregator": args.aggregator,
        "mean_agreement": sum(p["agreement"] for p in preds) / len(preds) if preds else 0.0,
        "preds": preds,
    })

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print(
        f"{args.exp_id}: acc={summary['accuracy']:.4f} "
        f"[wilson lo={summary['wilson_low']:.4f}, hi={summary['wilson_high']:.4f}] "
        f"({summary['n_correct']}/{summary['n_total']}) "
        f"mean_agreement={summary['mean_agreement']:.3f} "
        f"wall={wall_s:.1f}s"
    )


if __name__ == "__main__":
    main()
