"""Generate huikang-style CoT traces for our 1,602 real bit_manipulation puzzles.

For each puzzle in train_full.csv whose prompt matches the bit_manipulation
template, construct a Problem object and call huikang's
`reasoning_bit_manipulation()` to produce a natural-language step-by-step
reasoning trace ending in `\\boxed{<8-bit-binary>}`.

Validates each trace by:
1. Trace exists (reasoner returned not-None).
2. \\boxed{}-extracted answer matches the puzzle's ground-truth answer.

Output: bit_manipulation_plan/data/huikang_cot_corpus.jsonl

Schema per line:
  {
    "id": str,
    "in_failures": bool,               # whether this puzzle is one of the 196 misses
    "in_held_out": bool,               # whether this puzzle is in held_out_real
    "prompt": str,                     # original puzzle prompt (chat-message user content)
    "answer": str,                     # ground-truth 8-bit binary
    "huikang_trace": str,              # full reasoning trace from huikang's reasoner
    "trace_valid": bool,               # \\boxed{} answer matches ground truth
  }
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
HUIKANG = REPO / "dataset" / "huikang-upstream"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HUIKANG))

from bit_manipulation_plan.bitman.prompt import parse_demos_and_query  # noqa: E402
from bit_manipulation_plan.bitman.splits import classify_id, is_bit_manipulation  # noqa: E402
from bit_manipulation_plan.bitman.verifier import format_binary  # noqa: E402
from reasoners.bit_manipulation import reasoning_bit_manipulation  # noqa: E402
from reasoners.store_types import Example, Problem  # noqa: E402


BOXED_RE = re.compile(r"\\boxed\{\s*([01]{8})\s*\}")


def extract_boxed(text: str) -> str | None:
    matches = BOXED_RE.findall(text or "")
    return matches[-1] if matches else None


def make_problem(row: pd.Series) -> Problem:
    demos, query = parse_demos_and_query(row["prompt"])
    examples = [Example(format_binary(i), format_binary(o)) for i, o in demos]
    return Problem(
        id=row["id"],
        category="bit_manipulation",
        examples=examples,
        question=format_binary(query),
        answer=row["answer"],
        prompt=row["prompt"],
    )


def main():
    raw_csv = REPO / "bit_manipulation_plan" / "data" / "raw" / "train_full.csv"
    fails_path = REPO / "bit_manipulation_plan" / "data" / "raw" / "failed_predictions.jsonl"
    out_path = REPO / "bit_manipulation_plan" / "data" / "huikang_cot_corpus.jsonl"

    print(f"Loading {raw_csv} ...")
    df = pd.read_csv(raw_csv)
    df = df[df["prompt"].apply(is_bit_manipulation)].reset_index(drop=True)
    print(f"  bit_manipulation rows: {len(df)}")
    assert len(df) == 1602

    # Load failure ids
    fails = [json.loads(l) for l in open(fails_path)]
    fail_ids = {f["id"] for f in fails if f.get("category") == "bit_manipulation"}
    print(f"  failure ids: {len(fail_ids)}")

    held_out_ids = {pid for pid in df["id"] if classify_id(pid) == "held_out"}
    print(f"  held_out ids: {len(held_out_ids)}")

    n_total = len(df)
    n_traced = 0
    n_valid = 0
    n_none = 0
    n_invalid = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fout:
        for i, row in df.iterrows():
            problem = make_problem(row)
            try:
                trace = reasoning_bit_manipulation(problem)
            except Exception as e:
                trace = None
                if (i + 1) % 100 == 0 or i < 5:
                    print(f"  exception on {problem.id}: {type(e).__name__}: {e}")
            if trace is None:
                n_none += 1
                trace_valid = False
            else:
                n_traced += 1
                extracted = extract_boxed(trace)
                trace_valid = extracted == row["answer"]
                if trace_valid:
                    n_valid += 1
                else:
                    n_invalid += 1
            fout.write(json.dumps({
                "id": row["id"],
                "in_failures": row["id"] in fail_ids,
                "in_held_out": row["id"] in held_out_ids,
                "prompt": row["prompt"],
                "answer": row["answer"],
                "huikang_trace": trace if trace is not None else "",
                "trace_valid": trace_valid,
            }) + "\n")
            if (i + 1) % 200 == 0:
                print(f"  ... {i + 1}/{n_total}  traced={n_traced}  valid={n_valid}", flush=True)

    print()
    print(f"=== Summary ===")
    print(f"  Total puzzles:                  {n_total}")
    print(f"  Reasoner returned a trace:      {n_traced} ({n_traced / n_total * 100:.1f}%)")
    print(f"    of which valid (boxed=ans):   {n_valid} ({n_valid / n_total * 100:.1f}%)")
    print(f"    of which invalid:             {n_invalid}")
    print(f"  Reasoner returned None:         {n_none}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
