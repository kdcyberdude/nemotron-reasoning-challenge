#!/usr/bin/env python3
"""Generate intuitive CoT traces for equation_numeric_deduce (596 puzzles)."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBLEMS_DIR = os.path.join(ROOT, "dataset", "problems")
sys.path.insert(0, os.path.join(ROOT, "nemotron_data", "solvers"))

from reasoners.equation_numeric_deduce import reasoning_equation_numeric_deduce  # noqa: E402

BOXED = r"\boxed{"


def _extract_boxed(text: str) -> str:
    idx = text.rfind(BOXED)
    if idx == -1:
        return ""
    line = text[idx + len(BOXED) :].split("\n", 1)[0]
    close = line.rfind("}")
    return line[:close].strip() if close != -1 else line.strip()


def load_problems() -> list[dict]:
    problems = []
    for fname in sorted(os.listdir(PROBLEMS_DIR)):
        if not fname.endswith(".jsonl"):
            continue
        with open(os.path.join(PROBLEMS_DIR, fname)) as f:
            p = json.loads(f.readline())
        if p["category"] == "equation_numeric_deduce":
            problems.append(p)
    return problems


def main() -> None:
    out_path = os.path.join(ROOT, "dataset", "reasoning_equation_numeric_deduce.jsonl")
    problems = load_problems()
    written = skipped = wrong = 0

    print(f"Generating CoT for {len(problems)} equation_numeric_deduce puzzles…")
    with open(out_path, "w") as f:
        for prob in problems:
            try:
                trace = reasoning_equation_numeric_deduce(prob)
            except Exception as e:
                print(f"  SKIP {prob['id']}: {e}")
                skipped += 1
                continue
            if trace is None:
                skipped += 1
                continue

            pred = _extract_boxed(trace)
            if pred != prob["answer"]:
                wrong += 1
                skipped += 1
                if wrong <= 5:
                    print(
                        f"  WRONG {prob['id']}: pred={pred!r} expected={prob['answer']!r}"
                    )
                continue

            record = {
                "id": prob["id"],
                "category": prob["category"],
                "prompt": (
                    prob["prompt"]
                    + "\nPlease put your final answer inside `\\boxed{}`. "
                    "For example: `\\boxed{your answer}`"
                ),
                "question": prob.get("question", ""),
                "answer": prob["answer"],
                "reasoning_trace": trace,
            }
            f.write(json.dumps(record) + "\n")
            written += 1

    print(
        f"  wrote {written}/{len(problems)} → {out_path}"
        + (f" ({skipped} skipped, {wrong} wrong)" if skipped else "")
    )


if __name__ == "__main__":
    main()
