#!/usr/bin/env python3
"""Generate step-by-step reasoning traces for equation_numeric_deduce and _guess.

Prefer dedicated generators:
  - deduce (596/596, intuitive): dataset/generate_reasoning_equation_numeric_deduce.py
    → reasoning_equation_numeric_deduce.jsonl
  - This script uses reasoners/equation_numeric.py (large formula table; partial coverage).
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBLEMS_DIR = os.path.join(ROOT, "dataset", "problems")
sys.path.insert(0, os.path.join(ROOT, "nemotron_data", "solvers"))

from reasoners.equation_numeric import reasoning_equation_numeric  # noqa: E402


def _extract_boxed(text: str) -> str:
    needle = r"\boxed{"
    idx = text.rfind(needle)
    if idx == -1:
        return ""
    line = text[idx + len(needle):].split("\n", 1)[0]
    close = line.rfind("}")
    return line[:close].strip() if close != -1 else line.strip()


def load_problems(categories: list[str]) -> list[dict]:
    problems = []
    for fname in sorted(os.listdir(PROBLEMS_DIR)):
        if not fname.endswith(".jsonl"):
            continue
        with open(os.path.join(PROBLEMS_DIR, fname)) as f:
            p = json.loads(f.readline())
        if p["category"] in categories:
            problems.append(p)
    return problems


def write_traces(categories: list[str], out_file: str) -> None:
    problems = load_problems(categories)
    out_path = os.path.join(ROOT, "dataset", out_file)
    written = skipped = wrong = 0

    with open(out_path, "w") as f:
        for prob in problems:
            try:
                trace = reasoning_equation_numeric(prob)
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
                    print(f"  WRONG {prob['id']}: got={pred!r} expected={prob['answer']!r}")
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

    cats_str = "+".join(categories)
    print(
        f"  {cats_str}: wrote {written} traces → {out_file}"
        + (f" ({skipped} skipped, {wrong} wrong)" if skipped else "")
    )


if __name__ == "__main__":
    print("Generating equation_numeric reasoning traces...")
    write_traces(
        ["equation_numeric_deduce", "equation_numeric_guess"],
        "reasoning_equation_numeric.jsonl",
    )
    print("Done.")
