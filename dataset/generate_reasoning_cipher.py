#!/usr/bin/env python3
"""Generate step-by-step reasoning traces for cipher (substitution cipher) problems."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBLEMS_DIR = os.path.join(ROOT, "dataset", "problems")
sys.path.insert(0, os.path.join(ROOT, "nemotron_data", "solvers"))

from reasoners.cipher import Example, Problem, reasoning_cipher  # noqa: E402


def load_cipher_problems() -> list[dict]:
    problems = []
    for fname in os.listdir(PROBLEMS_DIR):
        if not fname.endswith(".jsonl"):
            continue
        with open(os.path.join(PROBLEMS_DIR, fname)) as f:
            p = json.loads(f.readline())
        if p["category"] == "cipher":
            problems.append(p)
    problems.sort(key=lambda p: p["id"])
    return problems


def write_traces(out_file: str) -> None:
    problems = load_cipher_problems()
    out_path = os.path.join(ROOT, "dataset", out_file)
    written = skipped = wrong = 0

    with open(out_path, "w") as f:
        for prob in problems:
            ex = [Example(e["input_value"], e["output_value"]) for e in prob["examples"]]
            p = Problem(prob["id"], ex, prob["question"], prob["answer"])
            try:
                trace = reasoning_cipher(p)
            except Exception as e:
                print(f"  SKIP {prob['id']}: {e}")
                skipped += 1
                continue
            if trace is None:
                skipped += 1
                continue

            # Verify boxed answer matches ground truth (use last \boxed{} in trace)
            import re
            needle = r"\boxed{"
            idx = trace.rfind(needle)
            if idx != -1:
                line = trace[idx + len(needle):].split("\n", 1)[0]
                close = line.rfind("}")
                pred = line[:close].strip() if close != -1 else line.strip()
            else:
                pred = ""
            if pred != prob["answer"]:
                wrong += 1
                skipped += 1
                continue

            record = {
                "id": prob["id"],
                "category": prob["category"],
                "prompt": prob["prompt"] + "\nPlease put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`",
                "question": prob.get("question", ""),
                "answer": prob["answer"],
                "reasoning_trace": trace,
            }
            f.write(json.dumps(record) + "\n")
            written += 1

    print(
        f"  cipher: wrote {written} traces → {out_file}"
        + (f" ({skipped} skipped, {wrong} wrong answer)" if skipped else "")
    )


if __name__ == "__main__":
    print("Generating cipher reasoning traces...")
    write_traces("reasoning_cipher.jsonl")
    print("Done.")
