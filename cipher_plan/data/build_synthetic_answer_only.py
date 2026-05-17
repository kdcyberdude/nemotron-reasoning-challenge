"""Generate synthetic substitution-cipher problems with answer-only labels.

Goal: extend the 1378-example real corpus to break the JOB-008/009/010 plateau.

Design (corrected after JOB-008 forensics, which revealed:
  - 11/15 of JOB-008's correct answers were GENUINE σ-derivations (held-out answer
    not in train answer set), not memorization
  - 4/15 were memorizable
  - So the LoRA is primarily teaching termination, not memorization
):

Each synthetic problem reuses one of the 1378 real grammatical plain answers
(picked uniformly with replacement) and re-encrypts it under a FRESH random σ.
This keeps:
  - Answer distribution = exactly real distribution (grammatical Wonderland phrases)
  - Prompt distribution structurally similar (Wonderland header, 3-5 demos, query)
But adds:
  - σ-derivation diversity (each problem has a new σ, so memorizing prompt → answer
    is impossible: the same plain answer maps to 5+ different prompts in the corpus)

This forces the LoRA to learn σ-derivation as the bottleneck rather than
memorizing answer-distribution shortcuts.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
csv.field_size_limit(sys.maxsize)

from cipher_plan.data.verifier import apply_substitution, build_substitution  # noqa: E402


HEADER = "In Alice's Wonderland, secret encryption rules are used on text. Here are some examples:"
QUERY_LINE = "Now, decrypt the following text:"


def load_real_examples() -> tuple[list[str], list[list[str]]]:
    """Returns (answers, demo_plains_per_problem)."""
    with (REPO / "dataset" / "train_categories.csv").open() as f:
        cipher_ids = {r["id"] for r in csv.DictReader(f) if r["category"] == "cipher"}
    answers = []
    demo_plain_pool = []  # all plain demo lines from all problems, pooled
    with (REPO / "dataset" / "train.csv").open() as f:
        for r in csv.DictReader(f):
            if r["id"] not in cipher_ids:
                continue
            answers.append(r["answer"].strip())
            # extract demo plaintexts (right side of "cipher -> plain" lines)
            for line in r["prompt"].split("\n"):
                if " -> " in line:
                    _cipher, plain = line.split(" -> ", 1)
                    demo_plain_pool.append(plain.strip())
    return answers, demo_plain_pool


def make_problem(*, seed: int, answers: list[str], demo_pool: list[str], rng_state: random.Random) -> dict:
    sigma = build_substitution(seed=seed)
    answer = rng_state.choice(answers)
    # Sample 3-5 demos (matching real distribution)
    n_demos = rng_state.choice([3, 4, 5])
    demos_plain = [rng_state.choice(demo_pool) for _ in range(n_demos)]
    demos = [(apply_substitution(p, sigma), p) for p in demos_plain]
    cipher_query = apply_substitution(answer, sigma)
    demo_lines = "\n".join(f"{c} -> {p}" for c, p in demos)
    prompt = f"{HEADER}\n{demo_lines}\n{QUERY_LINE} {cipher_query}"
    return {"prompt": prompt, "answer": answer}


def main() -> None:
    answers, demo_pool = load_real_examples()
    print(f"Loaded {len(answers)} real answers, {len(demo_pool)} demo-plain lines")
    print(f"First 5 answers: {answers[:5]}")
    print(f"First 5 demo plains: {demo_pool[:5]}")

    N = 5000
    out_path = REPO / "cipher_plan" / "data" / "corpora" / "answer_only_synth5k.jsonl"
    rng = random.Random(20260515)

    with out_path.open("w") as fout:
        for i in range(N):
            problem = make_problem(seed=100000 + i, answers=answers, demo_pool=demo_pool, rng_state=rng)
            fout.write(json.dumps({
                "id": f"synth-{i:05d}",
                "prompt": problem["prompt"],
                "teacher_cot": f"\\boxed{{{problem['answer']}}}",
                "answer": problem["answer"],
                "correct": True,
            }) + "\n")

    print(f"Wrote {N} synthetic answer-only examples to {out_path}")
    # Show one to sanity check
    with out_path.open() as f:
        sample = json.loads(f.readline())
    print(f"\nSample:")
    print(f"  prompt[:400]: {sample['prompt'][:400]!r}")
    print(f"  answer: {sample['answer']}")


if __name__ == "__main__":
    main()
