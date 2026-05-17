"""Build a synthetic answer-only SFT corpus using Wonderland vocabulary + diverse fresh σ.

JOB-023 finding: random English vocab increased boxed_rate (37.4% vs 21.7%) but
collapsed in_boxed_accuracy (10.8% vs 34.9%) because test answers use Wonderland
vocab. This script uses the exact 77-word Wonderland vocab from the real training
answers — preserving answer-distribution alignment while keeping diverse fresh σ.

Hypothesis: diverse σ (from JOB-023) + correct vocab (from JOB-008) should get
both the higher boxed_rate AND the ~35% in_boxed_acc simultaneously.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from cipher_plan.data.verifier import build_substitution, apply_substitution

PROMPT_HEADER = "In Alice's Wonderland, secret encryption rules are used on text. Here are some examples:"
PROMPT_QUERY = "Now, decrypt the following text:"

# Exact 77-word vocabulary from the 1378 real training answers (extracted 2026-05-16)
WONDERLAND_VOCAB = [
    "above", "alice", "ancient", "around", "beyond", "bird", "book", "bright",
    "castle", "cat", "cave", "chases", "clever", "colorful", "creates", "crystal",
    "curious", "dark", "discovers", "door", "dragon", "draws", "dreams", "explores",
    "follows", "forest", "found", "garden", "golden", "hatter", "hidden", "imagines",
    "in", "inside", "island", "key", "king", "knight", "library", "magical", "map",
    "message", "mirror", "mountain", "mouse", "mysterious", "near", "ocean", "palace",
    "potion", "princess", "puzzle", "queen", "rabbit", "reads", "school", "secret",
    "sees", "silver", "story", "strange", "student", "studies", "teacher", "the",
    "through", "tower", "treasure", "turtle", "under", "valley", "village", "watches",
    "wise", "wizard", "wonderland", "writes",
]


def sample_phrase(rng: random.Random, min_words: int = 3, max_words: int = 5) -> str:
    n = rng.randint(min_words, max_words)
    return " ".join(rng.choice(WONDERLAND_VOCAB) for _ in range(n))


def build_problem(seed: int, n_demos: int = 4) -> dict:
    rng = random.Random(seed)
    # Large offset to avoid colliding with build_random_synth.py sigma seeds
    sigma = build_substitution(seed=seed + 5_000_000)

    demos: list[tuple[str, str]] = []
    for _ in range(n_demos):
        plain = sample_phrase(rng, 3, 5)
        cipher = apply_substitution(plain, sigma)
        demos.append((cipher, plain))

    query_plain = sample_phrase(rng, 3, 5)
    query_cipher = apply_substitution(query_plain, sigma)

    demo_lines = "\n".join(f"{c} -> {p}" for c, p in demos)
    prompt = f"{PROMPT_HEADER}\n{demo_lines}\n{PROMPT_QUERY} {query_cipher}"

    return {
        "prompt": prompt,
        "answer": query_plain,
        "teacher_cot": f"\\boxed{{{query_plain}}}",
        "correct": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1378, help="Number of problems to generate")
    ap.add_argument("--out", type=Path,
                    default=REPO / "cipher_plan/data/corpora/answer_only_wonderland_synth.jsonl")
    ap.add_argument("--seed-base", type=int, default=7777)
    ap.add_argument("--n-demos", type=int, default=4, help="Demo pairs per problem")
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for i in range(args.n):
            prob = build_problem(seed=args.seed_base + i * 1000, n_demos=args.n_demos)
            prob["id"] = f"synth_wonderland_{i:05d}"
            f.write(json.dumps(prob) + "\n")

    print(f"Wrote {args.n} problems to {args.out}")
    sample = build_problem(seed=args.seed_base, n_demos=args.n_demos)
    print("\nSample problem:")
    print(sample["prompt"])
    print(f"Answer: {sample['answer']!r}")


if __name__ == "__main__":
    main()
