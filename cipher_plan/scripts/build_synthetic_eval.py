# cipher_plan/scripts/build_synthetic_eval.py
"""Generate the frozen synthetic cipher eval set (500 problems, 5 difficulty bins).

Bin definitions:
  bin1: 5 demos, 2 query words, 30-word vocab  (easy)
  bin2: 5 demos, 3 query words, 50-word vocab  (medium-short)
  bin3: 5 demos, 5 query words, 80-word vocab  (long ciphertext)
  bin4: 3 demos, 3 query words, 80-word vocab  (fewer demos)
  bin5: 3 demos, 5 query words, 120-word vocab (hard: long + few demos + rich vocab)

100 problems per bin.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from cipher_plan.data.generator import generate_problem  # noqa: E402

# Wonderland vocab — seeded by the most common plaintext words in real cipher problems.
# This list extends the top-30 from cipher_plan/axes/00_baseline/data_profile.md.
WONDERLAND_VOCAB = [
    "the", "cat", "dragon", "queen", "wizard", "secret", "princess", "mountain", "valley",
    "castle", "palace", "book", "mirror", "garden", "bird", "wise", "magical", "mysterious",
    "discovers", "reads", "imagines", "chases", "creates", "draws", "follows", "dreams",
    "near", "under", "inside", "into", "across", "beyond", "golden", "silver", "ancient",
    "hidden", "forest", "river", "door", "key", "rabbit", "hatter", "mouse",
    "student", "knight", "alice", "turtle", "writes", "sees", "watches", "finds", "loses",
    "remembers", "forgets", "speaks", "listens", "sleeps", "wakes", "runs", "walks",
    "old", "young", "bright", "dark", "tall", "small", "cold", "warm", "deep", "high",
    "tea", "cards", "clock", "throne", "crown", "feather", "rose", "garden", "tower",
    "library", "tunnel", "bridge", "fountain", "shore", "cave", "moon", "stars", "sun",
    "wind", "fire", "water", "earth", "shadow", "light", "song", "tale", "story", "spell",
    "dream", "thought", "memory", "promise", "secret", "truth", "lie", "wish", "gift",
    "treasure", "map", "letter", "key", "ring", "sword", "shield", "wand", "potion",
    "scroll", "lantern", "candle", "carriage", "horse", "raven", "hare", "tortoise",
]


BIN_CONFIGS = [
    {"name": "bin1", "n_demos": 5, "query_words": 2, "vocab_size": 30},
    {"name": "bin2", "n_demos": 5, "query_words": 3, "vocab_size": 50},
    {"name": "bin3", "n_demos": 5, "query_words": 5, "vocab_size": 80},
    {"name": "bin4", "n_demos": 3, "query_words": 3, "vocab_size": 80},
    {"name": "bin5", "n_demos": 3, "query_words": 5, "vocab_size": 120},
]
PROBLEMS_PER_BIN = 100


def main() -> None:
    out_path = REPO / "cipher_plan" / "eval" / "synthetic_eval.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fout:
        w = csv.DictWriter(fout, fieldnames=["id", "bin", "prompt", "answer"])
        w.writeheader()
        for bin_idx, cfg in enumerate(BIN_CONFIGS):
            # If vocab_size > len(WONDERLAND_VOCAB), cycle through the list.
            vocab = (WONDERLAND_VOCAB * 10)[: cfg["vocab_size"]]
            for k in range(PROBLEMS_PER_BIN):
                seed = bin_idx * 10_000 + k
                p = generate_problem(
                    seed=seed,
                    n_demos=cfg["n_demos"],
                    query_words=cfg["query_words"],
                    vocab=vocab,
                )
                problem_id = f"syn_{cfg['name']}_{k:03d}"
                w.writerow(
                    {
                        "id": problem_id,
                        "bin": cfg["name"],
                        "prompt": p["prompt"],
                        "answer": p["answer"],
                    }
                )
    print(f"Wrote 500 synthetic eval problems to {out_path}")


if __name__ == "__main__":
    main()
