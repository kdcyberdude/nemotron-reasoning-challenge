"""Generate 20 synthetic cipher problems for the Axis 7 distillation smoke test.

Outputs:
  cipher_plan/axes/07_distill_teacher/smoke_problems.jsonl
    {"id": "dst_NNNN", "bin": "binX", "prompt": "...", "answer": "..."}

Seeds are in [1_000_000, 1_000_020) — disjoint from synthetic_eval seeds (which
live in [0, 50_000)) to guarantee no overlap.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO.parent))
from cipher_plan.data.generator import generate_problem  # noqa: E402

# Mix of difficulty bins — 4 problems per bin × 5 bins = 20 problems total.
BIN_CONFIGS = [
    {"name": "bin1", "n_demos": 5, "query_words": 2, "vocab_size": 30},
    {"name": "bin2", "n_demos": 5, "query_words": 3, "vocab_size": 50},
    {"name": "bin3", "n_demos": 5, "query_words": 5, "vocab_size": 80},
    {"name": "bin4", "n_demos": 3, "query_words": 3, "vocab_size": 80},
    {"name": "bin5", "n_demos": 3, "query_words": 5, "vocab_size": 120},
]
PROBLEMS_PER_BIN = 4
SEED_BASE = 1_000_000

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


def main() -> None:
    out_path = REPO / "axes" / "07_distill_teacher" / "smoke_problems.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        seed = SEED_BASE
        for bin_idx, cfg in enumerate(BIN_CONFIGS):
            vocab = (WONDERLAND_VOCAB * 10)[: cfg["vocab_size"]]
            for k in range(PROBLEMS_PER_BIN):
                p = generate_problem(
                    seed=seed,
                    n_demos=cfg["n_demos"],
                    query_words=cfg["query_words"],
                    vocab=vocab,
                )
                problem_id = f"dst_{seed - SEED_BASE:04d}_{cfg['name']}"
                f.write(json.dumps({
                    "id": problem_id,
                    "bin": cfg["name"],
                    "prompt": p["prompt"],
                    "answer": p["answer"],
                }) + "\n")
                seed += 1
    print(f"Wrote {seed - SEED_BASE} distillation problems to {out_path}")


if __name__ == "__main__":
    main()
