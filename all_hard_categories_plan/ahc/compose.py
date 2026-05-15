"""Training-data composer for Group A axes.

A 'recipe' is a per-category dict:
  recipe[cat] = {'synth': <int>, 'real': <int>}

build() produces a deterministic shuffled JSONL training file that mixes:
  * <synth> generator-produced rows per category (calls ahc.generators)
  * <real> real-puzzle rows per category sliced from data/splits/train_<cat>.parquet
  * <easy_count> easy-anchor rows from an optional easy_pool parquet

Every line has fields: id, category, prompt, answer, source.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

from .categories import Category
from .generators import cipher as cipher_gen
from .generators import bit_manip as bit_manip_gen
from .generators import eq_numeric as eq_numeric_gen
from .generators import cryptarithm as cryptarithm_gen


_GENERATORS = {
    Category.CIPHER.value: ("cipher", None),
    Category.BIT_MANIPULATION.value: ("bit_manip", None),
    Category.EQUATION_NUMERIC_DEDUCE.value: ("eq_numeric", "deduce"),
    Category.EQUATION_NUMERIC_GUESS.value: ("eq_numeric", "guess"),
    Category.CRYPTARITHM_DEDUCE.value: ("cryptarithm", "deduce"),
    Category.CRYPTARITHM_GUESS.value: ("cryptarithm", "guess"),
}


def _gen_batch(cat: str, n: int, seed: int) -> list[dict]:
    """Generate n rows of synth data for the given category."""
    if n == 0:
        return []
    kind, variant = _GENERATORS[cat]
    if kind == "cipher":
        rows = cipher_gen.generate_batch(n=n, seed=seed)
    elif kind == "bit_manip":
        rows = bit_manip_gen.generate_batch(n=n, seed=seed)
    elif kind == "eq_numeric":
        rows = eq_numeric_gen.generate_batch(n=n, seed=seed, variant=variant)
    elif kind == "cryptarithm":
        rows = cryptarithm_gen.generate_batch(n=n, seed=seed, variant=variant)
    else:
        raise ValueError(f"unknown category {cat}")
    return [
        {"id": r["id"], "category": cat, "prompt": r["prompt"], "answer": r["answer"], "source": "synth"}
        for r in rows
    ]


def _real_batch(cat: str, n: int, splits_dir: Path, seed: int) -> list[dict]:
    """Sample n rows from the real per-category training split."""
    if n == 0:
        return []
    df = pd.read_parquet(splits_dir / f"train_{cat}.parquet")
    rng = random.Random(seed + hash(cat) % 1000)
    indices = list(range(len(df)))
    rng.shuffle(indices)
    take = indices[: min(n, len(df))]
    return [
        {"id": row["id"], "category": cat, "prompt": row["prompt"], "answer": str(row["answer"]), "source": "real"}
        for row in df.iloc[take].to_dict(orient="records")
    ]


def _easy_batch(easy_pool: Path, n: int, seed: int) -> list[dict]:
    if n == 0:
        return []
    df = pd.read_parquet(easy_pool)
    rng = random.Random(seed + 17)
    indices = list(range(len(df)))
    rng.shuffle(indices)
    take = indices[: min(n, len(df))]
    return [
        {"id": row["id"], "category": row["category"], "prompt": row["prompt"], "answer": str(row["answer"]), "source": "easy"}
        for row in df.iloc[take].to_dict(orient="records")
    ]


def build(
    recipe: dict[str, dict[str, int]],
    out_path: Path,
    splits_dir: Path,
    seed: int = 20260515,
    easy_pool: Path | None = None,
    easy_count: int = 0,
) -> int:
    """Materialise a JSONL training file matching `recipe`.

    Returns the total row count written.
    """
    rng = random.Random(seed)
    rows: list[dict] = []
    for cat, counts in recipe.items():
        synth_n = counts.get("synth", 0)
        real_n = counts.get("real", 0)
        rows.extend(_gen_batch(cat, synth_n, seed + hash(cat) % 100000))
        rows.extend(_real_batch(cat, real_n, splits_dir, seed))
    if easy_count and easy_pool is not None:
        rows.extend(_easy_batch(easy_pool, easy_count, seed))

    rng.shuffle(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)
