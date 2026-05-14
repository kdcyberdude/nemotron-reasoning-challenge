"""One-shot builder for the three eval splits (see spec.md §4.2).

Outputs:
- eval/holdout_real.csv: 100 deduce + 50 guess rows held out by id-hash from train.csv.
- eval/synthetic_seen_operator.csv: 500 synthetic puzzles using gym families.
- eval/synthetic_unseen_operator_family.csv: 500 synthetic puzzles using the
  held-out family (digit_xor by default), evaluating OOD generalisation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
from pathlib import Path

_PLAN_ROOT = Path(__file__).resolve().parent.parent   # equation_numeric_guess_plan/
if str(_PLAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLAN_ROOT))

import pandas as pd

from eqnum.grammar import gym_families, held_out_family
from eqnum.synth import sample_puzzle


REPO = Path(__file__).resolve().parents[2]
CLASSIFIED = REPO / "equation_numeric_guess_plan/data/train_classified.parquet"
OUT_DIR = REPO / "equation_numeric_guess_plan/eval"


def id_hash_holdout(df: pd.DataFrame, target_n: int, salt: str) -> pd.DataFrame:
    """Deterministic top-n holdout by sha256(salt+id)."""
    def score(row_id: str) -> int:
        return int(hashlib.sha256((salt + row_id).encode()).hexdigest(), 16)
    return df.assign(_hash=df["id"].map(score)).sort_values("_hash").head(target_n).drop(columns=["_hash"])


def build_holdout_real(salt: str, n_deduce: int = 100, n_guess: int = 50) -> pd.DataFrame:
    df = pd.read_parquet(CLASSIFIED)
    pieces = []
    for subtype, n in [("deduce", n_deduce), ("guess", n_guess)]:
        sub = df[df["subtype"] == subtype]
        held = id_hash_holdout(sub, target_n=n, salt=salt)
        pieces.append(held[["id", "prompt", "answer", "subtype", "probe_operator", "k_examples"]])
    out = pd.concat(pieces, ignore_index=True)
    out["operator_family"] = "<unknown_real>"
    return out


def _build_synth_split(n: int, seed: int, fam_pool, sym_pool, guess_fraction: float, prefix: str) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    attempts = 0
    while len(rows) < n and attempts < n * 5:
        attempts += 1
        family = rng.choice(fam_pool)
        symbol = rng.choice(sym_pool)
        mode = "guess" if rng.random() < guess_fraction else "deduce"
        k = rng.randint(3, 5)
        try:
            puzzle = sample_puzzle(
                seed=seed * 1_000_000 + len(rows),
                mode=mode,
                k_examples=k,
                operator_symbol=symbol,
                operator_family=family,
            )
        except ValueError:
            continue
        rows.append({
            "id": f"{prefix}_{len(rows):04d}",
            "prompt": puzzle["prompt"],
            "answer": puzzle["answer"],
            "subtype": puzzle["subtype"],
            "probe_operator": puzzle["probe_operator"],
            "operator_family": puzzle["operator_family"],
            "k_examples": puzzle["k_examples"],
        })
    return pd.DataFrame(rows)


def build_synth_seen(n: int = 500, seed: int = 100) -> pd.DataFrame:
    # Gym families minus the held-out one.
    fams = [f for f in gym_families() if f != held_out_family()]
    return _build_synth_split(
        n=n, seed=seed, fam_pool=fams,
        sym_pool=["+", "-", "*", "/", "{", "}", "@", "?", "!", "$", "%", "^", "&"],
        guess_fraction=0.30,
        prefix="synth_seen",
    )


def build_synth_unseen(n: int = 500, seed: int = 200) -> pd.DataFrame:
    # ALL puzzles use the held-out family — true OOD.
    return _build_synth_split(
        n=n, seed=seed, fam_pool=[held_out_family()],
        sym_pool=["+", "-", "*", "@", "?", "!", "$", "%", "^", "&", "#"],
        guess_fraction=1.0,    # always guess: symbol unseen in training set
        prefix="synth_unseen",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salt", default="eqnum-v1")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    holdout = build_holdout_real(salt=args.salt)
    (OUT_DIR / "holdout_real.csv").write_text(holdout.to_csv(index=False))
    print(f"holdout_real.csv: {len(holdout)} rows ({(holdout['subtype']=='deduce').sum()} deduce, {(holdout['subtype']=='guess').sum()} guess)")

    seen = build_synth_seen()
    (OUT_DIR / "synthetic_seen_operator.csv").write_text(seen.to_csv(index=False))
    print(f"synthetic_seen_operator.csv: {len(seen)} rows")

    unseen = build_synth_unseen()
    (OUT_DIR / "synthetic_unseen_operator_family.csv").write_text(unseen.to_csv(index=False))
    print(f"synthetic_unseen_operator_family.csv: {len(unseen)} rows")


if __name__ == "__main__":
    main()
