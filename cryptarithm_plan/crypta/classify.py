"""Classify cryptarithm puzzles in train.csv via the solver."""
from __future__ import annotations
import argparse
import re
from pathlib import Path
import pandas as pd
from .solver import solve, parse_examples, Outcome

_CRYPTARITHM_HEADER_RE = re.compile(
    r"a secret set of transformation rules is applied to equations",
    re.IGNORECASE,
)
_QUERY_RE = re.compile(r"determine the result for:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def is_cryptarithm(prompt: str) -> bool:
    return bool(_CRYPTARITHM_HEADER_RE.search(prompt))


def extract_examples_and_query(prompt: str) -> tuple[list[tuple[str, str]], str]:
    """Split the prompt into example lines and the final query operand."""
    m = _QUERY_RE.search(prompt)
    if not m:
        return ([], "")
    query = m.group(1).strip()
    head = prompt[: m.start()]
    lines = head.split("Below are a few examples:")[-1] if "Below are a few examples:" in head else head
    examples = parse_examples(lines)
    return (examples, query)


def classify_one(id: str, prompt: str, gold_answer: str, time_limit_ms: int = 5_000) -> dict:
    examples, query = extract_examples_and_query(prompt)
    if not examples or not query:
        return {
            "id": id,
            "prompt": prompt,
            "answer": gold_answer,
            "rule_signature": "PARSE_ERROR",
            "n_consistent_rules": 0,
            "subtype": "unsolvable",
            "elapsed_ms": 0,
            "solver_answer": None,
            "matches_gold": False,
            "n_examples": len(examples),
            "n_distinct_symbols": 0,
        }
    res = solve(examples, query, time_limit_ms=time_limit_ms)
    if res.outcome == Outcome.UNIQUE:
        subtype = "deduce"
    elif res.outcome == Outcome.AMBIGUOUS:
        subtype = "ambiguous"
    else:
        subtype = "guess"

    matches = (res.answer is not None) and (str(res.answer).strip() == str(gold_answer).strip())

    distinct_symbols = set()
    for lhs, rhs in examples:
        for ch in lhs + rhs:
            if not ch.isdigit() and ch != " ":
                distinct_symbols.add(ch)

    return {
        "id": id,
        "prompt": prompt,
        "answer": gold_answer,
        "rule_signature": res.rule_signature,
        "n_consistent_rules": res.candidate_count,
        "subtype": subtype,
        "elapsed_ms": res.elapsed_ms,
        "solver_answer": res.answer,
        "matches_gold": matches,
        "n_examples": len(examples),
        "n_distinct_symbols": len(distinct_symbols),
    }


def _cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default=Path("dataset/train.csv"), type=Path)
    ap.add_argument("--out", default=Path("dataset/crypta_train_classified.parquet"), type=Path)
    ap.add_argument("--time-limit-ms", type=int, default=5_000)
    ap.add_argument("--limit", type=int, default=None, help="Cap N puzzles for fast iteration")
    args = ap.parse_args()

    df = pd.read_csv(args.train_csv)
    crypta = df[df["prompt"].apply(is_cryptarithm)].reset_index(drop=True)
    if args.limit:
        crypta = crypta.head(args.limit)
    print(f"Classifying {len(crypta)} cryptarithm puzzles out of {len(df)} total")

    records = []
    for i, row in crypta.iterrows():
        rec = classify_one(
            id=str(row["id"]),
            prompt=str(row["prompt"]),
            gold_answer=str(row["answer"]),
            time_limit_ms=args.time_limit_ms,
        )
        records.append(rec)
        if (i + 1) % 50 == 0:
            n_matched = sum(1 for r in records if r["matches_gold"])
            print(f"  {i + 1}/{len(crypta)} classified — running match rate: {n_matched/(i+1):.1%}")

    out_df = pd.DataFrame(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out, index=False)

    print(f"\nWrote {args.out}")
    print(f"Subtype distribution:\n{out_df['subtype'].value_counts().to_string()}")
    print(f"Solver matches gold: {out_df['matches_gold'].sum()}/{len(out_df)} ({out_df['matches_gold'].mean():.1%})")
    # Break down by subtype
    print(f"\nMatch rate by subtype:")
    for st, sub in out_df.groupby("subtype"):
        print(f"  {st}: {sub['matches_gold'].mean():.1%} ({sub['matches_gold'].sum()}/{len(sub)})")


if __name__ == "__main__":
    _cli()
