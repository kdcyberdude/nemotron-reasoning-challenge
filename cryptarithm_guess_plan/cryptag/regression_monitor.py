"""Non-guess regression monitor.

Builds a 400-row stratified sample (50 per category × 8 non-guess categories)
and runs a backend over it, returning per-category accuracy. Phase 1+
experiments use this to detect catastrophic forgetting on the high-accuracy
categories. Regression > 5pp on numeral/gravity/unit_conversion/cipher is a
halt signal.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import random

from .prompt import TEMPLATES, render
from .grader import extract_answer, verify


NON_GUESS_CATEGORIES = [
    "numeral", "gravity", "unit_conversion", "cipher",
    "bit_manipulation", "equation_numeric_deduce",
    "equation_numeric_guess", "cryptarithm_deduce",
]


def build_sample(seed: int = 42, out_path: Path | None = None, per_category: int = 50) -> pd.DataFrame:
    repo = Path(__file__).resolve().parent.parent.parent
    train = pd.read_csv(repo / "dataset/train.csv")
    cats = pd.read_csv(repo / "dataset/train_categories.csv")
    m = train.merge(cats[["id", "category"]], on="id", how="left")
    rng = random.Random(seed)
    rows = []
    for cat in NON_GUESS_CATEGORIES:
        sub = m[m["category"] == cat]
        ids = sorted(sub["id"].tolist())
        rng.shuffle(ids)
        chosen = ids[:per_category]
        rows.append(sub[sub["id"].isin(chosen)])
    df = pd.concat(rows).reset_index(drop=True)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)
    return df


def run_monitor(sample_path: Path, backend, max_tokens: int = 7680,
                prompt_template: str = "plain", temperature: float = 0.0) -> dict:
    df = pd.read_parquet(sample_path)
    rows = df.to_dict("records")
    template = TEMPLATES[prompt_template]
    prompts = [render(template, r["prompt"]) for r in rows]
    completions = backend.generate(prompts, max_tokens=max_tokens, temperature=temperature)

    correct_by_cat: dict[str, int] = {}
    total_by_cat: dict[str, int] = {}
    n_correct = 0
    for row, comp in zip(rows, completions):
        pred = extract_answer(comp)
        ok = verify(str(row["answer"]), pred)
        cat = row["category"]
        total_by_cat[cat] = total_by_cat.get(cat, 0) + 1
        if ok:
            correct_by_cat[cat] = correct_by_cat.get(cat, 0) + 1
            n_correct += 1
    return {
        "overall_acc": n_correct / len(rows) if rows else 0.0,
        "n_total": len(rows),
        "per_category_acc": {cat: correct_by_cat.get(cat, 0) / total_by_cat[cat]
                             for cat in total_by_cat},
        "per_category_total": total_by_cat,
    }


if __name__ == "__main__":
    repo = Path(__file__).resolve().parent.parent.parent
    out = repo / "cryptarithm_guess_plan/data/regression_monitor_sample.parquet"
    df = build_sample(seed=42, out_path=out, per_category=50)
    print(f"Sample shape: {df.shape}")
    print("Per-category counts:")
    print(df.groupby("category").size().sort_index())
