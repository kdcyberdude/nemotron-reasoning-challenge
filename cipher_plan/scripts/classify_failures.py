"""Classify cipher failures into 6 categories using deterministic checks.

Categories:
  a — wrong letter mapping (consistent σ but the inferred σ is incorrect)
  b — inconsistent mapping within one query (same cipher char decoded to different plain chars)
  c — skipped or duplicated letter (length mismatch in chars after stripping spaces)
  d — output format wrong (no \\boxed{} and no quoted fallback)
  e — ran out of tokens (generation length near max_tokens)
  f — other (none of the above)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from cipher_plan.eval.score import extract_boxed  # noqa: E402

QUERY_RE = re.compile(r"Now,\s*decrypt\s*the following text:\s*(.*)", re.IGNORECASE)

# Heuristic boundary for "near max_tokens" — Kaggle uses max_tokens=7680.
# A prediction at or above this is almost certainly truncated.
MAX_TOKEN_PROXY_CHAR_LEN = 7500 * 4  # ≈ 4 chars/token average


def classify(prediction: str, answer: str, *, prompt: str | None = None) -> str:
    extracted = extract_boxed(prediction)
    if extracted is None or extracted == "":
        return "d"
    if len(prediction) >= MAX_TOKEN_PROXY_CHAR_LEN:
        return "e"
    # length-of-words mismatch suggests skipped/duplicated letter or word
    extracted_stripped = extracted.strip()
    answer_stripped = answer.strip()
    if len(extracted_stripped.split()) != len(answer_stripped.split()):
        return "c"
    # Char-level length mismatch (after stripping spaces) — still category c
    if len(extracted_stripped.replace(" ", "")) != len(answer_stripped.replace(" ", "")):
        return "c"
    # Inconsistent mapping check: see if the implied σ⁻¹ is a function
    if prompt is not None:
        q_match = QUERY_RE.search(prompt)
        if q_match:
            ciphertext = q_match.group(1).strip()
            cipher_chars = ciphertext.replace(" ", "")
            plain_chars = extracted_stripped.replace(" ", "")
            if len(cipher_chars) == len(plain_chars):
                mapping: dict[str, str] = {}
                inconsistent = False
                for c, p in zip(cipher_chars, plain_chars):
                    if c in mapping and mapping[c] != p:
                        inconsistent = True
                        break
                    mapping[c] = p
                if inconsistent:
                    return "b"
    return "a"


def load_predictions(path: Path) -> tuple[list[dict], dict | None]:
    with path.open() as f:
        data = json.load(f)
    return data["predictions"], data.get("score")


def maybe_load_prompts(eval_set: Path) -> dict[str, str]:
    """Load id -> prompt map from the eval CSV (so we can do mapping consistency checks)."""
    import csv
    csv.field_size_limit(sys.maxsize)
    out: dict[str, str] = {}
    if not eval_set.exists():
        return out
    with eval_set.open() as f:
        r = csv.DictReader(f)
        for row in r:
            out[row["id"]] = row.get("prompt", "")
    return out


def write_taxonomy(
    out_path: Path,
    *,
    source: Path,
    sample: list[dict],
    counts: Counter[str],
    total_failures: int,
) -> None:
    lines = [
        "# Cipher failure taxonomy",
        "",
        f"Source: {source}",
        f"Failures examined: {len(sample)} of {total_failures} total failures",
        "",
        "## Category counts",
        "",
        "| Category | Count | Pct |",
        "|---|---|---|",
    ]
    for cat, n in sorted(counts.items()):
        pct = 100 * n / max(1, len(sample))
        lines.append(f"| {cat} | {n} | {pct:.1f}% |")
    lines += [
        "",
        "## Sample failures (first 20)",
        "",
        "| id | cat | extracted | answer |",
        "|---|---|---|---|",
    ]
    for r in sample[:20]:
        ext = (r["extracted"] or "")[:60].replace("|", "\\|")
        ans = r["answer"][:60].replace("|", "\\|")
        lines.append(f"| {r['id']} | {r['category']} | {ext} | {ans} |")
    lines += [
        "",
        "## Legend",
        "",
        "- a: wrong mapping (consistent σ but the inferred σ is incorrect)",
        "- b: inconsistent mapping within one query",
        "- c: skipped/duplicated letter (length mismatch)",
        "- d: output format wrong (no \\boxed{} and no quoted fallback)",
        "- e: ran out of tokens",
        "- f: other",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--eval-set", default=None, help="CSV the predictions came from (for mapping checks)")
    p.add_argument("--output", required=True)
    p.add_argument("--n", type=int, default=100)
    args = p.parse_args()
    predictions_path = Path(args.predictions)
    preds, _ = load_predictions(predictions_path)
    prompts = maybe_load_prompts(Path(args.eval_set)) if args.eval_set else {}
    failures = [r for r in preds if (extract_boxed(r["prediction"]) or "").strip() != r["answer"].strip()]
    sample = failures[: args.n]
    counts: Counter[str] = Counter()
    classified: list[dict] = []
    for r in sample:
        prompt_for_r = prompts.get(r["id"]) if prompts else None
        category = classify(r["prediction"], r["answer"], prompt=prompt_for_r)
        counts[category] += 1
        classified.append(
            {
                "id": r["id"],
                "answer": r["answer"],
                "extracted": extract_boxed(r["prediction"]),
                "category": category,
            }
        )
    write_taxonomy(
        Path(args.output),
        source=predictions_path,
        sample=classified,
        counts=counts,
        total_failures=len(failures),
    )
    print(f"Wrote taxonomy to {args.output}")
    print(f"Distribution: {dict(sorted(counts.items()))}  (of {len(sample)} failures sampled / {len(failures)} total)")


if __name__ == "__main__":
    main()
