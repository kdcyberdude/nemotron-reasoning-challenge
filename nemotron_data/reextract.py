"""Re-extract predictions from raw_output using the fixed \boxed{} extractor.

Reads every predictions JSONL file that contains a 'raw_output' field, applies
the fixed extractor, recomputes the 'correct' flag, and reports before/after
accuracy for each file. Writes corrected files as <original>_fixed.jsonl.

Fixed extractor logic (matches the competition's announced fix):
  - Find the LAST \\boxed{ in the raw output.
  - Take everything on that same line.
  - Strip one trailing '}' (the closing macro brace).
  - The remaining string is the answer.
  This correctly handles answers that start with '}' (equation_numeric_deduce
  uses '}' as a unary-minus prefix for negative results).
"""
from __future__ import annotations

import json
import math
import pathlib


DATA_DIR = pathlib.Path(__file__).parent

# Only process files with both 'raw_output' and 'answer' (inference runs).
# Skip dry-runs (very small, not submitted) and the failure-only slice.
SKIP = {"failed_predictions.jsonl"}
DRYRUN_SUFFIX = "_dryrun.jsonl"


# ---------------------------------------------------------------------------
# Fixed extractor — mirrors nemotron_inference_home.py after the patch
# ---------------------------------------------------------------------------

def extract_final_answer(text: str | None) -> str:
    if text is None:
        return "NOT_FOUND"

    # Find the LAST \boxed{ and take everything on that same line up to the
    # LAST '}' on that line. Using rfind on the line (not just stripping one
    # trailing '}') correctly handles:
    #   - answers starting with '}' (e.g. '\boxed{}30}' → '}30')
    #   - post-closing content like '$' in '\boxed{22}$' (→ '22')
    needle = r"\boxed{"
    idx = text.rfind(needle)
    if idx != -1:
        line = text[idx + len(needle):].split('\n', 1)[0]
        close = line.rfind('}')
        return line[:close].strip() if close != -1 else line.strip()

    patterns = [
        r"The final answer is:\s*([^\n]+)",
        r"Final answer is:\s*([^\n]+)",
        r"Final answer\s*[:：]\s*([^\n]+)",
        r"final answer\s*[:：]\s*([^\n]+)",
    ]
    import re
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return matches[-1].strip()

    matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    if matches:
        return matches[-1]

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "NOT_FOUND"


def verify(stored: str, predicted: str) -> bool:
    stored = (stored or "").strip()
    predicted = (predicted or "").strip()
    try:
        return math.isclose(float(stored), float(predicted), rel_tol=1e-2, abs_tol=1e-5)
    except Exception:
        return predicted.lower() == stored.lower()


# ---------------------------------------------------------------------------
# Process files
# ---------------------------------------------------------------------------

def process_file(path: pathlib.Path) -> dict | None:
    """Return a summary dict, or None if file has no raw_output/answer fields."""
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        return None

    # Check required fields
    first = rows[0]
    if 'raw_output' not in first or 'answer' not in first:
        return None

    old_correct = sum(1 for r in rows if r.get('correct', False))
    new_correct = 0
    changed_rows = []   # rows where prediction flipped
    fixed_rows = []

    for r in rows:
        old_pred = r.get('prediction', '')
        new_pred = extract_final_answer(r['raw_output'])
        new_ok = verify(str(r['answer']), new_pred)
        if new_ok:
            new_correct += 1

        new_row = {**r, 'prediction': new_pred, 'correct': new_ok}
        fixed_rows.append(new_row)

        if old_pred != new_pred:
            old_ok = r.get('correct', False)
            changed_rows.append({
                'id': r['id'],
                'answer': r['answer'],
                'old_pred': old_pred,
                'new_pred': new_pred,
                'old_ok': old_ok,
                'new_ok': new_ok,
            })

    n = len(rows)
    out_path = path.with_name(path.stem + '_fixed.jsonl')
    with out_path.open('w') as fh:
        for row in fixed_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + '\n')

    return {
        'file': path.name,
        'n': n,
        'old_correct': old_correct,
        'old_acc': old_correct / n if n else 0.0,
        'new_correct': new_correct,
        'new_acc': new_correct / n if n else 0.0,
        'delta': new_correct - old_correct,
        'n_pred_changed': len(changed_rows),
        'changed_rows': changed_rows,
        'out_path': str(out_path),
    }


def main() -> None:
    jsonl_files = sorted(DATA_DIR.glob('*.jsonl'))
    results = []

    for path in jsonl_files:
        if path.name in SKIP:
            continue
        if path.name.endswith(DRYRUN_SUFFIX):
            continue
        if path.name.endswith('_fixed.jsonl'):
            continue

        summary = process_file(path)
        if summary is None:
            continue
        results.append(summary)

    if not results:
        print("No eligible files found.")
        return

    print()
    print("=" * 90)
    print(f"{'File':<50} {'N':>6} {'Old%':>7} {'New%':>7} {'Δ correct':>10} {'Δ rows':>8}")
    print("=" * 90)
    for s in results:
        print(
            f"{s['file']:<50} {s['n']:>6} "
            f"{s['old_acc']*100:>6.2f}% {s['new_acc']*100:>6.2f}% "
            f"{s['delta']:>+10} {s['n_pred_changed']:>8}"
        )
    print("=" * 90)

    print()
    print("Changed predictions detail (only files with changes):")
    for s in results:
        if not s['changed_rows']:
            continue
        print(f"\n  {s['file']}:")
        wins = [c for c in s['changed_rows'] if c['new_ok'] and not c['old_ok']]
        losses = [c for c in s['changed_rows'] if c['old_ok'] and not c['new_ok']]
        neutral = [c for c in s['changed_rows'] if c['old_ok'] == c['new_ok']]
        if wins:
            print(f"    GAINS ({len(wins)}):")
            for c in wins:
                print(f"      id={c['id']}  answer={c['answer']!r}  old={c['old_pred']!r}  new={c['new_pred']!r}")
        if losses:
            print(f"    LOSSES ({len(losses)}):")
            for c in losses:
                print(f"      id={c['id']}  answer={c['answer']!r}  old={c['old_pred']!r}  new={c['new_pred']!r}")
        if neutral:
            print(f"    neutral flips (wrong→different-wrong or empty→non-empty wrong): {len(neutral)}")
            for c in neutral[:5]:
                print(f"      id={c['id']}  answer={c['answer']!r}  old={c['old_pred']!r}  new={c['new_pred']!r}")

    print()
    print("Fixed files written:")
    for s in results:
        print(f"  {s['out_path']}")


if __name__ == "__main__":
    main()
