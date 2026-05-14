"""Post-process a JOB-NNN inference JSON: print headline metrics, per-slice
breakdowns, comparison to the 87.77% external reference, and a short
recommendation about which queued JOB makes most sense next.

Usage:
  uv run python bit_manipulation_plan/scripts/analyze_inference_result.py \
      bit_manipulation_plan/eval/results/JOB-001-4b-raw-held_out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_json", type=Path)
    ap.add_argument(
        "--failures-jsonl",
        type=Path,
        default=REPO / "bit_manipulation_plan" / "data" / "raw" / "failed_predictions.jsonl",
        help="Source of failure ids for slice analysis (default: synced from home server)",
    )
    args = ap.parse_args()

    d = load(args.result_json)
    print(f"\n=== {args.result_json.name} ===")
    print(f"  model:    {d.get('model')}")
    print(f"  adapter:  {d.get('adapter')}")
    print(f"  eval_set: {d.get('eval_set')}")
    params = d.get("params", {})
    print(f"  params:   T={params.get('temperature')}, top_p={params.get('top_p')}, "
          f"max_tokens={params.get('max_tokens')}, n_samples={params.get('n_samples')}, "
          f"vote={params.get('vote')}, prompt_suffix={params.get('prompt_suffix') is not None}")
    score = d.get("score", {})
    if score:
        acc = score.get("accuracy", 0.0)
        lo = score.get("wilson_lower", 0.0)
        hi = score.get("wilson_upper", 0.0)
        n_correct = score.get("n_correct", 0)
        n_total = score.get("n_total", 0)
        print(f"\n  Overall accuracy: {acc:.4f}  ({n_correct}/{n_total})")
        print(f"  Wilson 95% CI:   [{lo:.4f}, {hi:.4f}]")
        print(f"  vs 87.77% ref:   {(acc - 0.8777) * 100:+.2f}pp")
    else:
        print("  (no score field; --no-score was set?)")

    preds = d.get("predictions", [])
    if not preds:
        return

    # If we have access to the failures jsonl, slice by failure status
    if args.failures_jsonl.exists():
        try:
            fails = [json.loads(l) for l in args.failures_jsonl.open()]
            fail_ids = {f["id"] for f in fails if f.get("category") == "bit_manipulation"}
        except Exception:
            fail_ids = set()
    else:
        fail_ids = set()

    # Slice: was this id in the 196 failures?
    correct_on_fails = 0
    total_fails = 0
    correct_on_nonfails = 0
    total_nonfails = 0
    for p in preds:
        is_correct = p.get("extracted") == p.get("answer")
        if p["id"] in fail_ids:
            total_fails += 1
            if is_correct:
                correct_on_fails += 1
        else:
            total_nonfails += 1
            if is_correct:
                correct_on_nonfails += 1
    print(f"\n  Per-slice (on the {len(preds)} held-out puzzles):")
    if total_fails:
        print(f"    Was-failure puzzles:  {correct_on_fails}/{total_fails}  "
              f"({100 * correct_on_fails / total_fails:.1f}%)  "
              "← failures we recovered")
    if total_nonfails:
        print(f"    Was-correct puzzles:  {correct_on_nonfails}/{total_nonfails}  "
              f"({100 * correct_on_nonfails / total_nonfails:.1f}%)  "
              "← previously-correct held-out; ideally close to 100%")

    # Distribution of how many bits wrong on the errors
    from collections import Counter
    n_bits_wrong = Counter()
    for p in preds:
        a = p.get("answer", "")
        x = p.get("extracted", "")
        if not a or not x or len(a) != 8 or len(x) != 8 or x == a:
            if x != a:
                n_bits_wrong["non_8bit"] += 1
            continue
        n = sum(1 for ca, cx in zip(a, x) if ca != cx)
        n_bits_wrong[n] += 1
    n_correct = sum(1 for p in preds if p.get("extracted") == p.get("answer"))
    print(f"\n  Error mode breakdown (of {len(preds) - n_correct} wrong):")
    for k in sorted(n_bits_wrong.keys(), key=lambda x: (isinstance(x, str), x)):
        print(f"    {k} bits wrong: {n_bits_wrong[k]}")

    # Recommendations
    print(f"\n  --- Recommendations ---")
    acc = score.get("accuracy", 0.0)
    if acc >= 0.95:
        print("  4B raw already hits T2 (>=95%). Skip axes 4-6, validate on synthetic, ship.")
    elif acc >= 0.8777:
        print("  4B raw beats the upstream 30B+huikang reference. T1 already met.")
        print("  Recommended: approve JOB-100 (self-consistency) to see if quick wins reach T2.")
    elif acc >= 0.7:
        print("  4B raw is below T1 but in striking distance.")
        print("  Recommended: approve JOB-200 (SFT) AND JOB-100 (self-consistency) in parallel.")
    elif acc >= 0.4:
        print("  4B raw is at sub-baseline. Training is critical.")
        print("  Recommended: prioritize JOB-200 (axis 4.1 SFT) immediately. Inference-time tricks")
        print("  alone will not close this gap.")
    else:
        print("  4B raw is very low. Likely format/prompt issues or model failure to follow instructions.")
        print("  Recommended: first investigate output format (raw_output_first field) to see what")
        print("  the model is producing. Approve JOB-102 (prompt-suffix) to test if better prompting")
        print("  alone helps. Then approve JOB-200 (SFT).")


if __name__ == "__main__":
    main()
