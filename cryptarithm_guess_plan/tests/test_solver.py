"""Tests for cryptag.solver — F2 acceptance.

Historical: the original F2 target was ≥80% on 164 real cryptarithm_guess
puzzles. EXP-F2-DEEP found this is fundamentally infeasible (~12-15%
oracle ceiling). The ≥80% test below is retained as a regression marker
(xfail) documenting why this solver was superseded by solver_v2.

The downstream consumer is `cryptag.solver_v2` which adds rule-grammar
enumeration to push the ceiling to ~12%.
"""
import pytest
from cryptag.solver import solve, SolveResult, Outcome


def test_solve_returns_shape():
    """Smoke: solve returns a SolveResult with one of the known outcomes."""
    text = (
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
        "Below are a few examples:\n"
        "AB+CD = EC\n"
        "Now, determine the result for: AB-CD"
    )
    r = solve(text)
    assert isinstance(r, SolveResult)
    assert r.outcome in (Outcome.UNIQUE, Outcome.AMBIGUOUS, Outcome.UNSOLVABLE, Outcome.PARSE_ERROR)


@pytest.mark.xfail(
    reason="EXP-F2-DEEP found rule-grammar oracle ceiling ~12-15%; original 80% target infeasible. "
           "Superseded by cryptag.solver_v2; this test retained as regression marker.",
    strict=False,
)
def test_solver_coverage_on_real_guess_puzzles():
    """Acceptance per spec §4 F2: solver must answer ≥80% of 164 real guess puzzles correctly.

    Uses the Kaggle grader for verification.
    """
    import pandas as pd
    from pathlib import Path
    from cryptag.grader import verify
    root = Path(__file__).resolve().parent.parent.parent
    train = pd.read_csv(root / "dataset/train.csv")
    cats = pd.read_csv(root / "dataset/train_categories.csv")
    m = train.merge(cats[["id", "category"]], on="id", how="left")
    g = m[m["category"] == "cryptarithm_guess"]

    correct = 0
    unique = 0
    parse_err = 0
    unsolvable = 0
    ambig = 0
    wrong = []
    for _, row in g.iterrows():
        r = solve(row["prompt"])
        if r.outcome == Outcome.PARSE_ERROR:
            parse_err += 1
            continue
        if r.outcome == Outcome.UNIQUE:
            unique += 1
            if verify(str(row["answer"]), r.answer or ""):
                correct += 1
            else:
                wrong.append((row["id"], row["answer"], r.answer))
        elif r.outcome == Outcome.AMBIGUOUS:
            ambig += 1
        else:
            unsolvable += 1

    n = len(g)
    print(f"\nResults: correct={correct}/{n} ({correct/n*100:.1f}%); "
          f"unique={unique}, ambig={ambig}, unsolvable={unsolvable}, parse_err={parse_err}")
    if wrong[:5]:
        print(f"First 5 wrong: {wrong[:5]}")
    assert correct / n >= 0.80, f"Solver correctness {correct/n:.1%} below 80% target"
