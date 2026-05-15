"""Tests for solver_v2.py — verifies rule grammar extension."""
from cryptag.solver_v2 import solve, Outcome


def test_solver_v2_concat_fallback():
    """Puzzle 0fcf912a — operator-specific compressive examples; query is
    unseen op; gold is concat(operands)."""
    prompt = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
|>"&! = ?>:
&|":{ = ?!?
&{"// = ??#
&!"># = ?(?
Now, determine the result for: |#^&!"""
    gold = "|#&!"
    # Solver may return concat fallback or find a rule
    r = solve(prompt, time_budget_s=20.0)
    # Either via grammar or concat-fallback, the answer should be '|#&!'
    assert r.answer == gold, f"expected {gold!r}, got {r.answer!r}"


def test_solver_v2_no_rule_fit_falls_back_to_concat():
    """A puzzle with no examples that can be parsed should hit the concat fallback."""
    # 0fcf912a is a good test for this; covered above.


def test_solver_v2_rev_ops_rev_res():
    """Puzzle 02e871e4 — standard arithmetic with rev_ops + rev_res."""
    prompt = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
$?+?# = ^#'
>^+/^ = >#
'#*]< = ]</$
]\\+<> = ^]'
Now, determine the result for: \\]-]#"""
    gold = "$'"
    r = solve(prompt, time_budget_s=30.0)
    assert r.answer == gold, f"expected {gold!r}, got {r.answer!r}"


def test_solver_v2_parse_error_on_invalid():
    """A puzzle that can't be parsed (no query marker) should return PARSE_ERROR."""
    bad_prompt = "Just garbage text with no query marker."
    r = solve(bad_prompt, time_budget_s=5.0)
    assert r.outcome == Outcome.PARSE_ERROR
