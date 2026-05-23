#!/usr/bin/env python3
"""
Generic cryptarithm_deduce solver — derives rules from examples per problem.

Cascade (stops at first non-empty answer):
  1. cryptarithm.solve           — CSP backtracking + cross-merge
  2. cryptarithm_deduce_csp     — consensus over CSP candidates
  3. crypto_brute_fast          — numpy vectorized bijection search

No gold, no training-input lookup. Each call re-infers rules for that problem.
"""
from __future__ import annotations


def solve(question: str, examples: list) -> str:
    if len(question) != 5:
        return ""

    from nemotron_data.solvers.cryptarithm import solve as _s1

    ans = _s1(question, examples)
    if ans:
        return ans

    try:
        from nemotron_data.solvers.cryptarithm_deduce_csp import solve as _s2

        ans = _s2(question, examples)
        if ans:
            return ans
    except Exception:
        pass

    try:
        import crypto_brute_fast as _fast

        prob = {"question": question, "examples": examples}
        ans, _, _ = _fast.solve_problem_fast(prob, verbose=False)
        if ans:
            return str(ans)
    except Exception:
        pass

    try:
        from nemotron_data.crypto_solver.solver_v8 import solve_tiered

        r = solve_tiered(
            {"question": question, "examples": examples},
            budgets=(6, 14, 28),
        )
        pred = r.get("prediction")
        if pred:
            return str(pred)
    except Exception:
        pass

    return ""
