"""
Runtime generic solver for cryptarithm_guess.

Uses examples only at inference (no gold). Strategy cascade:
  1. Concat shortcut when query op is concat-only in examples
  2. Shared CSP solver (nemotron_data.solvers.cryptarithm)
  3. Numpy per-op brute with answer voting (crypto_brute_fast)
"""
from __future__ import annotations

import signal
from contextlib import contextmanager


class _Timeout(Exception):
    pass


@contextmanager
def _time_limit(seconds: float):
    def handler(signum, frame):
        raise _Timeout()

    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(max(1, int(seconds)))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _try_fast(problem: dict, budget_s: float = 20.0) -> str:
    try:
        with _time_limit(budget_s):
            import crypto_brute_fast as fast

            ans, _, _ = fast.solve_problem_fast(problem, verbose=False)
            return ans or ""
    except _Timeout:
        return ""
    except Exception:
        return ""


def solve(question: str, examples: list) -> str:
    """Generic cryptarithm_guess solver — examples only, no gold."""
    if len(question) != 5:
        return ""

    prob = {"question": question, "examples": examples}

    # Concat-only query op
    by_op: dict[str, list] = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) == 5:
            by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))
    q_op = question[2]
    if q_op in by_op:
        pairs = by_op[q_op]
        if all(ov == lv + rv for lv, rv, ov in pairs):
            return question[0:2] + question[3:5]
        if all(ov == rv + lv and lv != rv for lv, rv, ov in pairs):
            return question[3:5] + question[0:2]

    try:
        from nemotron_data.solvers.cryptarithm import solve as csp_solve

        got = csp_solve(question, examples)
        if got:
            return got
    except Exception:
        pass

    return _try_fast(prob, budget_s=25.0)
