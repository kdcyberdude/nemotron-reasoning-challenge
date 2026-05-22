#!/usr/bin/env python3
"""
Solver: equation_numeric_deduce and equation_numeric_guess categories
======================================================================
Each problem provides examples of the form "A op B = result" where op is a
custom operator with a fixed (but unknown) meaning within the problem.

Categories:
  equation_numeric_deduce — Question op appears in at least one example.
                            Routed to nemotron_data/solvers/eqnum_deduce.py.
  equation_numeric_guess  — Question op is unseen in examples.
                            Routed to nemotron_data/solvers/eqnum_guess.py.
"""
from __future__ import annotations

import re


def solve(question: str, examples: list) -> str:
    from nemotron_data.solvers.eqnum_deduce import solve as _solve_deduce
    from nemotron_data.solvers.eqnum_guess import solve as _solve_guess

    expr_re = re.compile(r"^(\d+)([^\d\s])(\d+)$")
    q = str(question).strip()
    by_op: dict[str, list] = {}
    for e in examples:
        iv = str(e["input_value"]).strip()
        mm = expr_re.fullmatch(iv)
        if not mm:
            return ""
        by_op.setdefault(mm.group(2), []).append(e)
    qm = expr_re.fullmatch(q)
    if qm and qm.group(2) in by_op:
        return _solve_deduce(question, examples)
    return _solve_guess(question, examples)
