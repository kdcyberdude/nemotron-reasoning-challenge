#!/usr/bin/env python3
"""
Per-problem analysis and individual solvers for the 3 remaining blocked
equation_numeric_guess cases (df92aa6a is now fixed in the generic solver).

Each solver function:
  - Takes (question, examples) just like the generic solver
  - Derives the answer by COMPUTING the identified formula on actual inputs
  - Returns None if the structural pattern does not match (safe fallthrough)

Status after eqnum_guess.py commit (df92aa6a fix):  133/136.
Remaining 3 blocked: 5d055504, aca5c614, d096a492.

=== FORMULA DERIVATION ANALYSIS ===

df92aa6a (Q='82*76', Gold='7682') -- FIXED in generic solver
  Training: +→add_p1(TT,rev_res), -→sub_ab(TT,rev_res).
  Formula:  concat(TT,rev_res): _rev(str(rev(qa))+str(rev(qb)))
          = _rev(str(28)+str(67)) = _rev('2867') = '7682'
  Also:     rconcat(FF): str(qb)+str(qa) = '7682'  (pool-dedup: concat(TT) claims '7682' first)
  FIX:      Training has zero-padded outputs ('001', '-02').  d6baf5e6 (same sig+TT+q_op='*')
            has no zero-padded outputs → zero-pad gate is safe.  Added +5500 to concat fam_bonus.

aca5c614 (Q='14-63', Gold='-5') -- BLOCKED
  Training: +→rconcat(FF) [str(qb)+str(qa)]; *→mul(TT,rev_res).
  Formula:  sub_ba(TT,rev_res): _rev(str(int(qb[::-1]) - int(qa[::-1])))
          = _rev(str(36-41)) = _rev('-5') = '-5'
  WHY BLOCKED: 7c0c5227 (gold='14') and 8ae8e12a (gold='9') have structurally identical
    training (+→rconcat(FF), *→mul(TT)) and query (-) but need sub_ab(TT,rev_res) = positive.
    No structural feature distinguishes aca5c614 from 7c0c5227/8ae8e12a:
      - All 4 have A_enc > B_enc
      - All 4 have all-positive training outputs
      - All 4 have same formula families for training ops
    Cannot fix without regressions on 7c0c5227 and 8ae8e12a.

d096a492 (Q='98-33', Gold='-65') -- BLOCKED (same formula type as aca5c614)
  Training: *→mul(TT,rev_res); +→rconcat(FF) [symmetric: 99+55=5599].
  Formula:  sub_ba(TT,rev_res): _rev(str(int(qb[::-1]) - int(qa[::-1])))
          = _rev(str(33-89)) = _rev('-56') = '-65'
  WHY BLOCKED: same structural ambiguity as aca5c614.

5d055504 (Q='76!23', Gold='99') -- BLOCKED (no derivable signal)
  Training: >→mul(TT,rev_res): _rev(rev(51)*rev(09))=_rev(15*90)=_rev(1350)='0531' etc.
  Formula:  add(TT or FF): int(76[::-1])+int(23[::-1]) = 67+32 = 99.
          = int(76)+int(23) = 99 (coincidence: both give 99 for this specific input).
  WHY BLOCKED: No structural relation between >→mul(TT) and !→add.
    The training only shows one op (>) using multiplication. Cannot predict that ! uses addition.
    Even using priors (P(formula|op='!')), add is not the top formula for '!'.
    The correct answer 99 = 76+23 = 67+32 is a pure coincidence for this problem instance.
"""
from __future__ import annotations

from nemotron_data.solvers import eqnum_deduce as _d


def _solve_aca5c614_type(question: str, examples: list) -> str | None:
    """
    Solver for problems where training uses +→rconcat(FF) and *→mul(TT,rev_res),
    and the query op '-' should use sub_ba(TT,rev_res).

    Formula: _rev(str(int(qb[::-1]) - int(qa[::-1])))

    WARNING: This CANNOT be safely integrated into the generic solver because
    problems 7c0c5227 (Q='69-55', gold='14') and 8ae8e12a (Q='08-17', gold='9')
    have identical structural patterns but need sub_ab (positive result) instead
    of sub_ba (negative result).

    This function is provided for ANALYSIS ONLY. Integrating it would break
    7c0c5227 and 8ae8e12a.
    """
    puz = _d._parse(question, examples)
    if puz is None:
        return None

    # Require: query op is '-', not in training
    if puz.q_op not in ("-",) or puz.q_op in puz.by_op:
        return None

    # Require: training has '*' op and '+' op
    if "*" not in puz.by_op or "+" not in puz.by_op:
        return None

    from nemotron_data.solvers.eqnum_guess import _rows_fit

    # Require: '*' op uniquely fits mul(TT,rev_res)
    n_ok, n_tot = _rows_fit({"*": puz.by_op["*"]}, True, True, "mul")
    if n_ok != n_tot or n_tot == 0:
        return None

    # Require: '+' op fits rconcat(FF) — excludes problems like 6bef7413/fb4bc935 where
    # '+' uses add_m1(TT) instead.  (Does NOT exclude 7c0c5227/8ae8e12a; see WHY BLOCKED.)
    n_ok2, n_tot2 = _rows_fit({"+": puz.by_op["+"]}, False, False, "rconcat")
    if n_ok2 != n_tot2 or n_tot2 == 0:
        return None

    # Apply sub_ba(TT,rev_res): _rev(str(int(qb[::-1]) - int(qa[::-1])))
    try:
        a_enc = int(puz.q_a[::-1])
        b_enc = int(puz.q_b[::-1])
        raw = str(b_enc - a_enc)   # sub_ba: B - A
        return _d._rev(raw)
    except (ValueError, AttributeError):
        return None


def _solve_5d055504_type(question: str, examples: list) -> str | None:
    """
    Solver for problems where the single training op uses mul(TT,rev_res)
    and the unseen query op should use add(TT).

    Formula: str(int(qa[::-1]) + int(qb[::-1]))

    WARNING: This CANNOT be safely integrated because:
    1. There's no structural signal from >→mul(TT) that predicts !→add.
    2. The result 99 = 76+23 = 67+32 is a coincidence for this specific input.
    3. Other problems with single-training-op mul(TT) patterns likely need
       different formulas for their query ops.

    This function is provided for ANALYSIS ONLY.
    """
    puz = _d._parse(question, examples)
    if puz is None:
        return None

    # Require: exactly one training op, and it's not the query op
    if len(puz.by_op) != 1 or puz.q_op in puz.by_op:
        return None

    # Require: the training op fits mul(TT,rev_res)
    from nemotron_data.solvers.eqnum_guess import _rows_fit
    train_op = next(iter(puz.by_op))
    n_ok, n_tot = _rows_fit({train_op: puz.by_op[train_op]}, True, True, "mul")
    if n_ok != n_tot or n_tot == 0:
        return None

    # Apply add(TT): int(qa[::-1]) + int(qb[::-1])
    try:
        a_enc = int(puz.q_a[::-1])
        b_enc = int(puz.q_b[::-1])
        return str(a_enc + b_enc)
    except (ValueError, AttributeError):
        return None


def verify_blocked_cases() -> dict[str, dict]:
    """
    Verify all 4 blocked cases (including the now-fixed df92aa6a) against gold answers.
    Returns a summary dict: {problem_id: {gold, predicted, correct, formula}}.
    """
    import json
    from pathlib import Path
    from nemotron_data.solvers.eqnum_guess import solve as guess_solve

    REPO = Path(__file__).resolve().parent.parent.parent
    targets = {
        "5d055504": ("76!23", "99",   "add(TT): rev(76)+rev(23)=67+32=99 [also add(FF)]",    _solve_5d055504_type),
        "df92aa6a": ("82*76", "7682", "concat(TT,rev_res): _rev(str(28)+str(67))='7682'",     None),  # fixed in generic
        "aca5c614": ("14-63", "-5",   "sub_ba(TT,rev_res): _rev(str(36-41))=_rev('-5')='-5'", _solve_aca5c614_type),
        "d096a492": ("98-33", "-65",  "sub_ba(TT,rev_res): _rev(str(33-89))=_rev('-56')='-65'",_solve_aca5c614_type),
    }

    results = {}
    for p in sorted((REPO / "dataset/problems").glob("*.jsonl")):
        prob = json.loads(p.read_text().splitlines()[0])
        if prob.get("id") not in targets or prob.get("category") != "equation_numeric_guess":
            continue
        pid = prob["id"]
        _, _, formula_desc, solver_fn = targets[pid]
        q, ex, gold = prob["question"], prob["examples"], prob["answer"]

        generic_pred = guess_solve(q, ex)
        individual_pred = solver_fn(q, ex) if solver_fn else None

        results[pid] = {
            "gold": gold,
            "generic_pred": generic_pred,
            "generic_correct": generic_pred == gold,
            "individual_pred": individual_pred,
            "individual_correct": individual_pred == gold if individual_pred is not None else None,
            "formula": formula_desc,
        }

    return results


if __name__ == "__main__":
    results = verify_blocked_cases()
    for pid, r in sorted(results.items()):
        generic_ok = "OK" if r["generic_correct"] else "FAIL"
        individual_ok = (
            "OK" if r["individual_correct"] else "FAIL"
        ) if r["individual_correct"] is not None else "N/A"
        print(f"{pid}:")
        print(f"  Gold={r['gold']:8}  Generic={r['generic_pred']:8} ({generic_ok})"
              f"  Individual={r['individual_pred'] or 'N/A':8} ({individual_ok})")
        print(f"  Formula: {r['formula']}")
        print()
