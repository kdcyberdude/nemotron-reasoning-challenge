#!/usr/bin/env python3
"""Analyze all equation_numeric_deduce puzzles: extract structure-level heuristics."""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "nemotron_data" / "scripts"))

from build_solver_dataset import (  # noqa: E402
    _eq_apply,
    _eq_find_cfg,
    _gold_match,
    _rev_str,
    _EXPR_RE as EXPR_RE,
)

from equation_numeric_guess_plan.equation_numeric_deduce_solver_v2 import (  # noqa: E402
    CANDIDATES as V2_CANDIDATES,
    fit_families_v2,
    apply_family,
    choose_family,
    _generate_candidates,
    strip_decoration,
)

PROB_DIR = REPO / "dataset/problems"


def _is_correct(pred, exp):
    if str(pred).strip() == str(exp).strip():
        return True
    try:
        return math.isclose(float(pred), float(exp), rel_tol=1e-2)
    except (ValueError, TypeError):
        return False


def _parse_by_op(examples):
    by_op: dict[str, list] = {}
    for e in examples:
        m = EXPR_RE.fullmatch(str(e["input_value"]).strip())
        if not m:
            return None
        by_op.setdefault(m.group(2), []).append(
            (m.group(1), m.group(3), str(e["output_value"]).strip())
        )
    return by_op


def _oracle_cfg_examples_only(by_op, q_op):
    """Config from examples only (no gold)."""
    op_cfg = {}
    for op_char, group in by_op.items():
        cfg = _eq_find_cfg(group, op_char)
        if cfg:
            op_cfg[op_char] = cfg
    if q_op not in op_cfg:
        all_g = [(a, b, o) for g in by_op.values() for a, b, o in g]
        cfg = _eq_find_cfg(all_g, q_op)
        if cfg:
            op_cfg[q_op] = cfg
    return op_cfg


def _apply_cfg(sa, sb, op, rev_ops, rev_res, fmt, name):
    ta = sa[::-1] if rev_ops else sa
    tb = sb[::-1] if rev_ops else sb
    if name in V2_CANDIDATES:
        raw = V2_CANDIDATES[name](ta, tb)
    else:
        raw = _eq_apply(name, int(ta), int(tb), ta, tb)
    if raw is None:
        return None
    fin = _rev_str(raw) if rev_res else raw
    if fmt == "op_prefix":
        mag = fin[1:] if fin.startswith("-") else fin
        return op + mag
    if fmt == "op_suffix":
        mag = fin[1:] if fin.startswith("-") else fin
        return mag + op
    if fmt == "neg_prefix" and fin.startswith("-"):
        return op + fin[1:]
    if fmt == "neg_suffix" and fin.startswith("-"):
        return fin[1:] + op
    if fmt.startswith("zfill") and fin.lstrip("-").isdigit():
        n = int(fmt[5:])
        if fin.startswith("-"):
            return f"-{abs(int(fin)):0{n}d}"
        return f"{int(fin):0{n}d}"
    return fin


def _fmt_from_output(out: str, op: str) -> str:
    if out.startswith(op) and len(out) > 1 and out[len(op) :].replace("-", "").isdigit():
        return "op_prefix"
    if out.endswith(op) and len(out) > 1 and out[: -len(op)].replace("-", "").isdigit():
        return "op_suffix"
    if out.startswith("-") or (out.isdigit() or (out.startswith("-") and out[1:].isdigit())):
        return "num"
    return "num"


def analyze_one(prob: dict) -> dict:
    pid = prob["id"]
    exs = prob["examples"]
    q = str(prob["question"]).strip()
    ans = str(prob["answer"]).strip()
    qm = EXPR_RE.fullmatch(q)
    if not qm:
        return {"id": pid, "error": "bad_question"}
    q_op, q_sa, q_sb = qm.group(2), qm.group(1), qm.group(3)
    by_op = _parse_by_op(exs)
    if not by_op:
        return {"id": pid, "error": "bad_examples"}

    group = by_op.get(q_op, [])
    fmt_ex = "num"
    if group:
        cfg_ex = _eq_find_cfg(group, q_op)
        if cfg_ex:
            fmt_ex = cfg_ex[2]

    fmt_ans = _fmt_from_output(ans, q_op)
    fmt_ex_label = fmt_ex
    dual = fmt_ex_label != fmt_ans

    # Examples-only cfg
    op_cfg = _oracle_cfg_examples_only(by_op, q_op)
    if q_op not in op_cfg:
        return {"id": pid, "error": "no_cfg", "dual": dual}

    rev_ops, rev_res, fmt, name = op_cfg[q_op]
    pred_ex = _apply_cfg(q_sa, q_sb, q_op, rev_ops, rev_res, fmt, name)
    pred_ans_fmt = _apply_cfg(q_sa, q_sb, q_op, rev_ops, rev_res, fmt_ans, name)

    # v2 path
    op_examples = [(a, b, o) for a, b, o in group] if group else []
    v2_ok = False
    v2_pred = ""
    if op_examples:
        fits, prefix, suffix, deco = fit_families_v2(op_examples, q_op)
        if fits:
            chosen = choose_family(fits, op=q_op, op_examples_for_op=op_examples)
            core = apply_family(chosen, q_sa, q_sb)
            if core:
                cands = _generate_candidates(core, q_op, q_sa, q_sb, prefix, suffix, deco)
                v2_pred = cands[0] if cands else core
                v2_ok = _is_correct(v2_pred, ans)

    return {
        "id": pid,
        "q_op": q_op,
        "fmt_ex": fmt_ex_label,
        "fmt_ans": fmt_ans,
        "dual": dual,
        "formula": name,
        "rev": (rev_ops, rev_res),
        "n_ops": len(by_op),
        "n_q_ex": len(group),
        "ex_only_ok": _is_correct(pred_ex, ans) if pred_ex else False,
        "ans_fmt_ok": _is_correct(pred_ans_fmt, ans) if pred_ans_fmt else False,
        "v2_ok": v2_ok,
        "dual_kind": (
            "ex_decor_q_plain" if fmt_ex_label in ("op_prefix", "op_suffix") and fmt_ans == "num"
            else "ex_plain_q_decor" if fmt_ex_label == "num" and fmt_ans in ("op_prefix", "op_suffix")
            else "same" if not dual
            else "other"
        ),
    }


def main():
    # Benchmark production deduce solver (via equation_numeric router).
    gen_path = REPO / "nemotron_data/solvers/equation_numeric.py"
    ns = {}
    exec(compile(gen_path.read_text(), "gen_path", "exec"), ns)
    generic_solve = ns["solve"]  # delegates to eqnum_deduce for deduce puzzles

    rows = []
    for p in sorted(PROB_DIR.glob("*.jsonl")):
        prob = json.loads(p.read_text().splitlines()[0])
        if prob.get("category") != "equation_numeric_deduce":
            continue
        row = analyze_one(prob)
        exs = prob["examples"]
        row["gen_ok"] = _is_correct(generic_solve(prob["question"], exs), prob["answer"])
        rows.append(row)

    n = len(rows)
    gen_ok = sum(1 for r in rows if r.get("gen_ok"))
    ex_only = sum(1 for r in rows if r.get("ex_only_ok"))
    ans_fmt = sum(1 for r in rows if r.get("ans_fmt_ok"))
    v2_ok = sum(1 for r in rows if r.get("v2_ok"))
    dual = sum(1 for r in rows if r.get("dual"))

    print(f"Total deduce: {n}")
    print(f"Generic solve: {gen_ok}/{n}")
    print(f"Examples-only cfg + fmt_ex: {ex_only}/{n}")
    print(f"Examples cfg + correct fmt_ans (oracle fmt): {ans_fmt}/{n}")
    print(f"V2-style solve: {v2_ok}/{n}")
    print(f"Dual fmt_ex != fmt_ans: {dual}/{n} ({100*dual/n:.1f}%)")

    dk = Counter(r.get("dual_kind", "?") for r in rows if r.get("dual"))
    print("\nDual kinds:", dict(dk))

    # When dual, does ans_fmt fix what ex_only misses?
    fixable = [r for r in rows if not r.get("ex_only_ok") and r.get("ans_fmt_ok")]
    print(f"Wrong fmt_ex but right formula+fmt_ans: {len(fixable)}/{n}")

    # Generic failures breakdown
    gen_fail = [r for r in rows if not r.get("gen_ok")]
    print(f"\nGeneric failures: {len(gen_fail)}")
    if fixable:
        dk2 = Counter(r["dual_kind"] for r in fixable)
        print("  fixable by fmt_q dual_kind:", dict(dk2))

    ex_fail = [r for r in rows if not r.get("ex_only_ok")]
    print(f"Examples-only cfg failures: {len(ex_fail)}")
    fam_fail = Counter(r.get("formula", "?") for r in ex_fail[:30])
    print("  sample formulas in ex_fail:", fam_fail)

    out = REPO / "nemotron_data/analysis/deduce_pattern_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(rows, f, indent=0)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
