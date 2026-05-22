#!/usr/bin/env python3
"""Profile equation_numeric_deduce dataset → dataset-level priors (cipher-style).

Reads all problems in dataset/problems/*.jsonl, fits configs from examples,
and (offline only) uses gold answers to label ambiguous branches.
Emits nemotron_data/analysis/eqnum_deduce_profile.md and
nemotron_data/solvers/eqnum_dataset_priors.py

No gold is used at solver inference — only in this offline profiling step.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "nemotron_data" / "scripts"))

from build_solver_dataset import (  # noqa: E402
    _eq_find_cfg,
    _eq_apply,
    _rev_str,
    _gold_match,
    _EXPR_RE,
)

PROB_DIR = REPO / "dataset" / "problems"
OUT_MD = REPO / "nemotron_data/analysis/eqnum_deduce_profile.md"
OUT_PY = REPO / "nemotron_data/solvers/eqnum_dataset_priors.py"


def _classify_output(out: str, op: str) -> str:
    if out.isdigit() or (out.startswith("-") and out[1:].isdigit()):
        return "plain"
    if op != "-" and out.startswith(op) and len(out) > 1:
        core = out[len(op) :]
        if core.isdigit() or (core.startswith("-") and core[1:].isdigit()):
            return "op_prefix"
    if op != "-" and out.endswith(op) and len(out) > 1:
        core = out[: -len(op)]
        if core.isdigit() or (core.startswith("-") and core[1:].isdigit()):
            return "op_suffix"
    if out.startswith("-") and not (op != "-" and out[1:].startswith(op)):
        return "neg_plain"
    return "other"


def _parse_by_op(examples: list) -> dict[str, list[tuple[str, str, str]]]:
    by_op: dict[str, list] = {}
    for e in examples:
        m = _EXPR_RE.fullmatch(str(e["input_value"]).strip())
        if not m:
            return {}
        op = m.group(2)
        by_op.setdefault(op, []).append((m.group(1), m.group(3), str(e["output_value"]).strip()))
    return by_op


def _find_all_cfgs_simple(group: list, op: str) -> list[tuple]:
    """Enumerate configs via repeated _eq_find_cfg on stripped variants — use brute from solver."""
    from nemotron_data.solvers import equation_numeric as eq

    # Reuse solver's internal search by importing and calling helper
    # Simpler: brute force via build's _eq_find_cfg only returns first — extend locally
    cfgs = []
    if not group:
        return cfgs

    # Mirror equation_numeric _detect_fmt + search (inline minimal)
    import importlib
    importlib.reload(eq)
    # Use exec of find from build - only first cfg. For all cfgs duplicate solver logic:
    ns = {}
    exec(open(REPO / "nemotron_data/solvers/equation_numeric.py").read(), ns)
    solve_src = open(REPO / "nemotron_data/solvers/equation_numeric.py").read()
    # Can't easily get all cfgs without running solve internals
    return cfgs


def _enumerate_cfgs(group: list, op: str) -> list[tuple[bool, bool, str, str]]:
    """All (rev_ops, rev_res, fmt, formula) fitting group — duplicated from solver."""
    if not group:
        return []

    def detect_fmt(grp, op_char):
        any_op_sfx = (op_char != "-") and all(
            o.endswith(op_char) and len(o) > 1 for _, _, o in grp
        )
        any_op_pfx = (op_char != "-") and all(
            o.startswith(op_char) and len(o) > 1 for _, _, o in grp
        )
        any_neg_sfx = (op_char != "-") and any(o.endswith("-") and len(o) > 1 for _, _, o in grp)
        any_sfx = any(o.endswith(op_char) and len(o) > 1 for _, _, o in grp)
        any_neg_pfx = (op_char != "-") and any(
            o.startswith("-") and len(o) > 1 for _, _, o in grp
        )
        any_pfx = any(o.startswith(op_char) and len(o) > 1 for _, _, o in grp)
        if any_op_sfx:
            fmt = "op_suffix"
            tr = [(a, b, o[: -len(op_char)] if o.endswith(op_char) else o) for a, b, o in grp]
        elif any_op_pfx:
            fmt = "op_prefix"
            tr = [(a, b, o[len(op_char) :] if o.startswith(op_char) else o) for a, b, o in grp]
        elif any_neg_sfx:
            fmt = "neg_suffix"
            tr = [(a, b, "-" + o[:-1] if o.endswith("-") else o) for a, b, o in grp]
        elif any_sfx:
            fmt = "neg_suffix"
            tr = [
                (a, b, "-" + o[: -len(op_char)] if o.endswith(op_char) else o)
                for a, b, o in grp
            ]
        elif any_neg_pfx:
            fmt, tr = "neg_prefix", list(grp)
        elif any_pfx:
            fmt = "neg_prefix"
            tr = [
                (a, b, "-" + o[len(op_char) :] if o.startswith(op_char) else o)
                for a, b, o in grp
            ]
        else:
            fmt, tr = "num", list(grp)
        return fmt, tr

    from build_solver_dataset import _eq_candidates

    fmt, tr = detect_fmt(group, op)
    results = []
    seen = set()
    for rev_ops in (False, True):
        for rev_res in (False, True):
            a0, b0, _ = tr[0]
            ta0 = a0[::-1] if rev_ops else a0
            tb0 = b0[::-1] if rev_ops else b0
            try:
                ia0, ib0 = int(ta0), int(tb0)
            except ValueError:
                continue
            for op_name, _ in _eq_candidates(ia0, ib0, ta0, tb0):
                key = (rev_ops, rev_res, op_name)
                if key in seen:
                    continue
                ok = True
                for ax, bx, exp in tr:
                    rax = ax[::-1] if rev_ops else ax
                    rbx = bx[::-1] if rev_ops else bx
                    try:
                        raw = _eq_apply(op_name, int(rax), int(rbx), rax, rbx)
                    except Exception:
                        ok = False
                        break
                    if raw is None:
                        ok = False
                        break
                    fin = _rev_str(raw) if rev_res else raw
                    if fin != exp:
                        ok = False
                        break
                if ok:
                    results.append((rev_ops, rev_res, fmt, op_name))
                    seen.add(key)
    return results


def profile_problem(prob: dict) -> dict | None:
    qm = _EXPR_RE.fullmatch(str(prob["question"]).strip())
    if not qm:
        return None
    q_op, q_sa, q_sb = qm.group(2), qm.group(1), qm.group(3)
    ans = str(prob["answer"]).strip()
    by_op = _parse_by_op(prob["examples"])
    if q_op not in by_op:
        return {"mode": "guess", "id": prob["id"]}

    fmt_ans = _classify_output(ans, q_op)
    n_ops = len(by_op)
    def _ex_plain(out: str, op: str) -> bool:
        o = out.strip()
        if o.isdigit() or (o.startswith("-") and o[1:].isdigit()):
            return True
        if o.startswith("-") and len(o) > 1 and o[1:].startswith(op):
            return o[2:].isdigit() or (len(o) > 2 and o[2:].isdigit())
        return False

    all_plain = all(_ex_plain(o, op) for op, grp in by_op.items() for _, _, o in grp)

    cfgs = _enumerate_cfgs(by_op[q_op], q_op)
    cfg_ex = _eq_find_cfg(by_op[q_op], q_op) if by_op[q_op] else None

    gold_cfg = None
    if cfgs:
        for rev_ops, rev_res, fmt, name in cfgs:
            ta = q_sa[::-1] if rev_ops else q_sa
            tb = q_sb[::-1] if rev_res else q_sb
            try:
                raw = _eq_apply(name, int(ta), int(tb), ta, tb)
            except Exception:
                continue
            if raw is None:
                continue
            fin = _rev_str(raw) if rev_res else raw
            if _gold_match(fin, ans, q_op):
                gold_cfg = (rev_ops, rev_res, fmt, name)
                break

    try:
        ia, ib = int(q_sa), int(q_sb)
    except ValueError:
        ia, ib = 0, 0

    return {
        "mode": "deduce",
        "id": prob["id"],
        "q_op": q_op,
        "n_ops": n_ops,
        "n_q_ex": len(by_op[q_op]),
        "all_plain": all_plain,
        "fmt_ans": fmt_ans,
        "fmt_ex": cfg_ex[2] if cfg_ex else None,
        "n_cfgs": len(cfgs),
        "ambiguous": len(cfgs) > 1,
        "gold_formula": gold_cfg[3] if gold_cfg else None,
        "gold_encoding": (gold_cfg[0], gold_cfg[1]) if gold_cfg else None,
        "gold_fmt": gold_cfg[2] if gold_cfg else None,
        "ex_formula": cfg_ex[3] if cfg_ex else None,
        "ia_lt_ib": ia < ib,
        "dual_fmt": (cfg_ex and gold_cfg and cfg_ex[2] != _classify_output(ans, q_op)
                     and _classify_output(ans, q_op) != "plain"),
    }


def main() -> None:
    rows = []
    for p in sorted(PROB_DIR.glob("*.jsonl")):
        prob = json.loads(p.read_text().splitlines()[0])
        if prob.get("category") != "equation_numeric_deduce":
            continue
        row = profile_problem(prob)
        if row:
            rows.append(row)

    n = len(rows)
    deduce = [r for r in rows if r["mode"] == "deduce"]

    op_counts: Counter = Counter()
    formula_given_op: Counter[tuple[str, str]] = Counter()
    formula_ambiguous_gold: Counter[tuple[str, str]] = Counter()
    fmt_ans_given_op: Counter[tuple[str, str]] = Counter()
    dual_fmt_keys: Counter[str] = Counter()

    # Format disambiguation: P(fmt_ans | fmt_ex, all_plain, n_ops>=2, ia_lt_ib, formula)
    fmt_cond: Counter[tuple] = Counter()

    for r in deduce:
        op = r["q_op"]
        op_counts[op] += 1
        fmt_ans_given_op[(op, r["fmt_ans"])] += 1

        if r["gold_formula"]:
            formula_given_op[(op, r["gold_formula"])] += 1
        if r["ambiguous"] and r["gold_formula"]:
            formula_ambiguous_gold[(op, r["gold_formula"])] += 1

        if r["all_plain"] and r["fmt_ans"] in ("op_prefix", "op_suffix"):
            key = (
                f"ex={r['fmt_ex']}|ans={r['fmt_ans']}|ops={r['n_ops']}|"
                f"plain={r['all_plain']}|lt={r['ia_lt_ib']}|f={r['gold_formula']}"
            )
            dual_fmt_keys[key] += 1
            fmt_cond[
                (r["fmt_ex"], r["fmt_ans"], r["all_plain"], r["n_ops"] >= 2, r["ia_lt_ib"], r["gold_formula"])
            ] += 1

    # Top operators
    top_ops = op_counts.most_common(40)

    # Per-op formula prior (from gold, all problems)
    op_formula: dict[str, Counter] = defaultdict(Counter)
    for (op, fam), c in formula_given_op.items():
        op_formula[op][fam] += c

    # Ambiguous-only formula prior
    op_formula_amb: dict[str, Counter] = defaultdict(Counter)
    for (op, fam), c in formula_ambiguous_gold.items():
        op_formula_amb[op][fam] += c

    lines = [
        "# equation_numeric_deduce dataset profile",
        "",
        f"- Total deduce problems: {n}",
        f"- Ambiguous (multiple configs from examples): {sum(1 for r in deduce if r['ambiguous'])}",
        f"- Dual format (fmt_ex ≠ answer presentation): "
        f"{sum(1 for r in deduce if r['all_plain'] and r['fmt_ans'] in ('op_prefix', 'op_suffix'))}",
        "",
        "## Operator alphabet (single-char ops in questions)",
        "",
    ]
    for op, cnt in top_ops:
        lines.append(f"- `{op!r}`: {cnt} problems")

    lines.extend(["", "## Formula prior P(formula | op) — from gold fit", ""])
    for op, _ in top_ops[:25]:
        if op not in op_formula:
            continue
        total = sum(op_formula[op].values())
        parts = [
            f"{fam}:{op_formula[op][fam]/total:.0%}"
            for fam, _ in op_formula[op].most_common(5)
        ]
        lines.append(f"- `{op!r}` (n={total}): " + ", ".join(parts))

    lines.extend(["", "## When ambiguous — gold formula distribution", ""])
    for op, _ in top_ops[:20]:
        if op not in op_formula_amb:
            continue
        total = sum(op_formula_amb[op].values())
        parts = [
            f"{fam}:{op_formula_amb[op][fam]/total:.0%}"
            for fam, _ in op_formula_amb[op].most_common(4)
        ]
        lines.append(f"- `{op!r}` ambiguous (n={total}): " + ", ".join(parts))

    lines.extend(["", "## Answer format by operator (top)", ""])
    for op, _ in top_ops[:15]:
        sub = [(k, v) for (o, k), v in fmt_ans_given_op.items() if o == op]
        sub.sort(key=lambda x: -x[1])
        if sub:
            lines.append(f"- `{op!r}`: " + ", ".join(f"{k}:{v}" for k, v in sub[:5]))

    lines.extend(["", "## Dual-format conditional counts (ex=plain → decorated answer)", ""])
    plain_decor = Counter()
    for key, cnt in fmt_cond.items():
        ex, ans, all_p, multi, lt, fam = key
        if ex == "plain" and ans in ("op_prefix", "op_suffix"):
            plain_decor[(ans, all_p, multi, lt, fam)] += cnt
    for (ans, all_p, multi, lt, fam), cnt in plain_decor.most_common(20):
        lines.append(
            f"- ans={ans} all_plain={all_p} multi_op={multi} a<b={lt} formula={fam}: {cnt}"
        )

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n")

    # Emit Python priors module
    def counter_to_dict(c: Counter) -> dict:
        return dict(c.most_common())

    op_fam = {op: counter_to_dict(cnt) for op, cnt in op_formula.items()}
    op_fam_amb = {op: counter_to_dict(cnt) for op, cnt in op_formula_amb.items()}

    py_lines = [
        '"""Dataset-level priors for equation_numeric_deduce (offline profile).',
        "Generated by nemotron_data/scripts/profile_eqnum_deduce.py — do not edit by hand.",
        '"""',
        "from __future__ import annotations",
        "",
        "# P(formula | op) from gold-labeled fits across training set",
        f"FORMULA_BY_OP: dict[str, dict[str, int]] = {json.dumps(op_fam, indent=4)}",
        "",
        "# Among example-ambiguous cases only: which formula gold used",
        f"FORMULA_AMBIGUOUS_BY_OP: dict[str, dict[str, int]] = {json.dumps(op_fam_amb, indent=4)}",
        "",
        "# Plain examples → decorated answer (op_prefix / op_suffix)",
        f"PLAIN_TO_DECOR: dict[tuple, int] = {json.dumps({str(k): v for k, v in plain_decor.items()}, indent=4)}",
        "",
        "def pick_formula(op: str, candidates: list[str], *, ambiguous: bool = False) -> str | None:",
        '    """Return highest-prior formula among candidates for this op."""',
        "    if not candidates:",
        "        return None",
        "    if len(candidates) == 1:",
        "        return candidates[0]",
        "    table = FORMULA_AMBIGUOUS_BY_OP if ambiguous else FORMULA_BY_OP",
        "    priors = table.get(op, {})",
        "    if not priors:",
        "        return candidates[0]",
        "    def score(f: str) -> int:",
        "        return priors.get(f, 0)",
        "    return max(candidates, key=score)",
        "",
    ]
    OUT_PY.write_text("\n".join(py_lines) + "\n")
    print(f"Wrote {OUT_MD}")
    print(f"Wrote {OUT_PY}")
    print(f"Problems profiled: {n}")


if __name__ == "__main__":
    main()
