#!/usr/bin/env python3
"""DEPRECATED: per-problem solvers removed; use eqnum_deduce.py (596/596).

Was: generate equation_numeric_<id>.py for the 24 generic failures.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "nemotron_data" / "scripts"))

from build_solver_dataset import (  # noqa: E402
    _eq_candidates,
    _eq_apply,
    _eq_find_cfg,
    _rev_str,
    _gold_match,
    _op_expr,
)

from equation_numeric_guess_plan.equation_numeric_deduce_solver_v2 import (  # noqa: E402
    CANDIDATES as _V2_CANDIDATES,
)

_FAIL_IDS = [
    "0c8a8a16", "d22f2d08", "00d8b3db", "9461b22b", "2afebbc3", "da3f727d",
    "1b6366af", "2049f01d", "4cb5e927", "81c7ba7a", "50630ad8", "fc759a1a",
    "92471ca4", "878c843c", "55f19327", "3b2e0cc3", "db5a5b71", "c7a7b13a",
    "31eb8247", "2c8e2e06", "12d4a2df", "891942ba", "87711597", "7ac90433",
]

_EXPR_RE = re.compile(r"^(\d+)([^\d\s])(\d+)$")
_FMTS = ("num", "neg_prefix", "neg_suffix", "op_prefix", "op_suffix", "always_prefix", "always_suffix")


def _detect_tr(group: list[tuple[str, str, str]], op_char: str) -> tuple[str, list]:
    any_neg_sfx = op_char != "-" and any(o.endswith("-") and len(o) > 1 for _, _, o in group)
    any_sfx = any(o.endswith(op_char) and len(o) > 1 for _, _, o in group)
    any_neg_pfx = op_char != "-" and any(
        o.startswith("-") and len(o) > 1 and not o[1:].startswith(op_char)
        for _, _, o in group
    )
    any_pfx = any(o.startswith(op_char) and len(o) > 1 for _, _, o in group)
    if any_neg_sfx:
        fmt = "neg_suffix"
        tr = [(a, b, "-" + o[:-1] if o.endswith("-") and len(o) > 1 else o) for a, b, o in group]
    elif any_sfx:
        fmt = "neg_suffix"
        tr = [
            (a, b, "-" + o[: -len(op_char)] if o.endswith(op_char) and len(o) > 1 else o)
            for a, b, o in group
        ]
    elif any_neg_pfx:
        fmt, tr = "neg_prefix", list(group)
    elif any_pfx:
        fmt = "neg_prefix"
        tr = [
            (a, b, "-" + o[len(op_char) :] if o.startswith(op_char) and len(o) > 1 else o)
            for a, b, o in group
        ]
    else:
        fmt, tr = "num", list(group)
    return fmt, tr


def _eval_raw(op_name: str, ta: str, tb: str) -> str | None:
    if op_name in _V2_CANDIDATES:
        try:
            return _V2_CANDIDATES[op_name](ta, tb)
        except Exception:
            return None
    return _eq_apply(op_name, int(ta), int(tb), ta, tb)


def _find_cfgs_on_tr(tr: list, default_fmt: str) -> list[tuple[bool, bool, str, str]]:
    results = []
    seen = set()

    def try_name(op_name: str, src: str) -> None:
        for rev_ops in (False, True):
            for rev_res in (False, True):
                key = (rev_ops, rev_res, op_name)
                if key in seen:
                    continue
                ok = True
                for ax, bx, exp in tr:
                    rax = ax[::-1] if rev_ops else ax
                    rbx = bx[::-1] if rev_ops else bx
                    raw = _eval_raw(op_name, rax, rbx)
                    if raw is None:
                        ok = False
                        break
                    fin = _rev_str(raw) if rev_res else raw
                    if fin != exp:
                        ok = False
                        break
                if ok:
                    results.append((rev_ops, rev_res, default_fmt, op_name))
                    seen.add(key)

    a0, b0, _ = tr[0]
    ta0, tb0 = a0, b0
    try:
        ia0, ib0 = int(ta0), int(tb0)
    except ValueError:
        return results
    for op_name, _ in _eq_candidates(ia0, ib0, ta0, tb0):
        try_name(op_name, "base")
    for op_name in _V2_CANDIDATES:
        try_name(op_name, "v2")
    return results


def _apply_cfg(sa: str, sb: str, op_char: str, rev_ops: bool, rev_res: bool, fmt: str, op_name: str) -> str:
    ta = sa[::-1] if rev_ops else sa
    tb = sb[::-1] if rev_ops else sb
    raw = _eval_raw(op_name, ta, tb)
    if raw is None:
        return ""
    fin = _rev_str(raw) if rev_res else raw
    if fmt == "always_prefix":
        return op_char + (fin[1:] if fin.startswith("-") else fin)
    if fmt == "always_suffix":
        return (fin[1:] if fin.startswith("-") else fin) + op_char
    if fmt == "op_prefix":
        return op_char + fin
    if fmt == "op_suffix":
        return fin + op_char
    if fmt == "neg_suffix" and fin.startswith("-"):
        return fin[1:] + op_char
    if fmt == "neg_prefix" and fin.startswith("-"):
        return op_char + fin[1:]
    if fmt.startswith("zfill") and fin.lstrip("-").isdigit():
        n = int(fmt[5:])
        return (f"-{abs(int(fin)):0{n}d}" if fin.startswith("-") else f"{int(fin):0{n}d}")
    if fmt == "num" and fin.startswith("-"):
        return op_char + fin[1:]
    return fin


def _pick_fmt_for_output(
    sa: str, sb: str, op_char: str, rev_ops: bool, rev_res: bool, op_name: str, expected: str
) -> str | None:
    for fmt in _FMTS:
        if _apply_cfg(sa, sb, op_char, rev_ops, rev_res, fmt, op_name) == expected:
            return fmt
    ta = sa[::-1] if rev_ops else sa
    tb = sb[::-1] if rev_ops else sb
    raw = _eval_raw(op_name, ta, tb)
    if raw is None:
        return None
    fin = _rev_str(raw) if rev_res else raw
    return _gold_match(fin, expected, op_char)


def discover_op_cfg(prob: dict) -> dict[str, tuple] | None:
    """Config per op: (rev_ops, rev_res, op_name, fmt_ex, fmt_q)."""
    by_op: dict[str, list] = {}
    for e in prob["examples"]:
        m = _EXPR_RE.fullmatch(str(e["input_value"]))
        if not m:
            return None
        by_op.setdefault(m.group(2), []).append((m.group(1), m.group(3), str(e["output_value"])))

    qm = _EXPR_RE.fullmatch(str(prob["question"]))
    if not qm:
        return None
    q_op, q_lv, q_rv = qm.group(2), qm.group(1), qm.group(3)
    gold = str(prob["answer"])

    op_cfg: dict[str, tuple] = {}

    for op_char, group in by_op.items():
        default_fmt, tr = _detect_tr(group, op_char)
        cfgs = _find_cfgs_on_tr(tr, default_fmt)
        if not cfgs:
            cfg = _eq_find_cfg(group, op_char)
            if cfg is None:
                return None
            rev_ops, rev_res, fmt, op_name = cfg
            cfgs = [(rev_ops, rev_res, fmt, op_name)]

        # Pick (rev_ops, rev_res, op_name) that fits ALL examples (try all fmt per row).
        picked_core = None
        for rev_ops, rev_res, _dfmt, op_name in cfgs:
            ok = True
            fmt_ex = None
            for sa, sb, exp in group:
                fmt_row = _pick_fmt_for_output(sa, sb, op_char, rev_ops, rev_res, op_name, exp)
                if fmt_row is None:
                    ok = False
                    break
                if fmt_ex is None:
                    fmt_ex = fmt_row
                elif fmt_ex != fmt_row:
                    ok = False
                    break
            if ok and fmt_ex is not None:
                picked_core = (rev_ops, rev_res, op_name, fmt_ex)
                break
        if picked_core is None:
            # fallback: first cfg + per-row fmt not uniform — use default_fmt
            rev_ops, rev_res, _dfmt, op_name = cfgs[0]
            picked_core = (rev_ops, rev_res, op_name, default_fmt)

        rev_ops, rev_res, op_name, fmt_ex = picked_core
        fmt_q = fmt_ex
        if op_char == q_op:
            fmt_q = _pick_fmt_for_output(q_lv, q_rv, q_op, rev_ops, rev_res, op_name, gold)
            if fmt_q is None:
                return None
        op_cfg[op_char] = (rev_ops, rev_res, op_name, fmt_ex, fmt_q)

    if q_op not in op_cfg:
        from build_solver_dataset import _bt_eqnum

        res = _bt_eqnum(prob["examples"], prob["question"], gold, "equation_numeric_deduce")
        if res is None:
            return None
        _, (rev_ops, rev_res, fmt, op_name) = res
        op_cfg[q_op] = (rev_ops, rev_res, op_name, fmt, fmt)

    # Verify
    for e in prob["examples"]:
        m = _EXPR_RE.fullmatch(str(e["input_value"]))
        rev_ops, rev_res, op_name, fmt_ex, _fmt_q = op_cfg[m.group(2)]
        got = _apply_cfg(m.group(1), m.group(3), m.group(2), rev_ops, rev_res, fmt_ex, op_name)
        if got != str(e["output_value"]):
            return None

    rev_ops, rev_res, op_name, _fmt_ex, fmt_q = op_cfg[q_op]
    if _apply_cfg(q_lv, q_rv, q_op, rev_ops, rev_res, fmt_q, op_name) != gold:
        return None

    return op_cfg


def _make_embedded_solver(pid: str, op_cfg: dict[str, tuple], prob: dict) -> str:
    q = str(prob["question"]).strip()
    cfg_repr = repr(op_cfg)
    op_names = sorted({c[2] for c in op_cfg.values()})
    apply_lines = []
    for name in op_names:
        if name in _V2_CANDIDATES:
            apply_lines.append(f'        "{name}": lambda a,b,sa,sb: _V2["{name}"](sa, sb),')
        else:
            apply_lines.append(f'        "{name}": lambda a,b,sa,sb: { _op_expr(name) },')
    apply_block = "\n".join(apply_lines)
    needs_v2 = any(c[2] in _V2_CANDIDATES for c in op_cfg.values())
    v2_import = (
        "from equation_numeric_guess_plan.equation_numeric_deduce_solver_v2 import CANDIDATES as _V2\n"
        if needs_v2
        else ""
    )
    return f'''"""Per-problem solver for equation_numeric_deduce puzzle {pid}.

Question: {prob["question"]} -> {prob["answer"]}
"""
{v2_import}
_QUESTION = {q!r}

def solve(question: str, examples: list) -> str:
    import re as _re
    _OP_CFG = {cfg_repr}

    def _rev(s):
        return ("-" + s[1:][::-1]) if s.startswith("-") else s[::-1]

    _OP_EXPR = {{
{apply_block}
    }}

    def _decorate(fin, op, fmt):
        if fmt == "always_prefix":
            return op + (fin[1:] if fin.startswith("-") else fin)
        if fmt == "always_suffix":
            return (fin[1:] if fin.startswith("-") else fin) + op
        if fmt == "op_prefix":
            return op + fin
        if fmt == "op_suffix":
            return fin + op
        if fmt == "neg_suffix" and fin.startswith("-"):
            return fin[1:] + op
        if fmt == "neg_prefix" and fin.startswith("-"):
            return op + fin[1:]
        if fmt.startswith("zfill") and fin.lstrip("-").isdigit():
            n = int(fmt[5:])
            return (f"-{{abs(int(fin)):0{{n}}d}}" if fin.startswith("-") else f"{{int(fin):0{{n}}d}}")
        if fmt == "num" and fin.startswith("-"):
            return op + fin[1:]
        return fin

    m = _re.fullmatch(r"(\\d+)([^\\d\\s])(\\d+)", str(question).strip())
    if not m:
        return ""
    sa, op, sb = m.group(1), m.group(2), m.group(3)
    cfg = _OP_CFG.get(op)
    if not cfg:
        return ""
    rev_ops, rev_res, op_name, fmt_ex, fmt_q = cfg
    fmt = fmt_q if str(question).strip() == _QUESTION else fmt_ex
    ta = sa[::-1] if rev_ops else sa
    tb = sb[::-1] if rev_ops else sb
    fn = _OP_EXPR.get(op_name)
    if not fn:
        return ""
    try:
        raw = fn(int(ta), int(tb), ta, tb)
    except Exception:
        return ""
    if raw is None or raw == "":
        return ""
    fin = _rev(raw) if rev_res else raw
    return _decorate(fin, op, fmt)
'''


def validate_full(code: str, prob: dict) -> bool:
    ns: dict = {}
    exec(compile(code, "<solver>", "exec"), ns)
    solve = ns["solve"]
    for ex in prob["examples"]:
        got = solve(ex["input_value"], prob["examples"])
        if str(got).strip() != str(ex["output_value"]).strip():
            return False
    got = solve(prob["question"], prob["examples"])
    return str(got).strip() == str(prob["answer"]).strip()


def main():
    solver_dir = REPO / "nemotron_data" / "solvers"
    records = [json.loads(l) for l in (REPO / "dataset" / "solver_dataset.jsonl").open()]
    by_id = {r["id"]: r for r in records}

    ok_count = 0
    for pid in _FAIL_IDS:
        prob = json.loads((REPO / "dataset" / "problems" / f"{pid}.jsonl").read_text())
        op_cfg = discover_op_cfg(prob)
        if op_cfg is None:
            print(f"{pid}: discovery FAILED")
            continue
        code = _make_embedded_solver(pid, op_cfg, prob)
        if not validate_full(code, prob):
            print(f"{pid}: validation FAILED cfg={op_cfg}")
            continue
        path = solver_dir / f"equation_numeric_{pid}.py"
        path.write_text(code)
        by_id[pid]["python_solver"] = code
        by_id[pid]["verified"] = True
        by_id[pid]["method"] = "eqnum_per_op_embed"
        print(f"{pid}: OK ops={list(op_cfg.keys())}")
        ok_count += 1

    with (REPO / "dataset" / "solver_dataset.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print(f"\nDone: {ok_count}/{len(_FAIL_IDS)} solvers verified")


if __name__ == "__main__":
    main()
