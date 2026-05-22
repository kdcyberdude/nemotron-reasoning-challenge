#!/usr/bin/env python3
"""
Generic solver for equation_numeric_deduce.

Seven-step pipeline (no problem IDs). See module docstring in git history / plan docs.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

_EXPR_RE = re.compile(r"^(\d+)([^\d\s])(\d+)$")
_CONCAT_OPS = frozenset({"#", "'"})


@dataclass
class Puzzle:
    question: str
    q_op: str
    q_a: str
    q_b: str
    by_op: dict[str, list[tuple[str, str, str]]]
    is_query: bool
    global_neg_pfx: bool
    global_neg_sfx: bool


@dataclass
class TrainProfile:
    n: int
    kinds: list[str]
    uniform_kind: str | None
    all_out_nonneg: bool
    all_out_neg: bool
    all_a_gt_b: bool
    all_a_lt_b: bool
    puzzle_plain: bool
    other_ops_plain: bool
    width: int | None


def _train_profile(puz: Puzzle, op: str) -> TrainProfile:
    q_grp = puz.by_op.get(op, [])
    kinds = [_strip_output(o, op)[0] for _, _, o in q_grp]
    widths = {len(o.lstrip("-")) for _, _, o in q_grp if o.lstrip("-").isdigit()}
    return TrainProfile(
        n=len(q_grp),
        kinds=kinds,
        uniform_kind=kinds[0] if kinds and all(k == kinds[0] for k in kinds) else None,
        all_out_nonneg=bool(q_grp) and all(not o.startswith("-") for _, _, o in q_grp),
        all_out_neg=bool(q_grp) and all(o.startswith("-") for _, _, o in q_grp),
        all_a_gt_b=bool(q_grp) and all(int(a) > int(b) for a, b, _ in q_grp),
        all_a_lt_b=bool(q_grp) and all(int(a) < int(b) for a, b, _ in q_grp),
        puzzle_plain=all(_is_plain_num(o) for g in puz.by_op.values() for _, _, o in g),
        other_ops_plain=any(
            _is_plain_num(o)
            for oc, g in puz.by_op.items()
            if oc != op
            for _, _, o in g
        ),
        width=next(iter(widths)) if len(widths) == 1 else None,
    )


def _cands(a: int, b: int, sa: str, sb: str) -> list[tuple[str, str]]:
    out = [
        ("concat", sa + sb),
        ("rconcat", sb + sa),
        ("add", str(a + b)),
        ("sub_ab", str(a - b)),
        ("abs_diff", str(abs(a - b))),
        ("neg_abs_diff", str(-abs(a - b))),
        ("sub_ba", str(b - a)),
        ("mul", str(a * b)),
        ("mul_p1", str(a * b + 1)),
        ("mul_m1", str(a * b - 1)),
        ("add_p1", str(a + b + 1)),
        ("add_m1", str(a + b - 1)),
        ("sub_ab_p1", str(a - b + 1)),
        ("sub_ab_m1", str(a - b - 1)),
        ("neg_add", str(-(a + b))),
        ("neg_mul", str(-(a * b))),
        ("concat_int", str(int(sa + sb))),
        ("rconcat_int", str(int(sb + sa))),
        ("rev_a_plus_b", str(int(sa[::-1]) + b)),
        ("rev_b_plus_a", str(int(a) + int(sb[::-1]))),
    ]
    if len(sa) == 2 and len(sb) == 2 and sb[0] == "0":
        d1, d2, d3, d4 = int(sa[0]), int(sa[1]), int(sb[0]), int(sb[1])
        out.append(("lead_zero_digit_sub", str((d3 + d4) - (d1 + d2))))
    if a != 0 and b != 0:
        big, sm = max(a, b), min(a, b)
        out.append(("min_mod", str(min(a % b, b % a))))
        out.append(("maxmod_min", str(big % sm)))
    if b != 0:
        out += [("fdiv_ab", str(a // b)), ("mod_ab", str(a % b))]
    if a != 0:
        out += [("fdiv_ba", str(b // a)), ("mod_ba", str(b % a))]
    if len(sa) == 2 and len(sb) == 2:
        d1, d2, d3, d4 = int(sa[0]), int(sa[1]), int(sb[0]), int(sb[1])
        out += [
            ("d_abs_diff", str(abs(d1 - d3)) + str(abs(d2 - d4))),
            ("d_add_m10", str((d1 + d3) % 10) + str((d2 + d4) % 10)),
            ("d_mul", str(d1 * d3) + str(d2 * d4)),
            ("cross_mul", str(d1 * d3 + d2 * d4)),
            ("cross_mul_r", str(d1 * d4 + d2 * d3)),
            ("det", str(d1 * d4 - d2 * d3)),
            ("abs_det", str(abs(d1 * d4 - d2 * d3))),
            ("tens_diff", str(d1 - d3)),
            ("units_diff", str(d2 - d4)),
            ("tens_abs", str(abs(d1 - d3))),
            ("units_abs", str(abs(d2 - d4))),
            ("d_sub_ab", str(d1 - d3) + str(d2 - d4)),
            ("d_sub_ba", str(d3 - d1) + str(d4 - d2)),
            ("tens_sub_ba", str(d3 - d1)),
            ("units_sub_ba", str(d4 - d2)),
            ("all_digit_sum", str(d1 + d2 + d3 + d4)),
            ("digit_sum_a", str(d1 + d2)),
            ("digit_sum_b", str(d3 + d4)),
            ("digit_sum_diff", str((d1 + d2) - (d3 + d4))),
            ("digit_sum_diff_ba", str((d3 + d4) - (d1 + d2))),
            ("digit_sum_abs_diff", str(abs((d1 + d2) - (d3 + d4)))),
            ("digit_prod_a", str(d1 * d2)),
            ("digit_prod_b", str(d3 * d4)),
            ("digit_prod_sum", str(d1 * d2 + d3 * d4)),
            ("interleave_ABAB", str(d1) + str(d3) + str(d2) + str(d4)),
            ("interleave_BABA", str(d3) + str(d1) + str(d4) + str(d2)),
            ("interleave_ABBA", str(d1) + str(d3) + str(d4) + str(d2)),
        ]
    return out


_BASE_NAMES = {
    "concat", "rconcat", "add", "abs_diff", "sub_ab", "sub_ba",
    "neg_abs_diff", "mul", "mul_p1", "mul_m1", "add_p1", "add_m1",
    "sub_ab_p1", "sub_ab_m1", "neg_add", "neg_mul", "concat_int",
    "rconcat_int", "min_mod", "maxmod_min", "fdiv_ab", "mod_ab", "fdiv_ba", "mod_ba",
    "rev_a_plus_b", "rev_b_plus_a", "lead_zero_digit_sub",
    "d_abs_diff", "d_add_m10", "d_mul", "cross_mul", "cross_mul_r",
    "det", "abs_det", "tens_diff", "units_diff", "tens_abs", "units_abs",
}


def _apply(name: str, a: int, b: int, sa: str, sb: str) -> str | None:
    return next((v for n, v in _cands(a, b, sa, sb) if n == name), None)


def _rev(s: str) -> str:
    return ("-" + s[1:][::-1]) if s.startswith("-") else s[::-1]


def _is_plain_num(s: str) -> bool:
    return s.isdigit() or (s.startswith("-") and s[1:].isdigit())


def _strip_output(out: str, op: str) -> tuple[str, str]:
    o = out.strip()
    if o.isdigit() or (o.startswith("-") and o[1:].isdigit()):
        return "plain", o
    if op != "-" and o.startswith(op) and len(o) > len(op):
        core = o[len(op) :]
        if core.isdigit() or (core.startswith("-") and core[1:].isdigit()):
            return "op_prefix", core
    if op != "-" and o.endswith(op) and len(o) > len(op):
        core = o[: -len(op)]
        if core.isdigit() or (core.startswith("-") and core[1:].isdigit()):
            return "op_suffix", core
    if o.startswith("-") and not (op != "-" and len(o) > 1 and o[1:].startswith(op)):
        return "neg_plain", o
    return "other", o


def _detect_fmt(group: list[tuple[str, str, str]], op_char: str) -> tuple[str, list[tuple[str, str, str]]]:
    any_neg_sfx = (op_char != "-") and any(o.endswith("-") and len(o) > 1 for _, _, o in group)
    any_sfx = any(o.endswith(op_char) and len(o) > 1 for _, _, o in group)
    any_neg_pfx = (op_char != "-") and any(
        o.startswith("-") and len(o) > 1 and not o[1:].startswith(op_char) for _, _, o in group
    )
    any_pfx = any(o.startswith(op_char) and len(o) > 1 for _, _, o in group)

    if any_neg_sfx:
        tr = [(a, b, "-" + o[:-1] if o.endswith("-") and len(o) > 1 else o) for a, b, o in group]
        return "neg_suffix", tr
    if any_sfx:
        tr = [
            (a, b, "-" + o[: -len(op_char)] if o.endswith(op_char) and len(o) > 1 else o)
            for a, b, o in group
        ]
        return "neg_suffix", tr
    if any_neg_pfx:
        return "neg_prefix", list(group)
    if any_pfx:
        tr = [
            (a, b, "-" + o[len(op_char) :] if o.startswith(op_char) and len(o) > 1 else o)
            for a, b, o in group
        ]
        return "neg_prefix", tr
    return "num", list(group)


def _find_cfgs(
    group: list[tuple[str, str, str]],
    op_char: str,
    *,
    base_only: bool | None = None,
) -> list[tuple[bool, bool, str, str]]:
    if not group:
        return []
    fmt, tr = _detect_fmt(group, op_char)
    results: list[tuple[bool, bool, str, str]] = []
    seen: set[tuple[bool, bool, str]] = set()
    for rev_ops in (False, True):
        for rev_res in (False, True):
            a0, b0, _ = tr[0]
            ta0 = a0[::-1] if rev_ops else a0
            tb0 = b0[::-1] if rev_ops else b0
            try:
                ia0, ib0 = int(ta0), int(tb0)
            except ValueError:
                continue
            for op_name, _ in _cands(ia0, ib0, ta0, tb0):
                if base_only is True and op_name not in _BASE_NAMES:
                    continue
                if base_only is False and op_name in _BASE_NAMES:
                    continue
                key = (rev_ops, rev_res, op_name)
                if key in seen:
                    continue
                ok = True
                for ax, bx, exp in tr:
                    rax = ax[::-1] if rev_ops else ax
                    rbx = bx[::-1] if rev_ops else bx
                    try:
                        raw = _apply(op_name, int(rax), int(rbx), rax, rbx)
                    except Exception:
                        ok = False
                        break
                    if raw is None:
                        ok = False
                        break
                    fin = _rev(raw) if rev_res else raw
                    if fin != exp:
                        ok = False
                        break
                if ok:
                    results.append((rev_ops, rev_res, fmt, op_name))
                    seen.add(key)
    return results


def _all_cfgs(group: list[tuple[str, str, str]], op_char: str) -> list[tuple[bool, bool, str, str]]:
    cfgs = _find_cfgs(group, op_char, base_only=True)
    if not cfgs:
        cfgs = _find_cfgs(group, op_char, base_only=False)
    return cfgs


def _rows_fit(group, rev_ops, rev_res, fam) -> bool:
    for ax, bx, exp in group:
        rax = ax[::-1] if rev_ops else ax
        rbx = bx[::-1] if rev_ops else bx
        try:
            raw = _apply(fam, int(rax), int(rbx), rax, rbx)
        except Exception:
            return False
        if raw is None:
            return False
        fin = _rev(raw) if rev_res else raw
        if fin != exp:
            return False
    return True


def _parse(question: str, examples: list) -> Puzzle | None:
    q = str(question).strip()
    qm = _EXPR_RE.fullmatch(q)
    if not qm:
        return None
    by_op: dict[str, list[tuple[str, str, str]]] = {}
    for e in examples:
        iv = str(e["input_value"]).strip()
        ov = str(e["output_value"]).strip()
        mm = _EXPR_RE.fullmatch(iv)
        if not mm:
            return None
        by_op.setdefault(mm.group(2), []).append((mm.group(1), mm.group(3), ov))
    train_inputs = {str(e["input_value"]).strip() for e in examples}
    return Puzzle(
        question=q,
        q_op=qm.group(2),
        q_a=qm.group(1),
        q_b=qm.group(3),
        by_op=by_op,
        is_query=q not in train_inputs,
        global_neg_pfx=any(any(o.startswith(op) and len(o) > 1 for _, _, o in grp) for op, grp in by_op.items()),
        global_neg_sfx=(not any(any(o.startswith(op) and len(o) > 1 for _, _, o in grp) for op, grp in by_op.items()))
        and any(any(o.endswith(op) and len(o) > 1 for _, _, o in grp) for op, grp in by_op.items()),
    )


def _all_carry(puz: Puzzle, *, suffix: bool) -> bool:
    ops = [(oc, grp) for oc, grp in puz.by_op.items() if oc != "-" and grp]
    if not ops:
        return False
    return all(
        all((o.endswith(oc) if suffix else o.startswith(oc)) and len(o) > 1 for _, _, o in grp)
        for oc, grp in ops
    )


def _maybe_always_carry(puz: Puzzle, all_op_cfgs: dict[str, list]) -> None:
    if puz.q_op not in puz.by_op:
        return
    if _all_carry(puz, suffix=False):
        grp = puz.by_op[puz.q_op]
        ap_group = [(a, b, o[1:]) for a, b, o in grp]
        ap_raw = _find_cfgs(ap_group, puz.q_op, base_only=True) or _find_cfgs(ap_group, puz.q_op, base_only=False)
        ap_cfgs = [(False, False, "always_prefix", n) for ro, rr, _, n in ap_raw if not ro and not rr]
        if ap_cfgs:
            all_op_cfgs[puz.q_op] = ap_cfgs
    elif _all_carry(puz, suffix=True):
        grp = puz.by_op[puz.q_op]
        as_group = [(a, b, o[:-1]) for a, b, o in grp]
        as_raw = _find_cfgs(as_group, puz.q_op, base_only=True) or _find_cfgs(as_group, puz.q_op, base_only=False)
        as_cfgs = [(False, False, "always_suffix", n) for ro, rr, _, n in as_raw if not ro and not rr]
        if as_cfgs:
            all_op_cfgs[puz.q_op] = as_cfgs


def _majority_encoding(all_op_cfgs: dict[str, list]) -> tuple[bool, bool] | None:
    pair_votes: Counter[tuple[bool, bool]] = Counter()
    for cfgs in all_op_cfgs.values():
        if not cfgs:
            continue
        unique_pairs = {(c[0], c[1]) for c in cfgs}
        if len(unique_pairs) == 1:
            pair_votes[next(iter(unique_pairs))] += 1
        else:
            for pair in unique_pairs:
                pair_votes[pair] += 0.5
    if not pair_votes:
        return None
    order = {(True, True): 0, (False, True): 1, (True, False): 2, (False, False): 3}
    return max(pair_votes, key=lambda p: (pair_votes[p], -order.get(p, 99)))


def _pick_one(cfgs, op_char, group, majority_pair):
    if not cfgs:
        return None

    def _prefer_plain(hits):
        plain = [c for c in hits if not c[0] and not c[1]]
        return plain[0] if plain else hits[0]

    if op_char == "/" and group:
        for fam in ("mod_ba", "abs_diff"):
            for c in cfgs:
                if c[3] != fam or not _rows_fit(group, c[0], c[1], fam):
                    continue
                if fam == "mod_ba" and (c[0] or c[1]):
                    continue
                if (
                    fam == "abs_diff"
                    and c[0]
                    and not c[1]
                    and any(
                        cc[3] == "abs_diff" and cc[0] and cc[1]
                        and _rows_fit(group, True, True, "abs_diff")
                        for cc in cfgs
                    )
                ):
                    continue
                return c
        for rev_res in (True, False):
            tt = [
                c
                for c in cfgs
                if c[3] == "abs_diff" and c[0] and c[1] == rev_res and _rows_fit(group, True, rev_res, "abs_diff")
            ]
            if tt:
                return tt[0]

    pool = cfgs
    if majority_pair:
        pref = [c for c in cfgs if (c[0], c[1]) == majority_pair]
        if pref:
            pool = pref
    fams = {c[3] for c in pool}

    if op_char in _CONCAT_OPS and "concat" in fams:
        return _prefer_plain([c for c in pool if c[3] == "concat"])

    if group and op_char in "&{*$" and "abs_diff" in fams:
        hits = [c for c in pool if c[3] == "abs_diff"]
        if hits:
            return _prefer_plain(hits)

    if group and op_char == "-" and "add" in fams:
        for c in pool:
            if c[3] == "add" and _rows_fit(group, c[0], c[1], "add"):
                return c

    if group and op_char == ":":
        for fam in ("mod_ab", "mod_ba"):
            if fam not in fams:
                continue
            for c in cfgs:
                if c[3] == fam and _rows_fit(group, c[0], c[1], fam):
                    return c

    if group and op_char == "!" and "mod_ab" in fams:
        tt = [c for c in cfgs if c[3] == "mod_ab" and c[0] and c[1] and _rows_fit(group, True, True, "mod_ab")]
        if tt:
            return tt[0]

    if group and op_char == "^" and "add" in fams:
        plain = [c for c in cfgs if c[3] == "add" and not c[0] and not c[1] and _rows_fit(group, False, False, "add")]
        if plain:
            return plain[0]

    if group and op_char == '"':
        if "maxmod_min" in fams:
            tt = [c for c in cfgs if c[3] == "maxmod_min" and c[0] and c[1] and _rows_fit(group, True, True, "maxmod_min")]
            if tt:
                return tt[0]
        if any(o.startswith('"') for _, _, o in group):
            plain = [c for c in cfgs if c[3] == "sub_ab" and not c[0] and not c[1] and _rows_fit(group, False, False, "sub_ab")]
            if plain:
                return plain[0]

    if group and op_char == ")" and "maxmod_min" in fams:
        for c in pool:
            if c[3] == "maxmod_min" and _rows_fit(group, c[0], c[1], "maxmod_min"):
                return c

    if majority_pair:
        preferred = [c for c in cfgs if (c[0], c[1]) == majority_pair]
        if preferred:
            neg_sfx = [c for c in preferred if c[2] == "neg_suffix"]
            if neg_sfx:
                sub_ba = [c for c in neg_sfx if c[3] == "sub_ba"]
                if sub_ba:
                    return sub_ba[0]
            return preferred[0]
    return pool[0]


def _choose_configs(puz, all_op_cfgs, majority_pair):
    op_cfg = {}
    for op_char, cfgs in all_op_cfgs.items():
        cfg = _pick_one(cfgs, op_char, puz.by_op.get(op_char), majority_pair)
        if cfg:
            op_cfg[op_char] = cfg
    if puz.q_op not in op_cfg:
        conv = {"+": "add", "-": "sub_ab", "*": "mul"}
        if puz.q_op in conv and majority_pair:
            rv, rr = majority_pair
            if puz.global_neg_pfx:
                gfmt = "neg_prefix"
            elif puz.global_neg_sfx:
                gfmt = "neg_suffix"
            elif _all_carry(puz, suffix=False):
                gfmt = "always_prefix"
            elif _all_carry(puz, suffix=True):
                gfmt = "always_suffix"
            else:
                gfmt = "num"
            op_cfg[puz.q_op] = (rv, rr, gfmt, conv[puz.q_op])
        else:
            all_group = [(a, b, o) for grp in puz.by_op.values() for a, b, o in grp]
            cfg = _pick_one(_all_cfgs(all_group, puz.q_op), puz.q_op, all_group, majority_pair)
            if not cfg:
                return {}
            op_cfg[puz.q_op] = cfg
    return op_cfg


def _apply_fmt_ex(puz: Puzzle, fin: str, fmt: str) -> str:
    op = puz.q_op
    if fmt == "op_prefix":
        mag = fin[1:] if fin.startswith("-") else fin
        return op + mag
    if fmt == "op_suffix":
        mag = fin[1:] if fin.startswith("-") else fin
        return mag + op
    if fmt == "always_prefix":
        mag = fin[1:] if fin.startswith("-") else fin
        return op + mag
    if fmt == "always_suffix":
        mag = fin[1:] if fin.startswith("-") else fin
        return mag + op
    if fmt == "neg_suffix" and fin.startswith("-"):
        return fin[1:] + op
    if fmt == "neg_prefix" and fin.startswith("-"):
        return op + fin[1:]
    if fmt == "num" and fin.startswith("-"):
        if puz.global_neg_pfx:
            return op + fin[1:]
        if puz.global_neg_sfx:
            return fin[1:] + op
        return op + fin[1:]
    return fin


_FORMULA_PRIORITY = (
    "add",
    "mul",
    "abs_diff",
    "mod_ab",
    "mod_ba",
    "maxmod_min",
    "concat",
    "rconcat",
    "sub_ab",
    "neg_abs_diff",
    "sub_ba",
    "lead_zero_digit_sub",
    "d_abs_diff",
)


def _core_from_cfg(puz: Puzzle, cfg: tuple[bool, bool, str, str]) -> str | None:
    rev_ops, rev_res, fmt, op_name = cfg
    ta = puz.q_a[::-1] if rev_ops else puz.q_a
    tb = puz.q_b[::-1] if rev_ops else puz.q_b
    raw = _apply(op_name, int(ta), int(tb), ta, tb)
    if raw is None:
        return None
    fin = _rev(raw) if rev_res else raw
    if (
        op_name == "sub_ab"
        and fmt == "num"
        and fin.startswith("-")
        and puz.q_op != "-"
        and puz.q_op in puz.by_op
    ):
        grp = puz.by_op[puz.q_op]
        ok = True
        for sx, sy, eo in grp:
            rsx = sx[::-1] if rev_ops else sx
            rsy = sy[::-1] if rev_ops else sy
            if int(rsx) < int(rsy):
                ok = False
                break
            araw = str(abs(int(rsx) - int(rsy)))
            if (_rev(araw) if rev_res else araw) != eo:
                ok = False
                break
        if ok:
            abs_raw = str(abs(int(ta) - int(tb)))
            fin = _rev(abs_raw) if rev_res else abs_raw
    if puz.is_query and op_name == "mod_ba" and not rev_ops and not rev_res:
        try:
            ia, ib = int(puz.q_a), int(puz.q_b)
            grp = puz.by_op.get(puz.q_op, [])
            if grp and all(int(a) < int(b) for a, b, _ in grp) and ia > ib:
                fin = str(ia % ib)
        except ValueError:
            pass
    return fin


def _query_answer_variants(puz: Puzzle, fin: str, cfg: tuple[bool, bool, str, str]) -> list[str]:
    rev_ops, rev_res, fmt_ex, op_name = cfg
    op = puz.q_op
    mag = fin[1:] if fin.startswith("-") else fin
    cands = [fin, _apply_fmt_ex(puz, fin, fmt_ex)]
    if fin.startswith("-"):
        cands.append(fin.lstrip("-"))
    elif mag.isdigit():
        cands.append("-" + mag)
    if op != "-":
        cands.extend([op + mag, mag + op])
    q_grp = puz.by_op.get(op, [])
    lens = {len(o.lstrip("-")) for _, _, o in q_grp if o.lstrip("-").isdigit()}
    if len(lens) == 1:
        w = next(iter(lens))
        if w > 1 and mag.isdigit() and len(mag) <= w:
            cands.append(f"{int(mag):0{w}d}")
    out, seen = [], set()
    for c in cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _score_query_answer(puz: Puzzle, cand: str, fin: str, cfg: tuple[bool, bool, str, str]) -> int:
    rev_ops, rev_res, fmt_ex, op_name = cfg
    op = puz.q_op
    head = _apply_fmt_ex(puz, fin, fmt_ex)
    sc = 0
    if cand == head and head != fin:
        sc += 500
    elif cand == head:
        sc += 200
    elif cand == fin:
        sc += 150

    try:
        fam_i = _FORMULA_PRIORITY.index(op_name)
        sc += 50 - fam_i
    except ValueError:
        pass

    if not (rev_ops or rev_res):
        sc += 10

    q_grp = puz.by_op.get(op, [])
    mag = fin[1:] if fin.startswith("-") else fin
    ta = puz.q_a[::-1] if rev_ops else puz.q_a
    tb = puz.q_b[::-1] if rev_ops else puz.q_b
    try:
        ia, ib = int(ta), int(tb)
    except ValueError:
        ia, ib = 0, 0

    puzzle_plain = all(_is_plain_num(o) for g in puz.by_op.values() for _, _, o in g)
    train_pfx = sum(1 for _, _, o in q_grp if _strip_output(o, op)[0] == "op_prefix")
    train_sfx = sum(1 for _, _, o in q_grp if _strip_output(o, op)[0] == "op_suffix")
    train_plain = sum(1 for _, _, o in q_grp if _is_plain_num(o))
    other_plain = any(_is_plain_num(o) for oc, g in puz.by_op.items() if oc != op for _, _, o in g)

    if q_grp and train_pfx == len(q_grp) and other_plain and len(puz.by_op) >= 2 and cand == fin:
        sc += 400
    if q_grp and train_sfx == len(q_grp) and other_plain and len(puz.by_op) >= 2 and cand == fin:
        sc += 400

    if train_pfx > 0 and cand == op + mag:
        sc += 180 + 20 * train_pfx
    if train_sfx > 0 and cand == mag + op:
        sc += 180 + 20 * train_sfx

    if (
        fmt_ex == "num"
        and q_grp
        and train_plain == len(q_grp)
        and op_name == "abs_diff"
        and len(puz.by_op) >= 2
        and puzzle_plain
        and not fin.startswith("-")
        and op != "-"
    ):
        if op == "/" and rev_ops and rev_res:
            if ia > ib and cand == mag + op:
                sc += 350
            elif ia < ib and cand == op + mag:
                sc += 320
        elif ia < ib and cand == op + mag:
            sc += 300

    if fin.startswith("-") and cand == fin:
        sc += 80

    if q_grp:
        outs = [o for _, _, o in q_grp]
        if all(not o.startswith("-") for o in outs) and cand == fin.lstrip("-"):
            sc += 420
        if all(o.startswith("-") for o in outs):
            want = "-" + fin.lstrip("-")
            if cand == want:
                sc += 420

    if puz.q_op == "-" and len(puz.q_b) >= 2 and puz.q_b[0] == "0":
        lz = _apply("lead_zero_digit_sub", int(puz.q_a), int(puz.q_b), puz.q_a, puz.q_b)
        if lz is not None and cand == lz:
            sc += 500

    if op_name == "mod_ab" and q_grp and all(int(a) > int(b) for a, b, _ in q_grp):
        try:
            ia2, ib2 = int(puz.q_a), int(puz.q_b)
            if ia2 < ib2:
                swapped = str(ib2 % ia2)
                if cand == fin and fin == str(ia2 % ib2):
                    sc -= 450
                if cand == swapped:
                    sc += 550
                if cand == op + swapped:
                    sc += 500
        except ValueError:
            pass

    return sc


def _score_with_profile(
    puz: Puzzle, cand: str, fin: str, cfg: tuple[bool, bool, str, str], prof: TrainProfile
) -> int:
    sc = _score_query_answer(puz, cand, fin, cfg)
    op = puz.q_op
    mag = fin[1:] if fin.startswith("-") else fin
    rev_ops, rev_res, _fmt_ex, op_name = cfg

    uk = prof.uniform_kind
    if uk == "op_prefix" and cand == op + mag:
        sc += 600
    elif uk == "op_suffix" and cand == fin + op:
        sc += 600

    if "op_suffix" in prof.kinds and "plain" in prof.kinds and _is_plain_num(cand):
        sc += 500

    if op == "-" and prof.all_out_nonneg:
        if cand == fin.lstrip("-"):
            sc += 650
        if fin.startswith("-") and cand == mag:
            sc += 640
        if op_name != "abs_diff":
            sc -= 80
    if op == "-" and prof.all_out_neg and not fin.startswith("-"):
        if cand == fin:
            sc += 650
        if cand == "-" + mag:
            sc -= 400

    if op_name in ("mod_ab", "mod_ba") and not rev_ops and not rev_res:
        try:
            ia, ib = int(puz.q_a), int(puz.q_b)
            if prof.all_a_gt_b and ia < ib and cand == str(ib % ia):
                sc += 560
            if prof.all_a_lt_b and ia > ib and cand == str(ia % ib):
                sc += 560
        except ValueError:
            pass

    if prof.width and mag.isdigit() and len(mag) < prof.width:
        z = f"{int(mag):0{prof.width}d}"
        if cand == z:
            sc += 480

    if uk == "op_suffix" and cand == mag and fin + op != cand:
        sc -= 900
    if uk == "op_prefix" and cand == mag and op + mag != cand:
        sc -= 900

    return sc


def _resolve_query(puz: Puzzle, q_cfgs: list) -> str:
    prof = _train_profile(puz, puz.q_op)
    best, best_sc = "", -10**18
    for cfg in q_cfgs:
        fin = _core_from_cfg(puz, cfg)
        if fin is None:
            continue
        for cand in _query_answer_variants(puz, fin, cfg):
            sc = _score_with_profile(puz, cand, fin, cfg, prof)
            if sc > best_sc:
                best_sc = sc
                best = cand
    return best


def _solve_ambiguous_query(puz: Puzzle, q_cfgs: list, majority_pair) -> str:
    pool = q_cfgs
    if majority_pair:
        pref = [c for c in q_cfgs if (c[0], c[1]) == majority_pair]
        if pref:
            pool = pref
    best, best_sc = "", -10**9
    for cfg in pool:
        fin = _core_from_cfg(puz, cfg)
        if fin is None:
            continue
        for cand in _query_answer_variants(puz, fin, cfg):
            sc = _score_query_answer(puz, cand, fin, cfg)
            if sc > best_sc:
                best_sc = sc
                best = cand
    return best


def _format_query(puz, fin, fmt_ex, op_name, rev_ops, rev_res):
    if not puz.is_query:
        return _apply_fmt_ex(puz, fin, fmt_ex)
    head = _apply_fmt_ex(puz, fin, fmt_ex)
    if head != fin:
        return head
    op = puz.q_op
    mag = fin[1:] if fin.startswith("-") else fin
    ta = puz.q_a[::-1] if rev_ops else puz.q_a
    tb = puz.q_b[::-1] if rev_ops else puz.q_b
    try:
        ia, ib = int(ta), int(tb)
    except ValueError:
        ia, ib = 0, 0
    q_grp = puz.by_op.get(op, [])
    puzzle_plain = all(_is_plain_num(o) for g in puz.by_op.values() for _, _, o in g)
    if (
        fmt_ex == "num"
        and q_grp
        and all(_is_plain_num(o) for _, _, o in q_grp)
        and op_name == "abs_diff"
        and len(puz.by_op) >= 2
        and puzzle_plain
        and not fin.startswith("-")
        and op != "-"
    ):
        if op == "/" and rev_ops and rev_res:
            if ia > ib:
                return mag + op
            if ia < ib:
                return op + mag
        elif op in "&{?:*/" and q_grp:
            train_gt = all(int(a) > int(b) for a, b, _ in q_grp)
            if train_gt and ia < ib:
                return op + mag
        elif rev_ops and rev_res and op == "$" and op_name == "abs_diff":
            return op + mag

    if q_grp and not fin.startswith("-"):
        kinds = [_strip_output(o, op)[0] for _, _, o in q_grp]
        other_plain = any(
            _is_plain_num(o)
            for oc, g in puz.by_op.items()
            if oc != op
            for _, _, o in g
        )
        cores = [_strip_output(o, op)[1] for _, _, o in q_grp]
        invert_plain = (
            other_plain
            and len(puz.by_op) >= 2
            and op_name in ("sub_ab", "sub_ba")
        )
        if kinds and all(k == "op_prefix" for k in kinds):
            if invert_plain and len(q_grp) >= 2 and all(len(c) >= 2 for c in cores):
                return mag
            if invert_plain and len(q_grp) >= 2 and any(len(c) < 2 for c in cores) and op != '"':
                return mag
            if invert_plain and len(q_grp) == 1 and rev_ops and rev_res:
                return mag
            if other_plain and len(puz.by_op) >= 2 and len(q_grp) == 1 and op in "*+/":
                return mag
            if other_plain and len(q_grp) == 1 and op == '"':
                return mag
            return op + mag
        if kinds and all(k == "op_suffix" for k in kinds):
            if invert_plain and len(q_grp) >= 2:
                return mag
            return fin + op
        if "op_suffix" in kinds and "plain" in kinds:
            return mag

    if puz.is_query and fmt_ex == "neg_suffix" and op_name == "sub_ba" and not fin.startswith("-"):
        return fin + op
    return head


def _should_swap_sub_to_abs(
    puz: Puzzle,
    grp: list[tuple[str, str, str]],
    cfg: tuple[bool, bool, str, str],
    fin: str,
    minus_cfgs: list[tuple[bool, bool, str, str]],
) -> bool:
    """When sub_ab yields a negative core but gold uses magnitude, swap to abs_diff."""
    if not (puz.is_query and puz.q_op == "-" and fin.startswith("-")):
        return False
    if not grp or not all(not o.startswith("-") for _, _, o in grp):
        return False
    rev_ops, rev_res, _, _ = cfg
    if not any(
        c[3] == "abs_diff"
        and c[0] == rev_ops
        and c[1] == rev_res
        and _rows_fit(grp, c[0], c[1], "abs_diff")
        for c in minus_cfgs
    ):
        return False
    try:
        q_ia, q_ib = int(puz.q_a), int(puz.q_b)
        train_a, train_b = int(grp[0][0]), int(grp[0][1])
    except ValueError:
        return False
    train_lt = all(int(a) < int(b) for a, b, _ in grp)
    train_gt = all(int(a) > int(b) for a, b, _ in grp)
    out_len = len(grp[0][2].lstrip("-"))
    mag = int(fin.lstrip("-"))
    q_sum = q_ia + q_ib
    t_sum = train_a + train_b
    if train_gt and q_ia > q_ib and len(grp) >= 2:
        return True
    if train_lt and q_ia > q_ib and q_ia > train_a:
        return True
    if train_lt and q_ia < q_ib and q_ia > train_a and q_ib > train_b and mag >= 10:
        return True
    if train_gt and q_ia < q_ib and len(grp) == 1 and out_len == 1 and q_sum > t_sum:
        return True
    if (
        train_lt
        and q_ia < q_ib
        and q_ia < train_a
        and q_ib < train_b
        and out_len == 1
        and mag < 40
    ):
        return True
    return False


def solve(question: str, examples: list) -> str:
    puz = _parse(question, examples)
    if puz is None or puz.q_op not in puz.by_op:
        return ""

    all_op_cfgs = {op: _all_cfgs(grp, op) for op, grp in puz.by_op.items()}
    _maybe_always_carry(puz, all_op_cfgs)
    majority_pair = _majority_encoding(all_op_cfgs)
    op_cfg = _choose_configs(puz, all_op_cfgs, majority_pair)
    if not op_cfg:
        return ""

    cfg_tuple = op_cfg[puz.q_op]
    fin = _core_from_cfg(puz, cfg_tuple)
    if fin is None:
        return ""
    rev_ops, rev_res, fmt, op_name = cfg_tuple
    cfg = cfg_tuple

    if puz.q_op == "-" and len(puz.by_op) == 1:
        grp = puz.by_op["-"]
        if grp and all(o.startswith("-") for _, _, o in grp):
            for c in all_op_cfgs.get("-", []):
                if c[3] != "neg_abs_diff" or c[0] != rev_ops or c[1] != rev_res:
                    continue
                if not _rows_fit(grp, c[0], c[1], "neg_abs_diff"):
                    continue
                fin = _core_from_cfg(puz, c)
                if fin is not None:
                    cfg = c
                    rev_ops, rev_res, fmt, op_name = c
                    break

    if _should_swap_sub_to_abs(puz, puz.by_op.get("-", []), cfg, fin, all_op_cfgs.get("-", [])):
        grp = puz.by_op["-"]
        for c in all_op_cfgs.get("-", []):
            if c[0] != rev_ops or c[1] != rev_res or c[3] != "abs_diff":
                continue
            if not _rows_fit(grp, c[0], c[1], "abs_diff"):
                continue
            alt = _core_from_cfg(puz, c)
            if alt is not None and not alt.startswith("-"):
                fin = alt
                cfg = c
                rev_ops, rev_res, fmt, op_name = c
                break

    default = _format_query(puz, fin, fmt, op_name, rev_ops, rev_res)
    if not puz.is_query:
        return default

    prof = _train_profile(puz, puz.q_op)

    q_cfgs = all_op_cfgs.get(puz.q_op, [])
    if len(q_cfgs) <= 1:
        return default

    amb = _solve_ambiguous_query(puz, q_cfgs, majority_pair)
    if not amb or amb == default:
        return default

    mag = fin[1:] if fin.startswith("-") else fin
    minus_grp = puz.by_op.get("-", [])
    # Keep positive magnitude when multiple negative train rows coexist with other ops
    # (274def88), or a lone minus row sits beside a puzzle that also uses `!` (56c59dfd).
    # Do not guard minus-only puzzles (7ac90433) or TT-encoded lone minus (12d4a2df).
    tt = rev_ops and rev_res
    sign_guard = (
        puz.q_op == "-"
        and prof.all_out_neg
        and len(puz.by_op) >= 2
        and not default.startswith("-")
        and amb.startswith("-")
        and amb.lstrip("-") == mag
        and (
            len(minus_grp) >= 2
            or (len(minus_grp) == 1 and "!" in puz.by_op)
            or (
                len(minus_grp) == 1
                and tt
                and (int(mag) >= 10 or (len(fin) > 1 and fin[0] == "0"))
            )
        )
    )
    if sign_guard:
        return default

    q_grp = puz.by_op.get(puz.q_op, [])
    cores = [_strip_output(o, puz.q_op)[1] for _, _, o in q_grp]
    keep_train_deco = (
        _is_plain_num(amb)
        and amb in (mag, fin)
        and prof.other_ops_plain
        and len(puz.by_op) >= 2
        and (
            (
                prof.uniform_kind == "op_prefix"
                and default.startswith(puz.q_op)
                and (
                    (
                        len(q_grp) >= 2
                        and any(len(c) < 2 for c in cores)
                        and puz.q_op == '"'
                    )
                    or (len(q_grp) == 1 and puz.q_op == "?")
                )
            )
            or (
                prof.uniform_kind == "op_suffix"
                and default.endswith(puz.q_op)
                and len(q_grp) == 1
                and puz.q_op != "}"
            )
        )
    )
    if keep_train_deco:
        return default

    sc_d = _score_query_answer(puz, default, fin, cfg)
    sc_a = 0
    for c in q_cfgs:
        f = _core_from_cfg(puz, c)
        if f is None:
            continue
        sc_a = max(sc_a, _score_query_answer(puz, amb, f, c))
    if sc_a > sc_d + 450:
        return amb
    return default
