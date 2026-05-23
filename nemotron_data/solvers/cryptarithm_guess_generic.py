"""
Generic runtime solver for the cryptarithm_guess category.

Pipeline (examples-only, no hardcoded answers, no gold):

  1. DETECT  -- parse 5-char inputs; operator at index 2.
  2. CRACK   -- backtracking search for a symbol->digit bijection with
                per-op (rL, rR, rO, op_name) configs that satisfy all
                examples. Examples-asap variable ordering with aggressive
                per-example pruning.
  3. PREDICT -- for each surviving (mapping, op_cfgs), enumerate the 11
                query semantics x 4 transforms, decode the question,
                compute, re-encode to cipher symbols, and vote.
  4. ENCODE  -- inverse cipher; skip any candidate that needs a digit
                with no symbol in the inverse map.

Hard rules followed: no hardcoded answers, no peeking at gold, examples +
question only. The mapping and op_cfgs are DERIVED from the examples at
runtime; they are not embedded as file constants.
"""
from __future__ import annotations

import itertools
import signal
import time
from collections import Counter, defaultdict


# ---- Op set + transforms ---------------------------------------------------

_OPS = {
    "add":      lambda a, b: a + b,
    "sub":      lambda a, b: a - b,
    "rev_sub":  lambda a, b: b - a,
    "abs_diff": lambda a, b: abs(a - b),
    "mul":      lambda a, b: a * b,
    "add+1":    lambda a, b: a + b + 1,
    "add-1":    lambda a, b: a + b - 1,
    "sub+1":    lambda a, b: a - b + 1,
    "sub-1":    lambda a, b: a - b - 1,
    "mul+1":    lambda a, b: a * b + 1,
    "mul-1":    lambda a, b: a * b - 1,
}
_OP_NAMES = list(_OPS.keys())

# CRACK cfg space: 8 (rL, rR, rO) x 11 ops = 88.
_REV_CFGS_FULL = list(itertools.product([False, True], repeat=3))
_ALL_CFGS = [(rL, rR, rO, name)
             for (rL, rR, rO) in _REV_CFGS_FULL
             for name in _OP_NAMES]

# PREDICT transforms -- (rev_ops_both, rev_res, drop_lz).
# Tiebreak rank: raw > drop_lz > rev_res > rev_both.
_PREDICT_TRANSFORMS = [
    ("raw",      (False, False, False)),
    ("drop_lz",  (False, False, True)),
    ("rev_res",  (False, True,  False)),
    ("rev_both", (True,  True,  False)),
]
_TIEBREAK_RANK = {name: i for i, (name, _tr) in enumerate(_PREDICT_TRANSFORMS)}


# ---- Timeout helpers ------------------------------------------------------

class _Timeout(Exception):
    pass


def _set_alarm(seconds: float):
    def _handler(signum, frame):
        raise _Timeout()
    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, float(seconds)))
    return old


def _clear_alarm(old):
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, old)


# ---- CRACK: backtracking bijection finder ---------------------------------

def _decode_example_under_cfg(ex_in, ex_out, mapping, rL, rR, rO, op_fn):
    s0, s1, _op, s3, s4 = ex_in
    d0 = mapping[s0]; d1 = mapping[s1]
    d3 = mapping[s3]; d4 = mapping[s4]
    L = (d1 * 10 + d0) if rL else (d0 * 10 + d1)
    R = (d4 * 10 + d3) if rR else (d3 * 10 + d4)
    try:
        val = op_fn(L, R)
    except Exception:
        return False
    if val is None or val < 0:
        return False
    s = str(val)
    if rO:
        s = s[::-1]
    if len(s) != len(ex_out):
        return False
    for c, ch in zip(ex_out, s):
        if mapping.get(c) != int(ch):
            return False
    return True


def _crack(examples, time_budget=5.0, max_solutions=3):
    """Find symbol->digit bijection(s) consistent with all examples.

    Returns (mapping, op_cfgs) | ('ambiguous', list[(mapping, op_cfgs)]) | None.
    op_cfgs is dict op_sym -> list[(rL, rR, rO, op_name)] (surviving alts).
    """
    t_start = time.time()

    parsed = []
    by_op = defaultdict(list)
    op_symbols = set()
    for e in examples:
        ex_in = str(e["input_value"])
        ex_out = str(e["output_value"])
        if len(ex_in) != 5:
            continue
        op_sym = ex_in[2]
        op_symbols.add(op_sym)
        used = set(ex_in[0:2] + ex_in[3:5] + ex_out)
        parsed.append((ex_in, ex_out, op_sym, used))
        by_op[op_sym].append(len(parsed) - 1)

    if not parsed:
        return None

    all_vars = set()
    for _ei, _eo, _op, used in parsed:
        all_vars |= (used - op_symbols)
    freq = Counter()
    for ex_in, ex_out, _op, _u in parsed:
        for c in ex_in[0:2] + ex_in[3:5] + ex_out:
            if c not in op_symbols:
                freq[c] += 1

    # Greedy variable order: pick example with smallest unplaced var count
    # so an example becomes ready ASAP (enabling early cfg pruning).
    var_order: list[str] = []
    placed: set[str] = set()
    remaining = list(range(len(parsed)))
    while remaining:
        def _unplaced(i):
            return parsed[i][3] - op_symbols - placed
        remaining.sort(key=lambda i: (len(_unplaced(i)),
                                      -sum(freq[c] for c in _unplaced(i))))
        pick = remaining.pop(0)
        new_vars = _unplaced(pick)
        for c in sorted(new_vars, key=lambda c: -freq[c]):
            if c not in placed:
                var_order.append(c)
                placed.add(c)
    for c in all_vars - placed:
        var_order.append(c)
        placed.add(c)

    n_vars = len(var_order)
    if n_vars == 0 or n_vars > 10:
        return None
    var_index = {s: i for i, s in enumerate(var_order)}

    ex_ready_at = []
    for ex_in, ex_out, _op, used in parsed:
        if not used.issubset(set(var_order)):
            ex_ready_at.append(None)
        else:
            ex_ready_at.append(max(var_index[c] for c in used))
    ready_buckets = defaultdict(list)
    for i, r in enumerate(ex_ready_at):
        if r is not None:
            ready_buckets[r].append(i)

    op_live = {op: set(_ALL_CFGS) for op in op_symbols}
    solutions = []
    timed_out = [False]
    found_enough = [False]

    def backtrack(idx, mapping, used_digits, op_live):
        if time.time() - t_start > time_budget:
            timed_out[0] = True
            return
        if len(solutions) >= max_solutions:
            found_enough[0] = True
            return

        if idx == n_vars:
            snap = {op: list(cfgs) for op, cfgs in op_live.items()}
            solutions.append((dict(mapping), snap))
            return

        sym = var_order[idx]
        ready = ready_buckets.get(idx, [])
        for d in range(10):
            if d in used_digits:
                continue
            mapping[sym] = d
            used_digits.add(d)
            saved = {}
            ok = True
            for ex_i in ready:
                ex_in, ex_out, op_sym, _u = parsed[ex_i]
                if op_sym not in saved:
                    saved[op_sym] = set(op_live[op_sym])
                survivors = set()
                for cfg in op_live[op_sym]:
                    rL, rR, rO, name = cfg
                    if _decode_example_under_cfg(ex_in, ex_out, mapping,
                                                  rL, rR, rO, _OPS[name]):
                        survivors.add(cfg)
                op_live[op_sym] = survivors
                if not survivors:
                    ok = False
                    break
            if ok:
                backtrack(idx + 1, mapping, used_digits, op_live)
            for op_sym, prev in saved.items():
                op_live[op_sym] = prev
            del mapping[sym]
            used_digits.remove(d)
            if timed_out[0] or found_enough[0]:
                return

    try:
        backtrack(0, {}, set(), op_live)
    except _Timeout:
        timed_out[0] = True

    if not solutions:
        return None
    if len(solutions) == 1:
        return solutions[0]
    return ("ambiguous", solutions)


# ---- PREDICT --------------------------------------------------------------

def _enc(v, inv, rev_res, drop_lz, length):
    """Encode int v >= 0 to cipher string."""
    s = str(v)
    if drop_lz:
        s = s.lstrip("0") or "0"
    else:
        if length is None or len(s) > length:
            return None
        s = s.zfill(length)
    if rev_res:
        s = s[::-1]
    try:
        return "".join(inv[int(d)] for d in s)
    except KeyError:
        return None


def _enc_signed(abs_v, inv, rev_res, drop_lz, body_len, sign_char):
    """Encode -|abs_v| as sign_char + body of length body_len (or natural
    length if drop_lz)."""
    s = str(abs_v)
    if drop_lz:
        body = s
    else:
        if body_len is None or len(s) > body_len:
            return None
        body = s.zfill(body_len)
    if rev_res:
        body = body[::-1]
    try:
        return sign_char + "".join(inv[int(d)] for d in body)
    except KeyError:
        return None


def _predict_one(question, mapping, op_cfgs, examples, has_sign):
    """Generate prediction candidates from a single (mapping, op_cfgs).

    Returns list of (prediction, tiebreak_rank, weight).
    """
    q_lv = question[0:2]
    q_op = question[2]
    q_rv = question[3:5]
    inv = {v: k for k, v in mapping.items()}

    try:
        d_lv0 = mapping[q_lv[0]]; d_lv1 = mapping[q_lv[1]]
        d_rv0 = mapping[q_rv[0]]; d_rv1 = mapping[q_rv[1]]
    except KeyError:
        return []

    # Output length candidates.
    q_op_lens = []
    all_lens = []
    for e in examples:
        iv = str(e["input_value"])
        ov = str(e["output_value"])
        if len(iv) != 5:
            continue
        all_lens.append(len(ov))
        if iv[2] == q_op:
            q_op_lens.append(len(ov))
    candidate_lengths = sorted(set(q_op_lens)) if q_op_lens else sorted(set(all_lens))
    if not candidate_lengths:
        candidate_lengths = [2, 3]

    # Common transforms across example op_cfgs.
    ex_transforms_per_op: list[set] = []
    ex_op_names_per_op: list[set] = []
    for ch, cfgs in op_cfgs.items():
        ex_transforms_per_op.append({(rL, rR, rO) for rL, rR, rO, _n in cfgs})
        ex_op_names_per_op.append({n for _rL, _rR, _rO, n in cfgs})
    if ex_transforms_per_op:
        common_transforms = set.intersection(*ex_transforms_per_op)
    else:
        common_transforms = set()

    # Choose which predict transforms to try and their weights.
    crack_eq = {
        "raw":      (False, False, False),
        "drop_lz":  (False, False, False),
        "rev_res":  (False, False, True),
        "rev_both": (True,  True,  False),
    }
    transforms_to_try = []
    for n, tr in _PREDICT_TRANSFORMS:
        w = 3 if (common_transforms and crack_eq[n] in common_transforms) else 1
        transforms_to_try.append((n, tr, w))

    # Symbol-family weighting.
    sym_family = {
        "+": ("add",),
        "-": ("sub", "rev_sub", "abs_diff"),
        "*": ("mul",),
    }
    family_prefs = sym_family.get(q_op, ())

    def _op_weight(qsem: str) -> int:
        w = 1
        for fam in family_prefs:
            if qsem.startswith(fam):
                w += 2
                break
        return w

    cands = []
    for fmt_name, (rev_ops, rev_res, drop_lz), tw in transforms_to_try:
        if rev_ops:
            L = d_lv1 * 10 + d_lv0
            R = d_rv1 * 10 + d_rv0
        else:
            L = d_lv0 * 10 + d_lv1
            R = d_rv0 * 10 + d_rv1
        for qsem in _OP_NAMES:
            try:
                raw = _OPS[qsem](L, R)
            except Exception:
                continue
            ow = _op_weight(qsem)
            w = tw * ow
            if raw >= 0:
                if drop_lz:
                    pred = _enc(raw, inv, rev_res, True, None)
                    if pred:
                        cands.append((pred, _TIEBREAK_RANK[fmt_name], w))
                else:
                    for length in candidate_lengths:
                        pred = _enc(raw, inv, rev_res, False, length)
                        if pred:
                            cands.append((pred, _TIEBREAK_RANK[fmt_name], w))
            else:
                if not has_sign:
                    continue
                abs_v = -raw
                sign_w = max(1, w // 2)
                if drop_lz:
                    pred = _enc_signed(abs_v, inv, rev_res, True, None, q_op)
                    if pred:
                        cands.append((pred, _TIEBREAK_RANK[fmt_name], sign_w))
                else:
                    for length in candidate_lengths:
                        if length < 2:
                            continue
                        pred = _enc_signed(abs_v, inv, rev_res, False,
                                           length - 1, q_op)
                        if pred:
                            cands.append((pred, _TIEBREAK_RANK[fmt_name], sign_w))
    return cands


# ---- Aggregate ------------------------------------------------------------

def _aggregate(all_cands):
    if not all_cands:
        return ""
    weights = Counter()
    best_rank = {}
    for pred, rank, w in all_cands:
        weights[pred] += w
        if pred not in best_rank or rank < best_rank[pred]:
            best_rank[pred] = rank
    ordered = sorted(weights.keys(),
                     key=lambda p: (-weights[p], best_rank[p], p))
    return ordered[0]


# ---- Public API ----------------------------------------------------------

def solve(question: str, examples: list) -> str:
    """Generic cryptarithm_guess solver. Examples-only, no gold peeking."""
    if not isinstance(question, str) or len(question) != 5:
        return ""
    if not examples:
        return ""

    # Concat shortcut: if all examples sharing query op are pure concat,
    # the query also is.
    q_op = question[2]
    by_op: dict[str, list] = {}
    for e in examples:
        iv = str(e["input_value"])
        ov = str(e["output_value"])
        if len(iv) == 5:
            by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))
    if q_op in by_op:
        pairs = by_op[q_op]
        if pairs and all(ov == lv + rv for lv, rv, ov in pairs):
            return question[0:2] + question[3:5]
        if pairs and all(ov == rv + lv and lv != rv for lv, rv, ov in pairs):
            return question[3:5] + question[0:2]

    # Sign-convention signal.
    has_sign = False
    for e in examples:
        iv = str(e["input_value"])
        ov = str(e["output_value"])
        if len(iv) != 5 or not ov:
            continue
        op_sym = iv[2]
        if ov[0] == op_sym and op_sym not in (iv[0:2] + iv[3:5]):
            has_sign = True
            break

    old = _set_alarm(8.0)
    try:
        cracked = _crack(examples, time_budget=4.0, max_solutions=3)
        if cracked is None:
            # Fall back to the comprehensive 37-op CSP solver.
            try:
                from nemotron_data.solvers.cryptarithm import solve as _csp_solve
                return _csp_solve(question, examples) or ""
            except Exception:
                return ""

        if isinstance(cracked, tuple) and len(cracked) == 2 and cracked[0] == "ambiguous":
            candidates = cracked[1]
        else:
            candidates = [cracked]

        all_cands = []
        for mapping, op_cfgs in candidates:
            q_syms = set(question[0:2] + question[3:5])
            missing = q_syms - mapping.keys()
            if missing:
                used_digits = set(mapping.values())
                free_digits = set(range(10)) - used_digits
                if len(missing) == 1 and len(free_digits) == 1:
                    mapping = dict(mapping)
                    mapping[next(iter(missing))] = next(iter(free_digits))
                elif missing and len(missing) * len(free_digits) <= 12:
                    from itertools import permutations
                    miss_list = list(missing)
                    for perm in permutations(free_digits, len(miss_list)):
                        mc = dict(mapping)
                        for s, d in zip(miss_list, perm):
                            mc[s] = d
                        all_cands.extend(_predict_one(question, mc, op_cfgs, examples, has_sign))
                    continue
                else:
                    continue
            all_cands.extend(_predict_one(question, mapping, op_cfgs, examples, has_sign))

        result = _aggregate(all_cands)
        if result:
            return result
        # Empty result -- fall back.
        try:
            from nemotron_data.solvers.cryptarithm import solve as _csp_solve
            return _csp_solve(question, examples) or ""
        except Exception:
            return ""
    except _Timeout:
        return ""
    except Exception:
        return ""
    finally:
        _clear_alarm(old)
