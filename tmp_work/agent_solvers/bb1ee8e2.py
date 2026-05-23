"""Solver for cryptarithm_deduce problem bb1ee8e2.

Structure: 5-char input "L0 L1 OP R0 R1" -> integer-result string.
Outputs may have leading zeros. A single bijection maps 10 symbols -> digits 0..9.
For this problem, operators '+', '*', '-' map to arithmetic ops where one of them
is offset (e.g. add_m1 = a+b-1).

Strategy: vectorised per-operator partial-bijection enumeration with numpy, then
cross-merge to a global bijection.
"""
from __future__ import annotations

from itertools import permutations
import numpy as np


# Library of binary operations (vectorised, accept numpy int arrays)
def _build_ops():
    ops = {}
    ops["add"] = lambda a, b: a + b
    ops["sub"] = lambda a, b: a - b
    ops["b_minus_a"] = lambda a, b: b - a
    ops["abs_diff"] = lambda a, b: np.abs(a - b)
    ops["mul"] = lambda a, b: a * b
    ops["add_m1"] = lambda a, b: a + b - 1
    ops["add_p1"] = lambda a, b: a + b + 1
    ops["add_m2"] = lambda a, b: a + b - 2
    ops["add_p2"] = lambda a, b: a + b + 2
    ops["mul_m1"] = lambda a, b: a * b - 1
    ops["mul_p1"] = lambda a, b: a * b + 1
    ops["abs_m1"] = lambda a, b: np.abs(a - b) - 1
    ops["abs_p1"] = lambda a, b: np.abs(a - b) + 1
    ops["xor"] = lambda a, b: a ^ b
    ops["bit_or"] = lambda a, b: a | b
    ops["bit_and"] = lambda a, b: a & b
    ops["max"] = lambda a, b: np.maximum(a, b)
    ops["min"] = lambda a, b: np.minimum(a, b)
    ops["dbl_sum"] = lambda a, b: 2 * (a + b)
    ops["concat_ab"] = lambda a, b: a * 100 + b
    ops["concat_ba"] = lambda a, b: b * 100 + a
    return ops


_OPS = _build_ops()
_OP_PREFS = [
    "mul", "add", "abs_diff", "sub", "b_minus_a",
    "add_m1", "add_p1", "mul_m1", "mul_p1",
    "add_m2", "add_p2", "abs_m1", "abs_p1",
    "xor", "bit_or", "bit_and", "max", "min", "dbl_sum",
    "concat_ab", "concat_ba",
]


def _verify_int(inp, out, m, op_fn):
    """Scalar verification of one example under assignment m (dict char->int)."""
    try:
        a = m[inp[0]] * 10 + m[inp[1]]
        b = m[inp[3]] * 10 + m[inp[4]]
        r = op_fn(a, b)
        # convert numpy to int
        if hasattr(r, "item"):
            r = r.item()
        if not isinstance(r, int) or r < 0:
            return False
        s = "".join(str(m[c]) for c in out)
        return int(s) == r and len(s) == len(str(r))
    except Exception:
        return False


def _find_partial_bijections_for_group(group, op_name, op_fn):
    """For a group of examples sharing an op symbol, enumerate all partial bijections
    over the distinct chars used in this group such that the op_name with op_fn
    satisfies every example. Returns list of dicts."""
    chars = sorted(set("".join(inp + out for inp, out in group)) - {"+", "-", "*"})
    k = len(chars)
    if k > 10:
        return []
    # Use numpy: try all P(10, k) permutations
    # k <= 10, 10! = 3.6M. For small k it's much smaller.
    # Build all permutations as a numpy array
    perms = np.array(list(permutations(range(10), k)), dtype=np.int8)
    # Shape: (n_perms, k)
    char_idx = {c: i for i, c in enumerate(chars)}

    # For each example, compute (a, b, target) vectors and compare
    mask = np.ones(perms.shape[0], dtype=bool)
    for inp, out in group:
        try:
            i0 = char_idx[inp[0]]
            i1 = char_idx[inp[1]]
            i3 = char_idx[inp[3]]
            i4 = char_idx[inp[4]]
        except KeyError:
            return []
        a = perms[:, i0].astype(np.int32) * 10 + perms[:, i1].astype(np.int32)
        b = perms[:, i3].astype(np.int32) * 10 + perms[:, i4].astype(np.int32)
        r = op_fn(a, b)
        # Compute expected from output chars
        try:
            out_idx = [char_idx[c] for c in out]
        except KeyError:
            return []
        # Expected: sum(perm[:, oi] * 10^(L-1-i))
        L = len(out)
        expected = np.zeros(perms.shape[0], dtype=np.int32)
        for pos, oi in enumerate(out_idx):
            expected += perms[:, oi].astype(np.int32) * (10 ** (L - 1 - pos))
        # Also need len matches (r as a number with at most L digits)
        # r must be nonneg
        mask &= (r >= 0) & (r == expected)
        # Length check: r's str length must equal len(s) (the encoded string)
        # But if expected has leading zero, str(expected) may be shorter than L
        # The encoded string s = ''.join(perm[oi] for oi in out_idx) (always L chars)
        # int(s) = expected. r must == expected AND str(r) must have length L
        # i.e. r >= 10^(L-1) or L == 1
        if L > 1:
            mask &= (r >= 10 ** (L - 1))
        if not mask.any():
            return []
    # Build dicts
    matching = perms[mask]
    out = []
    for row in matching:
        out.append(dict(zip(chars, [int(x) for x in row])))
    return out


def _merge(b1, b2):
    """Merge two partial bijections. Return merged dict or None if conflict."""
    out = dict(b1)
    used = set(b1.values())
    for c, d in b2.items():
        if c in out:
            if out[c] != d:
                return None
        else:
            if d in used:
                return None
            out[c] = d
            used.add(d)
    return out


_SOLVE_CACHE: dict = {}


def _solve_internal(examples):
    # Cache key: tuple of (input, output) pairs
    key = tuple((e["input_value"], e["output_value"]) for e in examples)
    if key in _SOLVE_CACHE:
        return _SOLVE_CACHE[key]

    # Group examples by op symbol
    op_groups: dict[str, list] = {}
    for ex in examples:
        inp = ex["input_value"]
        out = ex["output_value"]
        op = inp[2]
        op_groups.setdefault(op, []).append((inp, out))

    op_syms = sorted(op_groups.keys())

    # For each op symbol, for each candidate op_name, find partial bijections
    # over the chars in that group.
    per_sym: dict[str, list[tuple[str, dict]]] = {}
    for sym in op_syms:
        per_sym[sym] = []
        for op_name in _OP_PREFS:
            op_fn = _OPS[op_name]
            bijs = _find_partial_bijections_for_group(op_groups[sym], op_name, op_fn)
            for b in bijs:
                per_sym[sym].append((op_name, b))

    # Cross-merge: iterate symbol groups, intersect candidate (op_name, bijection) entries
    # Order by candidate count asc for fast pruning
    op_syms.sort(key=lambda s: len(per_sym[s]))

    # Start with first sym
    accumulated = [(({op_syms[0]: name}), bij) for name, bij in per_sym[op_syms[0]]]
    for sym in op_syms[1:]:
        new_acc = []
        for op_map, bij in accumulated:
            for name2, bij2 in per_sym[sym]:
                merged = _merge(bij, bij2)
                if merged is not None:
                    nop = dict(op_map)
                    nop[sym] = name2
                    new_acc.append((nop, merged))
        accumulated = new_acc
        if not accumulated:
            return None, None

    # Take first consistent candidate (or majority-vote on answer if multiple)
    if accumulated:
        op_map, bij = accumulated[0]
        _SOLVE_CACHE[key] = (bij, op_map)
        return bij, op_map
    _SOLVE_CACHE[key] = (None, None)
    return None, None


def solve(question: str, examples: list) -> str:
    if len(question) != 5:
        return ""
    bij, op_map = _solve_internal(examples)
    if bij is None:
        return ""
    op_sym = question[2]
    if op_sym not in op_map:
        return ""
    op_fn = _OPS[op_map[op_sym]]
    try:
        a = bij[question[0]] * 10 + bij[question[1]]
        b = bij[question[3]] * 10 + bij[question[4]]
    except KeyError:
        return ""
    r = op_fn(a, b)
    if hasattr(r, "item"):
        r = int(r.item())
    if not isinstance(r, int) or r < 0:
        return ""
    # If bijection only covers 9 chars but result needs a missing digit, fail
    # Build inverse including unbound digits
    inv = {d: c for c, d in bij.items()}
    out = []
    for ch in str(r):
        d = int(ch)
        if d not in inv:
            # Unmapped digit — try to pick the remaining unbound char
            remaining_digits = set(range(10)) - set(bij.values())
            if d in remaining_digits and len(remaining_digits) == 1:
                # If there's exactly one unbound digit, it must map to the one
                # unbound character we haven't seen
                all_chars_set = set()
                for ex in examples:
                    for c in ex["input_value"]:
                        if c not in "+-*":
                            all_chars_set.add(c)
                    for c in ex["output_value"]:
                        all_chars_set.add(c)
                unbound = all_chars_set - set(bij.keys())
                if len(unbound) == 1:
                    inv[d] = next(iter(unbound))
                    out.append(inv[d])
                    continue
            return ""
        out.append(inv[d])
    return "".join(out)
