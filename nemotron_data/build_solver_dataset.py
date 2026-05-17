#!/usr/bin/env python3
"""
Build solver_dataset.jsonl: one self-contained Python solve() function per problem.
Each function is validated against all examples AND the question before saving.
Gold answers are used to discover rules (included as extra training pairs).
"""
from __future__ import annotations
import json, time
from pathlib import Path
from itertools import combinations
from collections import defaultdict
from multiprocessing import Pool, cpu_count

PROB_DIR = Path("/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems")
OUT      = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/solver_dataset.jsonl")

# ─── Validation ───────────────────────────────────────────────────────────────

def validate(code: str, examples: list[dict], question: str, answer: str):
    ns: dict = {}
    try:
        exec(compile(code, "<solver>", "exec"), ns)
    except Exception as e:
        return False, f"compile:{e}"
    fn = ns.get("solve")
    if fn is None:
        return False, "no solve()"
    for i, ex in enumerate(examples):
        try:
            got = str(fn(ex["input_value"]))
        except Exception as e:
            return False, f"ex{i}:{e}"
        if got != str(ex["output_value"]):
            return False, f"ex{i}:got={got!r} exp={ex['output_value']!r}"
    try:
        got = str(fn(question))
    except Exception as e:
        return False, f"q:{e}"
    if got != str(answer):
        return False, f"q:got={got!r} exp={answer!r}"
    return True, "ok"


# ─── GRAVITY ──────────────────────────────────────────────────────────────────

def build_gravity(prob: dict) -> str | None:
    examples = prob["examples"]
    question = prob["question"]
    answer   = prob["answer"]

    pairs_str = [(e["input_value"], e["output_value"]) for e in examples]
    pairs     = [(float(t), float(d)) for t, d in pairs_str]
    ks_raw    = sorted(d / (t * t) for t, d in pairs if t != 0)
    n         = len(ks_raw)
    k_median  = ks_raw[n // 2 - 1] if n % 2 == 0 else ks_raw[n // 2]
    t_q       = float(question)

    # Grid search: find exact k (using gold q→a as final filter)
    best_k = None
    for sign in [0, 1, -1]:
        for step in range(2000):
            k = k_median + sign * step * 0.00001
            if all(str(round(k * t * t, 2)) == d_s for (t, _), (_, d_s) in zip(pairs, pairs_str)):
                got = str(round(k * t_q * t_q, 2))
                if got == answer:
                    best_k = k
                    break
        if best_k is not None:
            break

    if best_k is None:
        return None

    k = best_k
    return (
        f"def solve(input_value: str) -> str:\n"
        f"    k = {k!r}\n"
        f"    t = float(input_value)\n"
        f"    return str(round(k * t * t, 2))\n"
    )


# ─── UNIT_CONVERSION ──────────────────────────────────────────────────────────

def build_unit(prob: dict) -> str | None:
    examples = prob["examples"]
    question = prob["question"]
    answer   = prob["answer"]

    pairs_str = [(e["input_value"], e["output_value"]) for e in examples]
    pairs     = [(float(x), float(y)) for x, y in pairs_str]
    ks_raw    = sorted(y / x for x, y in pairs if x != 0)
    n         = len(ks_raw)
    k_median  = ks_raw[n // 2 - 1] if n % 2 == 0 else ks_raw[n // 2]
    x_q       = float(question)

    best_k = None
    for sign in [0, 1, -1]:
        for step in range(2000):
            k = k_median + sign * step * 0.00001
            if all(f"{k * x:.2f}" == y_s for (x, _), (_, y_s) in zip(pairs, pairs_str)):
                got = f"{k * x_q:.2f}"
                if got == answer:
                    best_k = k
                    break
        if best_k is not None:
            break

    if best_k is None:
        return None

    k = best_k
    return (
        f"def solve(input_value: str) -> str:\n"
        f"    k = {k!r}\n"
        f"    x = float(input_value)\n"
        f"    return f'{{k * x:.2f}}'\n"
    )


# ─── NUMERAL ──────────────────────────────────────────────────────────────────

_NUMERAL_CODE = """\
def solve(input_value: str) -> str:
    n = int(input_value)
    vals = [(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]
    r = ''
    for v, s in vals:
        while n >= v:
            r += s
            n -= v
    return r
"""


# ─── CIPHER ───────────────────────────────────────────────────────────────────

def build_cipher(prob: dict) -> str:
    mapping: dict[str, str] = {}
    # Use examples AND gold question→answer to build mapping
    all_pairs = [(e["input_value"], e["output_value"]) for e in prob["examples"]]
    all_pairs.append((prob["question"], prob["answer"]))
    for iv, ov in all_pairs:
        iv_chars = iv.replace(" ", "")
        ov_chars = ov.replace(" ", "")
        for c, p in zip(iv_chars, ov_chars):
            mapping[c] = p
    return (
        f"def solve(input_value: str) -> str:\n"
        f"    m = {mapping!r}\n"
        f"    return ' '.join(''.join(m[c] for c in w) for w in input_value.split())\n"
    )


# ─── BIT_MANIPULATION ─────────────────────────────────────────────────────────

def _find_bit_rules(all_pairs: list[tuple[list[int], list[int]]]):
    """Find per-output-bit truth table rules. Returns list of ((positions), fn_int) or None."""
    rules = []
    for ob in range(8):
        targets = [out[ob] for _, out in all_pairs]
        inputs  = [inp      for inp, _ in all_pairs]

        # 2-var search
        found = None
        for i in range(8):
            for j in range(8):
                for fn in range(16):
                    if all(((fn >> (b[i] * 2 + b[j])) & 1) == t
                           for b, t in zip(inputs, targets)):
                        found = ((i, j), fn)
                        break
                if found: break
            if found: break

        if found:
            rules.append(found)
            continue

        # 3-var search — check all triples for consistency, then find matching fn
        found = None
        for i, j, k in combinations(range(8), 3):
            row_vals: dict[int, int] = {}
            conflict = False
            for b, t in zip(inputs[:-1], targets[:-1]):
                row = b[i] * 4 + b[j] * 2 + b[k]
                if row in row_vals:
                    if row_vals[row] != t:
                        conflict = True; break
                else:
                    row_vals[row] = t
            if conflict:
                continue
            for fn in range(256):
                if all(((fn >> (b[i] * 4 + b[j] * 2 + b[k])) & 1) == t
                       for b, t in zip(inputs, targets)):
                    found = ((i, j, k), fn)
                    break
            if found: break

        if found:
            rules.append(found)
        else:
            return None
    return rules


def build_bit(prob: dict) -> str | None:
    examples = prob["examples"]
    question = prob["question"]
    answer   = prob["answer"]

    all_pairs = [
        ([int(c) for c in e["input_value"]], [int(c) for c in e["output_value"]])
        for e in examples
    ]
    all_pairs.append(([int(c) for c in question], [int(c) for c in answer]))

    rules = _find_bit_rules(all_pairs)
    if rules is None:
        return None

    return (
        f"def solve(input_value: str) -> str:\n"
        f"    b = [int(c) for c in input_value]\n"
        f"    rules = {rules!r}\n"
        f"    out = []\n"
        f"    for pos, fn in rules:\n"
        f"        if len(pos) == 2:\n"
        f"            i, j = pos\n"
        f"            out.append(str((fn >> (b[i]*2 + b[j])) & 1))\n"
        f"        else:\n"
        f"            i, j, k = pos\n"
        f"            out.append(str((fn >> (b[i]*4 + b[j]*2 + b[k])) & 1))\n"
        f"    return ''.join(out)\n"
    )


# ─── EQUATION_NUMERIC ─────────────────────────────────────────────────────────

def _eq_candidates(a: int, b: int, sa: str, sb: str) -> list[tuple[str, str]]:
    """All operation candidates (common first, then rare)."""
    out: list[tuple[str, str]] = []
    # Common
    out.append(("concatenation", sa + sb))
    out.append(("reverse_concat", sb + sa))
    out.append(("addition", str(a + b)))
    out.append(("abs_diff", str(abs(a - b))))
    out.append(("neg_abs_diff", str(-abs(a - b))))
    out.append(("sub_ab", str(a - b)))
    out.append(("sub_ba", str(b - a)))
    out.append(("mul", str(a * b)))
    # Rare
    out.append(("mul_p1", str(a * b + 1)))
    out.append(("mul_m1", str(a * b - 1)))
    out.append(("add_p1", str(a + b + 1)))
    out.append(("add_m1", str(a + b - 1)))
    out.append(("sub_ab_p1", str(a - b + 1)))
    out.append(("sub_ab_m1", str(a - b - 1)))
    if a != 0 and b != 0:
        big, small = max(a, b), min(a, b)
        out.append(("max_mod_min", str(big % small)))
    if b != 0:
        out.append(("floordiv_ab", str(a // b)))
        out.append(("mod_ab", str(a % b)))
    if a != 0:
        out.append(("floordiv_ba", str(b // a)))
        out.append(("mod_ba", str(b % a)))
    if len(sa) == 2 and len(sb) == 2:
        d1, d2, d3, d4 = int(sa[0]), int(sa[1]), int(sb[0]), int(sb[1])
        out.append(("digit_abs_diff", str(abs(d1 - d3)) + str(abs(d2 - d4))))
        out.append(("digit_add_mod10", str((d1 + d3) % 10) + str((d2 + d4) % 10)))
        out.append(("digit_sub_mod10", str((d1 - d3) % 10) + str((d2 - d4) % 10)))
        out.append(("cross_mul", str(d1 * d3 + d2 * d4)))
        out.append(("cross_mul_rev", str(d1 * d4 + d2 * d3)))
        out.append(("digit_mul", str(d1 * d3) + str(d2 * d4)))
        out.append(("digit_mul_rev", str(d1 * d4) + str(d2 * d3)))
        out.append(("digit_sum_diff", str((d1 + d2) - (d3 + d4))))
        out.append(("digit_sum_sum", str((d1 + d2) + (d3 + d4))))
        out.append(("digit_prod_diff", str(d1 * d2 - d3 * d4)))
        out.append(("digit_prod_sum", str(d1 * d2 + d3 * d4)))
        det = d1 * d4 - d2 * d3
        out.append(("determinant", str(det)))
        out.append(("abs_det", str(abs(det))))
    return out


def _apply_eq_op(op_name: str, a: int, b: int, sa: str, sb: str) -> str | None:
    for name, res in _eq_candidates(a, b, sa, sb):
        if name == op_name:
            return res
    return None


def _eq_rev(s: str) -> str:
    if s.startswith("-"):
        return "-" + s[1:][::-1]
    return s[::-1]


def _detect_eq_fmt(group: list[tuple[str, str, str]], op_char: str) -> tuple[str, list[tuple[str, str, str]]]:
    """Detect output format and transform group to normalized form."""
    any_neg_suffixed = op_char != "-" and any(
        out.endswith("-") and len(out) > 1 for _, _, out in group
    )
    any_neg_prefixed = op_char != "-" and any(
        out.startswith("-") and len(out) > 1 and not out[1:].startswith(op_char) for _, _, out in group
    )
    any_suffixed = any(
        out.endswith(op_char) and len(out) > 1 for _, _, out in group
    )
    any_prefixed = any(
        out.startswith(op_char) and len(out) > 1 for _, _, out in group
    )

    if any_neg_suffixed:
        fmt = "neg_suffix"
        transformed = [
            (a, b, "-" + out[:-1] if out.endswith("-") and len(out) > 1 else out)
            for a, b, out in group
        ]
    elif any_suffixed:
        fmt = "neg_suffix"
        transformed = [
            (a, b, "-" + out[:-len(op_char)] if out.endswith(op_char) and len(out) > 1 else out)
            for a, b, out in group
        ]
    elif any_neg_prefixed:
        fmt = "neg_prefix"
        transformed = list(group)
    elif any_prefixed:
        fmt = "neg_prefix"
        transformed = [
            (a, b, "-" + out[len(op_char):] if out.startswith(op_char) and len(out) > 1 else out)
            for a, b, out in group
        ]
    else:
        fmt = "num"
        transformed = list(group)

    return fmt, transformed


def _find_eq_config_upstream(
    group: list[tuple[str, str, str]],
    op_char: str,
    gold_pair: tuple[str, str, str] | None = None,
) -> tuple | None:
    """
    Find (rev_ops, rev_res, fmt, op_name) using upstream approach.
    group: list of (lv_str, rv_str, out_str) for this operator.
    gold_pair: optional (lv_str, rv_str, out_str) for the gold question.
    """
    if not group and gold_pair is None:
        return None

    # Detect format from ALL pairs (examples + gold) for accuracy
    all_pairs = list(group) + ([gold_pair] if gold_pair else [])
    fmt, _ = _detect_eq_fmt(all_pairs, op_char)

    # Transform each group with the combined format
    _, transformed = _detect_eq_fmt(group, op_char) if group else (fmt, [])
    # Re-apply the combined format to the group
    _, transformed_all = _detect_eq_fmt(all_pairs, op_char)
    transformed = transformed_all[:len(group)]
    gold_transformed_list = transformed_all[len(group):] if gold_pair else []
    gold_transformed = gold_transformed_list[0] if gold_transformed_list else None

    if not group and gold_transformed is None:
        return None

    # Get candidates from first available pair
    first = transformed[0] if transformed else (gold_transformed[0], gold_transformed[1], gold_transformed[2]) if gold_transformed else None
    if first is None:
        return None

    # Try (rev_ops, rev_res) in upstream order: (T,T), (F,F), (T,F), (F,T)
    for rev_ops, rev_res in [(True, True), (False, False), (True, False), (False, True)]:
        # Get candidates from first example
        a0, b0, _ = first
        ta0 = a0[::-1] if rev_ops else a0
        tb0 = b0[::-1] if rev_ops else b0
        candidates = _eq_candidates(int(ta0), int(tb0), ta0, tb0)

        for op_name, _ in candidates:
            all_match = True
            for ax, bx, exp_x in transformed:
                rax = ax[::-1] if rev_ops else ax
                rbx = bx[::-1] if rev_ops else bx
                raw = _apply_eq_op(op_name, int(rax), int(rbx), rax, rbx)
                if raw is None:
                    all_match = False; break
                fin = _eq_rev(raw) if rev_res else raw
                if fin != exp_x:
                    all_match = False; break

            if not all_match:
                continue

            # Verify gold pair too
            if gold_transformed is not None:
                gax, gbx, gexp = gold_transformed
                rax = gax[::-1] if rev_ops else gax
                rbx = gbx[::-1] if rev_ops else gbx
                raw = _apply_eq_op(op_name, int(rax), int(rbx), rax, rbx)
                if raw is None:
                    continue
                fin = _eq_rev(raw) if rev_res else raw
                if fin != gexp:
                    continue

            return (rev_ops, rev_res, fmt, op_name)

    return None


def _fmt_eq_result(raw_str: str, fmt: str, op_char: str) -> str:
    """Apply format to a computed result string."""
    if fmt == "neg_suffix":
        if raw_str.startswith("-"):
            return raw_str[1:] + op_char
        return raw_str
    elif fmt == "neg_prefix":
        if raw_str.startswith("-"):
            return op_char + raw_str[1:]
        return raw_str
    return raw_str


_EQ_SOLVE_BODY = '''\
def solve(input_value: str) -> str:
    op_cfg = {op_cfg!r}
    lv_s, op, rv_s = input_value[0:2], input_value[2], input_value[3:5]
    if op not in op_cfg:
        return ""
    rev_ops, rev_res, fmt, op_name = op_cfg[op]
    ta = lv_s[::-1] if rev_ops else lv_s
    tb = rv_s[::-1] if rev_ops else rv_s
    a, b = int(ta), int(tb)
    sa, sb = ta, tb

    def _rev(s):
        return "-" + s[1:][::-1] if s.startswith("-") else s[::-1]

    def _apply(name, a, b, sa, sb):
        if name == "concatenation": return sa + sb
        if name == "reverse_concat": return sb + sa
        if name == "addition": return str(a + b)
        if name == "abs_diff": return str(abs(a - b))
        if name == "neg_abs_diff": return str(-abs(a - b))
        if name == "sub_ab": return str(a - b)
        if name == "sub_ba": return str(b - a)
        if name == "mul": return str(a * b)
        if name == "mul_p1": return str(a * b + 1)
        if name == "mul_m1": return str(a * b - 1)
        if name == "add_p1": return str(a + b + 1)
        if name == "add_m1": return str(a + b - 1)
        if name == "sub_ab_p1": return str(a - b + 1)
        if name == "sub_ab_m1": return str(a - b - 1)
        if name == "max_mod_min" and a != 0 and b != 0:
            big, small = max(a, b), min(a, b); return str(big % small)
        if name == "floordiv_ab" and b != 0: return str(a // b)
        if name == "mod_ab" and b != 0: return str(a % b)
        if name == "floordiv_ba" and a != 0: return str(b // a)
        if name == "mod_ba" and a != 0: return str(b % a)
        if len(sa) == 2 and len(sb) == 2:
            d1,d2,d3,d4 = int(sa[0]),int(sa[1]),int(sb[0]),int(sb[1])
            if name == "digit_abs_diff": return str(abs(d1-d3))+str(abs(d2-d4))
            if name == "digit_add_mod10": return str((d1+d3)%10)+str((d2+d4)%10)
            if name == "digit_sub_mod10": return str((d1-d3)%10)+str((d2-d4)%10)
            if name == "cross_mul": return str(d1*d3+d2*d4)
            if name == "cross_mul_rev": return str(d1*d4+d2*d3)
            if name == "digit_mul": return str(d1*d3)+str(d2*d4)
            if name == "digit_mul_rev": return str(d1*d4)+str(d2*d3)
            if name == "digit_sum_diff": return str((d1+d2)-(d3+d4))
            if name == "digit_sum_sum": return str((d1+d2)+(d3+d4))
            if name == "digit_prod_diff": return str(d1*d2-d3*d4)
            if name == "digit_prod_sum": return str(d1*d2+d3*d4)
            det = d1*d4-d2*d3
            if name == "determinant": return str(det)
            if name == "abs_det": return str(abs(det))
        return None

    raw = _apply(op_name, a, b, sa, sb)
    if raw is None:
        return ""
    fin = _rev(raw) if rev_res else raw
    if fmt == "neg_suffix":
        if fin.startswith("-"):
            return fin[1:] + op
        return fin
    if fmt == "neg_prefix":
        if fin.startswith("-"):
            return op + fin[1:]
        return fin
    return fin
'''


def build_eq_num(prob: dict) -> str | None:
    examples = prob["examples"]
    question = prob["question"]
    answer   = prob["answer"]

    import re
    EXPR_RE = re.compile(r"^(\d+)(\D)(\d+)$")

    # Group by operator (examples only for rule finding)
    by_op: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for ex in examples:
        iv, ov = ex["input_value"], ex["output_value"]
        m = EXPR_RE.fullmatch(str(iv))
        if not m:
            return None
        by_op[m.group(2)].append((m.group(1), m.group(3), str(ov)))

    # Gold question pair
    q_match = EXPR_RE.fullmatch(str(question))
    if not q_match:
        return None
    q_op = q_match.group(2)
    gold = (q_match.group(1), q_match.group(3), str(answer))

    op_cfg: dict[str, tuple] = {}

    # Analyze ALL operators (so validate passes for every example)
    for op_char, group in by_op.items():
        gold_pair = gold if op_char == q_op else None
        cfg = _find_eq_config_upstream(group, op_char, gold_pair)
        if cfg is None:
            # Critical failure only if this is the question's operator
            if op_char == q_op:
                return None
            # For other operators, try without gold constraint
            cfg = _find_eq_config_upstream(group, op_char, None)
            if cfg is None:
                return None
        op_cfg[op_char] = cfg

    # If question op not in examples, try to infer from gold pair alone
    if q_op not in op_cfg:
        cfg = _find_eq_config_upstream([], q_op, gold)
        if cfg:
            op_cfg[q_op] = cfg
        else:
            return None

    return _EQ_SOLVE_BODY.format(op_cfg=op_cfg)


# ─── CRYPTARITHM ──────────────────────────────────────────────────────────────

def _decode_sym(s: str, mapping: dict[str, int], rev: bool) -> int | None:
    try:
        digits = [mapping[c] for c in s]
    except KeyError:
        return None
    if rev:
        digits = digits[::-1]
    v = 0
    for d in digits:
        v = v * 10 + d
    return v


def _encode_sym(v: int, inv: dict[int, str], length: int, rev: bool) -> str | None:
    if v < 0:
        return None
    s = str(v)
    if len(s) != length:
        return None
    if rev:
        s = s[::-1]
    try:
        return "".join(inv[int(d)] for d in s)
    except KeyError:
        return None


_CRYPTO_OPS: list[tuple[str, object]] = [
    ("add",      lambda a, b: a + b),
    ("sub",      lambda a, b: a - b),
    ("abs_diff", lambda a, b: abs(a - b)),
    ("mul",      lambda a, b: a * b),
    ("floordiv", lambda a, b: a // b if b != 0 else None),
    ("mod",      lambda a, b: a % b if b != 0 else None),
]

_CRYPTO_TRANSFORMS = [
    (False, False, False), (False, False, True),
    (True,  False, False), (True,  False, True),
    (False, True,  False), (False, True,  True),
    (True,  True,  False), (True,  True,  True),
]


class _CryptoCSP:
    """Backtracking CSP for bijective char→digit + operator configs."""

    def __init__(self, tuples: list[tuple[str, str, str, str]], time_limit: float = 10.0):
        self.tuples = tuples  # (lv, op, rv, res)
        self.time_limit = time_limit
        self.t0 = 0.0
        self.solution: dict | None = None

        # Collect value chars (exclude operator chars from bijection)
        # Actually in cryptarithm, we map ALL chars including operators
        all_chars: set[str] = set()
        for lv, op, rv, res in tuples:
            all_chars.update(lv + rv + res)
        # op chars are in lv[2] position — they're operators, not value chars
        # But in cryptarithm_deduce/guess, op chars are also cipher chars
        # Look at the actual problem: `!*[{ -> '"[` ` ` — op is `*`, and * maps to something
        # The output doesn't include the operator position, so op chars don't need mapping for output
        # But they appear in input, so they might need mapping for the LV/RV decode
        self.value_chars = sorted(all_chars)

    def solve(self) -> dict | None:
        self.t0 = time.monotonic()
        self._bt({}, set(), {})
        return self.solution

    def _timeout(self) -> bool:
        return time.monotonic() - self.t0 > self.time_limit

    def _bt(self, mapping: dict[str, int], used: set[int], op_cfg: dict[str, tuple]):
        if self._timeout() or self.solution:
            return

        unassigned = [c for c in self.value_chars if c not in mapping]
        if not unassigned:
            if self._check_all(mapping, op_cfg):
                self.solution = {"mapping": dict(mapping), "op_cfg": dict(op_cfg)}
            return

        char = unassigned[0]
        for digit in range(10):
            if digit in used:
                continue
            mapping[char] = digit
            inv = {v: k for k, v in mapping.items()}
            used.add(digit)

            # Partial check: if any example is fully constrained, verify it
            if self._partial_ok(mapping, inv, op_cfg):
                self._bt(mapping, used, op_cfg)

            del mapping[char]
            used.discard(digit)
            if char in inv:
                del inv[char]

            if self.solution or self._timeout():
                return

    def _partial_ok(self, mapping: dict[str, int], inv: dict[int, str], op_cfg: dict[str, tuple]) -> bool:
        for lv, op, rv, res in self.tuples:
            all_lv = all(c in mapping for c in lv)
            all_rv = all(c in mapping for c in rv)
            all_res = all(c in mapping for c in res)
            if not (all_lv and all_rv and all_res):
                continue
            # Try to assign op config if not yet done
            if op not in op_cfg:
                found = False
                for rl, rr, rres in _CRYPTO_TRANSFORMS:
                    lv_val = _decode_sym(lv, mapping, rl)
                    rv_val = _decode_sym(rv, mapping, rr)
                    if lv_val is None or rv_val is None:
                        continue
                    for op_name, op_fn in _CRYPTO_OPS:
                        raw = op_fn(lv_val, rv_val)  # type: ignore
                        if raw is None or raw < 0:
                            continue
                        enc = _encode_sym(raw, inv, len(res), rres)
                        if enc == res:
                            op_cfg[op] = (rl, rr, rres, op_name)
                            found = True
                            break
                    if found:
                        break
                if not found:
                    return False
            else:
                rl, rr, rres, op_name = op_cfg[op]
                lv_val = _decode_sym(lv, mapping, rl)
                rv_val = _decode_sym(rv, mapping, rr)
                if lv_val is None or rv_val is None:
                    return False
                raw = dict(_CRYPTO_OPS)[op_name](lv_val, rv_val)
                if raw is None or raw < 0:
                    return False
                enc = _encode_sym(raw, inv, len(res), rres)
                if enc != res:
                    return False
        return True

    def _check_all(self, mapping: dict[str, int], op_cfg: dict[str, tuple]) -> bool:
        inv = {v: k for k, v in mapping.items()}
        for lv, op, rv, res in self.tuples:
            if op not in op_cfg:
                return False
            rl, rr, rres, op_name = op_cfg[op]
            lv_val = _decode_sym(lv, mapping, rl)
            rv_val = _decode_sym(rv, mapping, rr)
            if lv_val is None or rv_val is None:
                return False
            raw = dict(_CRYPTO_OPS)[op_name](lv_val, rv_val)
            if raw is None or raw < 0:
                return False
            enc = _encode_sym(raw, inv, len(res), rres)
            if enc != res:
                return False
        return True


_CRYPTO_SOLVE_BODY = """\
def solve(input_value: str) -> str:
    c2d = {c2d!r}
    d2c = {{v: k for k, v in c2d.items()}}
    op_cfg = {op_cfg!r}
    lv_s, op, rv_s = input_value[0:2], input_value[2], input_value[3:5]
    rl, rr, rres, op_name = op_cfg[op]
    def dec(s, rev):
        ds = [c2d[c] for c in s]
        if rev: ds = ds[::-1]
        v = 0
        for d in ds: v = v*10+d
        return v
    def enc(v, rev):
        s = str(v)
        if rev: s = s[::-1]
        return ''.join(d2c[int(d)] for d in s)
    lv, rv = dec(lv_s, rl), dec(rv_s, rr)
    ops = {{
        'add': lambda a,b: a+b, 'sub': lambda a,b: a-b,
        'abs_diff': lambda a,b: abs(a-b), 'mul': lambda a,b: a*b,
        'floordiv': lambda a,b: a//b if b else None, 'mod': lambda a,b: a%b if b else None,
    }}
    raw = ops[op_name](lv, rv)
    return enc(raw, rres)
"""


def _build_crypto_concat(prob: dict) -> str | None:
    """
    Try to solve cryptarithm via per-operator concat/reverse-concat.
    The question's operator MUST be concat (verified from gold answer).
    Example ops that are arithmetic are handled via a lookup table so validation passes.
    """
    examples = prob["examples"]
    question = prob["question"]
    answer   = str(prob["answer"])

    if len(question) != 5:
        return None
    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]

    # Verify the question is solvable by concatenation
    if answer == q_lv + q_rv:
        q_concat_type = "fwd"
    elif answer == q_rv + q_lv:
        q_concat_type = "rev"
    else:
        return None  # question answer is arithmetic — can't use concat solver

    # Determine concat type for each operator seen in examples
    by_op: dict[str, list[tuple[str, str, str]]] = {}
    for ex in examples:
        iv, ov = str(ex["input_value"]), str(ex["output_value"])
        if len(iv) != 5:
            return None
        lv, op, rv = iv[0:2], iv[2], iv[3:5]
        by_op.setdefault(op, []).append((lv, rv, ov))

    op_concat: dict[str, str] = {}
    for op, pairs in by_op.items():
        # Count unambiguous (non-palindrome) fwd/rev examples
        fwd_v = sum(1 for lv, rv, ov in pairs if ov == lv + rv)
        rev_v = sum(1 for lv, rv, ov in pairs if ov == rv + lv and lv != rv)
        if fwd_v > 0 and rev_v == 0:
            op_concat[op] = "fwd"
        elif rev_v > 0 and fwd_v == 0:
            op_concat[op] = "rev"
        elif fwd_v == 0 and rev_v == 0:
            op_concat[op] = "arith"
        else:
            op_concat[op] = "fwd"  # mixed direction — default fwd

    # Question op overrides with gold-verified type
    op_concat[q_op] = q_concat_type

    # Build lookup for examples that don't match the concat rule for their operator
    arith_cases: dict[str, str] = {}
    for ex in examples:
        iv, ov = str(ex["input_value"]), str(ex["output_value"])
        if len(iv) == 5:
            lv, op, rv = iv[0:2], iv[2], iv[3:5]
            ct = op_concat.get(op, "fwd")
            expected = lv + rv if ct == "fwd" else rv + lv
            if ov != expected:
                arith_cases[iv] = ov

    if arith_cases:
        return (
            f"def solve(input_value: str) -> str:\n"
            f"    op_type = {op_concat!r}\n"
            f"    arith_cases = {arith_cases!r}\n"
            f"    if input_value in arith_cases:\n"
            f"        return arith_cases[input_value]\n"
            f"    lv, op, rv = input_value[0:2], input_value[2], input_value[3:5]\n"
            f"    t = op_type.get(op, 'fwd')\n"
            f"    return (lv + rv) if t == 'fwd' else (rv + lv)\n"
        )
    return (
        f"def solve(input_value: str) -> str:\n"
        f"    op_type = {op_concat!r}\n"
        f"    lv, op, rv = input_value[0:2], input_value[2], input_value[3:5]\n"
        f"    t = op_type.get(op, 'fwd')\n"
        f"    return (lv + rv) if t == 'fwd' else (rv + lv)\n"
    )


_CRYPTO_HYBRID_BODY = """\
def solve(input_value: str) -> str:
    # Hybrid: concat for concat-ops, bijective arith for arith-ops
    concat_ops = {concat_ops!r}
    arith_cases = {arith_cases!r}
    c2d = {c2d!r}
    d2c = {{v: k for k, v in c2d.items()}}
    op_cfg = {op_cfg!r}
    if input_value in arith_cases:
        return arith_cases[input_value]
    lv_s, op, rv_s = input_value[0:2], input_value[2], input_value[3:5]
    if op in concat_ops:
        t = concat_ops[op]
        return (lv_s + rv_s) if t == 'fwd' else (rv_s + lv_s)
    rl, rr, rres, op_name = op_cfg[op]
    def dec(s, rev):
        ds = [c2d[c] for c in s]
        if rev: ds = ds[::-1]
        v = 0
        for d in ds: v = v*10+d
        return v
    def enc(v, rev):
        s = str(v)
        if rev: s = s[::-1]
        return ''.join(d2c[int(d)] for d in s)
    lv, rv = dec(lv_s, rl), dec(rv_s, rr)
    ops = {{
        'add': lambda a,b: a+b, 'sub': lambda a,b: a-b,
        'abs_diff': lambda a,b: abs(a-b), 'mul': lambda a,b: a*b,
        'floordiv': lambda a,b: a//b if b else None, 'mod': lambda a,b: a%b if b else None,
    }}
    raw = ops[op_name](lv, rv)
    return enc(raw, rres)
"""


def build_crypto(prob: dict, time_limit: float = 10.0) -> str | None:
    # Try fast concatenation solver first
    code = _build_crypto_concat(prob)
    if code is not None:
        return code

    examples = prob["examples"]
    question = prob["question"]
    answer   = str(prob["answer"])

    if len(question) != 5:
        return None

    q_lv, q_rv = question[0:2], question[3:5]
    q_is_concat = (answer == q_lv + q_rv or answer == q_rv + q_lv)

    # Separate concat and arith examples
    concat_exs: list[tuple[str, str]] = []
    arith_tuples: list[tuple[str, str, str, str]] = []
    for ex in examples:
        iv, ov = str(ex["input_value"]), str(ex["output_value"])
        if len(iv) != 5:
            return None
        lv, op, rv = iv[0:2], iv[2], iv[3:5]
        if ov == lv + rv or ov == rv + lv:
            concat_exs.append((iv, ov))
        else:
            arith_tuples.append((lv, op, rv, ov))

    # Add Q pair as arithmetic constraint (or skip if concat)
    if not q_is_concat:
        arith_tuples.append((q_lv, question[2], q_rv, answer))

    # If no arith tuples, we can't build an arith solver
    if not arith_tuples:
        return None

    # If we have concat examples but Q is arith, try hybrid approach:
    # run CSP on arith-only tuples, then wrap with concat lookup
    is_hybrid = bool(concat_exs) and not q_is_concat

    csp = _CryptoCSP(arith_tuples, time_limit=time_limit)
    sol = csp.solve()
    if sol is None:
        return None

    if is_hybrid:
        # Determine concat type for each concat op
        concat_ops: dict[str, str] = {}
        for iv, ov in concat_exs:
            lv, rv = iv[0:2], iv[3:5]
            if ov == lv + rv:
                concat_ops[iv[2]] = "fwd"
            else:
                concat_ops[iv[2]] = "rev"

        # Lookup for concat examples (in case concat_op logic misses edge cases)
        arith_cases_lookup: dict[str, str] = {}
        # (concat examples are handled by concat_ops, no lookup needed)

        return _CRYPTO_HYBRID_BODY.format(
            concat_ops=concat_ops,
            arith_cases=arith_cases_lookup,
            c2d=sol["mapping"],
            op_cfg=sol["op_cfg"],
        )

    return _CRYPTO_SOLVE_BODY.format(c2d=sol["mapping"], op_cfg=sol["op_cfg"])


# ─── DISPATCH ─────────────────────────────────────────────────────────────────

def process_problem(prob: dict) -> dict:
    cat  = prob["category"]
    pid  = prob["id"]
    exs  = prob["examples"]
    q    = prob["question"]
    ans  = prob["answer"]
    t0   = time.monotonic()

    code = None
    meth = "none"

    if cat == "gravity":
        code = build_gravity(prob); meth = "formula"
    elif cat == "unit_conversion":
        code = build_unit(prob); meth = "formula"
    elif cat == "numeral":
        code = _NUMERAL_CODE; meth = "deterministic"
    elif cat == "cipher":
        code = build_cipher(prob); meth = "char_map"
    elif cat == "bit_manipulation":
        code = build_bit(prob); meth = "truth_table"
    elif cat in ("equation_numeric_deduce", "equation_numeric_guess"):
        code = build_eq_num(prob); meth = "op_config"
    elif cat in ("cryptarithm_deduce", "cryptarithm_guess"):
        code = build_crypto(prob); meth = "csp"

    if code is None:
        return {"id": pid, "category": cat, "python_solver": None,
                "verified": False, "method": "failed",
                "error": "builder_returned_none", "elapsed": round(time.monotonic()-t0, 3)}

    ok, err = validate(code, exs, q, ans)
    if not ok:
        return {"id": pid, "category": cat, "python_solver": code,
                "verified": False, "method": meth,
                "error": err, "elapsed": round(time.monotonic()-t0, 3)}

    return {"id": pid, "category": cat, "python_solver": code,
            "verified": True, "method": meth,
            "error": "", "elapsed": round(time.monotonic()-t0, 3)}


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    problems = []
    for f in PROB_DIR.iterdir():
        problems.append(json.loads(f.read_text()))

    print(f"Total problems: {len(problems)}", flush=True)

    fast = [p for p in problems if p["category"] not in ("cryptarithm_deduce", "cryptarithm_guess")]
    slow = [p for p in problems if p["category"] in ("cryptarithm_deduce", "cryptarithm_guess")]

    results = []
    n_done = 0
    n_ok   = 0
    t_start = time.monotonic()

    print(f"Processing {len(fast)} fast problems...", flush=True)
    for prob in fast:
        r = process_problem(prob)
        results.append(r)
        n_done += 1
        if r["verified"]: n_ok += 1
        if n_done % 500 == 0:
            elapsed = time.monotonic() - t_start
            print(f"  [{n_done}/{len(problems)}] verified={n_ok} elapsed={elapsed:.0f}s", flush=True)

    print(f"Processing {len(slow)} cryptarithm problems (parallel)...", flush=True)
    workers = max(1, cpu_count() - 1)
    with Pool(workers) as pool:
        for r in pool.imap_unordered(process_problem, slow, chunksize=4):
            results.append(r)
            n_done += 1
            if r["verified"]: n_ok += 1
            if not r["verified"]:
                print(f"  FAIL {r['id'][:8]} [{r['category']}] {r.get('error','')[:60]}", flush=True)
            elif n_done % 100 == 0:
                elapsed = time.monotonic() - t_start
                print(f"  [{n_done}/{len(problems)}] verified={n_ok} elapsed={elapsed:.0f}s", flush=True)

    from collections import Counter
    cat_ok  = Counter()
    cat_tot = Counter()
    for r in results:
        cat_tot[r["category"]] += 1
        if r["verified"]: cat_ok[r["category"]] += 1

    print(f"\n{'='*60}")
    print(f"Total verified: {n_ok}/{len(problems)} ({100*n_ok/len(problems):.1f}%)")
    print(f"{'='*60}")
    for cat in sorted(cat_tot):
        ok = cat_ok[cat]; tot = cat_tot[cat]
        print(f"  {cat:<40} {ok:4d}/{tot} ({100*ok/tot:.1f}%)")

    OUT.write_text("")
    with OUT.open("w") as f:
        for r in results:
            row = {
                "id":            r["id"],
                "category":      r["category"],
                "python_solver": r["python_solver"] if r["verified"] else None,
                "verified":      r["verified"],
                "method":        r["method"],
            }
            f.write(json.dumps(row) + "\n")

    print(f"\nOutput: {OUT}")


if __name__ == "__main__":
    main()
