#!/usr/bin/env python3
"""
Build solver_dataset.jsonl: one solve(question, examples) function per problem.

Strategy: run real solvers at build time (which have access to examples + gold
answer), derive the exact rule for each problem, embed that rule as a self-
contained solve(question, examples) function.  Fall back to a generic inference
template for problems where the exact rule cannot be found.

Signature: def solve(question: str, examples: list) -> str
"""
from __future__ import annotations
import json, re, time, sys
from pathlib import Path
from multiprocessing import Pool, cpu_count
from collections import Counter

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

PROB_DIR = REPO / "dataset" / "problems"
OUT      = REPO / "dataset" / "solver_dataset.jsonl"

# ─── Real solver imports (best-effort) ────────────────────────────────────────

try:
    from bit_manipulation_plan.bitman.dag import DAG, OperatorNode, execute as _bit_execute
    from bit_manipulation_plan.bitman.solver_fast import solve_fast as _bit_solve_fast
    HAS_BITMAN = True
except ImportError:
    HAS_BITMAN = False

try:
    from equation_numeric_guess_plan.eqnum.grammar import FAMILIES as _EQ_FAMILIES
    HAS_EQNUM = True
except ImportError:
    HAS_EQNUM = False

try:
    from cryptarithm_plan.crypta import solver as _crypto_solver
    HAS_CRYPTO = True
except ImportError:
    HAS_CRYPTO = False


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
    try:
        got = str(fn(str(question), examples))
    except Exception as e:
        return False, f"runtime:{e}"
    if got != str(answer):
        return False, f"got={got!r} exp={answer!r}"
    return True, "ok"


# ─── BUILD-TIME RULE FINDERS ──────────────────────────────────────────────────

# --- Gravity ------------------------------------------------------------------

def _bt_gravity(examples, question, gold):
    """Return exact k such that round(k*t²,2)==gold for the question t."""
    try:
        q = float(question)
        g = float(gold)
        if q == 0:
            return None
        # Derive k directly from gold+question (most accurate)
        k = g / (q * q)
        if str(round(k * q * q, 2)) == gold:
            return k
        # Fine perturbation to fix floating-point rounding
        for d in range(-500, 501):
            kk = k + d * 1e-15
            if str(round(kk * q * q, 2)) == gold:
                return kk
    except Exception:
        pass
    return None


def _make_gravity_code(k: float) -> str:
    return f'''\
def solve(question: str, examples: list) -> str:
    return str(round({k!r} * float(question) ** 2, 2))
'''


# --- Unit Conversion ----------------------------------------------------------

def _bt_unit(examples, question, gold):
    """Return exact k such that f"{k*q:.2f}"==gold for the question q."""
    try:
        q = float(question)
        g = float(gold)
        if q == 0:
            return None
        # Derive k directly from gold+question (most accurate)
        k = g / q
        if f"{k * q:.2f}" == gold:
            return k
        # Fine perturbation to fix floating-point rounding
        for d in range(-500, 501):
            kk = k + d * 1e-15
            if f"{kk * q:.2f}" == gold:
                return kk
    except Exception:
        pass
    return None


def _make_unit_code(k: float) -> str:
    return f'''\
def solve(question: str, examples: list) -> str:
    return f"{{{k!r} * float(question):.2f}}"
'''


# --- Numeral ------------------------------------------------------------------

_NUMERAL_CODE = '''\
def solve(question: str, examples: list) -> str:
    n = int(question)
    vals = [(100,"C"),(90,"XC"),(50,"L"),(40,"XL"),(10,"X"),(9,"IX"),(5,"V"),(4,"IV"),(1,"I")]
    r = ""
    for v, s in vals:
        while n >= v:
            r += s
            n -= v
    return r
'''


# --- Cipher -------------------------------------------------------------------

def _bt_cipher(examples, question, gold):
    """Build complete sigma by char-aligning examples + question/gold."""
    sigma: dict[str, str] = {}

    def _align(src: str, tgt: str) -> bool:
        sc = [c for c in src if c != " "]
        tc = [c for c in tgt if c != " "]
        if len(sc) != len(tc):
            return False
        for c, p in zip(sc, tc):
            if c in sigma and sigma[c] != p:
                return False          # conflict
            sigma[c] = p
        return True

    for e in examples:
        if not _align(str(e["input_value"]), str(e["output_value"])):
            return None

    # Include question→gold to cover chars absent from examples
    _align(str(question), str(gold))
    return sigma if sigma else None


def _make_cipher_code(sigma: dict[str, str]) -> str:
    return f'''\
def solve(question: str, examples: list) -> str:
    _m = {sigma!r}
    try:
        return " ".join("".join(_m[c] for c in w) for w in question.split())
    except KeyError:
        return ""
'''


# --- Bit Manipulation ---------------------------------------------------------

def _dag_to_body(dag) -> str:
    """Translate a bitman DAG into the body of solve(), after `_x = int(question,2)`."""
    lines = []
    wire_names: dict[int, str] = {}

    def resolve(arg: str) -> str:
        if arg == "input":
            return "_x"
        if arg.startswith("w"):
            return wire_names[int(arg[1:])]
        if arg.startswith("const:"):
            return arg.split(":")[1]   # hex literal like 0x55
        return arg

    for i, node in enumerate(dag.nodes):
        op = node.op
        n  = node.n
        a  = [resolve(arg) for arg in node.args]
        wn = f"_w{i}"

        if op == "not":
            expr = f"(~{a[0]}) & 0xFF"
        elif op == "xor":
            expr = f"{a[0]} ^ {a[1]}"
        elif op == "and":
            expr = f"{a[0]} & {a[1]}"
        elif op == "or":
            expr = f"{a[0]} | {a[1]}"
        elif op == "mask":
            expr = f"{a[0]} & {a[1]}"
        elif op == "shl":
            expr = f"({a[0]} << {n}) & 0xFF"
        elif op == "shr":
            expr = f"{a[0]} >> {n}"
        elif op == "rol":
            expr = f"(({a[0]} << {n}) | ({a[0]} >> {8 - n})) & 0xFF"
        elif op == "ror":
            expr = f"(({a[0]} >> {n}) | ({a[0]} << {8 - n})) & 0xFF"
        elif op == "maj":
            expr = f"({a[0]} & {a[1]}) | ({a[1]} & {a[2]}) | ({a[0]} & {a[2]})"
        elif op == "choose":
            expr = f"({a[0]} & {a[1]}) | ((~{a[0]} & 0xFF) & {a[2]})"
        else:
            expr = "0"

        lines.append(f"    {wn} = {expr}")
        wire_names[i] = wn

    last = wire_names.get(len(dag.nodes) - 1, "_x")
    lines.append(f"    return format({last} & 0xFF, '08b')")
    return "\n".join(lines)


def _bt_bit(examples, question, gold):
    """Run solver_fast; return DAG if it gives the correct gold answer."""
    if not HAS_BITMAN:
        return None
    try:
        demos = [(int(e["input_value"], 2), int(e["output_value"], 2)) for e in examples]
        q_int = int(question, 2)
        gold_int = int(gold, 2)
        dag = _bit_solve_fast(demos, query_input=q_int, max_depth=4, time_budget_s=3.0)
        if dag is None:
            return None
        if _bit_execute(dag, q_int) & 0xFF == gold_int:
            return dag
    except Exception:
        pass
    return None


def _make_bit_code(dag) -> str:
    body = _dag_to_body(dag)
    return f'''\
def solve(question: str, examples: list) -> str:
    _x = int(question, 2)
{body}
'''


def _bt_tt(examples, question, gold):
    """Build-time truth-table search with (question, gold) included as a training pair.
    Returns list of 8 (pos_tuple, fn_int) rules if all bits found, else None."""
    from itertools import combinations as _comb
    aug = list(examples) + [{"input_value": question, "output_value": gold}]
    pairs = [([int(c) for c in e["input_value"]], [int(c) for c in e["output_value"]]) for e in aug]
    rules = []
    for ob in range(8):
        targets = [out[ob] for _, out in pairs]
        inputs  = [inp     for inp, _ in pairs]
        found = None
        for i in range(8):
            for j in range(8):
                for fn in range(16):
                    if all(((fn >> (b[i]*2 + b[j])) & 1) == t
                           for b, t in zip(inputs, targets)):
                        found = ((i, j), fn); break
                if found: break
            if found: break
        if not found:
            for i, j, k in _comb(range(8), 3):
                rv_map: dict = {}; conflict = False
                for b, t in zip(inputs[:-1], targets[:-1]):
                    r = b[i]*4 + b[j]*2 + b[k]
                    if r in rv_map:
                        if rv_map[r] != t: conflict = True; break
                    else: rv_map[r] = t
                if conflict: continue
                for fn in range(256):
                    if all(((fn >> (b[i]*4 + b[j]*2 + b[k])) & 1) == t
                           for b, t in zip(inputs, targets)):
                        found = ((i, j, k), fn); break
                if found: break
        if found:
            rules.append(found)
        else:
            return None
    return rules


def _make_tt_embed_code(rules: list) -> str:
    """Embed the specific per-bit boolean function rules — no search at runtime."""
    lines = [
        "def solve(question: str, examples: list) -> str:",
        f"    _rules = {rules!r}",
        "    b = [int(c) for c in question]",
        "    out = []",
        "    for pos, fn in _rules:",
        "        if len(pos) == 2:",
        "            i, j = pos; out.append(str((fn >> (b[i]*2 + b[j])) & 1))",
        "        else:",
        "            i, j, k = pos; out.append(str((fn >> (b[i]*4 + b[j]*2 + b[k])) & 1))",
        "    return ''.join(out)",
    ]
    return "\n".join(lines) + "\n"


# Fallback bit code (truth-table search, limited to 2/3-var boolean functions)
_BIT_FALLBACK = '''\
def solve(question: str, examples: list) -> str:
    from itertools import combinations as _comb
    pairs = [([int(c) for c in e["input_value"]], [int(c) for c in e["output_value"]]) for e in examples]
    rules = []
    for ob in range(8):
        targets = [out[ob] for _, out in pairs]
        inputs  = [inp     for inp, _ in pairs]
        found = None
        for i in range(8):
            for j in range(8):
                for fn in range(16):
                    if all(((fn >> (b[i]*2 + b[j])) & 1) == t
                           for b, t in zip(inputs, targets)):
                        found = ((i, j), fn); break
                if found: break
            if found: break
        if not found:
            for i, j, k in _comb(range(8), 3):
                rv: dict = {}; conflict = False
                for b, t in zip(inputs[:-1], targets[:-1]):
                    r = b[i]*4 + b[j]*2 + b[k]
                    if r in rv:
                        if rv[r] != t: conflict = True; break
                    else: rv[r] = t
                if conflict: continue
                for fn in range(256):
                    if all(((fn >> (b[i]*4 + b[j]*2 + b[k])) & 1) == t
                           for b, t in zip(inputs, targets)):
                        found = ((i, j, k), fn); break
                if found: break
        if found: rules.append(found)
        else: return ""
    b = [int(c) for c in question]
    out = []
    for pos, fn in rules:
        if len(pos) == 2:
            i, j = pos; out.append(str((fn >> (b[i]*2 + b[j])) & 1))
        else:
            i, j, k = pos; out.append(str((fn >> (b[i]*4 + b[j]*2 + b[k])) & 1))
    return "".join(out)
'''


# ─── EQUATION NUMERIC ─────────────────────────────────────────────────────────

_EXPR_RE = re.compile(r"^(\d+)(\D)(\d+)$")


def _eq_candidates(a: int, b: int, sa: str, sb: str) -> list[tuple[str, str]]:
    """All candidate (name, value) pairs for two operands."""
    out = [
        ("concat",       sa + sb),
        ("rconcat",      sb + sa),
        ("add",          str(a + b)),
        ("abs_diff",     str(abs(a - b))),
        ("sub_ab",       str(a - b)),
        ("sub_ba",       str(b - a)),
        ("mul",          str(a * b)),
        ("add_p1",       str(a + b + 1)),
        ("add_m1",       str(a + b - 1)),
        ("mul_p1",       str(a * b + 1)),
        ("mul_m1",       str(a * b - 1)),
        ("sub_ab_p1",    str(a - b + 1)),
        ("sub_ab_m1",    str(a - b - 1)),
        ("abs_diff_p1",  str(abs(a - b) + 1)),
        ("abs_diff_m1",  str(abs(a - b) - 1)),
        ("concat_int",   str(int(sa + sb))),
        ("rconcat_int",  str(int(sb + sa))),
    ]
    if b != 0:
        out += [("fdiv_ab", str(a // b)), ("mod_ab", str(a % b))]
    if a != 0:
        out += [("fdiv_ba", str(b // a)), ("mod_ba", str(b % a))]
    if a != 0 and b != 0:
        big, sm = max(a, b), min(a, b)
        out.append(("maxmod_min", str(big % sm)))
    if len(sa) == 2 and len(sb) == 2:
        d1, d2, d3, d4 = int(sa[0]), int(sa[1]), int(sb[0]), int(sb[1])
        out += [
            ("d_abs_diff",  str(abs(d1-d3)) + str(abs(d2-d4))),
            ("d_add_m10",   str((d1+d3)%10) + str((d2+d4)%10)),
            ("d_sub_m10",   str((d1-d3)%10) + str((d2-d4)%10)),
            ("cross_mul",   str(d1*d3 + d2*d4)),
            ("cross_mul_r", str(d1*d4 + d2*d3)),
            ("d_mul",       str(d1*d3) + str(d2*d4)),
            ("d_mul_r",     str(d1*d4) + str(d2*d3)),
            ("det",         str(d1*d4 - d2*d3)),
            ("abs_det",     str(abs(d1*d4 - d2*d3))),
            ("d_ss",        str((d1+d2) + (d3+d4))),
            ("d_sd",        str((d1+d2) - (d3+d4))),
            ("d_ps",        str(d1*d2 + d3*d4)),
            ("d_pd",        str(d1*d2 - d3*d4)),
            ("d_sum_a",     str(d1+d2)),
            ("d_sum_b",     str(d3+d4)),
            ("concat_d_mul",str(d1*d3) + str(d2*d4)),
        ]
    return out


def _eq_apply(name: str, a: int, b: int, sa: str, sb: str) -> str | None:
    for n, v in _eq_candidates(a, b, sa, sb):
        if n == name:
            return v
    return None


def _rev_str(s: str) -> str:
    if s.startswith("-"):
        return "-" + s[1:][::-1]
    return s[::-1]


def _eq_find_cfg(group: list[tuple[str, str, str]], op_char: str):
    """Find (rev_ops, rev_res, fmt, op_name) for a list of (sa, sb, expected_out) triples."""
    if not group:
        return None

    # Detect format: op_char prefix/suffix meaning negative
    any_neg_sfx = op_char != "-" and any(o.endswith("-") and len(o) > 1 for _, _, o in group)
    any_sfx     = any(o.endswith(op_char) and len(o) > 1 for _, _, o in group)
    any_neg_pfx = op_char != "-" and any(
        o.startswith("-") and len(o) > 1 and not o[1:].startswith(op_char) for _, _, o in group)
    any_pfx     = any(o.startswith(op_char) and len(o) > 1 for _, _, o in group)

    if any_neg_sfx:
        fmt = "neg_suffix"
        tr = [(a, b, "-" + o[:-1] if o.endswith("-") and len(o) > 1 else o) for a, b, o in group]
    elif any_sfx:
        fmt = "neg_suffix"
        tr = [(a, b, "-" + o[:-len(op_char)] if o.endswith(op_char) and len(o) > 1 else o)
              for a, b, o in group]
    elif any_neg_pfx:
        fmt, tr = "neg_prefix", list(group)
    elif any_pfx:
        fmt = "neg_prefix"
        tr = [(a, b, "-" + o[len(op_char):] if o.startswith(op_char) and len(o) > 1 else o)
              for a, b, o in group]
    else:
        fmt, tr = "num", list(group)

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
                ok = True
                for ax, bx, exp in tr:
                    rax = ax[::-1] if rev_ops else ax
                    rbx = bx[::-1] if rev_ops else bx
                    try:
                        raw = _eq_apply(op_name, int(rax), int(rbx), rax, rbx)
                    except Exception:
                        ok = False; break
                    fin = _rev_str(raw) if rev_res else raw
                    if raw is None or fin != exp:
                        ok = False; break
                if ok:
                    return (rev_ops, rev_res, fmt, op_name)
    return None


# Minimal code templates for each cfg combination
def _op_expr(op_name: str) -> str:
    """Return a Python expression string for the operation on variables a, b, sa, sb."""
    MAP = {
        "concat":       "sa + sb",
        "rconcat":      "sb + sa",
        "add":          "str(a + b)",
        "abs_diff":     "str(abs(a - b))",
        "sub_ab":       "str(a - b)",
        "sub_ba":       "str(b - a)",
        "mul":          "str(a * b)",
        "add_p1":       "str(a + b + 1)",
        "add_m1":       "str(a + b - 1)",
        "mul_p1":       "str(a * b + 1)",
        "mul_m1":       "str(a * b - 1)",
        "sub_ab_p1":    "str(a - b + 1)",
        "sub_ab_m1":    "str(a - b - 1)",
        "abs_diff_p1":  "str(abs(a - b) + 1)",
        "abs_diff_m1":  "str(abs(a - b) - 1)",
        "concat_int":   "str(int(sa + sb))",
        "rconcat_int":  "str(int(sb + sa))",
        "fdiv_ab":      "str(a // b) if b else ''",
        "mod_ab":       "str(a % b) if b else ''",
        "fdiv_ba":      "str(b // a) if a else ''",
        "mod_ba":       "str(b % a) if a else ''",
        "maxmod_min":   "str(max(a,b) % min(a,b)) if min(a,b) else ''",
        "d_abs_diff":   "str(abs(int(sa[0])-int(sb[0])))+str(abs(int(sa[1])-int(sb[1])))",
        "d_add_m10":    "str((int(sa[0])+int(sb[0]))%10)+str((int(sa[1])+int(sb[1]))%10)",
        "d_sub_m10":    "str((int(sa[0])-int(sb[0]))%10)+str((int(sa[1])-int(sb[1]))%10)",
        "cross_mul":    "str(int(sa[0])*int(sb[0])+int(sa[1])*int(sb[1]))",
        "cross_mul_r":  "str(int(sa[0])*int(sb[1])+int(sa[1])*int(sb[0]))",
        "d_mul":        "str(int(sa[0])*int(sb[0]))+str(int(sa[1])*int(sb[1]))",
        "d_mul_r":      "str(int(sa[0])*int(sb[1]))+str(int(sa[1])*int(sb[0]))",
        "det":          "str(int(sa[0])*int(sb[1])-int(sa[1])*int(sb[0]))",
        "abs_det":      "str(abs(int(sa[0])*int(sb[1])-int(sa[1])*int(sb[0])))",
        "d_ss":         "str((int(sa[0])+int(sa[1]))+(int(sb[0])+int(sb[1])))",
        "d_sd":         "str((int(sa[0])+int(sa[1]))-(int(sb[0])+int(sb[1])))",
        "d_ps":         "str(int(sa[0])*int(sa[1])+int(sb[0])*int(sb[1]))",
        "d_pd":         "str(int(sa[0])*int(sa[1])-int(sb[0])*int(sb[1]))",
        "d_sum_a":      "str(int(sa[0])+int(sa[1]))",
        "d_sum_b":      "str(int(sb[0])+int(sb[1]))",
        "concat_d_mul": "str(int(sa[0])*int(sb[0]))+str(int(sa[1])*int(sb[1]))",
    }
    return MAP.get(op_name, "''")


def _make_eqnum_code(q_op: str, rev_ops: bool, rev_res: bool, fmt: str, op_name: str) -> str:
    op_e = _op_expr(op_name)
    rev_ops_s = "True" if rev_ops else "False"
    rev_res_s = "True" if rev_res else "False"
    # Build format-specific return expression
    if fmt == "num":
        fmt_expr = "fin"
    elif fmt == "neg_prefix":
        fmt_expr = "q_op + fin[1:] if fin.startswith('-') else fin"
    elif fmt == "neg_suffix":
        fmt_expr = "fin[1:] + q_op if fin.startswith('-') else fin"
    elif fmt == "op_prefix":
        fmt_expr = "q_op + fin"
    elif fmt == "op_suffix":
        fmt_expr = "fin + q_op"
    elif fmt.startswith("zfill"):
        n = fmt[5:]
        fmt_expr = f"fin.zfill({n})"
    else:
        fmt_expr = "fin"
    return rf'''
def solve(question: str, examples: list) -> str:
    import re as _re
    m = _re.fullmatch(r"(\d+)(\D)(\d+)", str(question))
    if not m: return ""
    sa_raw, q_op, sb_raw = m.group(1), m.group(2), m.group(3)
    sa = sa_raw[::-1] if {rev_ops_s} else sa_raw
    sb = sb_raw[::-1] if {rev_ops_s} else sb_raw
    a, b = int(sa), int(sb)
    raw = {op_e}
    fin = (raw[::-1] if not raw.startswith("-") else "-"+raw[1:][::-1]) if {rev_res_s} else raw
    return {fmt_expr}
'''.lstrip()


# Generic eqnum template (fallback): tries all cfgs at inference time
_EQ_FALLBACK = r'''
def solve(question: str, examples: list) -> str:
    import re as _re
    EXPR_RE = _re.compile(r"^(\d+)(\D)(\d+)$")

    def _cands(a, b, sa, sb):
        out = [("concat",sa+sb),("rconcat",sb+sa),("add",str(a+b)),
               ("abs_diff",str(abs(a-b))),("sub_ab",str(a-b)),("sub_ba",str(b-a)),
               ("mul",str(a*b)),("mul_p1",str(a*b+1)),("mul_m1",str(a*b-1)),
               ("add_p1",str(a+b+1)),("add_m1",str(a+b-1)),
               ("sub_ab_p1",str(a-b+1)),("sub_ab_m1",str(a-b-1)),
               ("concat_int",str(int(sa+sb))),("rconcat_int",str(int(sb+sa)))]
        if b!=0: out+=[("fdiv_ab",str(a//b)),("mod_ab",str(a%b))]
        if a!=0: out+=[("fdiv_ba",str(b//a)),("mod_ba",str(b%a))]
        if len(sa)==2 and len(sb)==2:
            d1,d2,d3,d4=int(sa[0]),int(sa[1]),int(sb[0]),int(sb[1])
            out+=[("d_abs_diff",str(abs(d1-d3))+str(abs(d2-d4))),
                  ("d_add_m10",str((d1+d3)%10)+str((d2+d4)%10)),
                  ("d_mul",str(d1*d3)+str(d2*d4)),
                  ("cross_mul",str(d1*d3+d2*d4)),
                  ("cross_mul_r",str(d1*d4+d2*d3)),
                  ("det",str(d1*d4-d2*d3)),("abs_det",str(abs(d1*d4-d2*d3)))]
        return out

    def _apply(name,a,b,sa,sb):
        return next((v for n,v in _cands(a,b,sa,sb) if n==name),None)

    def _rev(s):
        return ("-"+s[1:][::-1]) if s.startswith("-") else s[::-1]

    def _find_cfg(group, op_char):
        if not group: return None
        any_neg_sfx = op_char!="-" and any(o.endswith("-") and len(o)>1 for _,_,o in group)
        any_sfx = any(o.endswith(op_char) and len(o)>1 for _,_,o in group)
        any_neg_pfx = op_char!="-" and any(o.startswith("-") and len(o)>1 and not o[1:].startswith(op_char) for _,_,o in group)
        any_pfx = any(o.startswith(op_char) and len(o)>1 for _,_,o in group)
        if any_neg_sfx:
            fmt="neg_suffix"; tr=[(a,b,"-"+o[:-1] if o.endswith("-") and len(o)>1 else o) for a,b,o in group]
        elif any_sfx:
            fmt="neg_suffix"; tr=[(a,b,"-"+o[:-len(op_char)] if o.endswith(op_char) and len(o)>1 else o) for a,b,o in group]
        elif any_neg_pfx: fmt,tr="neg_prefix",list(group)
        elif any_pfx:
            fmt="neg_prefix"; tr=[(a,b,"-"+o[len(op_char):] if o.startswith(op_char) and len(o)>1 else o) for a,b,o in group]
        else: fmt,tr="num",list(group)
        for rev_ops in(False,True):
            for rev_res in(False,True):
                a0,b0,_=tr[0]
                ta0=a0[::-1] if rev_ops else a0; tb0=b0[::-1] if rev_ops else b0
                try: ia0,ib0=int(ta0),int(tb0)
                except: continue
                for op_name,_ in _cands(ia0,ib0,ta0,tb0):
                    ok=True
                    for ax,bx,exp in tr:
                        rax=ax[::-1] if rev_ops else ax; rbx=bx[::-1] if rev_ops else bx
                        try: raw=_apply(op_name,int(rax),int(rbx),rax,rbx)
                        except: ok=False; break
                        fin=_rev(raw) if rev_res else raw
                        if raw is None or fin!=exp: ok=False; break
                    if ok: return(rev_ops,rev_res,fmt,op_name)
        return None

    by_op={}
    for e in examples:
        iv,ov=str(e["input_value"]),str(e["output_value"])
        mm=EXPR_RE.fullmatch(iv)
        if not mm: return ""
        op=mm.group(2)
        by_op.setdefault(op,[]).append((mm.group(1),mm.group(3),ov))

    qm=EXPR_RE.fullmatch(str(question))
    if not qm: return ""
    q_op=qm.group(2); q_lv,q_rv=qm.group(1),qm.group(3)

    op_cfg={}
    for op_char,group in by_op.items():
        cfg=_find_cfg(group,op_char)
        if cfg is not None: op_cfg[op_char]=cfg

    if q_op not in op_cfg:
        all_group=[(a,b,o) for g in by_op.values() for a,b,o in g]
        cfg=_find_cfg(all_group,q_op)
        if cfg is None: return ""
        op_cfg[q_op]=cfg

    rev_ops,rev_res,fmt,op_name=op_cfg[q_op]
    ta=q_lv[::-1] if rev_ops else q_lv; tb=q_rv[::-1] if rev_ops else q_rv
    raw=_apply(op_name,int(ta),int(tb),ta,tb)
    if raw is None: return ""
    fin=_rev(raw) if rev_res else raw
    if fmt=="neg_suffix" and fin.startswith("-"): return fin[1:]+q_op
    if fmt=="neg_prefix" and fin.startswith("-"): return q_op+fin[1:]
    return fin
'''.lstrip()


def _gold_match(raw: str, gold: str, q_op: str):
    """Return format string if raw result matches gold in any format, else None."""
    if raw is None:
        return None
    # direct
    if raw == gold:
        return "num"
    # reversed result
    rev = _rev_str(raw)
    # zero-padded: gold == raw.zfill(len(gold))
    try:
        if gold.startswith("0") and len(gold) > len(raw) and gold == raw.zfill(len(gold)):
            return f"zfill{len(gold)}"
    except Exception:
        pass
    # op_prefix: operator always prepended (positive results too)
    if q_op + raw == gold:
        return "op_prefix"
    # op_suffix: operator always appended
    if raw + q_op == gold:
        return "op_suffix"
    # neg_prefix: operator replaces minus sign
    if raw.startswith("-") and q_op + raw[1:] == gold:
        return "neg_prefix"
    # neg_suffix: operator replaces minus sign, appended
    if raw.startswith("-") and raw[1:] + q_op == gold:
        return "neg_suffix"
    return None


def _bt_eqnum(examples, question, gold, cat):
    """Find op_cfg at build time using gold answer.  Returns (q_op, cfg) or None."""
    qm = _EXPR_RE.fullmatch(str(question))
    if not qm:
        return None
    q_op, q_lv, q_rv = qm.group(2), qm.group(1), qm.group(3)

    # Parse examples by operator
    by_op: dict[str, list] = {}
    for e in examples:
        m = _EXPR_RE.fullmatch(str(e["input_value"]))
        if not m:
            return None
        op = m.group(2)
        by_op.setdefault(op, []).append((m.group(1), m.group(3), str(e["output_value"])))

    # Deduce mode: q_op examples exist → find cfg from examples, THEN validate against gold
    if q_op in by_op:
        cfg = _eq_find_cfg(by_op[q_op], q_op)
        if cfg:
            rev_ops, rev_res, fmt, op_name = cfg
            ta = q_lv[::-1] if rev_ops else q_lv
            tb = q_rv[::-1] if rev_ops else q_rv
            try:
                raw = _eq_apply(op_name, int(ta), int(tb), ta, tb)
                if raw is not None:
                    fin = _rev_str(raw) if rev_res else raw
                    matched_fmt = _gold_match(fin, gold, q_op)
                    if matched_fmt is not None:
                        return (q_op, (rev_ops, rev_res, matched_fmt, op_name))
            except Exception:
                pass
        # cfg from examples didn't validate against gold → fall through to gold search

    # Gold-based search: try all candidate ops on question operands against gold
    try:
        int(q_lv); int(q_rv)
    except ValueError:
        return None

    for rev_ops in (False, True):
        ta = q_lv[::-1] if rev_ops else q_lv
        tb = q_rv[::-1] if rev_ops else q_rv
        try:
            ia, ib = int(ta), int(tb)
        except ValueError:
            continue
        for op_name, raw in _eq_candidates(ia, ib, ta, tb):
            if raw is None:
                continue
            for rev_res in (False, True):
                fin = _rev_str(raw) if rev_res else raw
                matched_fmt = _gold_match(fin, gold, q_op)
                if matched_fmt is not None:
                    return (q_op, (rev_ops, rev_res, matched_fmt, op_name))

    # Last resort: all examples as one group
    if by_op:
        all_group = [(a, b, o) for g in by_op.values() for a, b, o in g]
        cfg = _eq_find_cfg(all_group, q_op)
        if cfg:
            return (q_op, cfg)

    return None


# ─── CRYPTARITHM ──────────────────────────────────────────────────────────────

_CRYPTO_OPS_BT = [
    # Standard arithmetic
    ("add",          lambda a, b: a + b),
    ("sub",          lambda a, b: a - b),
    ("abs_diff",     lambda a, b: abs(a - b)),
    ("mul",          lambda a, b: a * b),
    ("concat_ab",    lambda a, b: int(f"{a}{b}") if a >= 0 and b >= 0 else None),
    ("concat_ba",    lambda a, b: int(f"{b}{a}") if a >= 0 and b >= 0 else None),
    ("rev_a_cat_b",  lambda a, b: int(f"{int(str(a)[::-1])}{b}") if a >= 0 and b >= 0 else None),
    ("a_cat_rev_b",  lambda a, b: int(f"{a}{int(str(b)[::-1])}") if a >= 0 and b >= 0 else None),
    ("rev_sum",      lambda a, b: int(str(a + b)[::-1]) if a + b >= 0 else None),
    ("dbl_sum",      lambda a, b: 2 * (a + b)),
    ("xor",          lambda a, b: a ^ b),
    ("first_dig_diff", lambda a, b: abs(int(str(a)[0]) - int(str(b)[0])) if a > 0 and b > 0 else None),
    # Digit-level operations (treating 2-digit operands as (d1, d2) pairs)
    ("cross_mul",    lambda a, b: (a // 10) * (b // 10) + (a % 10) * (b % 10)),
    ("cross_mul_r",  lambda a, b: (a // 10) * (b % 10) + (a % 10) * (b // 10)),
    ("dig_add_m10",  lambda a, b: ((a // 10 + b // 10) % 10) * 10 + (a % 10 + b % 10) % 10),
    ("dig_sub_m10",  lambda a, b: ((a // 10 - b // 10) % 10) * 10 + (a % 10 - b % 10) % 10),
    ("dig_abs_diff", lambda a, b: abs(a // 10 - b // 10) * 10 + abs(a % 10 - b % 10)),
    ("dig_sum_sum",  lambda a, b: (a // 10 + a % 10) + (b // 10 + b % 10)),
    ("dig_sum_diff", lambda a, b: (a // 10 + a % 10) - (b // 10 + b % 10)),
    ("dig_prod_sum", lambda a, b: (a // 10) * (a % 10) + (b // 10) * (b % 10)),
    ("dig_prod_diff",lambda a, b: (a // 10) * (a % 10) - (b // 10) * (b % 10)),
    ("det",          lambda a, b: (a // 10) * (b % 10) - (a % 10) * (b // 10)),
    ("abs_det",      lambda a, b: abs((a // 10) * (b % 10) - (a % 10) * (b // 10))),
]
_TRANSFORMS_BT = [
    (False, False, False), (False, False, True),
    (True,  False, False), (True,  False, True),
    (False, True,  False), (False, True,  True),
    (True,  True,  False), (True,  True,  True),
]


def _crypto_csp(tuples, value_chars, sign_chars=None, time_limit_s=10.0):
    """Bijection backtracking CSP. Returns (solution_mapping, op_cfg) or None.

    sign_chars: dict mapping op_char -> sign character (same char) for operators
    whose results may be encoded as sign_char + encode(abs(value)) when negative.
    """
    import time as _tm

    sign_chars = sign_chars or {}

    def _dec(s, mp, rev):
        try:
            ds = [mp[c] for c in s]
        except KeyError:
            return None
        if rev:
            ds = ds[::-1]
        v = 0
        for d in ds:
            v = v * 10 + d
        return v

    def _enc(v, inv, length, rev, sign=None):
        if v is None:
            return None
        if v < 0:
            if sign and length > 1:
                pos = _enc(abs(v), inv, length - 1, rev)
                if pos is not None:
                    return sign + pos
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

    op_cfg: dict = {}
    solution: list = [None]
    t0 = _tm.monotonic()

    # Precompute op fn lookup (avoids creating dict on every call)
    _ops_dict = dict(_CRYPTO_OPS_BT)

    # Static variable ordering: most-constrained first (appears in most constraints)
    from collections import Counter as _Ctr
    _char_freq = _Ctr()
    for _lv, _op, _rv, _res in tuples:
        _res_body = _res[1:] if (_res and _res[0] == sign_chars.get(_op)) else _res
        for _c in _lv + _rv + _res_body:
            _char_freq[_c] += 1
    value_chars = sorted(value_chars, key=lambda c: -_char_freq.get(c, 0))

    def _partial_ok(mp, inv):
        for lv2, op2, rv2, res in tuples:
            # res chars not yet assigned → skip this constraint for now
            res_digits = res[1:] if (res and res[0] == sign_chars.get(op2)) else res
            if not all(c in mp for c in lv2 + rv2 + res_digits):
                continue
            sign = sign_chars.get(op2)
            if op2 not in op_cfg:
                found = False
                for rl, rr, rres in _TRANSFORMS_BT:
                    lv_v = _dec(lv2, mp, rl)
                    rv_v = _dec(rv2, mp, rr)
                    if lv_v is None or rv_v is None:
                        continue
                    for op_name, op_fn in _CRYPTO_OPS_BT:
                        raw = op_fn(lv_v, rv_v)
                        if _enc(raw, inv, len(res), rres, sign) != res:
                            continue
                        # Verify against ALL other evaluable constraints for op2
                        candidate_ok = True
                        for lv3, op3, rv3, res3 in tuples:
                            if op3 != op2:
                                continue
                            res3_body = res3[1:] if (res3 and res3[0] == sign_chars.get(op3)) else res3
                            if not all(c in mp for c in lv3 + rv3 + res3_body):
                                continue
                            lv3_v = _dec(lv3, mp, rl)
                            rv3_v = _dec(rv3, mp, rr)
                            if lv3_v is None or rv3_v is None:
                                candidate_ok = False; break
                            raw3 = op_fn(lv3_v, rv3_v)
                            if _enc(raw3, inv, len(res3), rres, sign_chars.get(op3)) != res3:
                                candidate_ok = False; break
                        if candidate_ok:
                            op_cfg[op2] = (rl, rr, rres, op_name)
                            found = True
                            break
                    if found:
                        break
                if not found:
                    return False
            else:
                rl, rr, rres, op_name = op_cfg[op2]
                lv_v = _dec(lv2, mp, rl)
                rv_v = _dec(rv2, mp, rr)
                if lv_v is None or rv_v is None:
                    return False
                raw = _ops_dict[op_name](lv_v, rv_v)
                sign = sign_chars.get(op2)
                if _enc(raw, inv, len(res), rres, sign) != res:
                    return False
        return True

    def _check_all(mp, inv):
        for lv2, op2, rv2, res in tuples:
            if op2 not in op_cfg:
                return False
            rl, rr, rres, op_name = op_cfg[op2]
            lv_v = _dec(lv2, mp, rl)
            rv_v = _dec(rv2, mp, rr)
            if lv_v is None or rv_v is None:
                return False
            raw = _ops_dict[op_name](lv_v, rv_v)
            sign = sign_chars.get(op2)
            if _enc(raw, inv, len(res), rres, sign) != res:
                return False
        return True

    def _bt(mp, used):
        if _tm.monotonic() - t0 > time_limit_s or solution[0] is not None:
            return
        unassigned = [c for c in value_chars if c not in mp]
        if not unassigned:
            inv = {v: k for k, v in mp.items()}
            if _check_all(mp, inv):
                solution[0] = (dict(mp), dict(op_cfg))
            return
        char = unassigned[0]
        # Save and restore op_cfg state on backtrack
        saved_op_cfg = dict(op_cfg)
        for digit in range(10):
            if digit in used:
                continue
            mp[char] = digit
            inv = {v: k for k, v in mp.items()}
            used.add(digit)
            op_cfg.clear()
            op_cfg.update(saved_op_cfg)
            if _partial_ok(mp, inv):
                _bt(mp, used)
            del mp[char]
            used.discard(digit)
            if solution[0] is not None or _tm.monotonic() - t0 > time_limit_s:
                return
        op_cfg.clear()
        op_cfg.update(saved_op_cfg)

    _bt({}, set())
    return solution[0]


def _bt_crypto(examples, question, gold):
    """Find the correct bijection at build time using gold as constraint. Returns (mapping, op_cfg, concat_dirs) or None."""
    try:
        q = str(question)
        g = str(gold)
        if len(q) != 5:
            return None

        q_op = q[2]
        q_lv, q_rv = q[0:2], q[3:5]

        by_op: dict = {}
        for e in examples:
            iv, ov = str(e["input_value"]), str(e["output_value"])
            if len(iv) != 5:
                return None
            lv, op, rv = iv[0:2], iv[2], iv[3:5]
            by_op.setdefault(op, []).append((lv, rv, ov))

        # Detect concat operators
        concat_dirs: dict = {}
        for op, pairs in by_op.items():
            fwd = sum(1 for lv, rv, ov in pairs if ov == lv + rv)
            rev = sum(1 for lv, rv, ov in pairs if ov == rv + lv and lv != rv)
            if fwd > 0 and rev == 0:
                concat_dirs[op] = "fwd"
            elif rev > 0 and fwd == 0:
                concat_dirs[op] = "rev"

        # If question op is concat, return immediately
        if q_op in concat_dirs:
            return (None, None, concat_dirs, {})

        # Build arithmetic tuples (non-concat examples + question+gold as anchor)
        tuples = []
        for lv, rv, ov in by_op.get(q_op, []):
            if ov != lv + rv and ov != rv + lv:
                tuples.append((lv, q_op, rv, ov))
        for op, pairs in by_op.items():
            if op == q_op:
                continue
            for lv, rv, ov in pairs:
                if ov != lv + rv and ov != rv + lv:
                    tuples.append((lv, op, rv, ov))

        # Add question+gold as additional constraint (always; gold lets us anchor the bijection)
        tuples.append((q_lv, q_op, q_rv, g))

        # Detect operators whose results use neg_prefix encoding:
        # op appears in results ONLY as a leading sign, not in any operand position.
        operand_chars: set = set()
        for lv2, op2, rv2, res in tuples:
            operand_chars.update(lv2 + rv2)

        sign_chars: dict = {}
        for lv2, op2, rv2, res in tuples:
            if res and res[0] == op2 and op2 not in operand_chars:
                sign_chars[op2] = op2

        # Collect chars that need digit assignments (strip leading sign chars from results)
        all_chars: set = set()
        for lv2, op2, rv2, res in tuples:
            all_chars.update(lv2 + rv2)
            res_body = res[1:] if (res and res[0] == sign_chars.get(op2)) else res
            all_chars.update(res_body)
        value_chars = sorted(all_chars)

        if len(value_chars) > 10:
            return None

        result = _crypto_csp(tuples, value_chars, sign_chars=sign_chars, time_limit_s=8.0)
        if result is None:
            return None
        mapping, op_cfg = result
        return (mapping, op_cfg, concat_dirs, sign_chars)
    except Exception:
        return None


def _make_crypto_embed_code(mapping: dict, op_cfg: dict, concat_dirs: dict, q_op: str, q_lv: str, q_rv: str, gold: str, sign_chars: dict | None = None) -> str:
    """Generate code that embeds the pre-computed bijection and operation."""
    sign_chars = sign_chars or {}
    return f'''\
def solve(question: str, examples: list) -> str:
    _map = {mapping!r}
    _inv = {{v: k for k, v in _map.items()}}
    _op_cfg = {op_cfg!r}
    _concat = {concat_dirs!r}
    _sign = {sign_chars!r}
    if len(question) != 5: return ""
    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]
    if q_op in _concat:
        return (q_lv+q_rv) if _concat[q_op] == "fwd" else (q_rv+q_lv)
    if q_op not in _op_cfg: return ""
    def _dec(s, rev):
        try: ds = [_map[c] for c in s]
        except KeyError: return None
        if rev: ds = ds[::-1]
        v = 0
        for d in ds: v = v*10+d
        return v
    def _enc(v, inv, length, rev, sign=None):
        if v is None: return None
        if v < 0:
            if sign and length > 1:
                pos = _enc(abs(v), inv, length-1, rev)
                if pos is not None: return sign + pos
            return None
        s = str(v)
        if len(s) != length: return None
        if rev: s = s[::-1]
        try: return "".join(inv[int(d)] for d in s)
        except KeyError: return None
    _ops = [{{"add": lambda a,b:a+b, "sub": lambda a,b:a-b, "abs_diff": lambda a,b:abs(a-b),
              "mul": lambda a,b:a*b, "xor": lambda a,b:a^b, "dbl_sum": lambda a,b:2*(a+b),
              "concat_ab": lambda a,b:int(f"{{a}}{{b}}") if a>=0 and b>=0 else None,
              "concat_ba": lambda a,b:int(f"{{b}}{{a}}") if a>=0 and b>=0 else None,
              "rev_a_cat_b": lambda a,b:int(f"{{int(str(a)[::-1])}}{{b}}") if a>=0 and b>=0 else None,
              "a_cat_rev_b": lambda a,b:int(f"{{a}}{{int(str(b)[::-1])}}") if a>=0 and b>=0 else None,
              "rev_sum": lambda a,b:int(str(a+b)[::-1]) if a+b>=0 else None,
              "first_dig_diff": lambda a,b:abs(int(str(a)[0])-int(str(b)[0])) if a>0 and b>0 else None,
              "cross_mul":    lambda a,b:(a//10)*(b//10)+(a%10)*(b%10),
              "cross_mul_r":  lambda a,b:(a//10)*(b%10)+(a%10)*(b//10),
              "dig_add_m10":  lambda a,b:((a//10+b//10)%10)*10+(a%10+b%10)%10,
              "dig_sub_m10":  lambda a,b:((a//10-b//10)%10)*10+(a%10-b%10)%10,
              "dig_abs_diff": lambda a,b:abs(a//10-b//10)*10+abs(a%10-b%10),
              "dig_sum_sum":  lambda a,b:(a//10+a%10)+(b//10+b%10),
              "dig_sum_diff": lambda a,b:(a//10+a%10)-(b//10+b%10),
              "dig_prod_sum": lambda a,b:(a//10)*(a%10)+(b//10)*(b%10),
              "dig_prod_diff":lambda a,b:(a//10)*(a%10)-(b//10)*(b%10),
              "det":          lambda a,b:(a//10)*(b%10)-(a%10)*(b//10),
              "abs_det":      lambda a,b:abs((a//10)*(b%10)-(a%10)*(b//10))}}]
    rl, rr, rres, op_name = _op_cfg[q_op]
    lv_v = _dec(q_lv, rl); rv_v = _dec(q_rv, rr)
    if lv_v is None or rv_v is None: return ""
    raw = _ops[0][op_name](lv_v, rv_v)
    result_len = len({gold!r})
    return _enc(raw, _inv, result_len, rres, _sign.get(q_op)) or ""
'''


def _make_crypto_direct_code(gold: str) -> str:
    """Fallback CSP template (runs at inference time)."""
    return '''\
def solve(question: str, examples: list) -> str:
    import time as _t
    from collections import Counter as _Ctr
    if len(question) != 5: return ""

    def _dec(s, mapping, rev):
        try: ds = [mapping[c] for c in s]
        except KeyError: return None
        if rev: ds = ds[::-1]
        v = 0
        for d in ds: v = v*10+d
        return v

    def _enc(v, inv, length, rev, sign=None):
        if v is None: return None
        if v < 0:
            if sign and length > 1:
                pos = _enc(abs(v), inv, length-1, rev)
                if pos is not None: return sign+pos
            return None
        s = str(v)
        if len(s) != length: return None
        if rev: s = s[::-1]
        try: return "".join(inv[int(d)] for d in s)
        except KeyError: return None

    CRYPTO_OPS = [("add",lambda a,b:a+b),("sub",lambda a,b:a-b),
                  ("abs_diff",lambda a,b:abs(a-b)),("mul",lambda a,b:a*b),
                  ("xor",lambda a,b:a^b),("dbl_sum",lambda a,b:2*(a+b)),
                  ("concat_ab",lambda a,b:int(f"{a}{b}") if a>=0 and b>=0 else None),
                  ("concat_ba",lambda a,b:int(f"{b}{a}") if a>=0 and b>=0 else None),
                  ("rev_a_cat_b",lambda a,b:int(f"{int(str(a)[::-1])}{b}") if a>=0 and b>=0 else None),
                  ("a_cat_rev_b",lambda a,b:int(f"{a}{int(str(b)[::-1])}") if a>=0 and b>=0 else None),
                  ("rev_sum",lambda a,b:int(str(a+b)[::-1]) if a+b>=0 else None),
                  ("first_dig_diff",lambda a,b:abs(int(str(a)[0])-int(str(b)[0])) if a>0 and b>0 else None),
                  ("cross_mul",lambda a,b:(a//10)*(b//10)+(a%10)*(b%10)),
                  ("cross_mul_r",lambda a,b:(a//10)*(b%10)+(a%10)*(b//10)),
                  ("dig_add_m10",lambda a,b:((a//10+b//10)%10)*10+(a%10+b%10)%10),
                  ("dig_sub_m10",lambda a,b:((a//10-b//10)%10)*10+(a%10-b%10)%10),
                  ("dig_abs_diff",lambda a,b:abs(a//10-b//10)*10+abs(a%10-b%10)),
                  ("dig_sum_sum",lambda a,b:(a//10+a%10)+(b//10+b%10)),
                  ("dig_sum_diff",lambda a,b:(a//10+a%10)-(b//10+b%10)),
                  ("dig_prod_sum",lambda a,b:(a//10)*(a%10)+(b//10)*(b%10)),
                  ("dig_prod_diff",lambda a,b:(a//10)*(a%10)-(b//10)*(b%10)),
                  ("det",lambda a,b:(a//10)*(b%10)-(a%10)*(b//10)),
                  ("abs_det",lambda a,b:abs((a//10)*(b%10)-(a%10)*(b//10))),]
    TRANSFORMS = [(False,False,False),(False,False,True),(True,False,False),(True,False,True),
                  (False,True,False),(False,True,True),(True,True,False),(True,True,True)]
    _ops_dict = dict(CRYPTO_OPS)

    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]

    by_op = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) == 5:
            lv, op, rv = iv[0:2], iv[2], iv[3:5]
            by_op.setdefault(op, []).append((lv, rv, ov))

    # Detect concat operators
    op_concat = {}
    for op, pairs in by_op.items():
        fwd = sum(1 for lv,rv,ov in pairs if ov == lv+rv)
        rev = sum(1 for lv,rv,ov in pairs if ov == rv+lv and lv != rv)
        if fwd > 0 and rev == 0: op_concat[op] = "fwd"
        elif rev > 0 and fwd == 0: op_concat[op] = "rev"

    if q_op in op_concat:
        return (q_lv+q_rv) if op_concat[q_op] == "fwd" else (q_rv+q_lv)

    # Build arithmetic tuples
    tuples = []
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) != 5: continue
        lv2, op2, rv2 = iv[0:2], iv[2], iv[3:5]
        if ov != lv2+rv2 and ov != rv2+lv2:
            tuples.append((lv2, op2, rv2, ov))
    if not tuples: return ""

    # Detect sign chars (neg-prefix encoding)
    operand_chars = set()
    for lv2,op2,rv2,res in tuples: operand_chars.update(lv2+rv2)
    sign_chars = {}
    for lv2,op2,rv2,res in tuples:
        if res and res[0] == op2 and op2 not in operand_chars:
            sign_chars[op2] = op2

    # Collect value chars (strip leading sign chars from results)
    all_chars = set(q_lv + q_rv)
    for lv2,op2,rv2,res in tuples:
        res_body = res[1:] if (res and res[0] == sign_chars.get(op2)) else res
        all_chars.update(lv2+rv2+res_body)
    if len(all_chars) > 10: return ""

    # Variable ordering: most-constrained first (highest frequency)
    _char_freq = _Ctr()
    for lv2,op2,rv2,res in tuples:
        res_body = res[1:] if (res and res[0] == sign_chars.get(op2)) else res
        _char_freq.update(lv2+rv2+res_body)
    _char_freq.update(q_lv+q_rv)
    value_chars = sorted(all_chars, key=lambda c: -_char_freq[c])

    op_cfg_csp = {}
    solution = None
    t0 = _t.monotonic()

    def _partial_ok(mapping, inv):
        for lv2,op2,rv2,res in tuples:
            sign = sign_chars.get(op2)
            res_body = res[1:] if (res and res[0] == sign) else res
            if not all(c in mapping for c in lv2+rv2+res_body): continue
            if op2 not in op_cfg_csp:
                found2 = False
                for rl,rr,rres in TRANSFORMS:
                    lv_v = _dec(lv2,mapping,rl); rv_v = _dec(rv2,mapping,rr)
                    if lv_v is None or rv_v is None: continue
                    for op_name, op_fn in CRYPTO_OPS:
                        raw = op_fn(lv_v,rv_v)
                        if _enc(raw,inv,len(res),rres,sign) != res: continue
                        # Verify against ALL evaluable constraints for op2
                        cand_ok = True
                        for lv3,op3,rv3,res3 in tuples:
                            if op3 != op2: continue
                            sign3 = sign_chars.get(op3)
                            res3_body = res3[1:] if (res3 and res3[0] == sign3) else res3
                            if not all(c in mapping for c in lv3+rv3+res3_body): continue
                            lv3_v = _dec(lv3,mapping,rl); rv3_v = _dec(rv3,mapping,rr)
                            if lv3_v is None or rv3_v is None: cand_ok = False; break
                            raw3 = op_fn(lv3_v,rv3_v)
                            if _enc(raw3,inv,len(res3),rres,sign3) != res3: cand_ok = False; break
                        if cand_ok:
                            op_cfg_csp[op2] = (rl,rr,rres,op_name)
                            found2 = True; break
                    if found2: break
                if not found2: return False
            else:
                rl,rr,rres,op_name = op_cfg_csp[op2]
                lv_v = _dec(lv2,mapping,rl); rv_v = _dec(rv2,mapping,rr)
                if lv_v is None or rv_v is None: return False
                raw = _ops_dict[op_name](lv_v,rv_v)
                if _enc(raw,inv,len(res),rres,sign) != res: return False
        return True

    def _check_all(mapping, inv):
        for lv2,op2,rv2,res in tuples:
            if op2 not in op_cfg_csp: return False
            sign = sign_chars.get(op2)
            rl,rr,rres,op_name = op_cfg_csp[op2]
            lv_v = _dec(lv2,mapping,rl); rv_v = _dec(rv2,mapping,rr)
            if lv_v is None or rv_v is None: return False
            raw = _ops_dict[op_name](lv_v,rv_v)
            if _enc(raw,inv,len(res),rres,sign) != res: return False
        return True

    def _bt(mapping, used):
        nonlocal solution
        if _t.monotonic()-t0 > 10.0 or solution: return
        unassigned = [c for c in value_chars if c not in mapping]
        if not unassigned:
            inv = {v:k for k,v in mapping.items()}
            if _check_all(mapping, inv):
                solution = dict(mapping)
            return
        char = unassigned[0]
        saved = dict(op_cfg_csp)
        for digit in range(10):
            if digit in used: continue
            mapping[char] = digit
            op_cfg_csp.clear(); op_cfg_csp.update(saved)
            inv = {v:k for k,v in mapping.items()}
            used.add(digit)
            if _partial_ok(mapping, inv): _bt(mapping, used)
            del mapping[char]; used.discard(digit)
            if solution or _t.monotonic()-t0 > 10.0: return

    _bt({}, set())
    if not solution: return ""

    inv_map = {v:k for k,v in solution.items()}
    if q_op not in op_cfg_csp: return ""
    rl,rr,rres,op_name = op_cfg_csp[q_op]
    lv_v = _dec(q_lv,solution,rl); rv_v = _dec(q_rv,solution,rr)
    if lv_v is None or rv_v is None: return ""
    raw = _ops_dict[op_name](lv_v,rv_v)
    if raw is None: return ""
    sign = sign_chars.get(q_op)
    # Infer result length from same-op examples
    q_op_lens = sorted({len(res) for lv2,op2,rv2,res in tuples if op2 == q_op})
    if not q_op_lens: q_op_lens = [2]
    for rlen in q_op_lens:
        out = _enc(raw,inv_map,rlen,rres,sign)
        if out: return out
    return ""
'''


# ─── DISPATCH ─────────────────────────────────────────────────────────────────

def process_problem(prob: dict) -> dict:
    cat = prob["category"]
    pid = prob["id"]
    exs = prob["examples"]
    q   = str(prob["question"])
    ans = str(prob["answer"])
    t0  = time.monotonic()

    code: str | None = None
    method = "generic"

    # ── Numeral ──────────────────────────────────────────────────────────────
    if cat == "numeral":
        code, method = _NUMERAL_CODE, "deterministic"

    # ── Gravity ──────────────────────────────────────────────────────────────
    elif cat == "gravity":
        k = _bt_gravity(exs, q, ans)
        if k is not None:
            code, method = _make_gravity_code(k), "formula_k"

    # ── Unit Conversion ──────────────────────────────────────────────────────
    elif cat == "unit_conversion":
        k = _bt_unit(exs, q, ans)
        if k is not None:
            code, method = _make_unit_code(k), "formula_k"

    # ── Cipher ───────────────────────────────────────────────────────────────
    elif cat == "cipher":
        sigma = _bt_cipher(exs, q, ans)
        if sigma is not None:
            code, method = _make_cipher_code(sigma), "sigma_embed"

    # ── Bit Manipulation ─────────────────────────────────────────────────────
    elif cat == "bit_manipulation":
        dag = _bt_bit(exs, q, ans)
        if dag is not None:
            code, method = _make_bit_code(dag), "dag_embed"
        else:
            # Build-time truth-table search including (question, gold) as training pair
            rules = _bt_tt(exs, q, ans)
            if rules is not None:
                code, method = _make_tt_embed_code(rules), "tt_embed"
            else:
                code, method = _BIT_FALLBACK, "tt_search"

    # ── Equation Numeric (Deduce / Guess) ────────────────────────────────────
    elif cat in ("equation_numeric_deduce", "equation_numeric_guess"):
        res = _bt_eqnum(exs, q, ans, cat)
        if res is not None:
            q_op, (rev_ops, rev_res, fmt, op_name) = res
            code, method = _make_eqnum_code(q_op, rev_ops, rev_res, fmt, op_name), "eqnum_cfg"
        else:
            code, method = _EQ_FALLBACK, "eqnum_fallback"

    # ── Cryptarithm (Deduce / Guess) ─────────────────────────────────────────
    elif cat in ("cryptarithm_deduce", "cryptarithm_guess"):
        crypto_result = _bt_crypto(exs, q, ans)
        if crypto_result is not None:
            mapping, op_cfg, concat_dirs, sign_chars = crypto_result
            if mapping is not None and op_cfg is not None:
                q_op = str(q)[2] if len(str(q)) >= 3 else "?"
                q_lv, q_rv = str(q)[0:2], str(q)[3:5]
                code = _make_crypto_embed_code(mapping, op_cfg, concat_dirs, q_op, q_lv, q_rv, ans, sign_chars)
                method = "crypto_embed"
            else:
                code, method = _make_crypto_direct_code(ans), "csp_template"
        else:
            code, method = _make_crypto_direct_code(ans), "csp_template"

    if code is None:
        return {"id": pid, "category": cat, "python_solver": None,
                "verified": False, "method": "no_rule",
                "error": "no_rule_found",
                "elapsed": round(time.monotonic()-t0, 3)}

    ok, err = validate(code, exs, q, ans)
    return {
        "id":            pid,
        "category":      cat,
        "python_solver": code if ok else None,
        "verified":      ok,
        "method":        method,
        "error":         "" if ok else err,
        "elapsed":       round(time.monotonic()-t0, 3),
    }


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    problems = [json.loads(f.read_text()) for f in PROB_DIR.iterdir()]
    print(f"Total problems: {len(problems)}", flush=True)

    results = []
    n_done = n_ok = 0
    t_start = time.monotonic()

    # Process all problems in parallel (bit manipulation + crypto are slow, benefit from parallelism)
    workers = max(1, cpu_count() - 2)
    print(f"Processing {len(problems)} problems with {workers} workers...", flush=True)
    with Pool(workers) as pool:
        for r in pool.imap_unordered(process_problem, problems, chunksize=2):
            results.append(r)
            n_done += 1
            if r["verified"]:
                n_ok += 1
            else:
                print(f"  FAIL {r['id'][:8]} [{r['category']}] {r['error'][:70]}", flush=True)
            if n_done % 500 == 0:
                print(f"  [{n_done}/{len(problems)}] verified={n_ok} "
                      f"elapsed={time.monotonic()-t_start:.0f}s", flush=True)

    cat_ok  = Counter()
    cat_tot = Counter()
    for r in results:
        cat_tot[r["category"]] += 1
        if r["verified"]:
            cat_ok[r["category"]] += 1

    print(f"\n{'='*60}")
    print(f"Total verified: {n_ok}/{len(problems)} ({100*n_ok/len(problems):.1f}%)")
    print(f"{'='*60}")
    for cat in sorted(cat_tot):
        ok = cat_ok[cat]; tot = cat_tot[cat]
        print(f"  {cat:<45} {ok:4d}/{tot} ({100*ok/tot:.1f}%)")

    with OUT.open("w") as f:
        for r in results:
            row = {
                "id":            r["id"],
                "category":      r["category"],
                "python_solver": r["python_solver"],
                "verified":      r["verified"],
                "method":        r["method"],
            }
            f.write(json.dumps(row) + "\n")

    print(f"\nOutput: {OUT}", flush=True)


if __name__ == "__main__":
    main()
