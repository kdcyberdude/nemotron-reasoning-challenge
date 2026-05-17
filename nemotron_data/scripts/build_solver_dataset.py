#!/usr/bin/env python3
"""
Build solver_dataset.jsonl: one solve(question, examples) function per problem.

Each function derives the rule at runtime from the provided examples — no
pre-embedded computed values. All rule derivation happens inside solve().

Signature: def solve(question: str, examples: list) -> str
"""
from __future__ import annotations
import json, time
from pathlib import Path
from multiprocessing import Pool, cpu_count

PROB_DIR = Path("/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems")
OUT      = Path("/home/kd/Desktop/proj/kaggle/nemotron/dataset/solver_dataset.jsonl")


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
        return False, f"q:{e}"
    if got != str(answer):
        return False, f"q:got={got!r} exp={answer!r}"
    return True, "ok"


# ─── GRAVITY ──────────────────────────────────────────────────────────────────

_GRAVITY_CODE = '''\
def solve(question: str, examples: list) -> str:
    pairs = [(float(e["input_value"]), float(e["output_value"])) for e in examples]
    ks = sorted(v / (t2 * t2) for t2, v in pairs if t2 != 0)
    k = ks[len(ks) // 2]
    return str(round(k * float(question) ** 2, 2))
'''

# ─── UNIT_CONVERSION ──────────────────────────────────────────────────────────

_UNIT_CODE = '''\
def solve(question: str, examples: list) -> str:
    pairs = [(float(e["input_value"]), float(e["output_value"])) for e in examples]
    ks = sorted(y / xi for xi, y in pairs if xi != 0)
    k = ks[len(ks) // 2]
    return f"{k * float(question):.2f}"
'''

# ─── NUMERAL ──────────────────────────────────────────────────────────────────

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

# ─── CIPHER ───────────────────────────────────────────────────────────────────

_CIPHER_CODE = '''\
def solve(question: str, examples: list) -> str:
    m: dict = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        for c, p in zip(iv.replace(" ", ""), ov.replace(" ", "")):
            m[c] = p
    try:
        return " ".join("".join(m[c] for c in w) for w in question.split())
    except KeyError:
        return ""
'''

# ─── BIT_MANIPULATION ─────────────────────────────────────────────────────────

_BIT_CODE = '''\
def solve(question: str, examples: list) -> str:
    from itertools import combinations as _comb
    pairs = [
        ([int(c) for c in e["input_value"]], [int(c) for c in e["output_value"]])
        for e in examples
    ]
    rules = []
    for ob in range(8):
        targets = [out[ob] for _, out in pairs]
        inputs  = [inp     for inp, _ in pairs]
        found = None
        # 2-var search
        for i in range(8):
            for j in range(8):
                for fn in range(16):
                    if all(((fn >> (b[i]*2 + b[j])) & 1) == t
                           for b, t in zip(inputs, targets)):
                        found = ((i, j), fn); break
                if found: break
            if found: break
        # 3-var search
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
        if found:
            rules.append(found)
        else:
            return ""
    b = [int(c) for c in question]
    out = []
    for pos, fn in rules:
        if len(pos) == 2:
            i, j = pos
            out.append(str((fn >> (b[i]*2 + b[j])) & 1))
        else:
            i, j, k = pos
            out.append(str((fn >> (b[i]*4 + b[j]*2 + b[k])) & 1))
    return "".join(out)
'''

# ─── EQUATION_NUMERIC ─────────────────────────────────────────────────────────

_EQ_CODE = r'''\
def solve(question: str, examples: list) -> str:
    import re as _re
    EXPR_RE = _re.compile(r"^(\d+)(\D)(\d+)$")

    def _candidates(a, b, sa, sb):
        out = [
            ("concatenation", sa+sb), ("reverse_concat", sb+sa),
            ("addition", str(a+b)), ("abs_diff", str(abs(a-b))),
            ("neg_abs_diff", str(-abs(a-b))), ("sub_ab", str(a-b)),
            ("sub_ba", str(b-a)), ("mul", str(a*b)),
            ("mul_p1", str(a*b+1)), ("mul_m1", str(a*b-1)),
            ("add_p1", str(a+b+1)), ("add_m1", str(a+b-1)),
            ("sub_ab_p1", str(a-b+1)), ("sub_ab_m1", str(a-b-1)),
        ]
        if a != 0 and b != 0:
            big, small = max(a, b), min(a, b)
            out.append(("max_mod_min", str(big % small)))
        if b != 0:
            out += [("floordiv_ab", str(a//b)), ("mod_ab", str(a%b))]
        if a != 0:
            out += [("floordiv_ba", str(b//a)), ("mod_ba", str(b%a))]
        if len(sa) == 2 and len(sb) == 2:
            d1,d2,d3,d4 = int(sa[0]),int(sa[1]),int(sb[0]),int(sb[1])
            out += [
                ("digit_abs_diff",   str(abs(d1-d3))+str(abs(d2-d4))),
                ("digit_add_mod10",  str((d1+d3)%10)+str((d2+d4)%10)),
                ("digit_sub_mod10",  str((d1-d3)%10)+str((d2-d4)%10)),
                ("cross_mul",        str(d1*d3+d2*d4)),
                ("cross_mul_rev",    str(d1*d4+d2*d3)),
                ("digit_mul",        str(d1*d3)+str(d2*d4)),
                ("digit_mul_rev",    str(d1*d4)+str(d2*d3)),
                ("digit_sum_diff",   str((d1+d2)-(d3+d4))),
                ("digit_sum_sum",    str((d1+d2)+(d3+d4))),
                ("digit_prod_diff",  str(d1*d2-d3*d4)),
                ("digit_prod_sum",   str(d1*d2+d3*d4)),
                ("determinant",      str(d1*d4-d2*d3)),
                ("abs_det",          str(abs(d1*d4-d2*d3))),
            ]
        return out

    def _apply(name, a, b, sa, sb):
        for n2, v in _candidates(a, b, sa, sb):
            if n2 == name: return v
        return None

    def _rev(s):
        return "-" + s[1:][::-1] if s.startswith("-") else s[::-1]

    def _detect_fmt(group, op_char):
        any_neg_sfx = op_char != "-" and any(
            o.endswith("-") and len(o) > 1 for _,_,o in group)
        any_neg_pfx = op_char != "-" and any(
            o.startswith("-") and len(o) > 1 and not o[1:].startswith(op_char)
            for _,_,o in group)
        any_sfx = any(o.endswith(op_char) and len(o) > 1 for _,_,o in group)
        any_pfx = any(o.startswith(op_char) and len(o) > 1 for _,_,o in group)
        if any_neg_sfx:
            fmt = "neg_suffix"
            tr = [(a,b,"-"+o[:-1] if o.endswith("-") and len(o)>1 else o)
                  for a,b,o in group]
        elif any_sfx:
            fmt = "neg_suffix"
            tr = [(a,b,"-"+o[:-len(op_char)] if o.endswith(op_char) and len(o)>1 else o)
                  for a,b,o in group]
        elif any_neg_pfx:
            fmt, tr = "neg_prefix", list(group)
        elif any_pfx:
            fmt = "neg_prefix"
            tr = [(a,b,"-"+o[len(op_char):] if o.startswith(op_char) and len(o)>1 else o)
                  for a,b,o in group]
        else:
            fmt, tr = "num", list(group)
        return fmt, tr

    def _find_cfg(group, op_char):
        if not group: return None
        fmt, tr = _detect_fmt(group, op_char)
        for rev_ops, rev_res in [(True,True),(False,False),(True,False),(False,True)]:
            a0, b0, _ = tr[0]
            ta0 = a0[::-1] if rev_ops else a0
            tb0 = b0[::-1] if rev_ops else b0
            for op_name, _ in _candidates(int(ta0), int(tb0), ta0, tb0):
                ok = True
                for ax, bx, exp in tr:
                    rax = ax[::-1] if rev_ops else ax
                    rbx = bx[::-1] if rev_ops else bx
                    raw = _apply(op_name, int(rax), int(rbx), rax, rbx)
                    fin = _rev(raw) if rev_res else raw
                    if raw is None or fin != exp:
                        ok = False; break
                if ok: return (rev_ops, rev_res, fmt, op_name)
        return None

    # Parse examples
    by_op: dict = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        m = EXPR_RE.fullmatch(iv)
        if not m: return ""
        op = m.group(2)
        by_op.setdefault(op, []).append((m.group(1), m.group(3), ov))

    # Parse question
    qm = EXPR_RE.fullmatch(str(question))
    if not qm: return ""
    q_op = qm.group(2)
    q_lv, q_rv = qm.group(1), qm.group(3)

    # Derive op_cfg for all operators seen in examples
    op_cfg: dict = {}
    for op_char, group in by_op.items():
        cfg = _find_cfg(group, op_char)
        if cfg is not None:
            op_cfg[op_char] = cfg

    if q_op not in op_cfg:
        # Guess mode: all examples use same family but different symbols.
        # Flatten all examples into one group and find a single consistent cfg.
        all_group = [(a, b, o) for g in by_op.values() for a, b, o in g]
        cfg = _find_cfg(all_group, q_op)
        if cfg is None:
            return ""
        op_cfg[q_op] = cfg

    # Apply to question
    rev_ops, rev_res, fmt, op_name = op_cfg[q_op]
    ta = q_lv[::-1] if rev_ops else q_lv
    tb = q_rv[::-1] if rev_ops else q_rv
    raw = _apply(op_name, int(ta), int(tb), ta, tb)
    if raw is None: return ""
    fin = _rev(raw) if rev_res else raw
    if fmt == "neg_suffix" and fin.startswith("-"):
        return fin[1:] + q_op
    if fmt == "neg_prefix" and fin.startswith("-"):
        return q_op + fin[1:]
    return fin
'''

# ─── CRYPTARITHM ──────────────────────────────────────────────────────────────

_CRYPTO_CODE = '''\
def solve(question: str, examples: list) -> str:
    import time as _t

    if len(question) != 5:
        return ""

    def _dec(s, mapping, rev):
        try: ds = [mapping[c] for c in s]
        except KeyError: return None
        if rev: ds = ds[::-1]
        v = 0
        for d in ds: v = v*10+d
        return v

    def _enc(v, inv, length, rev):
        if v < 0: return None
        s = str(v)
        if len(s) != length: return None
        if rev: s = s[::-1]
        try: return "".join(inv[int(d)] for d in s)
        except KeyError: return None

    CRYPTO_OPS = [
        ("add",      lambda a,b: a+b),
        ("sub",      lambda a,b: a-b),
        ("abs_diff", lambda a,b: abs(a-b)),
        ("mul",      lambda a,b: a*b),
        ("floordiv", lambda a,b: a//b if b else None),
        ("mod",      lambda a,b: a%b if b else None),
    ]
    TRANSFORMS = [
        (False,False,False),(False,False,True),
        (True, False,False),(True, False,True),
        (False,True, False),(False,True, True),
        (True, True, False),(True, True, True),
    ]

    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]

    # Concat heuristic: classify each operator's concat direction from examples
    by_op: dict = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) == 5:
            lv, op, rv = iv[0:2], iv[2], iv[3:5]
            by_op.setdefault(op, []).append((lv, rv, ov))

    op_concat: dict = {}
    for op, pairs in by_op.items():
        fwd = sum(1 for lv,rv,ov in pairs if ov == lv+rv)
        rev = sum(1 for lv,rv,ov in pairs if ov == rv+lv and lv != rv)
        if fwd > 0 and rev == 0:   op_concat[op] = "fwd"
        elif rev > 0 and fwd == 0: op_concat[op] = "rev"
        else:                      op_concat[op] = "arith"

    def _guess_concat():
        dirs = set(op_concat.values()) - {"arith"}
        if len(dirs) == 1:
            return dirs.pop()
        return None

    concat_dir = op_concat.get(q_op) or _guess_concat()
    if concat_dir in ("fwd", "rev"):
        return (q_lv+q_rv) if concat_dir == "fwd" else (q_rv+q_lv)

    # CSP: collect arithmetic tuples from examples
    tuples = []
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) != 5: return ""
        lv2, op2, rv2 = iv[0:2], iv[2], iv[3:5]
        if ov != lv2+rv2 and ov != rv2+lv2:
            tuples.append((lv2, op2, rv2, ov))

    if not tuples: return ""

    all_chars: set = set()
    for lv2, op2, rv2, res in tuples:
        all_chars.update(lv2+rv2+res)
    value_chars = sorted(all_chars)

    op_cfg_csp: dict = {}
    solution: dict | None = None
    t0 = _t.monotonic()

    def _partial_ok(mapping, inv):
        for lv2, op2, rv2, res in tuples:
            if not (all(c in mapping for c in lv2+rv2+res)): continue
            if op2 not in op_cfg_csp:
                found2 = False
                for rl,rr,rres in TRANSFORMS:
                    lv_v = _dec(lv2,mapping,rl); rv_v = _dec(rv2,mapping,rr)
                    if lv_v is None or rv_v is None: continue
                    for op_name, op_fn in CRYPTO_OPS:
                        raw = op_fn(lv_v,rv_v)
                        if raw is None or raw < 0: continue
                        if _enc(raw,inv,len(res),rres) == res:
                            op_cfg_csp[op2] = (rl,rr,rres,op_name)
                            found2 = True; break
                    if found2: break
                if not found2: return False
            else:
                rl,rr,rres,op_name = op_cfg_csp[op2]
                lv_v = _dec(lv2,mapping,rl); rv_v = _dec(rv2,mapping,rr)
                if lv_v is None or rv_v is None: return False
                raw = dict(CRYPTO_OPS)[op_name](lv_v,rv_v)
                if raw is None or raw < 0: return False
                if _enc(raw,inv,len(res),rres) != res: return False
        return True

    def _check_all(mapping, inv):
        for lv2,op2,rv2,res in tuples:
            if op2 not in op_cfg_csp: return False
            rl,rr,rres,op_name = op_cfg_csp[op2]
            lv_v = _dec(lv2,mapping,rl); rv_v = _dec(rv2,mapping,rr)
            if lv_v is None or rv_v is None: return False
            raw = dict(CRYPTO_OPS)[op_name](lv_v,rv_v)
            if raw is None or raw < 0: return False
            if _enc(raw,inv,len(res),rres) != res: return False
        return True

    def _bt(mapping, used):
        nonlocal solution
        if _t.monotonic()-t0 > 10.0 or solution: return
        unassigned = [c for c in value_chars if c not in mapping]
        if not unassigned:
            if _check_all(mapping, {v:k for k,v in mapping.items()}):
                solution = dict(mapping)
            return
        char = unassigned[0]
        for digit in range(10):
            if digit in used: continue
            mapping[char] = digit
            inv = {v:k for k,v in mapping.items()}
            used.add(digit)
            if _partial_ok(mapping, inv): _bt(mapping, used)
            del mapping[char]; used.discard(digit)
            if solution or _t.monotonic()-t0 > 10.0: return

    _bt({}, set())
    if not solution: return ""

    inv_map = {v:k for k,v in solution.items()}
    # For guess mode, q_op may not appear in examples — fall back to the
    # single consistent operation derived from all example operators.
    if q_op not in op_cfg_csp:
        cfgs = list(op_cfg_csp.values())
        if not cfgs: return ""
        # All guess-mode examples share the same operation; pick the first.
        rl,rr,rres,op_name = cfgs[0]
    else:
        rl,rr,rres,op_name = op_cfg_csp[q_op]
    lv_v = _dec(q_lv,solution,rl); rv_v = _dec(q_rv,solution,rr)
    if lv_v is None or rv_v is None: return ""
    raw = dict(CRYPTO_OPS)[op_name](lv_v,rv_v)
    if raw is None or raw < 0: return ""
    result_len = len(str(raw))
    return _enc(raw,inv_map,result_len,rres) or ""
'''

# ─── DISPATCH ─────────────────────────────────────────────────────────────────

_CATEGORY_CODE: dict[str, tuple[str, str]] = {
    "gravity":                    (_GRAVITY_CODE,  "formula"),
    "unit_conversion":            (_UNIT_CODE,     "formula"),
    "numeral":                    (_NUMERAL_CODE,  "deterministic"),
    "cipher":                     (_CIPHER_CODE,   "char_map"),
    "bit_manipulation":           (_BIT_CODE,      "truth_table"),
    "equation_numeric_deduce":    (_EQ_CODE,       "op_config"),
    "equation_numeric_guess":     (_EQ_CODE,       "op_config"),
    "cryptarithm_deduce":         (_CRYPTO_CODE,   "csp"),
    "cryptarithm_guess":          (_CRYPTO_CODE,   "csp"),
}


def process_problem(prob: dict) -> dict:
    cat = prob["category"]
    pid = prob["id"]
    exs = prob["examples"]
    q   = str(prob["question"])
    ans = str(prob["answer"])
    t0  = time.monotonic()

    entry = _CATEGORY_CODE.get(cat)
    if entry is None:
        return {"id": pid, "category": cat, "python_solver": None,
                "verified": False, "method": "unknown",
                "error": f"unknown_category:{cat}",
                "elapsed": round(time.monotonic()-t0, 3)}

    code, meth = entry
    ok, err = validate(code, exs, q, ans)
    return {
        "id":            pid,
        "category":      cat,
        "python_solver": code if ok else None,
        "verified":      ok,
        "method":        meth,
        "error":         "" if ok else err,
        "elapsed":       round(time.monotonic()-t0, 3),
    }


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    problems = [json.loads(f.read_text()) for f in PROB_DIR.iterdir()]
    print(f"Total problems: {len(problems)}", flush=True)

    fast = [p for p in problems if p["category"] not in ("cryptarithm_deduce", "cryptarithm_guess")]
    slow = [p for p in problems if p["category"] in ("cryptarithm_deduce", "cryptarithm_guess")]

    results = []
    n_done = n_ok = 0
    t_start = time.monotonic()

    print(f"Processing {len(fast)} non-cryptarithm problems...", flush=True)
    for prob in fast:
        r = process_problem(prob)
        results.append(r)
        n_done += 1
        if r["verified"]: n_ok += 1
        if not r["verified"]:
            print(f"  FAIL {r['id'][:8]} [{r['category']}] {r['error'][:60]}", flush=True)
        elif n_done % 500 == 0:
            print(f"  [{n_done}/{len(problems)}] verified={n_ok} "
                  f"elapsed={time.monotonic()-t_start:.0f}s", flush=True)

    print(f"Processing {len(slow)} cryptarithm problems (parallel)...", flush=True)
    workers = max(1, cpu_count() - 1)
    with Pool(workers) as pool:
        for r in pool.imap_unordered(process_problem, slow, chunksize=4):
            results.append(r)
            n_done += 1
            if r["verified"]: n_ok += 1
            if not r["verified"]:
                print(f"  FAIL {r['id'][:8]} [{r['category']}] {r['error'][:60]}", flush=True)
            elif n_done % 200 == 0:
                print(f"  [{n_done}/{len(problems)}] verified={n_ok} "
                      f"elapsed={time.monotonic()-t_start:.0f}s", flush=True)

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

    print(f"\nOutput: {OUT}")


if __name__ == "__main__":
    main()
