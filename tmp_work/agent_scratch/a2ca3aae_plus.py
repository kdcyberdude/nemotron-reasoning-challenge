#!/usr/bin/env python3
"""Find '+' op consistent with the two + examples."""
from __future__ import annotations
import json, itertools, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
p = json.loads((ROOT / "dataset" / "problems" / "a2ca3aae.jsonl").read_text())

# + examples:
plus_examples = [e for e in p["examples"] if e["input_value"][2] == "+"]
print("+ examples:", plus_examples)

def safe(fn):
    def w(a,b):
        try:
            r = fn(a,b)
            if r is None: return None
            return int(r)
        except: return None
    return w

OPS = {
    "add":           safe(lambda a, b: a + b),
    "sub":           safe(lambda a, b: a - b),
    "abs_diff":      safe(lambda a, b: abs(a - b)),
    "mul":           safe(lambda a, b: a * b),
    "xor":           safe(lambda a, b: a ^ b),
    "dbl_sum":       safe(lambda a, b: 2 * (a + b)),
    "concat_ab":     safe(lambda a, b: int(f"{a}{b}") if a >= 0 and b >= 0 else None),
    "concat_ba":     safe(lambda a, b: int(f"{b}{a}") if a >= 0 and b >= 0 else None),
    "rev_a_cat_b":   safe(lambda a, b: int(f"{int(str(a)[::-1])}{b}") if a >= 0 and b >= 0 else None),
    "a_cat_rev_b":   safe(lambda a, b: int(f"{a}{int(str(b)[::-1])}") if a >= 0 and b >= 0 else None),
    "rev_sum":       safe(lambda a, b: int(str(a + b)[::-1]) if a + b >= 0 else None),
    "first_dig_diff":safe(lambda a, b: abs(int(str(a)[0]) - int(str(b)[0])) if a > 0 and b > 0 else None),
    "cross_mul":     safe(lambda a, b: (a // 10) * (b // 10) + (a % 10) * (b % 10)),
    "cross_mul_r":   safe(lambda a, b: (a // 10) * (b % 10) + (a % 10) * (b // 10)),
    "dig_add_m10":   safe(lambda a, b: ((a // 10 + b // 10) % 10) * 10 + (a % 10 + b % 10) % 10),
    "dig_sub_m10":   safe(lambda a, b: ((a // 10 - b // 10) % 10) * 10 + (a % 10 - b % 10) % 10),
    "dig_abs_diff":  safe(lambda a, b: abs(a // 10 - b // 10) * 10 + abs(a % 10 - b % 10)),
    "dig_sum_sum":   safe(lambda a, b: (a // 10 + a % 10) + (b // 10 + b % 10)),
    "dig_sum_diff":  safe(lambda a, b: (a // 10 + a % 10) - (b // 10 + b % 10)),
    "dig_prod_sum":  safe(lambda a, b: (a // 10) * (a % 10) + (b // 10) * (b % 10)),
    "dig_prod_diff": safe(lambda a, b: (a // 10) * (a % 10) - (b // 10) * (b % 10)),
    "det":           safe(lambda a, b: (a // 10) * (b % 10) - (a % 10) * (b // 10)),
    "abs_det":       safe(lambda a, b: abs((a // 10) * (b % 10) - (a % 10) * (b // 10))),
    "mod":           safe(lambda a, b: a % b if b != 0 else None),
    "floordiv":      safe(lambda a, b: a // b if b != 0 else None),
    "b_minus_a":     safe(lambda a, b: b - a),
    "bitwise_or":    safe(lambda a, b: a | b),
    "dig_xor":       safe(lambda a, b: (a//10 ^ b//10)*10 + (a%10 ^ b%10)),
    "dig_or":        safe(lambda a, b: (a//10 | b//10)*10 + (a%10 | b%10)),
    "prod_digits":   safe(lambda a, b: (a//10)*(a%10)*(b//10)*(b%10)),
    "pow2_b":        safe(lambda a, b: b * b),
    "pow2_a":        safe(lambda a, b: a * a),
    "bitwise_and":   safe(lambda a, b: a & b),
    "avg_floor":     safe(lambda a, b: (a + b) // 2),
    "b_mod_a":       safe(lambda a, b: b % a if a != 0 else None),
    "dig_and":       safe(lambda a, b: (a//10 & b//10)*10 + (a%10 & b%10)),
    "gcd":           safe(lambda a, b: math.gcd(a, b)),
    "add_plus1":     safe(lambda a, b: a + b + 1),
    "add_minus1":    safe(lambda a, b: a + b - 1),
    "mul_plus1":     safe(lambda a, b: a * b + 1),
    "mul_minus1":    safe(lambda a, b: a * b - 1),
    "mul_plus_a":    safe(lambda a, b: a * b + a),
    "mul_minus_a":   safe(lambda a, b: a * b - a),
    "mul_plus_b":    safe(lambda a, b: a * b + b),
    "mul_minus_b":   safe(lambda a, b: a * b - b),
    "a2_plus_b":     safe(lambda a, b: a * a + b),
    "a2_minus_b":    safe(lambda a, b: a * a - b),
    "b2_plus_a":     safe(lambda a, b: b * b + a),
    "b2_minus_a":    safe(lambda a, b: b * b - a),
    "sum2":          safe(lambda a, b: (a + b) ** 2),
    "diff2":         safe(lambda a, b: (a - b) ** 2),
}

TRANSFORMS = list(itertools.product([False, True], repeat=3))

# For each transform & op_name, try to find ANY bijection compatible with both '+' examples.
# Iterate over all (a1, b1) and (a2, b2) integer pairs in 0..99 such that:
#   v1 = op(a1,b1) matches result-string structure for example1
#   v2 = op(a2,b2) matches result-string structure for example2
#   AND the resulting digit assignments to L1,R1,out1 and L2,R2,out2 are consistent.

# Better: per-example, enumerate (a, b, v) such that v matches the result length and
# decoded digits per L,R can form a valid partial bijection.

def find_partials_for_op(op_name, op_fn, rl, rr, rres, sign_char):
    """Yield partial bijections covering both + examples."""
    partials = [dict()]
    for e in plus_examples:
        iv = e["input_value"]
        ov = e["output_value"]
        L, R = iv[:2], iv[3:5]
        # determine whether result has sign prefix
        if sign_char and ov.startswith(sign_char):
            body = ov[1:]; is_neg = True
        else:
            body = ov; is_neg = False
        length = len(body)
        new_partials = []
        for pb in partials:
            # iterate over all integer (a, b) pairs
            for a in range(100):
                for b in range(100):
                    v = op_fn(a, b)
                    if v is None: continue
                    if is_neg and v >= 0: continue
                    if not is_neg and v < 0: continue
                    abs_v = abs(v)
                    s = str(abs_v)
                    if len(s) > length: continue
                    s = s.zfill(length)
                    if rres: s = s[::-1]
                    # check that result digits map cleanly to body chars
                    # build a candidate partial: from L, R, and body
                    # L digits per rl, R digits per rr
                    da, db = a // 10, a % 10
                    if rl: da, db = db, da
                    Lpairs = [(L[0], da), (L[1], db)]
                    dc, dd = b // 10, b % 10
                    if rr: dc, dd = dd, dc
                    Rpairs = [(R[0], dc), (R[1], dd)]
                    # body chars to digits
                    res_pairs = list(zip(body, [int(c) for c in s]))
                    cand = dict(pb)
                    inv = {d: c for c, d in cand.items()}
                    ok = True
                    for c, d in Lpairs + Rpairs + res_pairs:
                        if c in cand:
                            if cand[c] != d: ok = False; break
                        else:
                            if d in inv:
                                if inv[d] != c: ok = False; break
                            cand[c] = d; inv[d] = c
                    if not ok: continue
                    new_partials.append(cand)
        if not new_partials:
            return []
        # dedupe
        seen = set()
        dedup = []
        for pb in new_partials:
            k = tuple(sorted(pb.items()))
            if k in seen: continue
            seen.add(k)
            dedup.append(pb)
        partials = dedup
    return partials

# Try each op + transform + sign combination
all_chars = set()
for e in p["examples"]:
    for ch in e["input_value"] + e["output_value"]:
        all_chars.add(ch)
for ch in p["question"]:
    all_chars.add(ch)
alpha = set()
for e in p["examples"]:
    iv = e["input_value"]
    alpha |= set(iv[:2]) | set(iv[3:5])
alpha |= set(p["question"][:2]) | set(p["question"][3:5])
res_chars = set()
for e in p["examples"]: res_chars |= set(e["output_value"])

sign_candidates = list(res_chars - alpha) + [None]
print(f"Sign candidates: {sign_candidates}")
print(f"Alpha: {sorted(alpha)}")
print(f"Result chars: {sorted(res_chars)}")

results = []
for op_name, op_fn in OPS.items():
    for rl, rr, rres in TRANSFORMS:
        for sign in sign_candidates:
            partials = find_partials_for_op(op_name, op_fn, rl, rr, rres, sign)
            if partials:
                results.append((op_name, (rl, rr, rres), sign, len(partials)))

print(f"\nViable '+' configs: {len(results)}")
for r in results[:40]:
    print(' ', r)
