#!/usr/bin/env python3
"""Brute-force search across all op_cfg + bijection candidates for a2ca3aae."""
from __future__ import annotations
import json
import itertools
from pathlib import Path

PID = "a2ca3aae"
ROOT = Path(__file__).resolve().parents[2]

p = json.loads((ROOT / "dataset" / "problems" / f"{PID}.jsonl").read_text())
EXAMPLES = p["examples"]
Q = p["question"]
GOLD = p["answer"]
print(f"Q={Q!r}, GOLD={GOLD!r}")

# Operand alphabet: chars in operands of examples
alpha = set()
for e in EXAMPLES:
    iv = e["input_value"]
    L, R = iv[:2], iv[3:5]
    alpha |= set(L) | set(R)
alpha |= set(Q[:2]) | set(Q[3:5])

# Result alphabet: chars in result strings
result_chars = set()
for e in EXAMPLES:
    ov = e["output_value"]
    # check sign prefix/suffix
    for c in ov:
        result_chars.add(c)

# Sign char candidates: chars in result but not in operand alpha
sign_candidates = (result_chars - alpha) | {None}

# Standard ops dict (extensive)
import math
def safe(fn):
    def wrapper(a, b):
        try:
            r = fn(a, b)
            if r is None: return None
            return int(r)
        except Exception:
            return None
    return wrapper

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
    # Novel ops mentioned in problem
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

# Group examples by operator
by_op = {}
for e in EXAMPLES:
    op = e["input_value"][2]
    by_op.setdefault(op, []).append(e)
print(f"Ops by example count: {[(o, len(v)) for o,v in by_op.items()]}")

# Decode helper
def decode(s, bij, rev):
    digs = [bij[c] for c in s]
    if rev: digs = digs[::-1]
    return digs[0] * 10 + digs[1]

def encode_result(v, inv, length, rev_res, sign):
    if v is None: return None
    if v < 0:
        if sign is None: return None
        if length < 2: return None
        body = encode_result(-v, inv, length - 1, rev_res, None)
        if body is None: return None
        return sign + body
    s = str(v)
    if len(s) > length: return None
    s = s.zfill(length)
    if rev_res:
        s = s[::-1]
    try:
        return "".join(inv[int(d)] for d in s)
    except KeyError:
        return None

# Build candidate partials per operator
# For each operator, for each (transform, op_name), enumerate all bijection partials
# consistent with the examples for that op.

def gen_partials_for_op(op_sym, op_examples):
    """yields (cfg_key, partial_bij dict)."""
    for op_name, op_fn in OPS.items():
        for rl, rr, rres in TRANSFORMS:
            for sign in sign_candidates:
                # find all partials consistent with all examples of this op
                partials = [{}]  # list of partial bijections
                ok = True
                for e in op_examples:
                    iv = e["input_value"]
                    ov = e["output_value"]
                    L = iv[:2]
                    R = iv[3:5]

                    # determine if result has sign
                    new_partials = []
                    # try all digit assignments to {L, R} chars, then check result
                    L_chars = list(set(L))
                    R_chars = list(set(R))
                    LR_chars = list(set(L) | set(R))
                    # enumerate digit assignments compatible with existing partials
                    for pb in partials:
                        # need digit values for chars in L|R not already mapped
                        unmapped = [c for c in LR_chars if c not in pb]
                        used_digits = set(pb.values())
                        for assignment in itertools.product(*[list(range(10))] * len(unmapped)):
                            if len(set(assignment)) != len(assignment):
                                continue
                            if any(d in used_digits for d in assignment):
                                continue
                            new_pb = dict(pb)
                            for c, d in zip(unmapped, assignment):
                                new_pb[c] = d
                            try:
                                a = decode(L, new_pb, rl)
                                b = decode(R, new_pb, rr)
                            except KeyError:
                                continue
                            v = op_fn(a, b)
                            if v is None: continue
                            # determine result length and sign
                            if v < 0:
                                if sign is None: continue
                                if not ov.startswith(sign): continue
                                body = ov[1:]
                            else:
                                if sign and ov.startswith(sign): continue
                                body = ov
                            length = len(body)
                            # encode v with this length
                            inv = {d: c for c, d in new_pb.items()}
                            enc = encode_result(v if v >= 0 else -v, inv, length, rres, None)
                            if enc != body: continue
                            # Now also need result chars to be mapped consistently
                            # The encode_result function uses existing inv mapping;
                            # but result chars might not be in new_pb. Let's also assign result chars.
                            # Actually we need result chars known: check that encoding matches ov.
                            # encode_result may fail if inv missing digits; but if it returns enc==body, OK.
                            # But wait — we also need to commit result char mappings.
                            # The result chars must map to specific digits per the computed value.
                            # Build result chars mapping from the value digits.
                            digits = str(v if v >= 0 else -v).zfill(length)
                            if rres: digits = digits[::-1]
                            ok2 = True
                            new_pb2 = dict(new_pb)
                            for c, dch in zip(body, digits):
                                d = int(dch)
                                if c in new_pb2:
                                    if new_pb2[c] != d: ok2 = False; break
                                else:
                                    if d in new_pb2.values(): ok2 = False; break
                                    new_pb2[c] = d
                            if not ok2: continue
                            new_partials.append(new_pb2)
                    if not new_partials:
                        ok = False
                        break
                    partials = new_partials
                    # dedupe
                    seen = set()
                    dedup = []
                    for pb in partials:
                        k = tuple(sorted(pb.items()))
                        if k in seen: continue
                        seen.add(k)
                        dedup.append(pb)
                    partials = dedup
                    if len(partials) > 5000:
                        # cap
                        partials = partials[:5000]
                if ok and partials:
                    cfg = (op_sym, op_name, (rl, rr, rres), sign)
                    for pb in partials:
                        yield cfg, pb


# Build per-op partials
from collections import defaultdict
per_op_partials = defaultdict(list)  # (op_sym) -> list of (cfg, partial)

for op_sym, op_examples in by_op.items():
    cnt = 0
    for cfg, pb in gen_partials_for_op(op_sym, op_examples):
        per_op_partials[op_sym].append((cfg, pb))
        cnt += 1
        if cnt >= 50000:
            break
    print(f"op {op_sym!r}: {cnt} candidate partials")

# Cross-merge: for each combination of cfgs, find merged bijection
# Each op has its own cfg. Try to find bijection consistent across all ops.

def merge_bij(a, b):
    out = dict(a)
    inv = {d: c for c, d in a.items()}
    for c, d in b.items():
        if c in out:
            if out[c] != d: return None
        else:
            if d in inv:
                if inv[d] != c: return None
            out[c] = d
            inv[d] = c
    return out

op_syms = list(per_op_partials.keys())
print(f"\nMerging across ops: {op_syms}")

# Merge in order, keep configs
def cross_merge(ops_list, cfg_map=None, bij=None):
    if cfg_map is None: cfg_map = {}
    if bij is None: bij = {}
    if not ops_list:
        yield cfg_map, bij
        return
    op = ops_list[0]
    for cfg, pb in per_op_partials[op]:
        merged = merge_bij(bij, pb)
        if merged is None: continue
        new_cfg = dict(cfg_map)
        new_cfg[op] = cfg
        yield from cross_merge(ops_list[1:], new_cfg, merged)

# Need to also verify question chars all have mapping (or we need to extend)
solutions = []
seen_ans = set()
for cfg_map, bij in cross_merge(op_syms):
    # Try to compute the answer for the question
    q_op = Q[2]
    q_cfg = cfg_map[q_op]
    op_sym, op_name, (rl, rr, rres), sign = q_cfg
    op_fn = OPS[op_name]
    # decode Q operands (may need to extend bij if chars missing)
    L = Q[:2]; R = Q[3:5]
    LR = list(set(L) | set(R))
    missing = [c for c in LR if c not in bij]
    used = set(bij.values())
    free_digits = [d for d in range(10) if d not in used]
    for assignment in itertools.product(*[free_digits] * len(missing)) if missing else [()]:
        if missing and len(set(assignment)) != len(assignment): continue
        ext = dict(bij)
        for c, d in zip(missing, assignment):
            ext[c] = d
        try:
            a = decode(L, ext, rl)
            b = decode(R, ext, rr)
        except KeyError:
            continue
        v = op_fn(a, b)
        if v is None: continue
        # Try plausible result lengths 1-4
        for length in range(1, 5):
            inv = {d: c for c, d in ext.items()}
            # encode
            enc = encode_result(v, inv, length, rres, sign)
            if enc is None:
                # Maybe result has new chars; try to extend
                if v >= 0:
                    s = str(v)
                    if len(s) > length: continue
                    s = s.zfill(length)
                    if rres: s = s[::-1]
                    # assign new chars
                    digit_to_char = dict(inv)
                    ans_chars = []
                    ext2 = dict(ext)
                    used2 = set(ext2.values())
                    ok = True
                    for ch in s:
                        d = int(ch)
                        if d in digit_to_char:
                            ans_chars.append(digit_to_char[d])
                        else:
                            # need a new char for digit d
                            # try chars from result_chars or alpha
                            avail = [c for c in (result_chars | alpha) if c not in ext2]
                            if not avail: ok = False; break
                            # nondeterministic — just pick any
                            new_c = avail[0]
                            ext2[new_c] = d
                            digit_to_char[d] = new_c
                            used2.add(d)
                            ans_chars.append(new_c)
                    if not ok: continue
                    enc = "".join(ans_chars)
            if enc is not None:
                key = (enc, op_name, (rl, rr, rres), sign, tuple(sorted(cfg_map.items())))
                if key not in seen_ans:
                    seen_ans.add(key)
                    solutions.append((enc, cfg_map, ext))

print(f"\nTotal candidate (answer, cfg, bij) tuples: {len(solutions)}")
# Filter: answer length must be 1-4, and chars must come from alpha
filt = []
for ans, cfg_map, bij in solutions:
    if not (1 <= len(ans) <= 4): continue
    if not all(c in (alpha | result_chars) for c in ans): continue
    filt.append((ans, cfg_map, bij))
print(f"After filter: {len(filt)}")

# Vote
from collections import Counter
votes = Counter(ans for ans, _, _ in filt)
print("Top votes:", votes.most_common(10))

# Check if GOLD appears
if GOLD in votes:
    print(f"\n*** GOLD {GOLD!r} found with {votes[GOLD]} votes")
    # find one solution producing it
    for ans, cfg_map, bij in filt:
        if ans == GOLD:
            print("  cfg:", cfg_map)
            print("  bij:", bij)
            break
else:
    print(f"\n!!! GOLD {GOLD!r} NOT in any candidate")
