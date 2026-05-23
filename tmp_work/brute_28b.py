#!/usr/bin/env python3
"""Brute force search for 28b0ff48."""
import itertools

examples = [
    ("/'+|#", "\"/"),
    ("(?-('", "'"),
    ("^\"*'#", "/]|("),
]
q_input = "|^-^^"
q_ans = "']"

# Operators are +, -, *
# Each input is LL OP RR format
# Each chunk has 2 chars (digits).
# Could have sign char encoding negatives.
all_chars = set()
for iv, ov in examples:
    for c in iv: all_chars.add(c)
    for c in ov: all_chars.add(c)
for c in q_input: all_chars.add(c)
for c in q_ans: all_chars.add(c)
print("All chars:", sorted(all_chars))

# Distinguish: operators are +, -, *
ops = {'+', '-', '*'}
digit_chars = all_chars - ops
print("Digit-candidate chars:", sorted(digit_chars), "count =", len(digit_chars))


# Parse examples
def parse(s):
    # 5 chars: L0 L1 OP R0 R1
    return s[0:2], s[2], s[3:5]

parsed = [(parse(iv), ov) for iv, ov in examples]
print("Parsed:", parsed)
qp = parse(q_input)
print("Q:", qp, "ans:", q_ans)


def dec(s, mapping, rev=False):
    try:
        ds = [mapping[c] for c in s]
    except KeyError:
        return None
    if rev: ds = ds[::-1]
    if len(ds) == 1: return ds[0]
    if len(ds) == 2: return ds[0]*10 + ds[1]
    return None


def enc(v, inv, length, rev=False, sign_char=None):
    if v is None: return None
    if v < 0:
        if sign_char and length > 1:
            pos = enc(abs(v), inv, length - 1, rev)
            if pos is not None: return sign_char + pos
        return None
    s = str(v)
    if len(s) > length: return None
    s = s.zfill(length)
    if rev: s = s[::-1]
    try:
        return ''.join(inv[int(d)] for d in s)
    except KeyError: return None


# Operations to try
import math
OPS = {
    'add': lambda a,b: a+b,
    'sub': lambda a,b: a-b,
    'mul': lambda a,b: a*b,
    'abs_diff': lambda a,b: abs(a-b),
    'b_minus_a': lambda a,b: b-a,
    'concat_ab': lambda a,b: int(f"{a:02d}{b:02d}"),
    'concat_ba': lambda a,b: int(f"{b:02d}{a:02d}"),
    'pow2_a': lambda a,b: a*a,
    'pow2_b': lambda a,b: b*b,
    'cross_mul': lambda a,b: (a//10)*(b//10) + (a%10)*(b%10),
    'cross_mul_r': lambda a,b: (a//10)*(b%10) + (a%10)*(b//10),
    'mul_p1': lambda a,b: a*b + 1,
    'mul_m1': lambda a,b: a*b - 1,
    'add_p1': lambda a,b: a+b+1,
    'add_m1': lambda a,b: a+b-1,
    'mul_pa': lambda a,b: a*b + a,
    'mul_pb': lambda a,b: a*b + b,
    'mul_ma': lambda a,b: a*b - a,
    'mul_mb': lambda a,b: a*b - b,
    'a2_p_b': lambda a,b: a*a + b,
    'a2_m_b': lambda a,b: a*a - b,
    'b2_p_a': lambda a,b: b*b + a,
    'b2_m_a': lambda a,b: b*b - a,
    'a_p_b_sq': lambda a,b: (a+b)**2,
    'a_m_b_sq': lambda a,b: (a-b)**2,
    'xor': lambda a,b: a ^ b,
    'bitwise_or': lambda a,b: a | b,
    'bitwise_and': lambda a,b: a & b,
    'dig_xor': lambda a,b: (a//10 ^ b//10)*10 + (a%10 ^ b%10),
    'dig_or': lambda a,b: (a//10 | b//10)*10 + (a%10 | b%10),
    'dig_and': lambda a,b: (a//10 & b//10)*10 + (a%10 & b%10),
    'b_floordiv_a': lambda a,b: b // a if a != 0 else None,
    'a_floordiv_b': lambda a,b: a // b if b != 0 else None,
    'b_mod_a': lambda a,b: b % a if a != 0 else None,
    'a_mod_b': lambda a,b: a % b if b != 0 else None,
    'gcd': lambda a,b: math.gcd(a,b),
}


# Look at example 3 first as it's most constraining: ^"*'# = /]|(
# So a=^", b='#, result = /]|( (4 chars)
# 4-char result rules out most. Concat_ab/ba give 4 digits.
# mul, a^2+b, etc could give up to 4-digit.
# pow2_a/b: max 99*99 = 9801 (4 chars)
# mul max: 9801

# Example 2: a=(? b=(' result='
# Only 1 char result. So abs_diff, sub (small), etc.
# Note '(' appears in both operands → so '(' is a fixed digit.

# Example 1: a=/', b=|#, result="/
# 2-char result.

# Question: a=|^ b=^^ → result expected ']
# Since op_q = '-', could correspond to bitwise_and (brute saw) or sub.

# Let me try every transform combination per op + ops
TRANSFORMS = list(itertools.product([False, True], repeat=3))


def try_config(parsed, candidates):
    """For each example, return list of (op_name, transform, partial_mapping) options."""
    pass


# For each example, try (rl, rr, rres, op_name) configs and produce list of dicts (mappings)
# Then merge across examples that share an operator.
def enum_partials(lv, rv, res, op_name, rl, rr, rres, sign_chars=set()):
    op_fn = OPS[op_name]
    rb = res
    neg = False
    sign_char = None
    if res and res[0] in sign_chars:
        neg = True
        sign_char = res[0]
        rb = res[1:]
    if not rb:
        return []
    rlen = len(rb)
    out = []
    for L in range(100):
        ld0, ld1 = (L % 10, L // 10) if rl else (L // 10, L % 10)
        if lv[0] == lv[1] and ld0 != ld1:
            continue
        for R in range(100):
            rd0, rd1 = (R % 10, R // 10) if rr else (R // 10, R % 10)
            if rv[0] == rv[1] and rd0 != rd1:
                continue
            try:
                raw = op_fn(L, R)
            except Exception:
                continue
            if raw is None:
                continue
            if neg:
                if raw >= 0:
                    continue
                raw = abs(raw)
            elif raw < 0:
                continue
            raw_s = str(raw)
            if len(raw_s) > rlen:
                continue
            raw_s = raw_s.zfill(rlen)
            if rres:
                raw_s = raw_s[::-1]
            p = {}
            conflict = False
            for sym, dig in ((lv[0], ld0), (lv[1], ld1), (rv[0], rd0), (rv[1], rd1)):
                if sym in p:
                    if p[sym] != dig:
                        conflict = True
                        break
                else:
                    p[sym] = dig
            if conflict:
                continue
            for sym, dc in zip(rb, raw_s):
                dig = int(dc)
                if sym in p:
                    if p[sym] != dig:
                        conflict = True
                        break
                else:
                    p[sym] = dig
            if conflict:
                continue
            # Bijection: no two symbols map to same digit
            seen = {}
            ok = True
            for sym, dig in p.items():
                if dig in seen and seen[dig] != sym:
                    ok = False
                    break
                seen[dig] = sym
            if not ok:
                continue
            out.append((dict(p), sign_char))
    return out


def merge(a, b):
    """Merge two partial bijections; return None on conflict."""
    result = dict(a)
    inv = {v: k for k, v in a.items()}
    for sym, dig in b.items():
        if sym in result:
            if result[sym] != dig:
                return None
        else:
            if dig in inv and inv[dig] != sym:
                return None
            result[sym] = dig
            inv[dig] = sym
    return result


# Try every combination of (op_for_+, op_for_-, op_for_*, transforms)
# This is huge, but we can do it example by example.

# Step 1: find sign chars. Look at examples where result is unusually short (1 char).
# Or chars in result that don't appear in any digit position.
# Ex2 result is just "'". Both operands have "(" twice and "(?". Hmm.
# Note: examples grouped by op:
# + : 1 example   -: 1 example  *: 1 example
# So each op has only 1 training example.

# We need to find a sign char. The brute force suggested bitwise_and worked, but answer was ^|, not ']
# So the brute didn't get the sign right.

# Let me allow each char to potentially be a sign for negative.
# Sign chars are chars that appear in some result but never in inputs as a digit position?
# In Ex2 result "'", the char "'" appears in input "(?-('" at the end (right operand position 1).
# So "'" appears as a digit char too.

# Try: candidate sign chars = chars that appear at position 0 of some result.
# Result chars at pos 0: "\"" (ex1), "'" (ex2), "/" (ex3), "'" (q ans)
# So possible signs: ", ', /
# But ", /, ' all appear in inputs as digit positions too.
# A char can be both a sign and a digit (in different occurrences? No, the bijection is unique.)
# In gold CSP solver, sign char is separate from digit chars: "they are NOT digit chars and are stripped".
# So sign char is a special char that ONLY appears at start of negative results, not in any input.

# Looking at "'" — appears in ex1 input "/'+|#" at pos 1 (left operand). So "'" is a digit char.
# Looking at "/" — appears in ex1 input "/'+|#" at pos 0. So "/" is a digit char.
# Looking at "\"" — appears in ex1 result and ex3 input. So "\"" is also a digit char? In ex3 "^\"*'#", "\"" is at left operand pos 1.

# So no char acts purely as a sign. Then how does ex2 give a 1-char result?
# Possible: the operation gives 0-9 single digit naturally, no sign needed.
# Or the result is leading-zero stripped? But the CSP fills zfill.

# Hmm. Maybe the result has variable length, and we just write the natural number without zfill.
# 0-9 → 1 char.  Let me try that interpretation.

print("\n--- Trying enum no-sign, variable result length ---")
for op_name in list(OPS.keys()):
    for tr in TRANSFORMS:
        rl, rr, rres = tr
        # Per example, enumerate partials
        all_partials_per_ex = []
        for (lv, op_sym, rv), res in parsed:
            partials = enum_partials(lv, rv, res, op_name, rl, rr, rres)
            if not partials:
                all_partials_per_ex = None
                break
            all_partials_per_ex.append(partials)
        if all_partials_per_ex is None:
            continue
        # Try to find a globally consistent mapping with same op for all 3 (toy test)
        for p1, _ in all_partials_per_ex[0]:
            for p2, _ in all_partials_per_ex[1]:
                m12 = merge(p1, p2)
                if m12 is None: continue
                for p3, _ in all_partials_per_ex[2]:
                    m = merge(m12, p3)
                    if m is not None:
                        # Check question
                        # apply same op
                        ans_v = OPS[op_name](dec(qp[0], m, rl) or 0, dec(qp[2], m, rr) or 0)
                        # Encode
                        ans_str = enc(ans_v, {v:k for k,v in m.items()}, len(q_ans), rres)
                        if ans_str == q_ans:
                            print(f"FOUND single-op: op={op_name} tr={tr} m={m}")
                            break
