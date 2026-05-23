#!/usr/bin/env python3
"""Search for bijection.

Hypothesis 1: One of ^,},[ is op-only.
Hypothesis 2: [ in output [%< is a SIGN char or special marker.

Approach: enumerate digit assignments for 10 chars, test all op functions.
"""
import json
from itertools import permutations, product

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/f2209ca5.jsonl').read())
examples = p['examples']
question = p['question']
answer = p['answer']

# All ops to try
def make_ops():
    ops = {}
    # binary ops on integers
    ops['a+b'] = lambda a,b: a+b
    ops['a-b'] = lambda a,b: a-b
    ops['b-a'] = lambda a,b: b-a
    ops['a*b'] = lambda a,b: a*b
    ops['a//b'] = lambda a,b: a//b if b!=0 else None
    ops['b//a'] = lambda a,b: b//a if a!=0 else None
    ops['a%b'] = lambda a,b: a%b if b!=0 else None
    ops['b%a'] = lambda a,b: b%a if a!=0 else None
    ops['a+b+1'] = lambda a,b: a+b+1
    ops['a+b-1'] = lambda a,b: a+b-1
    ops['a*b+1'] = lambda a,b: a*b+1
    ops['a*b-1'] = lambda a,b: a*b-1
    ops['a*b+a'] = lambda a,b: a*b+a
    ops['a*b-a'] = lambda a,b: a*b-a
    ops['a*b+b'] = lambda a,b: a*b+b
    ops['a*b-b'] = lambda a,b: a*b-b
    ops['a^2+b'] = lambda a,b: a*a+b
    ops['a^2-b'] = lambda a,b: a*a-b
    ops['b^2+a'] = lambda a,b: b*b+a
    ops['b^2-a'] = lambda a,b: b*b-a
    ops['(a+b)^2'] = lambda a,b: (a+b)**2
    ops['(a-b)^2'] = lambda a,b: (a-b)**2
    ops['concat_ab'] = lambda a,b: int(f"{a}{b}")
    ops['concat_ba'] = lambda a,b: int(f"{b}{a}")
    return ops

def dig_xor(a, b, w=2):
    sa = f"{a:0{w}d}"; sb = f"{b:0{w}d}"
    return int(''.join(str(int(da) ^ int(db)) for da,db in zip(sa,sb)))
def dig_or(a, b, w=2):
    sa = f"{a:0{w}d}"; sb = f"{b:0{w}d}"
    return int(''.join(str(int(da) | int(db)) for da,db in zip(sa,sb)))
def dig_and(a, b, w=2):
    sa = f"{a:0{w}d}"; sb = f"{b:0{w}d}"
    return int(''.join(str(int(da) & int(db)) for da,db in zip(sa,sb)))

OPS = make_ops()
OPS['dig_xor'] = dig_xor
OPS['dig_or'] = dig_or
OPS['dig_and'] = dig_and

# Transforms applied to result
def transforms():
    return {
        'id': lambda x: x,
        'abs': lambda x: abs(x),
        'neg': lambda x: -x,
        '+1': lambda x: x+1,
        '-1': lambda x: x-1,
        '*2': lambda x: x*2,
        '*-1': lambda x: -x,
        'mod10': lambda x: x % 10,
        'mod100': lambda x: x % 100,
    }

TRANSFORMS = transforms()

def decode(s, bij_inv):
    """Decode a string output back to int. bij_inv: char -> digit."""
    try:
        return int(''.join(str(bij_inv[c]) for c in s))
    except KeyError:
        return None

# Possible "digit" char sets — 10 chars from {# $ % & / : < > @ ] [}
# (^ and } can also be digits but they appear at pos2 only — try assumption first)
ALL_CANDIDATE_CHARS = ['#','$','%','&','/',':','<','>','@',']','[']
# 10 of 11 are digits. Try each removing-one combo.

parsed = []
for e in examples:
    iv = e['input_value']
    ov = e['output_value']
    L = iv[0:2]; op = iv[2]; R = iv[3:5]
    parsed.append((L, op, R, ov))

# For each example, what chars are in input (need to map)
all_input_chars = set()
for L,op,R,ov in parsed:
    all_input_chars.update(L); all_input_chars.update(R); all_input_chars.update(ov)
all_input_chars.update(question[0:2]); all_input_chars.update(question[3:5]); all_input_chars.update(answer)
# Remove op chars
op_chars_in_data = set([op for _,op,_,_ in parsed])
op_chars_in_data.add(question[2])
print("ALL chars (input+output+question+answer):", sorted(all_input_chars))
print("Op chars:", sorted(op_chars_in_data))

# Decision: drop one of these chars from "digit chars" — try removing each of {^,},[}
# But ^ and } don't appear in outputs/inputs (non-op pos), so they're op-only.
# [ DOES appear in output. So if we exclude [, the output [%< can't decode.
# UNLESS [ in output is a SIGN char (e.g., negative sign).

# Let's try the hypothesis: [ in output denotes a sign or some prefix.
# Maybe [ at start of output means negative.

# Alternative: maybe one of the chars #$%&/:<>@] is op (e.g., > or @ or %)
# No — those clearly appear inside two-digit input L/R.

# Let's assume digit chars are: # $ % & / : < > @ ] (10 chars), no [
# Then output [%< : the [ must denote something. Try [ = "minus sign" in output.

# OK, let's just search.

digit_chars = ['#','$','%','&','/',':','<','>','@',']']
# Also need to handle [, ^, } as op markers

def try_bijection(digit_chars, parsed, op_func_map, transform_map, sign_chars=None):
    """sign_chars: dict mapping output-prefix-char -> int sign (+1 or -1)
       Returns list of (bij, ops_with_transforms) that work."""
    results = []
    perms = permutations(range(10))
    for perm in perms:
        bij = dict(zip(digit_chars, perm))
        # Validate each example
        all_ok = True
        deduced_ops = {}  # op_char -> (op_name, transform_name)
        for L,op,R,ov in parsed:
            try:
                a = bij[L[0]]*10 + bij[L[1]]
                b = bij[R[0]]*10 + bij[R[1]]
            except KeyError:
                all_ok = False; break
            # Parse output: handle sign chars
            ov_chars = ov
            sign = 1
            if sign_chars and ov[0] in sign_chars:
                sign = sign_chars[ov[0]]
                ov_chars = ov[1:]
            try:
                target = sign * int(''.join(str(bij[c]) for c in ov_chars))
            except KeyError:
                all_ok = False; break
            # Try ops
            if op in deduced_ops:
                op_name, t_name = deduced_ops[op]
                f = op_func_map[op_name]
                t = transform_map[t_name]
                try:
                    val = f(a,b)
                    if val is None: all_ok=False; break
                    val = t(val)
                except: all_ok=False; break
                if val != target:
                    all_ok = False; break
            else:
                matched = False
                for op_name, f in op_func_map.items():
                    try:
                        val = f(a,b)
                    except: continue
                    if val is None: continue
                    for t_name, t in transform_map.items():
                        try:
                            v2 = t(val)
                        except: continue
                        if v2 == target:
                            deduced_ops[op] = (op_name, t_name)
                            matched = True
                            break
                    if matched: break
                if not matched:
                    all_ok = False; break
        if all_ok:
            results.append((dict(bij), dict(deduced_ops)))
    return results

print("\nTrying basic search (digit chars = 10 chars excluding [)")
print("Treating [ in output as a possible sign char (+/-)")

import time
t0=time.time()
# Hypothesis: [ = '-' (negative sign)
sign_chars_hyp = {'[': -1}
res = try_bijection(digit_chars, parsed, OPS, TRANSFORMS, sign_chars=sign_chars_hyp)
print(f"With [=- sign: {len(res)} solutions in {time.time()-t0:.2f}s")
if res:
    for bij, ops in res[:3]:
        print("  bij:", bij)
        print("  ops:", ops)
        # Apply to question
        qL = question[0:2]; qop = question[2]; qR = question[3:5]
        a = bij[qL[0]]*10 + bij[qL[1]]
        b = bij[qR[0]]*10 + bij[qR[1]]
        op_name, t_name = ops[qop]
        val = OPS[op_name](a,b)
        val = TRANSFORMS[t_name](val)
        # Encode back
        inv = {v:k for k,v in bij.items()}
        sign_inv = {-1: '[', 1: ''}
        sign = ''
        if val < 0:
            sign = '['
            val = abs(val)
        s = str(val)
        out = sign + ''.join(inv[int(c)] for c in s)
        print("  predict:", out, "expected:", answer)
