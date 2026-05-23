#!/usr/bin/env python3
"""Analyze f2209ca5 - search for bijection + ops + transform."""
import json
from itertools import permutations

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/f2209ca5.jsonl').read())

examples = p['examples']
question = p['question']
answer = p['answer']

# Operators: ^, }, [
# Digit chars: # $ % & / : < > @ ]
digit_chars = sorted(['#', '$', '%', '&', '/', ':', '<', '>', '@', ']'])
op_chars = ['^', '}', '[']

print(f"Digits: {digit_chars}")
print(f"Ops: {op_chars}")
print()

# Parse examples
parsed = []
for e in examples:
    iv = e['input_value']
    ov = e['output_value']
    L = iv[0:2]; op = iv[2]; R = iv[3:5]
    parsed.append((L, op, R, ov))
    print(f"  L={L} op={op} R={R} -> {ov}")
print()

# Define operations
def op_funcs():
    return {
        'add': lambda a,b: a+b,
        'sub': lambda a,b: a-b,
        'mul': lambda a,b: a*b,
        'div': lambda a,b: a//b if b!=0 else None,
        'mod': lambda a,b: a%b if b!=0 else None,
        'add1': lambda a,b: a+b+1,
        'addm1': lambda a,b: a+b-1,
        'mul1': lambda a,b: a*b+1,
        'mulm1': lambda a,b: a*b-1,
        'mulpa': lambda a,b: a*b+a,
        'mulma': lambda a,b: a*b-a,
        'mulpb': lambda a,b: a*b+b,
        'mulmb': lambda a,b: a*b-b,
        'sq_a_p_b': lambda a,b: a*a+b,
        'sq_a_m_b': lambda a,b: a*a-b,
        'sq_b_p_a': lambda a,b: b*b+a,
        'sq_b_m_a': lambda a,b: b*b-a,
        'sq_apb': lambda a,b: (a+b)**2,
        'sq_amb': lambda a,b: (a-b)**2,
        'bsuba': lambda a,b: b-a,
        'bdiva': lambda a,b: b//a if a!=0 else None,
        'bmoda': lambda a,b: b%a if a!=0 else None,
        # digit-wise ops require thinking about digit lists
        'concat_ab': lambda a,b: int(str(a)+str(b)),
        'concat_ba': lambda a,b: int(str(b)+str(a)),
    }

# Digit ops on 2-digit numbers
def dig_xor(a, b):
    # element-wise xor of digit pairs
    sa = f"{a:02d}"; sb = f"{b:02d}"
    return int(''.join(str(int(da) ^ int(db)) for da,db in zip(sa,sb)))
def dig_or(a, b):
    sa = f"{a:02d}"; sb = f"{b:02d}"
    return int(''.join(str(int(da) | int(db)) for da,db in zip(sa,sb)))
def dig_and(a, b):
    sa = f"{a:02d}"; sb = f"{b:02d}"
    return int(''.join(str(int(da) & int(db)) for da,db in zip(sa,sb)))

OPS = op_funcs()
OPS['dig_xor'] = dig_xor
OPS['dig_or'] = dig_or
OPS['dig_and'] = dig_and

# Transforms: identity, abs, sign-mul-1
def t_identity(x): return x
def t_abs(x): return abs(x) if x is not None else None
def t_negate(x): return -x if x is not None else None

# We want: encode digits (b is the bijection from digit chars -> 0..9)
# L = b[L[0]]*10 + b[L[1]], same for R. output is decoded.

# Output strings have lengths: 4, 2, 2, 3
# Each char must encode to a single digit via b.
# So output must be parsed as a number then converted digit by digit through inverse bijection.

# Strategy: for each operator (^,},[), try each function and possibly transform.
# Generate all candidate bijections and check.

# Actually, with 10!  ~3.6M permutations this is feasible-ish but slow.
# Better: use constraint propagation.

# For each example, parse output as digits.
# Output chars from examples: $]%@, :/, ]#, [%<. Wait, [ is an op char...
# Hmm, [ appears in output "[%<". And ] appears in output too. So [ might be both op and digit?
# Re-check: "[" appears once as op (example 4). "]" appears as both input digit and output digit.
# In output "[%<", the "[" — is it a digit?

# Let me check chars only in output:
print("Chars per example:")
for L,op,R,out in parsed:
    print(f"  input chars: {set(L+R)}, output chars: {set(out)}")

# Check if [ in output [%< is a digit (i.e., one of the 10 digit chars)
# digit chars assumed: # $ % & / : < > @ ]
# But "[%<" contains "[" — which is NOT in our digit set. So [ is BOTH an operator AND a digit?
# Or we need to re-think.

print()
print("Output chars union:")
out_chars = set()
for _,_,_,o in parsed:
    out_chars.update(o)
out_chars.update(answer)
print(out_chars)

# Input non-op chars
in_chars = set()
for L,_,R,_ in parsed:
    in_chars.update(L); in_chars.update(R)
in_chars.update(question[0:2]); in_chars.update(question[3:5])
print("Input non-op chars:", in_chars)

# Total digit chars
total_digits = in_chars | out_chars
print("Total digit chars:", total_digits, "count:", len(total_digits))
