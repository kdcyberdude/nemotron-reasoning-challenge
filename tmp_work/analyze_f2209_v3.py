#!/usr/bin/env python3
"""Search v3: try multiple sign hypotheses and find all valid (bij, ops) combos."""
import json
from itertools import permutations

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/f2209ca5.jsonl').read())
examples = p['examples']
question = p['question']
answer = p['answer']

OPS = {}
OPS['a+b'] = lambda a,b: a+b
OPS['a-b'] = lambda a,b: a-b
OPS['b-a'] = lambda a,b: b-a
OPS['a*b'] = lambda a,b: a*b
OPS['a//b'] = lambda a,b: a//b if b!=0 else None
OPS['b//a'] = lambda a,b: b//a if a!=0 else None
OPS['a%b'] = lambda a,b: a%b if b!=0 else None
OPS['b%a'] = lambda a,b: b%a if a!=0 else None
OPS['a+b+1'] = lambda a,b: a+b+1
OPS['a+b-1'] = lambda a,b: a+b-1
OPS['a*b+1'] = lambda a,b: a*b+1
OPS['a*b-1'] = lambda a,b: a*b-1
OPS['a*b+a'] = lambda a,b: a*b+a
OPS['a*b-a'] = lambda a,b: a*b-a
OPS['a*b+b'] = lambda a,b: a*b+b
OPS['a*b-b'] = lambda a,b: a*b-b
OPS['a^2+b'] = lambda a,b: a*a+b
OPS['a^2-b'] = lambda a,b: a*a-b
OPS['b^2+a'] = lambda a,b: b*b+a
OPS['b^2-a'] = lambda a,b: b*b-a
OPS['(a+b)^2'] = lambda a,b: (a+b)**2
OPS['(a-b)^2'] = lambda a,b: (a-b)**2
OPS['concat_ab'] = lambda a,b: int(f"{a}{b}")
OPS['concat_ba'] = lambda a,b: int(f"{b}{a}")
OPS['a*a'] = lambda a,b: a*a
OPS['b*b'] = lambda a,b: b*b
OPS['a+a'] = lambda a,b: a+a
OPS['b+b'] = lambda a,b: b+b
OPS['max'] = lambda a,b: max(a,b)
OPS['min'] = lambda a,b: min(a,b)

def dig_xor(a, b, w=2):
    sa = f"{a:0{w}d}"; sb = f"{b:0{w}d}"
    return int(''.join(str(int(da) ^ int(db)) for da,db in zip(sa,sb)))
def dig_or(a, b, w=2):
    sa = f"{a:0{w}d}"; sb = f"{b:0{w}d}"
    return int(''.join(str(int(da) | int(db)) for da,db in zip(sa,sb)))
def dig_and(a, b, w=2):
    sa = f"{a:0{w}d}"; sb = f"{b:0{w}d}"
    return int(''.join(str(int(da) & int(db)) for da,db in zip(sa,sb)))
OPS['dig_xor'] = dig_xor
OPS['dig_or'] = dig_or
OPS['dig_and'] = dig_and

TRANSFORMS = {
    'id': lambda x: x,
    'abs': lambda x: abs(x),
    'neg': lambda x: -x,
    '+1': lambda x: x+1,
    '-1': lambda x: x-1,
    '*2': lambda x: x*2,
    'mod10': lambda x: x % 10,
    'mod100': lambda x: x % 100,
    '*10': lambda x: x*10,
    '//10': lambda x: x // 10,
}

parsed = []
for e in examples:
    iv = e['input_value']
    ov = e['output_value']
    L = iv[0:2]; op = iv[2]; R = iv[3:5]
    parsed.append((L, op, R, ov))

# Compute expected answer's chars
print("Answer chars:", set(answer), "len:", len(answer))
print("Output lengths:", [len(o[3]) for o in parsed])

# Hypothesis: each op has a fixed (op_func, transform) pair.
# Output strings can be of any length 1-4.
# Look at example 4: L=@$, op=[, R=$# -> [%<
# If [ is NOT in bijection, then [%< must be parsed: [ is op_char_in_output and %< is 2-digit result?
# Actually maybe ops can put the op-char in the output as a literal!

# Let's check: if op=[, output starts with [. So if op-char [ in output is LITERAL (representing the op),
# then "[%<" means literal "[" followed by 2-digit result "%<".

# This is a special "concat with op-prefix" or "negative sign" pattern.

# Alternative: output starts with op-char to signal sign. Or output prefixed with op for negative.

# Let's enumerate possible interpretations of output for each example, then search.

# For each example, parse output into (sign_str, digit_str)
# sign_str can be op chars (^, }, [) or empty
# digit_str is the actual numeric output

# Then for each interpretation, search bijection.

def parse_output_interpretations(ov):
    """Yield (sign_chars, digit_chars) interpretations."""
    yield ('', ov)  # no sign
    # If first char is non-digit-char (i.e., one of ops)
    if ov[0] in '[^}':
        yield (ov[0], ov[1:])
    # Trailing op
    if ov[-1] in '[^}':
        yield (ov[-1], ov[:-1])

# Limit: digit chars are 10 distinct, no op chars in them.
# Already known op chars: ^, }, [
# So digit chars = the 10 in {#$%&/:<>@]}

digit_chars = ['#','$','%','&','/',':','<','>','@',']']

# Search all bijections (10! = 3.6M, slow)
# Better: for each example, list all (a, b, op_name, t_name, target) compatible with constraint, then intersect

# Use a smarter approach: for example 2 (L=@@, op=}, R=]#, out=:/)
# L = 10*x@ + x@ = 11*x@   (where x@ is bij[@])
# We can iterate x@ from 0-9 (and skip x@=0 if leading-zero forbidden — but probably allowed here)

# Let's do a smart constraint-prop search.

# Identify unique chars per example:
ex_chars = []
for L,op,R,ov in parsed:
    cs = set(L+R+ov)
    ex_chars.append(cs)
    print(f"  {L} {op} {R} -> {ov}, chars={cs}")

# For example 2: chars {@,#,],:,/} — 5 unique. Iterating digit assignments for these 5 chars = 10*9*8*7*6 = 30240. Very fast.

# Approach: for each example, find all valid assignments and check consistency.

# But output [%< for example 4 contains [ which is not in our digit_chars.
# Try interpretation: ex4 output is "[" prefix + "%<"
def ex_valid(L, op_char, R, ov, bij):
    """Check if bij is valid for this example with given op interpretation.
       Returns set of (op_name, t_name) compatible."""
    try:
        a = bij[L[0]]*10 + bij[L[1]]
        b = bij[R[0]]*10 + bij[R[1]]
    except KeyError:
        return set()
    valid = set()
    # Parse output
    for sign_str, digit_str in parse_output_interpretations(ov):
        try:
            target_abs = int(''.join(str(bij[c]) for c in digit_str)) if digit_str else None
        except KeyError:
            continue
        if target_abs is None: continue
        # Try sign multipliers
        for sign_val in ([1] if sign_str == '' else [1, -1]):
            target = sign_val * target_abs
            for op_name, f in OPS.items():
                try:
                    v = f(a, b)
                except: continue
                if v is None: continue
                for t_name, t in TRANSFORMS.items():
                    try:
                        vt = t(v)
                    except: continue
                    if vt == target:
                        valid.add((sign_str, op_name, t_name))
    return valid

# Smart enumeration: pick 10 distinct digits for 10 chars
import time

def search():
    """Use example 2 (5 chars) as base, then check others."""
    L,op,R,ov = parsed[1]
    # chars: @, #, ], :, /
    target_chars = sorted({'@','#',']',':','/'})
    other_chars = [c for c in digit_chars if c not in target_chars]
    t0 = time.time()
    count = 0
    sols = []
    # Try all assignments for ex2 chars first
    for perm in permutations(range(10), 5):
        if time.time() - t0 > 120: break
        bij_partial = dict(zip(target_chars, perm))
        # Validate ex2 directly
        # @@ } ]# -> :/
        a = bij_partial['@']*10 + bij_partial['@']
        b = bij_partial[']']*10 + bij_partial['#']
        try:
            target = bij_partial[':']*10 + bij_partial['/']
        except KeyError: continue
        # Try all ops for }
        found_op_yt = []
        for op_name, f in OPS.items():
            try:
                v = f(a,b)
            except: continue
            if v is None: continue
            for t_name, t in TRANSFORMS.items():
                try:
                    vt = t(v)
                except: continue
                if vt == target:
                    found_op_yt.append((op_name, t_name))
        if not found_op_yt: continue
        # ex2 passes for some op. Now extend to other examples.
        # Need to handle: ex1 chars >, :, @, %, $, ]
        # ex3 chars: &, ], %, #
        # ex4 chars: @, $, #, %, <, [(but [ might be sign)
        # Already have @, #, ], :, / from ex2 -> need: >, %, $, &, <
        # Available digits: 10 - {bij_partial values} = 5 left, for 5 new chars.
        used = set(bij_partial.values())
        remaining_digits = [d for d in range(10) if d not in used]
        remaining_chars = ['>','%','$','&','<']
        for perm2 in permutations(remaining_digits):
            bij = dict(bij_partial); bij.update(dict(zip(remaining_chars, perm2)))
            # Check ex1: > : ^ @ % -> $ ] % @
            L1,op1,R1,ov1 = parsed[0]
            a1 = bij[L1[0]]*10+bij[L1[1]]
            b1 = bij[R1[0]]*10+bij[R1[1]]
            try:
                t1 = bij[ov1[0]]*1000+bij[ov1[1]]*100+bij[ov1[2]]*10+bij[ov1[3]]
            except: continue
            ex1_ok = False
            for op_name, f in OPS.items():
                try: v = f(a1,b1)
                except: continue
                if v is None: continue
                for t_name, t in TRANSFORMS.items():
                    try: vt = t(v)
                    except: continue
                    if vt == t1:
                        ex1_ok = True
                        ex1_optr = (op_name, t_name)
                        break
                if ex1_ok: break
            if not ex1_ok: continue
            # Check ex3: & ] } ] % -> ] #
            L3,op3,R3,ov3 = parsed[2]
            a3 = bij[L3[0]]*10+bij[L3[1]]
            b3 = bij[R3[0]]*10+bij[R3[1]]
            t3 = bij[ov3[0]]*10+bij[ov3[1]]
            # op3 = } same as op2 (ex2's op).
            ex3_ok_opt = None
            for op_name, t_name in found_op_yt:
                try: v = OPS[op_name](a3,b3)
                except: continue
                if v is None: continue
                try: vt = TRANSFORMS[t_name](v)
                except: continue
                if vt == t3:
                    ex3_ok_opt = (op_name, t_name)
                    break
            if ex3_ok_opt is None: continue
            # Check ex4: @ $ [ $ # -> [ % <
            L4,op4,R4,ov4 = parsed[3]
            a4 = bij[L4[0]]*10+bij[L4[1]]
            b4 = bij[R4[0]]*10+bij[R4[1]]
            # output [%< : try sign interpretation, or [ as marker
            for sign_str, digit_str in [('', ov4)] + ([('[', ov4[1:])] if ov4[0] == '[' else []):
                if not digit_str: continue
                try:
                    if len(digit_str)==1:
                        t4_abs = bij[digit_str[0]]
                    elif len(digit_str)==2:
                        t4_abs = bij[digit_str[0]]*10+bij[digit_str[1]]
                    elif len(digit_str)==3:
                        t4_abs = bij[digit_str[0]]*100+bij[digit_str[1]]*10+bij[digit_str[2]]
                    elif len(digit_str)==4:
                        t4_abs = bij[digit_str[0]]*1000+bij[digit_str[1]]*100+bij[digit_str[2]]*10+bij[digit_str[3]]
                except KeyError:
                    continue
                for sign_val in ([1] if sign_str == '' else [1,-1]):
                    t4 = sign_val * t4_abs
                    for op_name, f in OPS.items():
                        try: v = f(a4,b4)
                        except: continue
                        if v is None: continue
                        for t_name, t in TRANSFORMS.items():
                            try: vt = t(v)
                            except: continue
                            if vt == t4:
                                # found valid combo
                                sols.append({
                                    'bij': dict(bij),
                                    'op^': ex1_optr,
                                    'op}': ex3_ok_opt,
                                    'op[': (op_name, t_name),
                                    'ex4_sign': sign_str,
                                    'sign_val': sign_val,
                                })
                                if len(sols) > 20:
                                    return sols
                                break
    return sols

print("Searching ...")
import time
t0=time.time()
sols = search()
print(f"Found {len(sols)} solutions in {time.time()-t0:.2f}s")

# For each solution, predict the question
print("\nPredictions for question:", question)
print("Expected answer:", answer)
for i, sol in enumerate(sols[:20]):
    bij = sol['bij']
    qL = question[0:2]; qop = question[2]; qR = question[3:5]
    a = bij[qL[0]]*10+bij[qL[1]]
    b = bij[qR[0]]*10+bij[qR[1]]
    op_name, t_name = sol[f'op{qop}']
    try: v = OPS[op_name](a,b)
    except: continue
    if v is None: continue
    try: vt = TRANSFORMS[t_name](v)
    except: continue
    # Encode back
    inv = {v2:k for k,v2 in bij.items()}
    # Handle sign
    sign_prefix = ''
    if vt < 0:
        sign_prefix = '[' if sol['ex4_sign'] == '[' else '-'
        vt = abs(vt)
    s = str(vt)
    try:
        out = sign_prefix + ''.join(inv[int(c)] for c in s)
    except KeyError:
        out = '?'
    match = '<--' if out == answer else ''
    print(f"  Sol {i}: ops={sol['op^']},{sol['op}']},{sol['op[']}; predict={out} {match}")
    if out == answer:
        print(f"    bij = {bij}")
