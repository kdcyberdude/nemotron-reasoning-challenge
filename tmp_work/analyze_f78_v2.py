import json
from itertools import permutations

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/f7828fc1.jsonl').read())

# Let me think again about each example individually.
# In each example we have: LR(2-digit) OP LR(2-digit) -> N-digit output
#
# ex 0: '&/' * '`>' -> ']^&>' (4 digits)
# ex 1: '{$' - '/&' -> '@@' (2 digits)
# ex 2: ']{' + ']{' -> ']{]{' (4 digits) - SAME as ex 3 below if + is concat
# ex 3: '"@' - '"$' -> '`' (1 digit)
#
# ex 2 (']{' + ']{'): since both operands identical and output is operand twice,
# this is either: concat (a||a) OR a + a where 2a happens to look like ']{]{' (unlikely)
#
# Multiplying 2-digit by 2-digit can yield 3 or 4 digits.
# Subtraction 2-digit minus 2-digit yields 1, 2 digits at most (or could be neg).
#
# In ex 1, output is '@@' (same digit twice -> 11*x or 1*11 patterns?)
# In ex 3, '"@' - '"$' = '`': if same first char, that's just '@' - '$' as 1-digit
# I.e., '"@' - '"$' = (10*"+@) - (10*"+$) = @ - $
# So the value '@'-'$' = '`'  (single digit, where `=@-$)
#
# In ex 1: '{$' - '/&' = '@@': '{*10+$' - '/*10+&' = 11*'@'  (since '@@')
#
# In ex 0: '&/' * '`>' = ']^&>': '&*10+/' * '`*10+>' = ']*1000+^*100+&*10+>'
# Notice the result's last digit is '>' and second-to-last is '&'.
# The product's last digit = (/*>) mod 10 = '>' (so / * > ≡ > mod 10, meaning / ≡ 1 mod 10 (if > !=0) OR / and > are special)
# Or / * > mod 10 = >. So either /=1, or /=6 and >=2 (6*2=12...no), or ...
# Let's check: if /=1, then 1*> = > for last digit. Possible.
#
# Maybe operators aren't standard. Let me check 2 more carefully:
# - '+' on identical operands gives concat output. Could be concat of input strings? No, the output isn't dependent on chars; it depends on digit values via bijection.
# - But ']{' = ']{' so output = ']{]{' which could be interpreted as: result is digits ']','{','{','{'? No wait it's ']','{',']','{' = same as concat of operand!
#
# What if the operator '+' interprets as "duplicate"? a || a as integer?
# E.g., for ex 2: result = (10*]+{) * 100 + (10*]+{) = e.g. if ]=5, {=3, then 53*100+53 = 5353 → output '5353' which decodes back to ']{]{'. YES, this fits!
#
# So '+' = a*100 + a (only when both operands equal!) ... or maybe '+' = a*100 + b?
# Let's check: if + is concat 2digit||2digit = a*100+b, ex 2: ']{' (let's say =X) || ']{' (=X) = X*100+X = ']{]{', which equals the integer X*101.
# But here both operands ARE the same so we cannot distinguish concat(a,b) from concat(a,a). We need more data.
#
# Let me check if + might be (a*100 + b) i.e., a 2-digit number concat 2-digit number
# But there's only 1 example of +. Hmm.
#
# What about *? '&/' * '`>' = ']^&>'.
# Hypothesis: * is normal multiplication
# Let me parametrize.
# Let &=A, /=B, `=C, >=D, ]=E, ^=F
# (10A+B) * (10C+D) = 1000E + 100F + 10A + D
# That means: result starts with 10A+D in the low 2 digits. Notice the low 2 digits ARE 'A,D' i.e., the first digit of left operand and the last digit of right operand!
# That's a weird coincidence — UNLESS this is a structural thing: maybe the * op outputs concat(a,b)?
# Wait: 10A+B concat 10C+D = 1000A + 100B + 10C + D = ABCD
# But output is ']^&>' = EFAD (where & = A, > = D)
# So output = E F A D, not A B C D. Doesn't match concat.
#
# Hmm. Let me try: output = (a*b) and see if there's a digit pattern.
#
# Actually maybe ALL these are weird ops. Let me try all NP_OPS for each example and find consistent bijections.

LETTERS = ['"', '$', '&', '/', '>', '@', ']', '^', '`', '{']

def to_num(s, m):
    n = 0
    for c in s:
        n = n*10 + m[c]
    return n

import sys
sys.path.insert(0,'/home/kd/Desktop/proj/kaggle/nemotron')
import crypto_brute_fast as F
NP_OPS = F.NP_OPS
EXTRA_OPS = F._NP_OPS_LONG
print('Total NP_OPS:', len(NP_OPS))
print('Total LONG:', len(EXTRA_OPS))

# Per example, find candidate op + bijection
# For each example, brute over digit assignments and ops, find matches
def find_ops_for_example(iv, ov, all_ops):
    """Return list of (op_name, bij) matching this example."""
    op_char = iv[2]
    left = iv[:2]
    right = iv[3:]
    out = ov
    chars = set(left + right + out)
    chars = sorted(chars)
    matches = []  # (op_name, bij_for_these_chars)
    n = len(chars)
    if n > 8:
        return matches  # too slow
    for op_name, fn in all_ops:
        for perm in permutations(range(10), n):
            m = dict(zip(chars, perm))
            try:
                a = to_num(left, m)
                b = to_num(right, m)
                # Avoid leading zero on operands
                if (m[left[0]] == 0 and len(left) > 1) or (m[right[0]] == 0 and len(right) > 1):
                    continue
                r = fn(a, b)
                if r is None or r < 0 or not isinstance(r, (int,)) and not isinstance(r, type(0)):
                    continue
                if r != int(r):
                    continue
                r = int(r)
                # Check r matches output decoded
                expected = to_num(out, m)
                if r == expected:
                    # Also check leading-zero on output
                    if m[out[0]] == 0 and len(out) > 1:
                        continue
                    # Length check
                    if len(str(r)) != len(out) and not (r == 0 and len(out) == 1):
                        # Allow it if leading zero suppressed, but we already check above
                        continue
                    matches.append((op_name, m))
            except Exception:
                continue
    return matches

# Combine standard ops + extra 4-digit ops
ALL_OPS = list(EXTRA_OPS)  # the long version contains everything

# Find candidate ops for each example
# But too slow with all NP_OPS x permutations. Let me reduce.
# For just ex 2 (smallest unique chars): ']{+]{' -> ']{]{' has chars {]:0, {:1} only 2 unique
# Wait ']{ +]{' has chars ']' and '{', and result ']{]{' too. So just 2 chars.
ex = p['examples'][2]
print(f"\nex2: {ex['input_value']} -> {ex['output_value']}")
matches = find_ops_for_example(ex['input_value'], ex['output_value'], ALL_OPS)
print(f"matches for ex2: {len(matches)}")
op_set = set(om for om,_ in matches)
print('ops:', sorted(op_set))
