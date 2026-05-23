import json
from itertools import permutations

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/f7828fc1.jsonl').read())
print('Q:', repr(p['question']), '->', repr(p['answer']))
for e in p['examples']:
    print(repr(e['input_value']), '->', repr(e['output_value']))

# Question: '$"*{/' -> answer '@${"'
# Question is: $" * {/ = @${"
# Let's figure out what these are
# The 10 letters are: " $ & / > @ ] ^ ` { (sorted)
# Operators: * + -
# The answer '@${"' has letters [@, $, {, "] - all 4 are letters
# Now the puzzle: 2-digit num OP 2-digit num = N-digit num

# Approach: Maybe operators aren't standard. Let me think of patterns:
# '&/*\`>' -> ']^&>' : "&/" * "\`>" = "]^&>" (4-digit output)
# '{$-/&' -> '@@' : "{$" - "/&" = "@@" (2-digit output, maybe abs_diff or signed?)
# ']{+]{' -> ']{]{' : "]{" + "]{" = "]{]{" (4-digit, equal so doubled?)
# '\"@-\"$' -> '\`' : "\"@" - "\"$" = "\`" (1-digit)
# Q: '$\"*{/' -> '@${\"' : "$\"" * "{/" = "@${\""

# Looking at ex 3: ']{+]{' -> ']{]{'  same operand both sides. If a + a, you'd get 2a.
# But output is the concatenation "]{]{"? Interesting!
# Actually maybe operator '+' here = concat? Let's check.
# concat: ']{' + ']{' = ']{]{' yes!
# What about ex 0: '&/*\`>' -> ']^&>' : '&/' * '\`>' = ']^&>' ?
# That's interesting: maybe * is multiply with 4-digit result?
# ex 1: '{$-/&' -> '@@' : '{$' - '/&' = '@@' (2-digit)
# ex 3: '\"@-\"$' -> '\`' : '\"@' - '\"$' = '\`' (1-digit)
# So '-' gives variable length results (subtraction)

# Hypothesis: + is concat (4-digit a||b), * is multiply, - is subtract
# Let's solve for digit assignments

LETTERS = ['"', '$', '&', '/', '>', '@', ']', '^', '`', '{']

def to_num(s, m):
    n = 0
    for c in s:
        n = n*10 + m[c]
    return n

OPS = {
    '+': lambda a, b: int(f"{a:02d}{b:02d}"),  # concat 2-digit each
    '-': lambda a, b: a - b,
    '*': lambda a, b: a * b,
}

found = []
for perm in permutations(range(10), 10):
    m = dict(zip(LETTERS, perm))
    ok = True
    for e in p['examples']:
        iv = e['input_value']; ov = e['output_value']
        op = iv[2]
        a = to_num(iv[:2], m)
        b = to_num(iv[3:], m)
        out_val = to_num(ov, m)
        # Verify length matches
        expected_len = len(ov)
        try:
            r = OPS[op](a, b)
        except:
            ok = False; break
        if r != out_val:
            ok = False; break
        # length check - leading digit nonzero?
        if len(str(r)) != expected_len and not (r == 0 and expected_len == 1):
            # Allow leading-zero output (might be acceptable)
            # Actually output might have leading zero so str(r) shorter than expected_len
            if r >= 0 and len(str(r)) > expected_len:
                ok = False; break
            # Otherwise it's leading zero, but output is unique so let's enforce
            # Don't enforce for now, see what happens
    if ok:
        found.append(m)
        if len(found) <= 5:
            print('FOUND:', m)
            # Apply to question
            q = p['question']
            a = to_num(q[:2], m); b = to_num(q[3:], m); op = q[2]
            r = OPS[op](a, b)
            print('  question result:', r)
print('Total found:', len(found))
