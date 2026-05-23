"""Find distinguishing features between correct and incorrect bijections."""
import json
p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/f7828fc1.jsonl').read())

# The two main competing bijections (both use *=mul, -=abs_diff, +=concat_ab):
correct = {'"': 5, '$': 7, '&': 8, '/': 3, '>': 0, '@': 1, ']': 4, '^': 9, '`': 6, '{': 2}
wrong1 = {'"': 3, '$': 5, '&': 6, '/': 9, '>': 0, '@': 1, ']': 2, '^': 7, '`': 4, '{': 8}
wrong2 = {'"': 6, '$': 3, '&': 8, '/': 9, '>': 0, '@': 5, ']': 1, '^': 7, '`': 2, '{': 4}
wrong3 = {'"': 4, '$': 5, '&': 8, '/': 9, '>': 0, '@': 3, ']': 1, '^': 7, '`': 2, '{': 6}

def show(name, m):
    print(f"\n{name}: {sorted(m.items())}")
    for e in p['examples']:
        iv, ov = e['input_value'], e['output_value']
        op = iv[2]
        a = int(''.join(str(m[c]) for c in iv[:2]))
        b = int(''.join(str(m[c]) for c in iv[3:]))
        out_str = ''.join(str(m[c]) for c in ov)
        if op == '*': r = a*b
        elif op == '-': r = abs(a-b)
        elif op == '+': r = a*100 + b
        print(f"  {iv} ({a} {op} {b}) = {r} -> {ov} ({out_str})")
    q = p['question']
    op = q[2]
    a = int(''.join(str(m[c]) for c in q[:2]))
    b = int(''.join(str(m[c]) for c in q[3:]))
    if op == '*': r = a*b
    elif op == '-': r = abs(a-b)
    elif op == '+': r = a*100 + b
    inv = {v:k for k,v in m.items()}
    rs = str(r)
    decoded = ''.join(inv[int(d)] for d in rs)
    print(f"  Q: {q} ({a} {op} {b}) = {r} -> {decoded} (expected {p['answer']})")

show('correct', correct)
show('wrong1', wrong1)
show('wrong2', wrong2)
show('wrong3', wrong3)

# Look for "canonical" properties of the correct bijection:
# - assignment order? Frequency? First seen char?
# All bijections satisfy training, so structural feature unclear
# Maybe most "natural" bij — first chars get 0/1/2 in order?
# Let's compute "natural" rank
def natural_rank(m, all_chars_order):
    """Rank: sum of (digit position - char appearance order)^2"""
    score = 0
    for i, c in enumerate(all_chars_order):
        score += abs(i - m[c])
    return score

# Compute order chars appear in problem
chars_seen = []
for e in p['examples']:
    for c in e['input_value']:
        if c not in chars_seen: chars_seen.append(c)
    for c in e['output_value']:
        if c not in chars_seen: chars_seen.append(c)
for c in p['question']:
    if c not in chars_seen: chars_seen.append(c)
for c in p['answer']:
    if c not in chars_seen: chars_seen.append(c)
print(f"\nChars seen order: {chars_seen}")
chars_letters_only = [c for c in chars_seen if c not in '*+-']
print(f"Letters seen order: {chars_letters_only}")
print(f"correct ranks: {[correct[c] for c in chars_letters_only]}")
print(f"wrong1 ranks:  {[wrong1[c] for c in chars_letters_only]}")
print(f"wrong2 ranks:  {[wrong2[c] for c in chars_letters_only]}")
print(f"wrong3 ranks:  {[wrong3[c] for c in chars_letters_only]}")
