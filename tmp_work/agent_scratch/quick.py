"""Quick exploration: what op + bij + sign produces gold."""
import json, sys, os
sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron')
os.chdir('/home/kd/Desktop/proj/kaggle/nemotron')
import numpy as np
import crypto_brute_fast as cbf

p = json.loads(open('dataset/problems/5e95a417.jsonl').read())
gold = p['answer']

# Try: what if the operator ':' isn't mul, but something else, and ex1 just LOOKS like mul.
# Let me enumerate ALL (bij, op_for_:, transform) that satisfy ex1 ONLY.
# Then for each, compute Q and see if Q matches gold.

NP_OPS = cbf.NP_OPS
NP_OPS_dict = dict(NP_OPS)

from itertools import permutations
TRANSFORMS = [(rl, rr, rrr) for rl in [False, True] for rr in [False, True] for rrr in [False, True]]

def parse_n(s, bij):
    n = 0
    for c in s:
        if c not in bij: return None
        n = n*10 + bij[c]
    return n

def enc(n, inv, tl=None):
    if n < 0: return None
    if n == 0:
        if 0 not in inv: return None
        s = inv[0]
    else:
        s = ''; nn = n
        while nn > 0:
            d = nn % 10
            if d not in inv: return None
            s = inv[d] + s
            nn //= 10
    if tl is not None:
        if len(s) > tl: return None
        if 0 not in inv: return None
        s = inv[0]*(tl-len(s)) + s
    return s

# Iterate: bij over chars in ex1 and Q  = chars |, ], ?, $, &, (, > (the latter two from gold)
# 7 chars
all_chars_in_ex1_q = ['|', ']', '?', '$', '&', '(', '>']
ex1_chars = ['|', ']', '?', '$', '&']

q_lv, q_op, q_rv = '$]', ':', ']$'
gold_target = '](>?'

# For each op and transform, find bij satisfying ex1
# Then check if Q with same op,transform matches gold
hits = []
for op_name, op_func in NP_OPS:
    for t in TRANSFORMS:
        rl, rr, rrr = t
        # Enumerate bij for ex1_chars
        for digits in permutations(range(10), 5):
            bij = dict(zip(ex1_chars, digits))
            bij_inv = {v: k for k, v in bij.items()}
            lv = '||'[::-1] if rl else '||'
            rv = ']?'[::-1] if rr else ']?'
            a = parse_n(lv, bij); b = parse_n(rv, bij)
            try:
                r = int(op_func(np.array([a]), np.array([b]))[0])
            except: continue
            if r < 0: continue
            e = enc(r, bij_inv, 4)
            if e is None: continue
            if rrr: e = e[::-1]
            if e != ']$?&': continue
            # ex1 OK. Now apply same op,transform to Q.
            # Q chars: $, ], + ans chars: ], (, >, ?
            # So need bij for '(' and '>'
            free_digs = [d for d in range(10) if d not in digits]
            for d_paren in free_digs:
                for d_gt in free_digs:
                    if d_paren == d_gt: continue
                    bij_full = dict(bij)
                    bij_full['('] = d_paren
                    bij_full['>'] = d_gt
                    bij_inv_full = {v: k for k, v in bij_full.items()}
                    qlv = q_lv[::-1] if rl else q_lv
                    qrv = q_rv[::-1] if rr else q_rv
                    qa = parse_n(qlv, bij_full); qb = parse_n(qrv, bij_full)
                    try:
                        qr = int(op_func(np.array([qa]), np.array([qb]))[0])
                    except: continue
                    if qr < 0: continue
                    e_q = enc(qr, bij_inv_full, 4)
                    if e_q is None: continue
                    if rrr: e_q = e_q[::-1]
                    if e_q == gold_target:
                        hits.append((op_name, t, dict(bij_full)))

print(f'Hits without ex2/ex3 check: {len(hits)}')
if hits:
    by_op = {}
    for h in hits:
        by_op.setdefault(h[0], 0)
        by_op[h[0]] += 1
    print('By op:', sorted(by_op.items(), key=lambda x: -x[1])[:10])

    # Now check each hit against ex2 and ex3
    valid = []
    for op_name, t, bij in hits:
        bij_inv = {v: k for k, v in bij.items()}
        # ex2: |? OP {| = (|
        ex2_chars_missing = ['{']
        ex3_chars_missing = ['/']
        free_for_ex2 = [d for d in range(10) if d not in bij.values()]
        for d_brace in free_for_ex2:
            bij_e2 = dict(bij); bij_e2['{'] = d_brace
            bij_inv_e2 = {v: k for k, v in bij_e2.items()}
            ex2_ok = False
            ex2_choice = None
            for op2_name, op2_func in NP_OPS:
                for t2 in TRANSFORMS:
                    rl2, rr2, rrr2 = t2
                    lv2 = '|?'[::-1] if rl2 else '|?'
                    rv2 = '{|'[::-1] if rr2 else '{|'
                    a2 = parse_n(lv2, bij_e2); b2 = parse_n(rv2, bij_e2)
                    try:
                        r2 = int(op2_func(np.array([a2]), np.array([b2]))[0])
                    except: continue
                    if r2 < 0: continue
                    e2 = enc(r2, bij_inv_e2, 2)
                    if e2 is None: continue
                    if rrr2: e2 = e2[::-1]
                    if e2 == '(|':
                        ex2_ok = True; ex2_choice = (op2_name, t2); break
                if ex2_ok: break
            if not ex2_ok: continue
            free_for_ex3 = [d for d in range(10) if d not in bij_e2.values()]
            for d_slash in free_for_ex3:
                bij_e3 = dict(bij_e2); bij_e3['/'] = d_slash
                bij_inv_e3 = {v: k for k, v in bij_e3.items()}
                ex3_ok = False
                ex3_choice = None
                for op3_name, op3_func in NP_OPS:
                    for t3 in TRANSFORMS:
                        rl3, rr3, rrr3 = t3
                        lv3 = '?('[::-1] if rl3 else '?('
                        rv3 = '&/'[::-1] if rr3 else '&/'
                        a3 = parse_n(lv3, bij_e3); b3 = parse_n(rv3, bij_e3)
                        try:
                            r3 = int(op3_func(np.array([a3]), np.array([b3]))[0])
                        except: continue
                        if r3 < 0: continue
                        e3 = enc(r3, bij_inv_e3, 3)
                        if e3 is None: continue
                        if rrr3: e3 = e3[::-1]
                        if e3 == ']]{':
                            ex3_ok = True; ex3_choice = (op3_name, t3); break
                    if ex3_ok: break
                if not ex3_ok: continue
                valid.append((op_name, t, bij_e3, ex2_choice, ex3_choice))
                if len(valid) <= 30:
                    print(f'VALID: op1={op_name} t={t} bij={dict(sorted(bij_e3.items()))} ex2={ex2_choice} ex3={ex3_choice}')
    print(f'Total valid (all 3 examples + Q): {len(valid)}')
