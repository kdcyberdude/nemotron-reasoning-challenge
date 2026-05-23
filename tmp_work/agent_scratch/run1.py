"""Exhaustively check all bij + all ops + all transforms to find Q answer = '](>?' """
import sys, os
sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron')
os.chdir('/home/kd/Desktop/proj/kaggle/nemotron')
import json
from itertools import permutations
import numpy as np
import crypto_brute_fast as cbf

p = json.loads(open('dataset/problems/5e95a417.jsonl').read())
NP_OPS = cbf.NP_OPS

chars_8 = sorted(set('$&(/?]{|'))
TRANSFORMS = [(rl, rr, rrr) for rl in [False, True] for rr in [False, True] for rrr in [False, True]]

# Each example needs >= 1 op-transform combo, Q must yield '](>?'.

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

# Precompute which (op, transform, tl) give the desired enc for each example
def find_ops_for_ex(lv, rv, ov, bij):
    """All (op_name, transform) where bij produces ov from lv,rv."""
    bij_inv = {v:k for k,v in bij.items()}
    out = []
    for op_name, op_func in NP_OPS:
        for t in TRANSFORMS:
            rl, rr, rrr = t
            lv2 = lv[::-1] if rl else lv
            rv2 = rv[::-1] if rr else rv
            a = parse_n(lv2, bij); b = parse_n(rv2, bij)
            try:
                r = int(op_func(np.array([a]), np.array([b]))[0])
            except: continue
            if r < 0: continue
            # Try expected lens
            for tl in [len(ov), len(str(r)) if r != 0 else 1]:
                e = enc(r, bij_inv, tl)
                if e is None: continue
                if rrr: e = e[::-1]
                if e == ov:
                    out.append((op_name, t, tl))
                    break
    return out

ex_specs = [
    ('||', ']?', ']$?&'),
    ('|?', '{|', '(|'),
    ('?(', '&/', ']]{'),
]
q_lv, q_rv = '$]', ']$'
gold = '](>?'

count_total = 0
hits = []
sys.stdout.write("Starting...\n"); sys.stdout.flush()

for digits in permutations(range(10), 8):
    bij = dict(zip(chars_8, digits))
    e1 = find_ops_for_ex(*ex_specs[0], bij)
    if not e1: continue
    e2 = find_ops_for_ex(*ex_specs[1], bij)
    if not e2: continue
    e3 = find_ops_for_ex(*ex_specs[2], bij)
    if not e3: continue
    # All 3 examples satisfiable
    bij_inv = {v:k for k,v in bij.items()}
    for op_name, t, _ in e1:
        rl, rr, rrr = t
        qlv = q_lv[::-1] if rl else q_lv
        qrv = q_rv[::-1] if rr else q_rv
        a = parse_n(qlv, bij); b = parse_n(qrv, bij)
        op_func = dict(NP_OPS)[op_name]
        try:
            qr = int(op_func(np.array([a]), np.array([b]))[0])
        except: continue
        if qr < 0: continue
        # Try all extensions with '>' = a free digit
        free_digs = list(set(range(10)) - set(digits))
        for fd in free_digs:
            ext_inv = dict(bij_inv); ext_inv[fd] = '>'
            for tl in [4, len(str(qr))]:
                e = enc(qr, ext_inv, tl)
                if e is None: continue
                if rrr: e = e[::-1]
                if e == gold:
                    hits.append((dict(bij), op_name, t, fd))
                    if len(hits) <= 30:
                        sys.stdout.write(f'bij={dict(sorted(bij.items()))} op={op_name} t={t} >={fd} -> {e}\n')
                        sys.stdout.flush()
    count_total += 1
    if count_total % 200000 == 0:
        sys.stdout.write(f'  ... {count_total} bijs, hits={len(hits)}\n'); sys.stdout.flush()

sys.stdout.write(f'TOTAL hits: {len(hits)}\n'); sys.stdout.flush()
