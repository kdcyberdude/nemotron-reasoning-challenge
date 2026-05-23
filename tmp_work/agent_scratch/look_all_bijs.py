"""List all bijections that satisfy all 3 examples with appropriate ops/transforms."""
import json
import math
import os, sys
from itertools import permutations
sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron')
os.chdir('/home/kd/Desktop/proj/kaggle/nemotron')

import numpy as np
import crypto_brute_fast as cbf

p = json.loads(open('dataset/problems/5e95a417.jsonl').read())
NP_OPS = cbf.NP_OPS
NP_OPS_dict = dict(NP_OPS)

def parse_num(s, bij):
    n = 0
    for c in s:
        n = n*10 + bij[c]
    return n

def encode(n, bij_inv, target_len=None):
    if n < 0: return None
    if n == 0:
        if 0 not in bij_inv: return None
        s = bij_inv[0]
    else:
        s = ''
        nn = n
        while nn > 0:
            d = nn % 10
            if d not in bij_inv: return None
            s = bij_inv[d] + s
            nn //= 10
    if target_len is not None:
        if len(s) > target_len: return None
        if 0 not in bij_inv: return None
        s = bij_inv[0] * (target_len - len(s)) + s
    return s

TRANSFORMS = [(rl, rr, rrr) for rl in [False, True] for rr in [False, True] for rrr in [False, True]]

# Use known chars 8 + try '>' inclusion
chars_8 = sorted(set('$&(/?]{|'))
target_ex = [
    ('||', ']?', ']$?&'),
    ('|?', '{|', '(|'),
    ('?(', '&/', ']]{'),
]

def find_op_transform(lv_str, rv_str, ov, bij):
    bij_inv = {v: k for k, v in bij.items()}
    for op_name, op_func in NP_OPS:
        for t in TRANSFORMS:
            rl, rr, rrr = t
            lv = lv_str[::-1] if rl else lv_str
            rv = rv_str[::-1] if rr else rv_str
            a = parse_num(lv, bij); b = parse_num(rv, bij)
            try:
                r = int(op_func(np.array([a]), np.array([b]))[0])
            except: continue
            if r < 0: continue
            # Allow target_len = natural OR len(ov)
            for tlen in [len(ov), len(str(r))]:
                if tlen < len(str(r)): continue
                enc = encode(r, bij_inv, tlen)
                if enc is None: continue
                if rrr: enc = enc[::-1]
                if enc == ov:
                    yield (op_name, t, tlen)

# Iterate
import time
t0 = time.monotonic()
total = 0
configs = []
seen_q_answers = {}

q_lv, q_rv = '$]', ']$'
target_ans = '](>?'

for digits in permutations(range(10), 8):
    bij = dict(zip(chars_8, digits))
    # Find op,transform for each example
    e1 = list(find_op_transform(*target_ex[0], bij))
    if not e1: continue
    e2 = list(find_op_transform(*target_ex[1], bij))
    if not e2: continue
    e3 = list(find_op_transform(*target_ex[2], bij))
    if not e3: continue
    # All examples satisfiable. Now try each (op,transform) from e1 for Q
    for op_name, t, tlen1 in e1:
        rl, rr, rrr = t
        qlv = q_lv[::-1] if rl else q_lv
        qrv = q_rv[::-1] if rr else q_rv
        qa = parse_num(qlv, bij); qb = parse_num(qrv, bij)
        op_func = NP_OPS_dict[op_name]
        try:
            qr = int(op_func(np.array([qa]), np.array([qb]))[0])
        except: continue
        if qr < 0: continue
        # Try encoding with possible mystery char '>'
        bij_inv = {v: k for k, v in bij.items()}
        free_digs = set(range(10)) - set(digits)
        # Try each target_len in [4]
        for tlen in [4]:
            for fd in free_digs:
                ext_inv = dict(bij_inv); ext_inv[fd] = '>'
                enc = encode(qr, ext_inv, tlen)
                if enc is None: continue
                if rrr: enc = enc[::-1]
                if enc == target_ans:
                    configs.append((bij, op_name, t, fd))
                    if len(configs) <= 30:
                        print(f'bij={dict(sorted(bij.items()))} op={op_name} t={t} >={fd}')
            # Also without mystery
            enc = encode(qr, bij_inv, tlen)
            if enc is None: continue
            if rrr: enc = enc[::-1]
            if enc == target_ans:
                configs.append((bij, op_name, t, None))
                if len(configs) <= 30:
                    print(f'bij={dict(sorted(bij.items()))} op={op_name} t={t} (no mystery)')
    total += 1
    if total % 100000 == 0:
        print(f'  ... {total} bijs checked, configs={len(configs)} elapsed={time.monotonic()-t0:.1f}s')

print(f'Total configs producing answer: {len(configs)}')
