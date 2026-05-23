"""Investigate v15 per-op solutions for 30e4b199."""
import json, time
import sys
sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron/nemotron_data/crypto_solver')

from solver_v15 import RULES, per_op_csp_single

with open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/30e4b199.jsonl') as f:
    problem = json.loads(f.readline())

# Build per-op examples
from collections import defaultdict
by_op = defaultdict(list)
for e in problem['examples']:
    inp = e['input_value']; out = e['output_value']
    by_op[inp[2]].append((inp[0], inp[1], inp[3], inp[4], tuple(out)))

print("Per-op:")
for op, exs in by_op.items():
    print(f"  {op}: {exs}")

# Try all rules for '*' and find ones that fit
print("\nLooking for '*' rules:")
star_ok = []
deadline = time.time() + 60
for rname, rfn in RULES:
    if time.time() > deadline:
        break
    mapping = per_op_csp_single(by_op['*'], rfn, '*', time.time() + 0.5)
    if mapping is not None:
        star_ok.append((rname, mapping))

print(f"\n'*' rules: {len(star_ok)}")
for rname, mp in star_ok[:30]:
    print(f"  {rname}: {mp}")

# Try all rules for '<' (much harder - 4-char output)
print("\nLooking for '<' rules:")
lt_ok = []
deadline = time.time() + 300
done = 0
for rname, rfn in RULES:
    if time.time() > deadline:
        print(f"  Timeout after {done} rules")
        break
    done += 1
    if done % 5000 == 0:
        print(f"  Tried {done} rules, found {len(lt_ok)}", flush=True)
    mapping = per_op_csp_single(by_op['<'], rfn, '<', time.time() + 0.5)
    if mapping is not None:
        lt_ok.append((rname, mapping))
        if len(lt_ok) <= 20:
            print(f"  {rname}: {mp}")

print(f"\n'<' rules: {len(lt_ok)}")
for rname, mp in lt_ok[:30]:
    print(f"  {rname}: {mp}")
