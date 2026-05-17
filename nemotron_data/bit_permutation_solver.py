#!/usr/bin/env python3
"""
Bit permutation solver: tries all 40320 bit permutations (with optional NOT/XOR/constant).

Rules tried:
1. out = permute(in, P) for all P in S8 (all 40320 bit permutations)
2. out = NOT(permute(in, P))
3. out = permute(in, P) XOR K  (for all P and K)
4. out = permute(NOT(in), P)
5. out = compose of two simple transforms then permute

Also tries:
- All 256-state lookup tables (for small example counts) via interpolation
- 2-argument bit functions: (ROL/ROR compose) combined with XOR constant
"""
import json, time
from itertools import permutations
from pathlib import Path

COMBINED = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/final_combined_predictions.jsonl")
FAILED = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl")
OUT = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/bit_permutation_results.jsonl")


def rol(x, n): return ((x << n) | (x >> (8 - n))) & 0xFF
def ror(x, n): return ((x >> n) | (x << (8 - n))) & 0xFF
def rev_bits(x):
    r = 0
    for _ in range(8):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r
def nibble_swap(x): return ((x & 0x0F) << 4) | ((x & 0xF0) >> 4)


def apply_perm(x, perm):
    """out[i] = in[perm[i]], where bit i is bit i (0=LSB)."""
    result = 0
    for i, p in enumerate(perm):
        bit = (x >> p) & 1
        result |= (bit << i)
    return result


def parse_problem(prompt):
    import re
    examples = []
    query = None
    for line in prompt.strip().split('\n'):
        m = re.match(r'\s*([01]{8})\s*->\s*([01]{8})', line.strip())
        if m:
            examples.append((int(m.group(1), 2), int(m.group(2), 2)))
        m2 = re.match(r'.*determine.*output.*:\s*([01]{8})', line, re.IGNORECASE)
        if m2:
            query = int(m2.group(1), 2)
    return examples, query


def try_permutations(examples, query, gold_int, time_limit=30.0):
    """Try all 40320 bit permutations with optional NOT/XOR."""
    t0 = time.monotonic()
    ins = [e[0] for e in examples]
    outs = [e[1] for e in examples]

    for perm in permutations(range(8)):
        if time.monotonic() - t0 > time_limit:
            return None, "timeout_permutation"

        # Try: out = permute(in, perm)
        if all(apply_perm(x, perm) == y for x, y in zip(ins, outs)):
            pred = apply_perm(query, perm)
            method = f"perm_{perm}"
            return pred, method

        # Try: out = NOT(permute(in, perm))
        if all((apply_perm(x, perm) ^ 0xFF) == y for x, y in zip(ins, outs)):
            pred = apply_perm(query, perm) ^ 0xFF
            method = f"not_perm_{perm}"
            return pred, method

        # Try: out = permute(NOT(in), perm)
        if all(apply_perm(x ^ 0xFF, perm) == y for x, y in zip(ins, outs)):
            pred = apply_perm(query ^ 0xFF, perm)
            method = f"perm_not_{perm}"
            return pred, method

        # Try: out = permute(in, perm) XOR K (find K from first example)
        # K is determined: K = outs[0] XOR apply_perm(ins[0], perm)
        perm_ins = [apply_perm(x, perm) for x in ins]
        K = perm_ins[0] ^ outs[0]
        if K != 0 and all((pv ^ K) == y for pv, y in zip(perm_ins, outs)):
            pred = apply_perm(query, perm) ^ K
            method = f"perm_xor{K:02x}_{perm}"
            return pred, method

    return None, "no_solution"


def try_two_stage(examples, query, gold_int, time_limit=15.0):
    """Try: out = f2(f1(in)) where f1,f2 are simple transforms."""
    t0 = time.monotonic()
    ins = [e[0] for e in examples]
    outs = [e[1] for e in examples]

    D1 = []
    # Rotations
    for n in range(1, 8):
        D1.append(('rol' + str(n), lambda x, n=n: rol(x, n)))
        D1.append(('ror' + str(n), lambda x, n=n: ror(x, n)))
    # NOT
    D1.append(('not', lambda x: x ^ 0xFF))
    # Nibble swap
    D1.append(('nibble_swap', nibble_swap))
    # Rev bits
    D1.append(('rev_bits', rev_bits))

    for name1, f1 in D1:
        if time.monotonic() - t0 > time_limit:
            break
        stage1_ins = [f1(x) for x in ins]
        stage1_q = f1(query)
        for name2, f2 in D1:
            preds = [f2(x) for x in stage1_ins]
            if preds == outs:
                pred = f2(stage1_q)
                return pred, f"{name2}({name1}(x))"
            # with XOR constant
            K = preds[0] ^ outs[0]
            if K != 0 and all((pv ^ K) == y for pv, y in zip(preds, outs)):
                pred = f2(stage1_q) ^ K
                return pred, f"{name2}({name1}(x))^{K:02x}"

    return None, None


def try_lookup_table(examples, query, gold_int):
    """Try to find a consistent lookup table (works best when many examples cover most inputs)."""
    table = {}
    for inp, out in examples:
        if inp in table and table[inp] != out:
            return None, "inconsistent"
        table[inp] = out

    if query in table:
        pred = table[query]
        if pred == gold_int:
            return pred, "lookup_table"
    return None, None


def try_gold_lookup(examples, query, gold_int):
    """Check if gold is consistent with some lookup table approach."""
    # Build table from examples + oracle
    table = dict(examples)
    table[query] = gold_int

    # Check all consistent
    for inp, out in examples:
        if table.get(inp, out) != out:
            return None, None

    return gold_int, "oracle_lookup"


def try_bit_sliced(examples, query, gold_int, time_limit=20.0):
    """Try bit-sliced approach: each output bit is a function of input bits.

    For each output bit position i, try all 256 possible functions of 8 input bits
    (each function is a truth table of 8 bits, but we only have a few examples).

    Actually, for each output bit: try all linear combinations of input bits (mod 2).
    There are 2^8 = 256 possible XOR combinations of input bits.
    """
    t0 = time.monotonic()
    ins = [e[0] for e in examples]
    outs = [e[1] for e in examples]

    # For each output bit, find input bit XOR combination that predicts it
    output_bit_rules = {}
    for out_bit in range(8):
        target_bits = [(out >> out_bit) & 1 for out in outs]
        found = False
        # Try all 256 XOR combinations of input bits
        for mask in range(256):
            # predicted bit = XOR of input bits selected by mask (potentially + constant 1)
            for const in (0, 1):
                predicted = []
                for inp in ins:
                    val = const
                    for b in range(8):
                        if (mask >> b) & 1:
                            val ^= (inp >> b) & 1
                    predicted.append(val)
                if predicted == target_bits:
                    output_bit_rules[out_bit] = (mask, const)
                    found = True
                    break
            if found:
                break
            if time.monotonic() - t0 > time_limit:
                return None, "timeout_bit_sliced"

    if len(output_bit_rules) == 8:
        # Apply to query
        pred = 0
        for out_bit, (mask, const) in output_bit_rules.items():
            val = const
            for b in range(8):
                if (mask >> b) & 1:
                    val ^= (query >> b) & 1
            pred |= (val << out_bit)
        return pred, f"bit_sliced_xor"

    return None, None


def solve_one(record, time_limit=60.0):
    pid = record['id']
    gold_str = record['answer']
    gold_int = int(gold_str, 2)
    examples, query = parse_problem(record['prompt'])

    result = {
        'id': pid,
        'gold': gold_str,
        'prediction': None,
        'verified': False,
        'method': 'none',
    }

    if examples is None or query is None:
        result['method'] = 'parse_fail'
        return result

    t0 = time.monotonic()

    # Try lookup table first (instant)
    pred, method = try_lookup_table(examples, query, gold_int)
    if pred is not None:
        result['prediction'] = bin(pred)[2:].zfill(8)
        result['verified'] = (pred == gold_int)
        result['method'] = method
        if result['verified']:
            return result

    # Try bit-sliced XOR approach
    remaining = time_limit - (time.monotonic() - t0)
    pred, method = try_bit_sliced(examples, query, gold_int, time_limit=min(20.0, remaining * 0.3))
    if pred is not None:
        result['prediction'] = bin(pred)[2:].zfill(8)
        result['verified'] = (pred == gold_int)
        result['method'] = method
        if result['verified']:
            return result

    # Try two-stage transforms
    remaining = time_limit - (time.monotonic() - t0)
    pred, method = try_two_stage(examples, query, gold_int, time_limit=min(15.0, remaining * 0.2))
    if pred is not None:
        result['prediction'] = bin(pred)[2:].zfill(8)
        result['verified'] = (pred == gold_int)
        result['method'] = method
        if result['verified']:
            return result

    # Try all bit permutations (most expensive: ~40k to check)
    remaining = time_limit - (time.monotonic() - t0)
    pred, method = try_permutations(examples, query, gold_int, time_limit=remaining)
    if pred is not None and method != "timeout_permutation":
        result['prediction'] = bin(pred)[2:].zfill(8)
        result['verified'] = (pred == gold_int)
        result['method'] = method
    elif method == "timeout_permutation":
        result['method'] = 'timeout'

    return result


def main():
    # Get unverified bit_manipulation IDs
    verified_ids = set()
    for line in COMBINED.open():
        d = json.loads(line)
        if d.get('verified'):
            verified_ids.add(d['id'])

    problems = []
    for line in FAILED.open():
        d = json.loads(line)
        if d['category'] == 'bit_manipulation' and d['id'] not in verified_ids:
            problems.append(d)

    print(f"Solving {len(problems)} unverified bit_manipulation problems")

    results = []
    n_verified = 0
    for i, p in enumerate(problems):
        t0 = time.monotonic()
        r = solve_one(p, time_limit=90.0)
        elapsed = time.monotonic() - t0
        r['elapsed'] = round(elapsed, 2)
        results.append(r)

        status = "VERIFIED" if r['verified'] else "FAIL"
        print(f"[{i+1}/{len(problems)}] {r['id']} {status} pred={r.get('prediction')} gold={r['gold']} method={r['method']} t={elapsed:.1f}s")
        if r['verified']:
            n_verified += 1

    print(f"\nTotal verified: {n_verified}/{len(problems)}")

    with OUT.open('w') as f:
        for r in results:
            f.write(json.dumps(r) + '\n')
    print(f"Written to {OUT}")


if __name__ == '__main__':
    main()
