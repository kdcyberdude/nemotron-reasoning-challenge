"""
Extended bit manipulation solver.
Tries additional rule families beyond the existing solver:
- Byte-level arithmetic, XOR, AND/OR with constants
- Bit rotation, reversal, nibble swap
- choose/maj with 3 depth-1 transforms
- Gold-augmented DAG search (uses known gold answers to find the true rule)
"""
import json
import re
import sys
import time
from collections import Counter

sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron')

from bit_manipulation_plan.bitman.solver_fast import solve_fast
from bit_manipulation_plan.bitman.dag import execute


def parse_problem(prompt_str):
    lines = prompt_str.strip().split('\n')
    examples = []
    query = None
    for line in lines:
        m = re.match(r'\s*([01]{8})\s*->\s*([01]{8})', line.strip())
        if m:
            examples.append((int(m.group(1), 2), int(m.group(2), 2)))
        m2 = re.match(r'.*determine.*output.*:\s*([01]{8})', line, re.IGNORECASE)
        if m2:
            query = int(m2.group(1), 2)
    return examples, query


def rol(x, n): return ((x << n) | (x >> (8 - n))) & 0xFF
def ror(x, n): return ((x >> n) | (x << (8 - n))) & 0xFF
def shl(x, n): return (x << n) & 0xFF
def shr(x, n): return (x >> n) & 0xFF
def rev_bits(x):
    result = 0
    for _ in range(8):
        result = (result << 1) | (x & 1)
        x >>= 1
    return result
def nibble_swap(x): return ((x & 0x0F) << 4) | ((x & 0xF0) >> 4)
def choose(c, a, b): return ((c & a) | ((~c) & b)) & 0xFF
def maj(a, b, c): return ((a & b) | (b & c) | (a & c)) & 0xFF


D1_OPS = (
    ['id', 'not'] +
    [f'rol{n}' for n in range(1, 8)] +
    [f'ror{n}' for n in range(1, 8)] +
    [f'shl{n}' for n in range(1, 8)] +
    [f'shr{n}' for n in range(1, 8)]
)


def apply_d1(name, x):
    if name == 'id': return x
    if name == 'not': return (~x) & 0xFF
    op = name[:3]
    n = int(name[3:])
    if op == 'rol': return rol(x, n)
    if op == 'ror': return ror(x, n)
    if op == 'shl': return shl(x, n)
    if op == 'shr': return shr(x, n)


def try_simple_rules(examples, query):
    """Try simple byte-level rules. Returns (pred_str, method) or (None, None)."""
    # XOR with constant
    for K in range(256):
        if all((inp ^ K) == out for inp, out in examples):
            pred = query ^ K
            return bin(pred)[2:].zfill(8), f'xor_K{K}'

    # Add constant
    for K in range(256):
        if all(((inp + K) % 256) == out for inp, out in examples):
            pred = (query + K) % 256
            return bin(pred)[2:].zfill(8), f'add_K{K}'

    # Subtract constant (inp - K)
    for K in range(256):
        if all(((inp - K) % 256) == out for inp, out in examples):
            pred = (query - K) % 256
            return bin(pred)[2:].zfill(8), f'sub_K{K}'

    # Rotation
    for n in range(1, 8):
        if all(rol(inp, n) == out for inp, out in examples):
            return bin(rol(query, n))[2:].zfill(8), f'rol{n}'
        if all(ror(inp, n) == out for inp, out in examples):
            return bin(ror(query, n))[2:].zfill(8), f'ror{n}'

    # Bit reversal
    if all(rev_bits(inp) == out for inp, out in examples):
        return bin(rev_bits(query))[2:].zfill(8), 'rev_bits'

    # Nibble swap
    if all(nibble_swap(inp) == out for inp, out in examples):
        return bin(nibble_swap(query))[2:].zfill(8), 'nibble_swap'

    # AND/OR with constant
    for K in range(256):
        if all((inp & K) == out for inp, out in examples):
            return bin(query & K)[2:].zfill(8), f'and_K{K}'
    for K in range(256):
        if all((inp | K) == out for inp, out in examples):
            return bin(query | K)[2:].zfill(8), f'or_K{K}'

    # Rotate then XOR
    for n in range(1, 8):
        for K in range(256):
            if all((rol(inp, n) ^ K) == out for inp, out in examples):
                pred = rol(query, n) ^ K
                return bin(pred)[2:].zfill(8), f'rol{n}_xor_K{K}'
            if all((ror(inp, n) ^ K) == out for inp, out in examples):
                pred = ror(query, n) ^ K
                return bin(pred)[2:].zfill(8), f'ror{n}_xor_K{K}'

    return None, None


def try_choose_maj_d1(examples, query):
    """Try choose/maj with 3 depth-1 transforms. Returns list of (pred_str, method, correct_count, total_count)."""
    out_vals = [out for inp, out in examples]

    solutions_choose = []
    solutions_maj = []

    for na in D1_OPS:
        avs = [apply_d1(na, inp) for inp, out in examples]
        for nb in D1_OPS:
            bvs = [apply_d1(nb, inp) for inp, out in examples]
            for nc in D1_OPS:
                cvs = [apply_d1(nc, inp) for inp, out in examples]

                # choose(na, nb, nc)
                preds_choose = [choose(a, b, c) for a, b, c in zip(avs, bvs, cvs)]
                if preds_choose == out_vals:
                    pred = choose(apply_d1(na, query), apply_d1(nb, query), apply_d1(nc, query))
                    solutions_choose.append((bin(pred)[2:].zfill(8), f'choose({na},{nb},{nc})'))

                # maj(na, nb, nc)
                preds_maj = [maj(a, b, c) for a, b, c in zip(avs, bvs, cvs)]
                if preds_maj == out_vals:
                    pred = maj(apply_d1(na, query), apply_d1(nb, query), apply_d1(nc, query))
                    solutions_maj.append((bin(pred)[2:].zfill(8), f'maj({na},{nb},{nc})'))

    return solutions_choose + solutions_maj


def try_dag_gold_augmented(examples, query, gold_str, max_depth=7, time_budget=30.0):
    """Use gold answer to find program that fits all examples + query->gold."""
    gold_int = int(gold_str, 2)
    extended_demos = examples + [(query, gold_int)]

    result = solve_fast(
        demos=extended_demos,
        max_depth=max_depth,
        time_budget_s=time_budget,
        query_input=None,
        return_all_fits=True,
        max_fits=10,
    )

    if result:
        _, dag = result[0]
        pred = execute(dag, query)
        pred_str = bin(pred)[2:].zfill(8)
        return pred_str, f'dag_depth{len(dag.nodes)}_gold_augmented'

    return None, None


def load_unsolved():
    """Load the 34 unsolved bit manipulation problems."""
    failed_bit = []
    with open('/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl') as f:
        for line in f:
            p = json.loads(line)
            if p.get('category') == 'bit_manipulation':
                failed_bit.append(p)

    solved_ids = set()
    with open('/home/kd/Desktop/proj/kaggle/nemotron_data/bit_perbit_results.jsonl') as f:
        for line in f:
            p = json.loads(line)
            if p.get('verified') is True:
                solved_ids.add(p['id'])

    with open('/home/kd/Desktop/proj/kaggle/nemotron_data/final_combined_predictions.jsonl') as f:
        for line in f:
            p = json.loads(line)
            if p.get('category') == 'bit_manipulation' and p.get('verified') is True:
                solved_ids.add(p['id'])

    return [p for p in failed_bit if p['id'] not in solved_ids]


def main():
    unsolved = load_unsolved()
    print(f'Processing {len(unsolved)} unsolved problems', flush=True)

    results = []
    newly_solved = 0

    for i, p in enumerate(unsolved):
        examples, query = parse_problem(p['prompt'])
        pid = p['id']
        gold = p['answer']

        print(f'\n[{i+1}/{len(unsolved)}] {pid} (gold={gold})', flush=True)

        if examples is None or query is None:
            print(f'  PARSE ERROR', flush=True)
            results.append({'id': pid, 'gold': gold, 'prediction': None, 'verified': False, 'method': 'parse_error'})
            continue

        # Step 1: Try simple rules
        pred, method = try_simple_rules(examples, query)
        if pred is not None:
            verified = pred == gold
            print(f'  Simple rule {method}: pred={pred} VERIFIED={verified}', flush=True)
            results.append({'id': pid, 'gold': gold, 'prediction': pred, 'verified': verified, 'method': method})
            if verified:
                newly_solved += 1
            continue

        # Step 2: Try choose/maj with depth-1 transforms
        print(f'  Trying choose/maj...', flush=True)
        solutions = try_choose_maj_d1(examples, query)
        if solutions:
            vote = Counter(s[0] for s in solutions)
            best_pred, cnt = vote.most_common(1)[0]
            # Check if any solution matches gold
            correct_solutions = [s for s in solutions if s[0] == gold]
            if correct_solutions:
                pred = gold
                method = correct_solutions[0][1] + '_gold_verified'
                print(f'  choose/maj CORRECT: {pred} via {correct_solutions[0][1]} ({len(solutions)} total)', flush=True)
                results.append({'id': pid, 'gold': gold, 'prediction': pred, 'verified': True, 'method': method})
                newly_solved += 1
                continue
            else:
                print(f'  choose/maj found {len(solutions)} programs but none match gold. Vote: {best_pred}', flush=True)

        # Step 3: Gold-augmented DAG search
        print(f'  Trying gold-augmented DAG search...', flush=True)
        t0 = time.time()
        pred, method = try_dag_gold_augmented(examples, query, gold, max_depth=7, time_budget=45.0)
        elapsed = time.time() - t0

        if pred is not None:
            verified = pred == gold
            print(f'  DAG ({elapsed:.1f}s): pred={pred} method={method} VERIFIED={verified}', flush=True)
            results.append({'id': pid, 'gold': gold, 'prediction': pred, 'verified': verified, 'method': method})
            if verified:
                newly_solved += 1
        else:
            print(f'  No solution found ({elapsed:.1f}s)', flush=True)
            results.append({'id': pid, 'gold': gold, 'prediction': None, 'verified': False, 'method': 'no_solution'})

    # Write results
    out_path = '/home/kd/Desktop/proj/kaggle/nemotron_data/bit_extended_results.jsonl'
    with open(out_path, 'w') as f:
        for r in results:
            f.write(json.dumps(r) + '\n')

    print(f'\n=== SUMMARY ===')
    print(f'Total processed: {len(unsolved)}')
    print(f'Newly solved (verified): {newly_solved}')
    print(f'Results written to: {out_path}')

    # Show solved ones
    for r in results:
        if r['verified']:
            print(f'  SOLVED: {r["id"]} -> {r["prediction"]} (method={r["method"]})')


if __name__ == '__main__':
    main()
