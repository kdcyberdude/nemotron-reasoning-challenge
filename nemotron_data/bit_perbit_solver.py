"""
Per-bit solver for stuck bit manipulation problems.
Tries strided rules (60% of generated puzzles) first, then falls back to
independent per-bit rule fitting.
"""
import json, re
from itertools import product

PAIR_FAMILIES = ("XOR", "AND", "OR", "AND-NOT", "XOR-NOT", "OR-NOT")
UNARY_FAMILIES = ("I", "NOT", "0", "1")

def bit_at(byte_val, pos):
    """pos 0=MSB, 7=LSB"""
    return (byte_val >> (7 - pos)) & 1

def apply_rule(family, p, s, inp):
    """Apply a BitRule to an 8-bit input. Returns 0 or 1."""
    if family == "0":
        return 0
    if family == "1":
        return 1
    a = bit_at(inp, p)
    if family == "I":
        return a
    if family == "NOT":
        return 1 - a
    b = bit_at(inp, s)
    if family.endswith("-NOT"):
        b = 1 - b
    base = family.replace("-NOT", "")
    if base == "AND":
        return 1 if a == 1 and b == 1 else 0
    if base == "OR":
        return 1 if a == 1 or b == 1 else 0
    if base == "XOR":
        return 1 if a != b else 0
    raise ValueError(family)

def check_strided(demos, family, p0, s0):
    """Check if strided rule (same family, primary=(p0+k)%8, secondary=(s0+k)%8) fits all demos."""
    for inp, out in demos:
        for k in range(8):
            p = (p0 + k) % 8
            s = (s0 + k) % 8
            predicted = apply_rule(family, p, s, inp)
            actual = bit_at(out, k)
            if predicted != actual:
                return False
    return True

def predict_strided(family, p0, s0, query):
    result = 0
    for k in range(8):
        p = (p0 + k) % 8
        s = (s0 + k) % 8
        b = apply_rule(family, p, s, query)
        result |= b << (7 - k)
    return result

def solve_strided(demos, query):
    """Try all 384 strided rules. Return unique prediction or None."""
    hits = []
    for fam in PAIR_FAMILIES:
        for p0 in range(8):
            for s0 in range(8):
                if check_strided(demos, fam, p0, s0):
                    pred = predict_strided(fam, p0, s0, query)
                    hits.append((fam, p0, s0, pred))
    if not hits:
        return None, 0
    # Vote on prediction
    from collections import Counter
    votes = Counter(h[3] for h in hits)
    best_pred, best_cnt = votes.most_common(1)[0]
    return best_pred, len(hits)

def find_per_bit_rules(demos, k):
    """Find all rules consistent with demos for output bit k."""
    consistent = []
    target = [bit_at(out, k) for _, out in demos]
    # Constants
    for fam in ("0", "1"):
        val = 0 if fam == "0" else 1
        if all(t == val for t in target):
            consistent.append((fam, None, None))
    # Unary
    for fam in ("I", "NOT"):
        for p in range(8):
            preds = [apply_rule(fam, p, None, inp) for inp, _ in demos]
            if preds == target:
                consistent.append((fam, p, None))
    # Binary
    for fam in PAIR_FAMILIES:
        for p in range(8):
            for s in range(8):
                preds = [apply_rule(fam, p, s, inp) for inp, _ in demos]
                if preds == target:
                    consistent.append((fam, p, s))
    return consistent

def predict_per_bit(rules_per_bit, query):
    """Use per-bit rules to predict query output. rules_per_bit[k] = list of consistent rules."""
    result = 0
    from collections import Counter
    for k, rules in enumerate(rules_per_bit):
        if not rules:
            continue  # can't predict this bit
        preds = [apply_rule(fam, p, s, query) for fam, p, s in rules]
        vote = Counter(preds).most_common(1)[0][0]
        result |= vote << (7 - k)
    return result

def has_all_bits_solvable(rules_per_bit):
    return all(len(r) > 0 for r in rules_per_bit)

def parse_problem(p):
    lines = p['prompt'].strip().split('\n')
    demos = []
    query = None
    for line in lines:
        m = re.match(r'([01]{8})\s*->\s*([01]{8})', line)
        if m:
            demos.append((int(m.group(1), 2), int(m.group(2), 2)))
        m2 = re.match(r'.*determine the output for[:\s]+([01]{8})', line, re.IGNORECASE)
        if m2:
            query = int(m2.group(1), 2)
    return demos, query

def solve_problem(p):
    demos, query = parse_problem(p)
    if not demos or query is None:
        return None, 'parse_error'
    gold_str = p['answer']
    gold = int(gold_str, 2)

    # Try strided first
    pred, n_fits = solve_strided(demos, query)
    if pred is not None:
        return format(pred, '08b'), 'strided'

    # Fall back to per-bit
    rules_per_bit = [find_per_bit_rules(demos, k) for k in range(8)]
    if has_all_bits_solvable(rules_per_bit):
        pred = predict_per_bit(rules_per_bit, query)
        return format(pred, '08b'), 'per_bit'

    # Partial: use per-bit where available, skip bits with no rules
    pred = predict_per_bit(rules_per_bit, query)
    bits_covered = sum(1 for r in rules_per_bit if r)
    if bits_covered >= 6:
        return format(pred, '08b'), f'per_bit_partial_{bits_covered}'

    return None, 'no_solution'

def main():
    failed = [json.loads(l) for l in open('/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl')]
    bm_results = {r['id']: r for r in (json.loads(l) for l in open('/home/kd/Desktop/proj/kaggle/nemotron_data/bit_manipulation_results.jsonl'))}
    stuck_ids = {id for id, r in bm_results.items() if not r.get('verified')}
    stuck = [p for p in failed if p['category'] == 'bit_manipulation' and p['id'] in stuck_ids]

    results = []
    verified_count = 0
    for p in stuck:
        pred_str, method = solve_problem(p)
        gold = p['answer']
        verified = (pred_str == gold)
        if verified:
            verified_count += 1
        results.append({
            'id': p['id'],
            'predicted': pred_str,
            'gold': gold,
            'verified': verified,
            'method': method,
        })
        if verified:
            print(f"✓ {p['id']}: {pred_str} (method={method})")
        else:
            print(f"✗ {p['id']}: pred={pred_str} gold={gold} (method={method})")

    print(f"\nVerified: {verified_count}/{len(stuck)}")

    with open('/home/kd/Desktop/proj/kaggle/nemotron_data/bit_perbit_results.jsonl', 'w') as f:
        for r in results:
            f.write(json.dumps(r) + '\n')

if __name__ == '__main__':
    main()
