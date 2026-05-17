"""
Universal-rule approach for equation_numeric_guess:
Find a single operator family that works for ALL examples across ALL operators.
If found, apply to the probe query.
Also tries: each operator uses the same family parametrized by op position.
"""
import json, re, sys, math
from pathlib import Path
from collections import Counter

FAILED = Path('/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl')
OUT = Path('/home/kd/Desktop/proj/kaggle/nemotron_data/eq_guess_universal_results.jsonl')


def parse_prompt(prompt):
    """Returns (examples, question) where each example is (a, op, b, rhs_str)."""
    lines = prompt.strip().split('\n')
    examples, question = [], None
    for line in lines:
        m = re.match(r'\s*0*(\d+)\s*([^0-9\s]+)\s*0*(\d+)\s*=\s*(.+)', line)
        if m:
            a, op, b, rhs = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4).strip()
            examples.append((a, op, b, rhs))
        mq = re.search(r'(?:determine|result).*?:\s*0*(\d+)\s*([^0-9\s]+)\s*0*(\d+)', line, re.IGNORECASE)
        if mq:
            question = (int(mq.group(1)), mq.group(2), int(mq.group(3)))
    return examples, question


def fmt(v, ref=None):
    """Format value as string matching reference pattern where possible."""
    if v is None: return None
    s = str(v)
    if ref and ref.startswith('-') and v < 0:
        return s
    return s


def z2(x):
    return f"{int(x):02d}"


def make_families():
    """Return dict of name -> fn(a,b) -> str."""
    def safe(fn):
        def wrapper(a, b):
            try:
                r = fn(a, b)
                if r is None: return None
                return str(r) if r is not None else None
            except: return None
        return wrapper

    fams = {}
    # Arithmetic
    fams['add'] = safe(lambda a,b: a+b)
    fams['sub'] = safe(lambda a,b: a-b)
    fams['sub_rev'] = safe(lambda a,b: b-a)
    fams['mul'] = safe(lambda a,b: a*b)
    fams['abs_diff'] = safe(lambda a,b: abs(a-b))
    fams['floor_div'] = safe(lambda a,b: a//b if b else None)
    fams['mod'] = safe(lambda a,b: a%b if b else None)
    fams['max_ab'] = safe(lambda a,b: max(a,b))
    fams['min_ab'] = safe(lambda a,b: min(a,b))
    fams['gcd'] = safe(lambda a,b: math.gcd(a,b))
    # Signed (negative values)
    fams['neg_sub'] = safe(lambda a,b: -(a-b))
    fams['neg_add'] = safe(lambda a,b: -(a+b))
    # Concat
    fams['concat_ab'] = safe(lambda a,b: int(str(a)+str(b)))
    fams['concat_ba'] = safe(lambda a,b: int(str(b)+str(a)))
    fams['concat_rev_ab'] = safe(lambda a,b: int(str(a)[::-1]+str(b)))
    fams['concat_ab_rev'] = safe(lambda a,b: int(str(a)+str(b)[::-1]))
    fams['concat_rev_both'] = safe(lambda a,b: int(str(a)[::-1]+str(b)[::-1]))
    fams['concat_rev_ba'] = safe(lambda a,b: int(str(b)[::-1]+str(a)))
    fams['concat_ba_rev'] = safe(lambda a,b: int(str(b)+str(a)[::-1]))
    # Multiplied by reversed
    fams['a_mul_rev_b'] = safe(lambda a,b: a*int(str(b)[::-1]))
    fams['b_mul_rev_a'] = safe(lambda a,b: b*int(str(a)[::-1]))
    fams['rev_a_mul_rev_b'] = safe(lambda a,b: int(str(a)[::-1])*int(str(b)[::-1]))
    # With offsets
    for c in [-2,-1,1,2]:
        fams[f'add_c{c}'] = safe(lambda a,b,c=c: a+b+c)
        fams[f'sub_c{c}'] = safe(lambda a,b,c=c: a-b+c)
        fams[f'mul_c{c}'] = safe(lambda a,b,c=c: a*b+c)
    # Digit operations
    def digits2(x): return (int(str(x).zfill(2)[0]), int(str(x).zfill(2)[1]))
    d2 = digits2
    fams['d0a_d0b_concat'] = safe(lambda a,b: int(str(d2(a)[0])+str(d2(b)[0])))
    fams['d1a_d1b_concat'] = safe(lambda a,b: int(str(d2(a)[1])+str(d2(b)[1])))
    fams['d0a_d1b_sum'] = safe(lambda a,b: d2(a)[0]+d2(b)[1])
    fams['d1a_d0b_sum'] = safe(lambda a,b: d2(a)[1]+d2(b)[0])
    fams['digit_sum_ab'] = safe(lambda a,b: sum(int(c) for c in str(a)+str(b)))
    fams['digit_sum_a'] = safe(lambda a,b: sum(int(c) for c in str(a)))
    fams['digit_sum_b'] = safe(lambda a,b: sum(int(c) for c in str(b)))
    fams['xor'] = safe(lambda a,b: a^b)
    fams['bit_and'] = safe(lambda a,b: a&b)
    fams['bit_or'] = safe(lambda a,b: a|b)
    # Squares
    fams['a_sq'] = safe(lambda a,b: a*a)
    fams['b_sq'] = safe(lambda a,b: b*b)
    fams['a_sq_plus_b_sq'] = safe(lambda a,b: a*a+b*b)
    fams['a_sq_minus_b_sq'] = safe(lambda a,b: a*a-b*b)
    fams['a_mul_rev_b_minus_10'] = safe(lambda a,b: a*int(str(b)[::-1])-10)
    fams['a_mul_rev_b_plus_10'] = safe(lambda a,b: a*int(str(b)[::-1])+10)
    # 4-digit digit combos
    fams['d0a_d0b_d1a_d1b'] = safe(lambda a,b: int(str(d2(a)[0])+str(d2(b)[0])+str(d2(a)[1])+str(d2(b)[1])))
    fams['d0a_d1a_d0b_d1b'] = safe(lambda a,b: int(str(d2(a)[0])+str(d2(a)[1])+str(d2(b)[0])+str(d2(b)[1])))
    fams['d0b_d0a_d1b_d1a'] = safe(lambda a,b: int(str(d2(b)[0])+str(d2(a)[0])+str(d2(b)[1])+str(d2(a)[1])))
    fams['d1b_d1a_d0b_d0a'] = safe(lambda a,b: int(str(d2(b)[1])+str(d2(a)[1])+str(d2(b)[0])+str(d2(a)[0])))
    return fams


FAMILIES = make_families()


def solve_universal(examples, question):
    """Try to find a single family that works for ALL examples regardless of operator."""
    universal_fits = []
    for fname, ffn in FAMILIES.items():
        fits_all = True
        for a, op, b, rhs in examples:
            pred = ffn(a, b)
            if pred != rhs:
                fits_all = False; break
        if fits_all:
            universal_fits.append(fname)
    if not universal_fits:
        return None, universal_fits
    # Apply best fit to query
    qa, qop, qb = question
    for fname in universal_fits:
        pred = FAMILIES[fname](qa, qb)
        if pred is not None:
            return pred, universal_fits
    return None, universal_fits


def solve_majority_per_op(examples, question):
    """Find family that fits for EACH operator's examples, then try probe."""
    from collections import defaultdict
    by_op = defaultdict(list)
    for a, op, b, rhs in examples:
        by_op[op].append((a, b, rhs))
    
    # For each op, find fitting families
    fits_per_op = {}
    for op, exs in by_op.items():
        good = []
        for fname, ffn in FAMILIES.items():
            if all(ffn(a,b) == rhs for a,b,rhs in exs):
                good.append(fname)
        fits_per_op[op] = good
    
    # For the probe, try each family that fits ALL known operators
    common_fams = None
    for op, fams in fits_per_op.items():
        if common_fams is None:
            common_fams = set(fams)
        else:
            common_fams &= set(fams)
    
    if not common_fams:
        # Fall back: use families from any single operator (the one with fewest fits)
        all_fits = [f for fams in fits_per_op.values() for f in fams]
        c = Counter(all_fits)
        # Use the most-common family across all operators
        if c:
            top_fam = c.most_common(1)[0][0]
            qa, qop, qb = question
            pred = FAMILIES[top_fam](qa, qb)
            return pred, fits_per_op, common_fams
        return None, fits_per_op, set()
    
    qa, qop, qb = question
    for fname in sorted(common_fams):
        pred = FAMILIES[fname](qa, qb)
        if pred is not None:
            return pred, fits_per_op, common_fams
    return None, fits_per_op, common_fams


def main():
    problems = [json.loads(l) for l in open(FAILED)]
    eq_guess = [p for p in problems if p['category'] == 'equation_numeric_guess']
    
    results = []
    verified_count = 0
    for p in eq_guess:
        examples, question = parse_prompt(p['prompt'])
        gold = p.get('answer', '')
        if not examples or not question:
            results.append({'id': p['id'], 'verified': False, 'strategy': 'parse_fail'})
            continue
        
        # Try universal rule
        pred_u, univ_fits = solve_universal(examples, question)
        if pred_u is not None:
            verified = (str(pred_u) == str(gold))
            if verified: verified_count += 1
            results.append({
                'id': p['id'], 'gold': gold, 'prediction': str(pred_u),
                'verified': verified, 'strategy': 'universal',
                'families': univ_fits[:5]
            })
            continue
        
        # Try common-across-all-ops family
        pred_m, fits_per_op, common = solve_majority_per_op(examples, question)
        if pred_m is not None:
            verified = (str(pred_m) == str(gold))
            if verified: verified_count += 1
            results.append({
                'id': p['id'], 'gold': gold, 'prediction': str(pred_m),
                'verified': verified, 'strategy': 'majority_op',
                'common_families': sorted(common)[:5]
            })
            continue
        
        results.append({'id': p['id'], 'gold': gold, 'verified': False, 'strategy': 'no_fit'})
    
    print(f"Total: {len(results)}, Verified: {verified_count}")
    strats = Counter(r.get('strategy') for r in results)
    print(f"Strategies: {dict(strats)}")
    
    # Show verified examples
    for r in results:
        if r.get('verified'):
            print(f"  VERIFIED: {r}")
    
    with open(OUT, 'w') as f:
        for r in results: f.write(json.dumps(r) + '\n')

if __name__ == '__main__':
    main()
