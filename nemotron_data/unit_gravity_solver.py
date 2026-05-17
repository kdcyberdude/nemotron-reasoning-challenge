"""
Simple deterministic solvers for unit_conversion (y=k*x) and gravity (d=0.5*g*t^2).
"""
import json, re, math, sys

def parse_unit_conversion(prompt):
    lines = prompt.strip().split('\n')
    examples = []
    question_x = None
    for line in lines:
        m = re.search(r'([\d.]+)\s*m\s+becomes\s+([\d.]+)', line)
        if m:
            examples.append((float(m.group(1)), float(m.group(2))))
        m2 = re.search(r'convert.*?:\s*([\d.]+)\s*m', line)
        if m2:
            question_x = float(m2.group(1))
    return examples, question_x

def solve_unit_conversion(examples, question_x):
    if not examples or question_x is None:
        return None
    from decimal import Decimal, ROUND_HALF_UP
    xs = [Decimal(str(x)) for x, y in examples]
    ys = [Decimal(str(y)) for x, y in examples]
    n = Decimal(len(examples))
    sx = sum(xs); sy = sum(ys); qx = Decimal(str(question_x))
    sxx = sum(x*x for x in xs); sxy = sum(x*y for x, y in zip(xs, ys))
    denom = n * sxx - sx * sx
    if denom != 0:
        k = (n * sxy - sx * sy) / denom
        b = (sy - k * sx) / n
        r = (k * qx + b).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
    else:
        k = sy / sx
        r = (k * qx).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
    return float(r)

def parse_gravity(prompt):
    lines = prompt.strip().split('\n')
    examples = []
    question_t = None
    for line in lines:
        m = re.search(r't\s*=\s*([\d.]+)s.*?distance\s*=\s*([\d.]+)\s*m', line)
        if m:
            examples.append((float(m.group(1)), float(m.group(2))))
        m2 = re.search(r'falling distance for t\s*=\s*([\d.]+)s', line)
        if m2:
            question_t = float(m2.group(1))
    return examples, question_t

def solve_gravity(examples, question_t):
    if not examples or question_t is None:
        return None
    # g = 2*d / t^2 from each example, then average
    gs = [2 * d / (t * t) for t, d in examples]
    g_avg = sum(gs) / len(gs)
    result = 0.5 * g_avg * question_t * question_t
    return round(result, 2)

def main():
    failed = [json.loads(l) for l in open('/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl')]
    results = []
    for p in failed:
        cat = p['category']
        if cat not in ('unit_conversion', 'gravity'):
            continue
        prompt = p.get('prompt', '')
        gold = p.get('answer', '')
        if cat == 'unit_conversion':
            examples, qx = parse_unit_conversion(prompt)
            pred = solve_unit_conversion(examples, qx)
        else:
            examples, qt = parse_gravity(prompt)
            pred = solve_gravity(examples, qt)
        
        pred_str = str(pred) if pred is not None else None
        verified = (pred_str == gold)
        results.append({
            'id': p['id'],
            'category': cat,
            'prediction': pred_str,
            'gold': gold,
            'verified': verified,
        })
        print(f"[{cat}] {p['id']}: pred={pred_str} gold={gold} {'✓' if verified else '✗'}")
    
    print(f"\nTotal: {len(results)}, Verified: {sum(1 for r in results if r['verified'])}")
    with open('/home/kd/Desktop/proj/kaggle/nemotron_data/unit_gravity_results.jsonl', 'w') as f:
        for r in results:
            f.write(json.dumps(r) + '\n')

if __name__ == '__main__':
    main()
