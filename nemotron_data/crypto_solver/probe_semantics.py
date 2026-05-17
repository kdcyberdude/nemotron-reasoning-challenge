"""
Probe the arithmetic semantics used by these cryptarithm problems.

We have 65 problems where the gold answer is known AND the model got them right
(so the gold is trustworthy). For each, we enumerate every possible (digit-mapping,
operator-mapping) under each hypothesis about precedence / division, count how many
are consistent with all examples AND produce the gold answer for the question.

A hypothesis is "consistent" if for every probed problem at least one mapping exists
that satisfies all examples AND yields the known gold answer.
"""
import json, itertools, sys
from collections import Counter
from pathlib import Path

PROBLEMS = Path('/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_solver/correct_cryptarithm.jsonl')


def evaluate(a, op1, b, op2, c, precedence, div_mode):
    """Return integer result or None if invalid under the rules."""
    def divide(x, y):
        if y == 0: return None
        if div_mode == 'exact':
            if x % y != 0: return None
            return x // y
        if div_mode == 'floor':
            return x // y
        if div_mode == 'trunc':
            # truncate toward zero
            q = abs(x) // abs(y)
            return q if (x >= 0) == (y >= 0) else -q
        raise ValueError(div_mode)

    def apply(x, op, y):
        if op == '+': return x + y
        if op == '-': return x - y
        if op == '*': return x * y
        if op == '/':
            return divide(x, y)
        raise ValueError(op)

    if precedence == 'ltr':
        r = apply(a, op1, b)
        if r is None: return None
        return apply(r, op2, c)
    elif precedence == 'pemdas':
        # *,/ first
        if op1 in '*/' and op2 in '+-':
            r = apply(a, op1, b)
            if r is None: return None
            return apply(r, op2, c)
        elif op1 in '+-' and op2 in '*/':
            r = apply(b, op2, c)
            if r is None: return None
            return apply(a, op1, r)
        else:
            # same precedence class → ltr
            r = apply(a, op1, b)
            if r is None: return None
            return apply(r, op2, c)
    else:
        raise ValueError(precedence)


def encode_int_as_cipher(n, digit_to_sym):
    """Convert non-negative int to cipher string using digit_to_sym mapping."""
    if n < 0: return None
    if n == 0:
        return digit_to_sym.get(0)
    out = []
    while n > 0:
        d = n % 10
        if d not in digit_to_sym: return None
        out.append(digit_to_sym[d])
        n //= 10
    return ''.join(reversed(out))


def solve_problem(problem, precedence, div_mode, target_question_output=None):
    """Try every (op-map, digit-map) consistent with examples. Yield mappings.
    If target_question_output given, only yield mappings that also match it on the question.
    """
    examples = problem['examples']
    question = problem['question']

    # Collect symbols
    op_syms = set()
    dig_syms = set()
    for ex in examples:
        s = ex['input_value']
        if len(s) != 5: return  # malformed
        op_syms.add(s[1]); op_syms.add(s[3])
        for i in (0, 2, 4): dig_syms.add(s[i])
        for ch in ex['output_value']:
            dig_syms.add(ch)
    op_syms.add(question[1]); op_syms.add(question[3])
    for i in (0, 2, 4): dig_syms.add(question[i])

    op_syms = sorted(op_syms)
    dig_syms = sorted(dig_syms)
    if len(dig_syms) > 10:
        return  # can't map distinct digits 0-9
    if len(op_syms) > 4:
        return

    OPS = ['+','-','*','/']
    # Enumerate operator maps: op_sym -> op (allow same op for different syms? generally distinct)
    # We'll allow distinct operators (4 distinct plaintext ops, but ≤ #op_syms ≤ 4 used)
    for op_perm in itertools.permutations(OPS, len(op_syms)):
        op_map = dict(zip(op_syms, op_perm))
        # Enumerate digit maps: each dig_sym -> distinct digit 0..9
        for dig_perm in itertools.permutations(range(10), len(dig_syms)):
            dig_map = dict(zip(dig_syms, dig_perm))
            inv_dig = {v:k for k,v in dig_map.items()}
            ok = True
            for ex in examples:
                s = ex['input_value']
                a = dig_map[s[0]]; b = dig_map[s[2]]; c = dig_map[s[4]]
                op1 = op_map[s[1]]; op2 = op_map[s[3]]
                r = evaluate(a, op1, b, op2, c, precedence, div_mode)
                if r is None: ok = False; break
                enc = encode_int_as_cipher(r, inv_dig)
                if enc != ex['output_value']: ok = False; break
            if not ok: continue
            # Apply to question
            s = question
            a = dig_map[s[0]]; b = dig_map[s[2]]; c = dig_map[s[4]]
            op1 = op_map[s[1]]; op2 = op_map[s[3]]
            r = evaluate(a, op1, b, op2, c, precedence, div_mode)
            if r is None: continue
            enc = encode_int_as_cipher(r, inv_dig)
            if enc is None: continue
            if target_question_output is not None and enc != target_question_output:
                continue
            yield op_map, dig_map, enc


def main():
    problems = [json.loads(l) for l in open(PROBLEMS)]
    print(f"Probing {len(problems)} known-correct problems")
    hyps = [
        ('pemdas', 'exact'),
        ('pemdas', 'floor'),
        ('pemdas', 'trunc'),
        ('ltr',    'exact'),
        ('ltr',    'floor'),
        ('ltr',    'trunc'),
    ]
    results = {h: {'consistent_with_examples': 0, 'consistent_with_examples_and_gold': 0}
               for h in hyps}

    # Sample 20 random problems for speed
    import random
    random.seed(0)
    sample = random.sample(problems, min(20, len(problems)))

    for i, p in enumerate(sample):
        gold = p['answer']
        for h in hyps:
            prec, div = h
            # Any mapping consistent with examples?
            it = solve_problem(p, prec, div, target_question_output=None)
            first = next(it, None)
            if first is None:
                continue
            results[h]['consistent_with_examples'] += 1
            # Any mapping also consistent with gold question answer?
            it = solve_problem(p, prec, div, target_question_output=gold)
            first = next(it, None)
            if first is not None:
                results[h]['consistent_with_examples_and_gold'] += 1

    print(f"\nResults over {len(sample)} problems:")
    print(f"{'Hypothesis':<25} {'examples-consistent':>22} {'+ gold-consistent':>22}")
    for h in hyps:
        r = results[h]
        print(f"{str(h):<25} {r['consistent_with_examples']:>22} {r['consistent_with_examples_and_gold']:>22}")


if __name__ == '__main__':
    main()
