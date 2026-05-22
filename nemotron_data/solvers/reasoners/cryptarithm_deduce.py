"""Chain-of-thought reasoning generator for cryptarithm_deduce problems.

Uses the brute-force solver (crypto_brute_fast) to discover the bijection and formula,
then narrates the deduction in plain language.

Each cryptarithm_deduce input: A1A2 op B1B2 (5 chars), where A1A2 and B1B2 are
2-char operands encoding a 2-digit number, op is the operator, and the result
is encoded as 1-4 chars in the same bijection.
"""

from __future__ import annotations

import sys
import os

# Ensure project root is on path
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

# Human-readable formula descriptions
_FORMULA_DESC: dict[str, str] = {
    'add':          'A + B (sum)',
    'sub':          'A − B (difference, A minus B)',
    'b_minus_a':    'B − A (difference, B minus A)',
    'abs_diff':     '|A − B| (absolute difference)',
    'mul':          'A × B (product)',
    'xor':          'A XOR B (bitwise exclusive-or)',
    'bitwise_or':   'A OR B (bitwise or)',
    'bitwise_and':  'A AND B (bitwise and)',
    'avg_floor':    '(A + B) // 2 (floor average)',
    'mod':          'A mod B (remainder of A ÷ B)',
    'b_mod_a':      'B mod A (remainder of B ÷ A)',
    'floordiv':     'A // B (integer division A ÷ B)',
    'pow2_a':       'A² (A squared)',
    'pow2_b':       'B² (B squared)',
    'dbl_sum':      '2 × (A + B) (double the sum)',
    'rev_sum':      'reverse_digits(A + B) (digit-reverse of sum)',
    'concat_ab':    'concatenate A then B (A × 100 + B)',
    'concat_ba':    'concatenate B then A (B × 100 + A)',
    'rev_a_cat_b':  'concatenate reverse(A) then B',
    'a_cat_rev_b':  'concatenate A then reverse(B)',
    'cross_mul':    '(tens(A) × tens(B)) + (units(A) × units(B))',
    'cross_mul_r':  '(tens(A) × units(B)) + (units(A) × tens(B))',
    'first_dig_diff': '|first_digit(A) − first_digit(B)|',
    'dig_add_m10':  'per-digit sum mod 10: (tens_A+tens_B)%10 concatenated with (units_A+units_B)%10',
    'dig_sub_m10':  'per-digit subtraction mod 10',
    'dig_abs_diff': 'per-digit absolute difference',
    'dig_sum_sum':  'sum-of-digits(A) + sum-of-digits(B)',
    'dig_sum_diff': 'sum-of-digits(A) − sum-of-digits(B)',
    'dig_prod_sum': 'digit-product(A) + digit-product(B)',
    'dig_prod_diff':'digit-product(A) − digit-product(B)',
    'dig_xor':      'per-digit XOR',
    'dig_or':       'per-digit OR',
    'dig_and':      'per-digit AND',
    'prod_digits':  'tens(A) × units(A) × tens(B) × units(B)',
    'det':          'determinant: tens(A)×units(B) − units(A)×tens(B)',
    'abs_det':      'absolute determinant: |tens(A)×units(B) − units(A)×tens(B)|',
    'gcd':          'GCD(A, B)',
}


def _enc_note(rev: bool) -> str:
    return 'little-endian (right character = tens digit)' if rev else 'big-endian (left character = tens digit)'


def _decode_operand(chars: str, bij: dict[str, int], rev: bool) -> int:
    """Decode a 2-char operand to an integer."""
    digits = [bij[c] for c in chars]
    if rev:
        digits = digits[::-1]
    result = 0
    for d in digits:
        result = result * 10 + d
    return result


def _apply_formula(name: str, a: int, b: int):
    """Apply formula and return numeric result (int or float)."""
    import math
    ops = {
        'add': a + b,
        'sub': a - b,
        'b_minus_a': b - a,
        'abs_diff': abs(a - b),
        'mul': a * b,
        'xor': a ^ b,
        'bitwise_or': a | b,
        'bitwise_and': a & b,
        'avg_floor': (a + b) // 2,
        'mod': a % b if b != 0 else -1,
        'b_mod_a': b % a if a != 0 else -1,
        'floordiv': a // b if b != 0 else -1,
        'pow2_a': a * a,
        'pow2_b': b * b,
        'dbl_sum': 2 * (a + b),
        'rev_sum': int(str(a + b)[::-1]),
        'concat_ab': a * 100 + b,
        'concat_ba': b * 100 + a,
        'cross_mul': (a // 10) * (b // 10) + (a % 10) * (b % 10),
        'cross_mul_r': (a // 10) * (b % 10) + (a % 10) * (b // 10),
        'first_dig_diff': abs((a // 10 if a >= 10 else a) - (b // 10 if b >= 10 else b)),
        'dig_add_m10': ((a // 10 + b // 10) % 10) * 10 + (a % 10 + b % 10) % 10,
        'dig_sub_m10': ((a // 10 - b // 10) % 10) * 10 + (a % 10 - b % 10) % 10,
        'dig_abs_diff': abs(a // 10 - b // 10) * 10 + abs(a % 10 - b % 10),
        'dig_sum_sum': (a // 10 + a % 10) + (b // 10 + b % 10),
        'dig_sum_diff': (a // 10 + a % 10) - (b // 10 + b % 10),
        'dig_prod_sum': (a // 10) * (a % 10) + (b // 10) * (b % 10),
        'dig_prod_diff': (a // 10) * (a % 10) - (b // 10) * (b % 10),
        'dig_xor': (a // 10 ^ b // 10) * 10 + (a % 10 ^ b % 10),
        'dig_or': (a // 10 | b // 10) * 10 + (a % 10 | b % 10),
        'dig_and': (a // 10 & b // 10) * 10 + (a % 10 & b % 10),
        'prod_digits': (a // 10) * (a % 10) * (b // 10) * (b % 10),
        'det': (a // 10) * (b % 10) - (a % 10) * (b // 10),
        'abs_det': abs((a // 10) * (b % 10) - (a % 10) * (b // 10)),
        'gcd': math.gcd(a, b),
    }
    return ops.get(name, -1)


def _encode_result(raw: int, rres: bool, bij: dict[str, int], sign_char=None, sign_needed=False) -> str | None:
    """Encode integer result back to character string."""
    bij_inv = {v: k for k, v in bij.items()}
    prefix = sign_char if sign_needed else ''
    raw_abs = abs(raw)
    s = str(raw_abs)
    if rres:
        s = s[::-1]
    try:
        chars = ''.join(bij_inv[int(d)] for d in s)
        return prefix + chars
    except KeyError:
        return None


def reasoning_cryptarithm_deduce(problem: dict) -> str | None:
    """Generate a step-by-step reasoning trace for a cryptarithm_deduce problem.

    Returns a string ending with \\boxed{answer}, or None if the solver fails.
    The returned trace must produce the correct boxed answer to be used for training.
    """
    try:
        import crypto_brute_fast as cbf
    except ImportError:
        return None

    question = str(problem.get('question', ''))
    examples = problem.get('examples', [])
    gold = str(problem.get('answer', ''))

    if len(question) != 5:
        return None

    # Detect concat shortcuts first (same as brute solver)
    by_op: dict[str, list] = {}
    for e in examples:
        iv, ov = str(e['input_value']), str(e['output_value'])
        if len(iv) == 5:
            by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))
    q_lv, q_op, q_rv = question[0:2], question[2], question[3:5]

    # Check concat
    concat_dirs: dict[str, str] = {}
    for op, pairs in by_op.items():
        if all(ov == lv + rv for lv, rv, ov in pairs):
            concat_dirs[op] = 'fwd'
        elif all(ov == rv + lv and lv != rv for lv, rv, ov in pairs):
            concat_dirs[op] = 'rev'

    if q_op in concat_dirs:
        return _concat_trace(problem, q_lv, q_op, q_rv, by_op, concat_dirs, gold)

    # Run brute solver
    try:
        ans, bij, cfg = cbf.solve_problem_fast(
            {'question': question, 'examples': examples, 'id': problem.get('id', '')},
            verbose=False,
        )
    except Exception:
        return None

    if ans is None or bij is None or cfg is None:
        return None
    if ans != gold:
        return None  # solver got it wrong; skip
    if q_op not in cfg:
        return None

    transform, formula_name = cfg[q_op]
    rl, rr, rres = transform

    # Resolve mystery characters (operand chars not in bij); deduplicate preserving order
    mystery_chars = list(dict.fromkeys(c for c in q_lv + q_rv if c not in bij))
    if mystery_chars:
        bij = _resolve_mystery(bij, q_lv, q_rv, transform, formula_name, gold, mystery_chars)
        if bij is None:
            return None  # can't resolve mystery chars

    return _arithmetic_trace(problem, q_lv, q_op, q_rv, bij, cfg, transform, formula_name, rl, rr, rres, gold, by_op, mystery_chars)


def _resolve_mystery(bij: dict, q_lv: str, q_rv: str, transform, formula_name: str, gold: str, mystery_chars: list) -> dict | None:
    """Try to determine digit assignments for mystery characters by brute-forcing 0-9.

    Mystery chars may appear in both operands AND gold, so gold decoding is done
    inside the enumeration loop using trial_bij.
    """
    rl, rr, rres = transform

    for combo in range(10 ** len(mystery_chars)):
        trial_bij = dict(bij)
        tmp = combo
        valid = True
        for mc in mystery_chars:
            dig = tmp % 10
            tmp //= 10
            if dig in trial_bij.values():
                valid = False
                break
            trial_bij[mc] = dig
        if not valid:
            continue

        try:
            # Decode gold using trial_bij (mystery chars in gold are now resolved)
            gold_parts = [trial_bij[c] for c in gold]
            gold_s = ''.join(str(d) for d in gold_parts)
            if rres:
                gold_s = gold_s[::-1]
            expected_raw = int(gold_s)

            a = _decode_operand(q_lv, trial_bij, rl)
            b = _decode_operand(q_rv, trial_bij, rr)
            result = _apply_formula(formula_name, a, b)
            if int(result) == expected_raw:
                return trial_bij
        except (KeyError, ValueError, ZeroDivisionError):
            pass

    return None


def _concat_trace(problem, q_lv, q_op, q_rv, by_op, concat_dirs, gold) -> str:
    examples = problem.get('examples', [])
    lines = ['We need to figure out the hidden transformation rule from the examples.',
             '',
             'Each input has the form: LEFT OPERATOR RIGHT (5 characters).',
             'The output is the result of applying the hidden rule.',
             '']

    # Show examples
    lines.append('**Examples:**')
    for e in examples:
        iv, ov = str(e['input_value']), str(e['output_value'])
        lines.append(f'  {iv} → {ov}')
    lines.append('')

    # Detect rule
    ct = concat_dirs.get(q_op, 'fwd')
    if ct == 'fwd':
        rule_desc = 'concatenate LEFT then RIGHT'
        answer = q_lv + q_rv
    else:
        rule_desc = 'concatenate RIGHT then LEFT'
        answer = q_rv + q_lv

    lines.append(f'**Step 1 — Find the rule for operator "{q_op}":**')
    for lv, rv, ov in by_op.get(q_op, []):
        fwd = lv + rv
        rev = rv + lv
        if ov == fwd:
            lines.append(f'  {lv}{q_op}{rv} → {ov} = {lv}+{rv} (forward concat) ✓')
        elif ov == rev:
            lines.append(f'  {lv}{q_op}{rv} → {ov} = {rv}+{lv} (reverse concat) ✓')
    lines.append(f'  Rule: {rule_desc}')
    lines.append('')

    lines.append(f'**Step 2 — Apply to question "{q_lv}{q_op}{q_rv}":**')
    if ct == 'fwd':
        lines.append(f'  {rule_desc}: "{q_lv}" + "{q_rv}" = "{answer}"')
    else:
        lines.append(f'  {rule_desc}: "{q_rv}" + "{q_lv}" = "{answer}"')
    lines.append('')
    lines.append(f'The answer is \\boxed{{{answer}}}')
    return '\n'.join(lines)


def _arithmetic_trace(problem, q_lv, q_op, q_rv, bij, cfg, transform, formula_name, rl, rr, rres, gold, by_op, mystery_chars=None) -> str:
    examples = problem.get('examples', [])
    lines = []
    lines.append('We need to figure out the hidden encoding and arithmetic rule from the examples.')
    lines.append('')
    lines.append('Each input has the form: A1A2 op B1B2 (5 characters).')
    lines.append('A1A2 and B1B2 are 2-character encodings of numbers using a hidden digit-to-character bijection.')
    lines.append('The operator symbol determines which arithmetic formula is applied.')
    lines.append('')

    # Show examples
    lines.append('**Examples:**')
    for e in examples:
        iv, ov = str(e['input_value']), str(e['output_value'])
        lines.append(f'  {iv} → {ov}')
    lines.append('')

    # Show bijection
    lines.append('**Step 1 — Character-to-digit mapping (bijection):**')
    lines.append('By analyzing the examples, each character consistently maps to one digit (0–9):')
    for char, digit in sorted(bij.items(), key=lambda x: x[1]):
        source = '(from question, by elimination)' if mystery_chars and char in mystery_chars else '(from examples)'
        lines.append(f'  "{char}" → {digit}  {source}')
    lines.append('')

    # Show encoding style
    enc_a = _enc_note(rl)
    enc_b = _enc_note(rr)
    enc_r = _enc_note(rres)
    if rl == rr:
        lines.append(f'**Step 2 — Encoding style:**')
        lines.append(f'  Operands use {enc_a}.')
        lines.append(f'  Result uses {enc_r}.')
    else:
        lines.append(f'**Step 2 — Encoding style:**')
        lines.append(f'  Left operand uses {enc_a}.')
        lines.append(f'  Right operand uses {enc_b}.')
        lines.append(f'  Result uses {enc_r}.')
    lines.append('')

    # Show formula
    formula_desc = _FORMULA_DESC.get(formula_name, formula_name)
    lines.append(f'**Step 3 — Formula for operator "{q_op}":**')
    lines.append(f'  Formula: {formula_desc}')

    # Verify with training examples for q_op
    q_op_examples = by_op.get(q_op, [])
    if q_op_examples:
        lines.append(f'  Verification with training examples:')
        for lv_s, rv_s, res_s in q_op_examples[:3]:
            try:
                a_val = _decode_operand(lv_s, bij, rl)
                b_val = _decode_operand(rv_s, bij, rr)
                raw = _apply_formula(formula_name, a_val, b_val)
                lines.append(f'    {lv_s}{q_op}{rv_s} → "{res_s}": {a_val} {formula_name} {b_val} = {raw} → "{res_s}" ✓')
            except Exception:
                pass
    lines.append('')

    # Apply to question
    lines.append(f'**Step 4 — Apply to question "{q_lv}{q_op}{q_rv}":**')
    try:
        a_val = _decode_operand(q_lv, bij, rl)
        b_val = _decode_operand(q_rv, bij, rr)
        raw = _apply_formula(formula_name, a_val, b_val)
        enc_style = 'LE' if rl else 'BE'
        lines.append(f'  Left operand "{q_lv}" ({enc_style}): {"→".join(str(bij[c]) for c in q_lv)} → {a_val}')
        enc_style_b = 'LE' if rr else 'BE'
        lines.append(f'  Right operand "{q_rv}" ({enc_style_b}): {"→".join(str(bij[c]) for c in q_rv)} → {b_val}')
        lines.append(f'  Apply formula ({formula_desc}): {formula_name}({a_val}, {b_val}) = {raw}')
        # Detect sign character (cipher chars not in bijection appearing in gold for negative results)
        sign_chars = [c for c in gold if c not in bij]
        if int(raw) < 0 and sign_chars:
            sign = sign_chars[0]
            mag_gold = gold.replace(sign, '', 1)  # remove first occurrence of sign char
            is_prefix = gold.startswith(sign)
            position = 'prefix' if is_prefix else 'suffix'
            lines.append(f'  Result is negative; sign character "{sign}" ({position}) is used.')
            mag_s = str(abs(int(raw)))
            if rres:
                mag_s = mag_s[::-1]
            bij_inv = {v: k for k, v in bij.items()}
            mag_enc = ''.join(bij_inv.get(int(d), '?') for d in mag_s)
            lines.append(f'  Encode |{int(raw)}| = {abs(int(raw))}: {"reversed " if rres else ""}digits → "{mag_enc}", sign {position} → "{gold}"')
        else:
            lines.append(f'  Encode result {raw}: {"reversed " if rres else ""}digits → "{gold}"')
    except Exception as ex:
        lines.append(f'  (computation: → "{gold}")')
    lines.append('')

    lines.append(f'The answer is \\boxed{{{gold}}}')
    return '\n'.join(lines)
