"""Analytic solve for a362e44a.

ex1: >[ * >) -> >/\{
ex2: ][ + ){ -> ][){  (concat)
ex3: >/ - [{ -> \'
ex4: >) * >] -> >\\>

Candidates from joint brute on ex1+ex4:
  ab_plus_b: {'>': 9, '[': 7, ')': 8, '/': 6, '\\': 0, '{': 4, ']': 1}
  ab_plus_1: {'>': 9, '[': 5, ')': 7, '/': 2, '\\': 1, '{': 6, ']': 4}
  ab_plus_1: {'>': 9, '[': 8, ')': 4, '/': 2, '\\': 1, '{': 3, ']': 7}
  ab_minus_1: {'>': 9, '[': 7, ')': 5, '/': 2, '\\': 1, '{': 4, ']': 6}
"""

import itertools

candidates = [
    ('ab_plus_b', (False, False, False), {'>': 9, '[': 7, ')': 8, '/': 6, '\\': 0, '{': 4, ']': 1}),
    ('ab_plus_1', (False, False, False), {'>': 9, '[': 5, ')': 7, '/': 2, '\\': 1, '{': 6, ']': 4}),
    ('ab_plus_1', (False, False, False), {'>': 9, '[': 8, ')': 4, '/': 2, '\\': 1, '{': 3, ']': 7}),
    ('ab_minus_1', (False, False, False), {'>': 9, '[': 7, ')': 5, '/': 2, '\\': 1, '{': 4, ']': 6}),
]

ops = {
    'add': lambda a, b: a + b,
    'sub': lambda a, b: a - b,
    'rsub': lambda a, b: b - a,
    'mul': lambda a, b: a * b,
    'abs_diff': lambda a, b: abs(a - b),
    'ab_plus_b': lambda a, b: a * b + b,
    'ab_plus_a': lambda a, b: a * b + a,
    'ab_minus_a': lambda a, b: a * b - a,
    'ab_minus_b': lambda a, b: a * b - b,
    'a_plus_b_plus_1': lambda a, b: a + b + 1,
    'a_plus_b_minus_1': lambda a, b: a + b - 1,
    'ab_plus_1': lambda a, b: a * b + 1,
    'ab_minus_1': lambda a, b: a * b - 1,
    'a_sq_plus_b': lambda a, b: a * a + b,
    'b_sq_plus_a': lambda a, b: b * b + a,
    'aplusb_sq': lambda a, b: (a + b) ** 2,
    'aminusb_sq': lambda a, b: (a - b) ** 2,
    'a_plus_2b': lambda a, b: a + 2 * b,
    'b_plus_2a': lambda a, b: b + 2 * a,
    'dbl_sum': lambda a, b: 2 * (a + b),
    'apb_m10': lambda a, b: (a + b) % 10,
    'apb_m100': lambda a, b: (a + b) % 100,
    'cross_mul': lambda a, b: (a // 10) * (b % 10) + (a % 10) * (b // 10),
    'det': lambda a, b: (a // 10) * (b % 10) - (a % 10) * (b // 10),
    'a_sq': lambda a, b: a * a,
    'b_sq': lambda a, b: b * b,
}

rev_opts = list(itertools.product([False, True], repeat=3))

# For each candidate from ex1/ex4, try to extend to ex3.
for op_name_mul, rev_opt_mul, bij_partial in candidates:
    print('\n--- Candidate ---')
    print(f'mul: {op_name_mul} {rev_opt_mul}')
    print(f'bij partial: {bij_partial}')
    # Now we need to find a digit for "'" (not in bij yet) and any other unknown.
    # ex3: LV=>/  RV=[{  output \\'
    # If output has 2 chars, result might be 1-digit (with sign?) or 2-digit value.
    # Need to find op_name for '-' and bijection extension that works.
    # Available digits: {0..9} - used digits
    used = set(bij_partial.values())
    free = [d for d in range(10) if d not in used]
    # Two chars not in bij_partial: "'" and possibly '%' (only in answer).
    # ' must be assigned to one of free digits.

    chars_remaining = ["'"]

    for op_name_sub in ops:
        for rev_opt_sub in rev_opts:
            rev_lv, rev_rv, rev_res = rev_opt_sub
            # Compute lv3, rv3
            lv3_chars = '>/' if not rev_lv else '/>'
            rv3_chars = '[{' if not rev_rv else '{['
            lv3 = bij_partial[lv3_chars[0]] * 10 + bij_partial[lv3_chars[1]]
            rv3 = bij_partial[rv3_chars[0]] * 10 + bij_partial[rv3_chars[1]]
            try:
                r3 = ops[op_name_sub](lv3, rv3)
            except Exception:
                continue
            # Check sign / negative handling. r3 might be negative.
            # If sign convention: prefix some char if negative? For now, assume r3 >= 0.
            # Output = \\' (2 chars, no sign)
            # Result decoded to chars matches \\' or reverse if rev_res.
            # \\' = chars: \\, ' -> digits: 1, ?
            # Actually need to decode bidirectionally.
            target = "\\'" if not rev_res else "'\\"
            # target chars: target[0], target[1]
            # target[0] = '\\' or "'"
            # we know bij[ '\\' ] = bij_partial['\\']
            # we don't know bij[ "'" ]
            # If r3 < 0, skip
            if r3 < 0:
                continue
            if r3 > 99:
                # Result is more than 2 digits. Skip unless we allow truncation.
                continue
            d1 = r3 // 10
            d2 = r3 % 10
            # Match d1 to target[0], d2 to target[1]
            # If target[0] == '\\', then d1 must == bij_partial['\\']
            # If target[1] == "'", then d2 must == some free digit
            ok = True
            target_g = None
            for tc, td in zip(target, (d1, d2)):
                if tc in bij_partial:
                    if bij_partial[tc] != td:
                        ok = False
                        break
                else:
                    # tc not in bij; must assign target_g = td
                    if td in used:
                        ok = False
                        break
                    if target_g is None:
                        target_g = td
                    elif target_g != td:
                        ok = False
                        break
            if not ok:
                continue
            # We found a candidate!
            new_bij = dict(bij_partial)
            if target_g is not None:
                new_bij["'"] = target_g
            print(f'  HIT sub={op_name_sub} rev={rev_opt_sub} r3={r3} bij={new_bij}')
            # Try question
            # Q: >[ - \\{
            q_lv_chars = '>[' if not rev_lv else '[>'
            q_rv_chars = '\\{' if not rev_rv else '{\\'
            q_lv = new_bij[q_lv_chars[0]] * 10 + new_bij[q_lv_chars[1]]
            q_rv = new_bij[q_rv_chars[0]] * 10 + new_bij[q_rv_chars[1]]
            q_res = ops[op_name_sub](q_lv, q_rv)
            print(f'    Q: {q_lv} {op_name_sub} {q_rv} = {q_res}')
            # Decode
            inv = {v: k for k, v in new_bij.items()}
            free_digit = [d for d in range(10) if d not in new_bij.values()]
            # If q_res is 2 digits, decode each
            if 0 <= q_res <= 99:
                d1 = q_res // 10
                d2 = q_res % 10
                if rev_res:
                    d1, d2 = d2, d1
                c1 = inv.get(d1, f'<{d1}>')
                c2 = inv.get(d2, f'<{d2}>')
                # Note: gold is '%
                # ' is now in new_bij at digit target_g.
                # If c1 == "'" and c2 is unmapped, then % gets assigned to d2 (or d1 if rev).
                print(f'    Decoded chars: {c1}{c2}  (free digits: {free_digit})')
            elif 0 <= q_res <= 9:
                print(f'    1-digit result: {q_res} -> {inv.get(q_res, "?")}')
            else:
                print(f'    Out of range or negative: {q_res}')
