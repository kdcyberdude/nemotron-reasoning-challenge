def solve(question: str, examples: list) -> str:
    """Per-call: find bijection + op + transforms that produce ALL example outputs.

    Search strategy: for the input's op symbol, find (op, tr) and bijection that
    satisfies the same-op-symbol examples. Then verify the bijection also
    satisfies all other examples (with their own per-op-sym choice). Apply to input.
    """
    import time as _time
    from itertools import product as _prod

    _ops = {
        'add':            lambda a, b: a + b,
        'sub':            lambda a, b: a - b,
        'abs_diff':       lambda a, b: abs(a - b),
        'mul':            lambda a, b: a * b,
        'b_minus_a':      lambda a, b: b - a,
        'a_plus_2b':      lambda a, b: a + 2 * b,
        '2a_plus_b':      lambda a, b: 2 * a + b,
        'a_minus_2b':     lambda a, b: a - 2 * b,
        '2a_minus_b':     lambda a, b: 2 * a - b,
        'b_minus_2a':     lambda a, b: b - 2 * a,
        '2b_minus_a':     lambda a, b: 2 * b - a,
        '3a':             lambda a, b: 3 * a,
        '3b':             lambda a, b: 3 * b,
        '4a':             lambda a, b: 4 * a,
        '4b':             lambda a, b: 4 * b,
        'half_a':         lambda a, b: a // 2,
        'half_b':         lambda a, b: b // 2,
        'ab_div_2':       lambda a, b: (a * b) // 2,
        'pow2_a':         lambda a, b: a * a,
        'pow2_b':         lambda a, b: b * b,
        'avg_floor':      lambda a, b: (a + b) // 2,
        'dbl_sum':        lambda a, b: 2 * (a + b),
        'triple_sum':     lambda a, b: 3 * (a + b),
        'sum_sq':         lambda a, b: (a + b) ** 2,
        'diff_sq':        lambda a, b: (a - b) ** 2,
        'ab_plus_a':      lambda a, b: a * b + a,
        'ab_plus_b':      lambda a, b: a * b + b,
        'ab_minus_a':     lambda a, b: a * b - a,
        'ab_minus_b':     lambda a, b: a * b - b,
        'a2_plus_b':      lambda a, b: a * a + b,
        'b2_plus_a':      lambda a, b: b * b + a,
        'a2_minus_b':     lambda a, b: a * a - b,
        'b2_minus_a':     lambda a, b: b * b - a,
        'a2_plus_b2':     lambda a, b: a * a + b * b,
        'a2_minus_b2':    lambda a, b: a * a - b * b,
        'mul_plus_sum':   lambda a, b: a * b + a + b,
        'mul_minus_sum':  lambda a, b: a * b - a - b,
        'cross_mul':      lambda a, b: (a // 10) * (b // 10) + (a % 10) * (b % 10),
        'cross_mul_r':    lambda a, b: (a // 10) * (b % 10) + (a % 10) * (b // 10),
        'det':            lambda a, b: (a // 10) * (b % 10) - (a % 10) * (b // 10),
        'abs_det':        lambda a, b: abs((a // 10) * (b % 10) - (a % 10) * (b // 10)),
        'dig_add_m10':    lambda a, b: ((a // 10 + b // 10) % 10) * 10 + (a % 10 + b % 10) % 10,
        'dig_sub_m10':    lambda a, b: ((a // 10 - b // 10) % 10) * 10 + (a % 10 - b % 10) % 10,
        'dig_abs_diff':   lambda a, b: abs(a // 10 - b // 10) * 10 + abs(a % 10 - b % 10),
        'dig_sum_sum':    lambda a, b: (a // 10 + a % 10) + (b // 10 + b % 10),
        'dig_sum_diff':   lambda a, b: (a // 10 + a % 10) - (b // 10 + b % 10),
        'dig_prod_sum':   lambda a, b: (a // 10) * (a % 10) + (b // 10) * (b % 10),
        'dig_prod_diff':  lambda a, b: (a // 10) * (a % 10) - (b // 10) * (b % 10),
        'dig_xor':        lambda a, b: (a // 10 ^ b // 10) * 10 + (a % 10 ^ b % 10),
        'dig_or':         lambda a, b: (a // 10 | b // 10) * 10 + (a % 10 | b % 10),
        'dig_and':        lambda a, b: (a // 10 & b // 10) * 10 + (a % 10 & b % 10),
        'prod_digits':    lambda a, b: (a // 10) * (a % 10) * (b // 10) * (b % 10),
        'max':            lambda a, b: max(a, b),
        'min':            lambda a, b: min(a, b),
        'apb_m10':        lambda a, b: (a + b) % 10,
        'ab_m100':        lambda a, b: (a * b) % 100,
        'mul_dig1_a':     lambda a, b: (a // 10) * b,
        'mul_dig0_a':     lambda a, b: (a % 10) * b,
        'mul_dig1_b':     lambda a, b: a * (b // 10),
        'mul_dig0_b':     lambda a, b: a * (b % 10),
        'lrot_a':         lambda a, b: (a % 10) * 10 + (a // 10),
        'rrot_a':         lambda a, b: (a // 10) + (a % 10) * 10,
        'lrot_b':         lambda a, b: (b % 10) * 10 + (b // 10),
        'rrot_b':         lambda a, b: (b // 10) + (b % 10) * 10,
        'interleave_ab':  lambda a, b: (a // 10) * 1000 + (b // 10) * 100 + (a % 10) * 10 + (b % 10),
        'interleave_ba':  lambda a, b: (b // 10) * 1000 + (a // 10) * 100 + (b % 10) * 10 + (a % 10),
        'concat_ab':      lambda a, b: a * 100 + b,
        'concat_ba':      lambda a, b: b * 100 + a,
        'rev_a_cat_b':    lambda a, b: (a % 10) * 1000 + (a // 10) * 100 + (b // 10) * 10 + (b % 10),
        'a_cat_rev_b':    lambda a, b: (a // 10) * 1000 + (a % 10) * 100 + (b % 10) * 10 + (b // 10),
        'ab_cat_rev':     lambda a, b: (b % 10) * 1000 + (b // 10) * 100 + (a % 10) * 10 + (a // 10),
        'xor':            lambda a, b: a ^ b,
        'bitwise_or':     lambda a, b: a | b,
        'bitwise_and':    lambda a, b: a & b,
        'dig_sum_product': lambda a, b: (a // 10 + a % 10) * (b // 10 + b % 10),
        'first_dig_diff': lambda a, b: abs(int(str(a)[0]) - int(str(b)[0])) if a > 0 and b > 0 else None,
    }

    _TRANS = [(rl, rr, rres) for rl in (False, True) for rr in (False, True) for rres in (False, True)]

    if len(question) != 5:
        return ""

    chars = set(question[0:2] + question[3:5])
    for e in examples:
        iv = str(e['input_value'])
        ov = str(e['output_value'])
        if len(iv) == 5:
            chars |= set(iv[0:2] + iv[3:5])
        chars |= set(ov)
    chars = sorted(chars)
    if len(chars) > 10:
        return ""

    parsed = []
    for e in examples:
        iv = str(e['input_value'])
        ov = str(e['output_value'])
        if len(iv) != 5:
            continue
        parsed.append((iv[0:2], iv[2], iv[3:5], ov))

    by_op = {}
    for lv, op_sym, rv, out in parsed:
        by_op.setdefault(op_sym, []).append((lv, rv, out))

    inp_lv = question[0:2]
    inp_op = question[2]
    inp_rv = question[3:5]

    if inp_op not in by_op:
        # input's op not seen in examples — return empty
        return ""

    def _dec(s, mp, rev):
        try:
            ds = [mp[c] for c in s]
        except KeyError:
            return None
        if rev:
            ds = ds[::-1]
        v = 0
        for d in ds:
            v = v * 10 + d
        return v

    def _enc(v, inv, length, rev):
        if v is None or v < 0:
            return None
        s = str(v)
        if len(s) > length:
            return None
        s = s.zfill(length)
        if rev:
            s = s[::-1]
        try:
            return ''.join(inv[int(d)] for d in s)
        except KeyError:
            return None

    # Strategy: use numpy if available for fast bijection enumeration; else fall back
    try:
        import numpy as _np
        import itertools as _it
        n = len(chars)
        c2i = {c: i for i, c in enumerate(chars)}
        perms = _np.array(list(_it.permutations(range(10), n)), dtype=_np.int8)

        def _encode_2d(s, rev):
            if rev:
                s = s[::-1]
            return perms[:, c2i[s[0]]].astype(_np.int64) * 10 + perms[:, c2i[s[1]]].astype(_np.int64)

        # Build per-op-sym masks: for each (op_sym), find list of (op_name, tr, mask)
        per_op_masks = {}
        deadline = _time.monotonic() + 90.0
        for op_sym, exs in by_op.items():
            if _time.monotonic() > deadline:
                break
            per_op_masks[op_sym] = []
            for op_name, fn in _ops.items():
                if _time.monotonic() > deadline:
                    break
                for tr in _TRANS:
                    rl, rr, rres = tr
                    mask = _np.ones(len(perms), dtype=bool)
                    bad = False
                    for lv, rv, out in exs:
                        L = _encode_2d(lv, rl)
                        R = _encode_2d(rv, rr)
                        try:
                            with _np.errstate(over='ignore', invalid='ignore'):
                                res = _np.asarray(fn(L, R), dtype=_np.int64)
                        except Exception:
                            bad = True
                            break
                        s_len = len(out)
                        m = (res >= 0) & (res < 10 ** s_len)
                        if not m.any():
                            mask = _np.zeros(len(perms), dtype=bool)
                            break
                        for i, ch in enumerate(out):
                            pos = i if rres else (s_len - 1 - i)
                            digit = (res // (10 ** pos)) % 10
                            m &= (digit == perms[:, c2i[ch]].astype(_np.int64))
                            if not m.any():
                                break
                        mask &= m
                        if not mask.any():
                            break
                    if bad:
                        continue
                    if mask.any():
                        per_op_masks[op_sym].append((op_name, tr, mask))

        # Find a bijection that has at least one valid (op_name, tr) PER op symbol
        # Combine per-op masks (OR within each op_sym, AND across op_syms)
        combined_per_op = {}
        for op_sym, lst in per_op_masks.items():
            if not lst:
                # No (op, tr) works for this op symbol — bijection can't exist
                return ""
            agg = _np.zeros(len(perms), dtype=bool)
            for op_name, tr, m in lst:
                agg |= m
            combined_per_op[op_sym] = agg

        global_mask = _np.ones(len(perms), dtype=bool)
        for op_sym, m in combined_per_op.items():
            global_mask &= m
            if not global_mask.any():
                break

        if not global_mask.any():
            return ""

        # For each surviving bijection, try to find an (op_name, tr) for inp_op that
        # both satisfies the inp_op examples AND produces some output for the question.
        # Pick the first one whose output is non-empty.
        # Prefer bijections where ALL example outputs match consistently AND we have an answer.

        bij_indices = _np.where(global_mask)[0]

        # For inp_op, iterate (op_name, tr) tuples that have non-empty mask
        inp_op_choices = per_op_masks.get(inp_op, [])
        # Sort by mask popcount (most constraining first — fewer survivors)
        inp_op_choices.sort(key=lambda t: -int(t[2].sum()))

        # Vote: collect predictions across all consistent (bij, op, tr) choices
        from collections import Counter
        vote = Counter()
        seen_combos = 0
        for op_name, tr, mask in inp_op_choices:
            joint = mask & global_mask
            if not joint.any():
                continue
            rl, rr, rres = tr
            fn = _ops[op_name]
            # Compute predictions for all surviving bijections
            indices_here = _np.where(joint)[0]
            for bi in indices_here:
                bij = {chars[i]: int(perms[bi, i]) for i in range(n)}
                inv = {v: k for k, v in bij.items()}
                lv_v = _dec(inp_lv, bij, rl)
                rv_v = _dec(inp_rv, bij, rr)
                if lv_v is None or rv_v is None:
                    continue
                try:
                    raw = fn(lv_v, rv_v)
                except Exception:
                    continue
                # Determine target output length: same as min/max from existing examples or 2
                for out_len in (2, 4, 1, 3):
                    ans = _enc(raw, inv, out_len, rres)
                    if ans is not None:
                        vote[ans] += 1
                        break
                seen_combos += 1
                if seen_combos > 20000:
                    break
            if seen_combos > 20000:
                break

        if vote:
            return vote.most_common(1)[0][0]
        return ""
    except ImportError:
        return ""
