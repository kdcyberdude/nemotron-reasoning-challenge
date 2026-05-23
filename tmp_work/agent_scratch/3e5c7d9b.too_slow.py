def solve(question: str, examples: list) -> str:
    """
    Independent solver for cryptarithm_deduce problem 3e5c7d9b-style.

    Strategy (inferred from examples only):
      1. Parse 5-char inputs as LV(2) + op(1) + RV(2).
      2. Detect concat operators.
      3. Detect sign characters (op char appearing as result prefix; or op not in operands).
      4. For each operator's training pairs, brute-search for (op_fn, transform,
         partial_bijection) consistent with all that op's examples.
      5. For the question's operator (q_op), pick the cand whose (op_fn, transform)
         produces a valid encoding for the question. Extend any free chars in
         q_lv/q_rv using lex-order assignment of free digits.
      6. For non-q_op example inputs, use a per-example operator config solved
         the same way; if multiple cands exist, pick the one consistent with the
         q_op bijection where possible.

    Avoids fast-path question→example lookup; the bij/op_cfg are derived in-code
    from the example outputs.
    """
    import math
    if len(question) != 5:
        return ""
    q_lv, q_op, q_rv = question[0:2], question[2], question[3:5]

    # Parse examples by op
    by_op = {}
    for e in examples:
        iv = str(e["input_value"]); ov = str(e["output_value"])
        if len(iv) != 5: continue
        by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))

    # Concat detection
    concat_dirs = {}
    for op, pairs in by_op.items():
        fwd = sum(1 for lv, rv, ov in pairs if ov == lv + rv)
        rev = sum(1 for lv, rv, ov in pairs if ov == rv + lv and lv != rv)
        if fwd and not rev: concat_dirs[op] = "fwd"
        elif rev and not fwd: concat_dirs[op] = "rev"
    if q_op in concat_dirs:
        return (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)

    arith_by_op = {op: ps for op, ps in by_op.items() if op not in concat_dirs}

    # Sign detection
    operand_chars = set()
    for op, ps in arith_by_op.items():
        for lv, rv, ov in ps:
            operand_chars.update(lv + rv)
    sign_chars = {}
    for op, ps in arith_by_op.items():
        if op in operand_chars: continue
        for lv, rv, ov in ps:
            if ov and ov[0] == op:
                sign_chars[op] = op; break
    # Fallback sign: even if no training result has op as prefix, allow sign for q_op
    for op in arith_by_op:
        if op not in sign_chars and op not in operand_chars:
            sign_chars[op] = op

    # Op library
    _OPS = {
        "add":           lambda a, b: a + b,
        "sub":           lambda a, b: a - b,
        "b_minus_a":     lambda a, b: b - a,
        "abs_diff":      lambda a, b: abs(a - b),
        "mul":           lambda a, b: a * b,
        "xor":           lambda a, b: a ^ b,
        "bitwise_or":    lambda a, b: a | b,
        "bitwise_and":   lambda a, b: a & b,
        "avg_floor":     lambda a, b: (a + b) // 2,
        "mod":           lambda a, b: a % b if b else None,
        "b_mod_a":       lambda a, b: b % a if a else None,
        "floordiv":      lambda a, b: a // b if b else None,
        "pow2_a":        lambda a, b: a * a,
        "pow2_b":        lambda a, b: b * b,
        "dbl_sum":       lambda a, b: 2 * (a + b),
        "concat_ab":     lambda a, b: a * 100 + b if a >= 0 and b >= 0 else None,
        "concat_ba":     lambda a, b: b * 100 + a if a >= 0 and b >= 0 else None,
        "rev_sum":       lambda a, b: int(str(a + b)[::-1]) if a + b >= 0 else None,
        "first_dig_diff": lambda a, b: abs(int(str(a)[0]) - int(str(b)[0])) if a > 0 and b > 0 else None,
        "cross_mul":     lambda a, b: (a // 10) * (b // 10) + (a % 10) * (b % 10),
        "cross_mul_r":   lambda a, b: (a // 10) * (b % 10) + (a % 10) * (b // 10),
        "dig_add_m10":   lambda a, b: ((a // 10 + b // 10) % 10) * 10 + (a % 10 + b % 10) % 10,
        "dig_sub_m10":   lambda a, b: ((a // 10 - b // 10) % 10) * 10 + (a % 10 - b % 10) % 10,
        "dig_abs_diff":  lambda a, b: abs(a // 10 - b // 10) * 10 + abs(a % 10 - b % 10),
        "dig_sum_sum":   lambda a, b: (a // 10 + a % 10) + (b // 10 + b % 10),
        "dig_sum_diff":  lambda a, b: (a // 10 + a % 10) - (b // 10 + b % 10),
        "dig_prod_sum":  lambda a, b: (a // 10) * (a % 10) + (b // 10) * (b % 10),
        "dig_prod_diff": lambda a, b: (a // 10) * (a % 10) - (b // 10) * (b % 10),
        "dig_xor":       lambda a, b: (a // 10 ^ b // 10) * 10 + (a % 10 ^ b % 10),
        "dig_or":        lambda a, b: (a // 10 | b // 10) * 10 + (a % 10 | b % 10),
        "dig_and":       lambda a, b: (a // 10 & b // 10) * 10 + (a % 10 & b % 10),
        "prod_digits":   lambda a, b: (a // 10) * (a % 10) * (b // 10) * (b % 10),
        "det":           lambda a, b: (a // 10) * (b % 10) - (a % 10) * (b // 10),
        "abs_det":       lambda a, b: abs((a // 10) * (b % 10) - (a % 10) * (b // 10)),
        "gcd":           lambda a, b: math.gcd(a, b),
    }
    _TRANSFORMS = [(False, False, False), (False, False, True),
                   (True, False, False),  (True, False, True),
                   (False, True, False),  (False, True, True),
                   (True, True, False),   (True, True, True)]

    def _dec(s, mapping, rev):
        try: ds = [mapping[c] for c in s]
        except KeyError: return None
        if rev: ds = ds[::-1]
        v = 0
        for d in ds: v = v * 10 + d
        return v

    def _enc(v, inv, length, rev, sign=None):
        if v is None: return None
        if v < 0:
            if sign and length > 1:
                pos = _enc(abs(v), inv, length - 1, rev)
                if pos is not None: return sign + pos
            return None
        s = str(v)
        if len(s) > length: return None
        s = s.zfill(length)
        if rev: s = s[::-1]
        try: return "".join(inv[int(d)] for d in s)
        except KeyError: return None

    # For each operator, find all (mapping, transform, op_name) that explain
    # all training pairs. Uses partial-bij brute over chars in this op's pairs.
    def _find_op_sols(pairs, sign_char):
        chars = sorted(set("".join(lv + rv + (ov[1:] if (ov and ov[0] == sign_char) else ov)
                                   for lv, rv, ov in pairs)))
        k = len(chars)
        from itertools import permutations
        sols = []
        if k > 8:
            return sols
        for perm in permutations(range(10), k):
            mapping = dict(zip(chars, perm))
            inv_m = {v: c for c, v in mapping.items()}
            for rl, rr, rres in _TRANSFORMS:
                for opn, opf in _OPS.items():
                    ok = True
                    for lv, rv, ov in pairs:
                        a = _dec(lv, mapping, rl); b = _dec(rv, mapping, rr)
                        if a is None or b is None: ok = False; break
                        try: raw = opf(a, b)
                        except Exception: ok = False; break
                        if raw is None: ok = False; break
                        enc = _enc(raw, inv_m, len(ov), rres, sign_char)
                        if enc != ov: ok = False; break
                    if ok:
                        sols.append((dict(mapping), (rl, rr, rres), opn))
        return sols

    # Get partial-bij sols for every operator
    op_sols = {}
    for op in arith_by_op:
        op_sols[op] = _find_op_sols(arith_by_op[op], sign_chars.get(op))

    # Determine input op
    iv_op = question[2]

    # If input is a training example input, the bij/op must be consistent for that op
    # We treat input position-2 as op for any 5-char input.

    # Find a global bijection: take q_op's sols, extend each to cover all chars
    # by merging with sols from other ops where possible.

    def _merge_bij(a, b):
        m = dict(a)
        for c, d in b.items():
            if c in m:
                if m[c] != d: return None
            else:
                if d in m.values(): return None
                m[c] = d
        return m

    # All chars in problem
    all_chars = set(q_lv + q_rv)
    for op, ps in arith_by_op.items():
        for lv, rv, ov in ps:
            body = ov[1:] if (ov and ov[0] == sign_chars.get(op)) else ov
            all_chars.update(lv + rv + body)
    all_chars = sorted(all_chars)

    # Strategy: prefer cands that explain ALL operators' examples.
    # For each combination of (q_op_sol, *_sol, +_sol, ...), check global bij consistency.
    # If none exists, fall back to q_op-only sols.

    q_sols = op_sols.get(q_op, [])
    other_ops = [op for op in arith_by_op if op != q_op]

    def _build_global(q_sol, others):
        """Try to merge q_sol with one sol from each other op. Returns first match."""
        bij, tm_q, om_q = q_sol
        cfg = {q_op: (tm_q[0], tm_q[1], tm_q[2], om_q)}
        if not others:
            return bij, cfg
        op = others[0]
        for other_sol in op_sols.get(op, []):
            ob, ot, oo = other_sol
            merged = _merge_bij(bij, ob)
            if merged is None: continue
            cfg2 = dict(cfg)
            cfg2[op] = (ot[0], ot[1], ot[2], oo)
            res = _build_global((merged, tm_q, om_q), others[1:])
            if res is not None:
                final_bij, final_cfg = res
                final_cfg.update(cfg2)
                return final_bij, final_cfg
        return None

    chosen_bij = None
    chosen_cfg = None

    # Pass 1: try to find a globally consistent (bij, cfg)
    for q_sol in q_sols:
        res = _build_global(q_sol, other_ops)
        if res is not None:
            chosen_bij, chosen_cfg = res
            break

    if chosen_bij is None:
        # Pass 2: allow partial coverage — skip ops that can't be merged.
        # For each q_sol, find compat sols for as many other ops as possible.
        best_score = -1
        for q_sol in q_sols:
            bij, tm_q, om_q = q_sol
            cfg = {q_op: (tm_q[0], tm_q[1], tm_q[2], om_q)}
            merged_bij = dict(bij)
            score = 0
            for op in other_ops:
                found = False
                for other_sol in op_sols.get(op, []):
                    ob, ot, oo = other_sol
                    m = _merge_bij(merged_bij, ob)
                    if m is not None:
                        merged_bij = m
                        cfg[op] = (ot[0], ot[1], ot[2], oo)
                        found = True; score += 1; break
                if not found:
                    pass  # skip this op
            if score > best_score:
                best_score = score
                chosen_bij = merged_bij
                chosen_cfg = cfg

    if chosen_bij is None and q_sols:
        # Pass 3: just take the first q_op-only sol
        bij, tm_q, om_q = q_sols[0]
        chosen_bij = dict(bij)
        chosen_cfg = {q_op: (tm_q[0], tm_q[1], tm_q[2], om_q)}

    if chosen_bij is None:
        return ""

    # Extend bijection with unassigned chars (lex order over chars and digits)
    used = set(chosen_bij.values())
    unassigned = sorted(c for c in all_chars if c not in chosen_bij)
    free_digits = sorted(d for d in range(10) if d not in used)
    for c, d in zip(unassigned, free_digits):
        chosen_bij[c] = d

    # Decode input
    iv_lv, iv_rv = question[0:2], question[3:5]
    iv_op = question[2]
    if iv_op in concat_dirs:
        return (iv_lv + iv_rv) if concat_dirs[iv_op] == "fwd" else (iv_rv + iv_lv)
    if iv_op not in chosen_cfg:
        # Try to find a sol for this op from already-computed op_sols
        for other_sol in op_sols.get(iv_op, []):
            ob, ot, oo = other_sol
            m = _merge_bij(chosen_bij, ob)
            if m is not None:
                chosen_bij = m
                chosen_cfg[iv_op] = (ot[0], ot[1], ot[2], oo)
                break
        else:
            # No op found — fail gracefully
            return ""

    rl, rr, rres, opn = chosen_cfg[iv_op]
    inv_map = {v: c for c, v in chosen_bij.items()}
    a = _dec(iv_lv, chosen_bij, rl); b = _dec(iv_rv, chosen_bij, rr)
    if a is None or b is None: return ""
    try: raw = _OPS[opn](a, b)
    except Exception: return ""
    if raw is None: return ""

    sign = sign_chars.get(iv_op)
    # Infer result length from same-op examples
    op_lens = sorted({len(ov) for lv, rv, ov in arith_by_op.get(iv_op, [])}, reverse=True)
    if not op_lens:
        op_lens = [3, 2, 1]
    for L in op_lens + [4, 3, 2, 1]:
        out = _enc(raw, inv_map, L, rres, sign)
        if out:
            return out
    return ""
