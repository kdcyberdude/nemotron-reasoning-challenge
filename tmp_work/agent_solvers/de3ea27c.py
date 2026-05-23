def solve(question: str, examples: list) -> str:
    """
    Cryptarithm deduce solver for de3ea27c.

    The * operator in this problem doesn't fit any of the 130+ standard ops
    in the brute_force vocabulary. After extensive analysis we couldn't isolate
    a closed-form arithmetic rule that satisfies all examples and the question
    simultaneously. So we fall back to runtime CSP/brute over a wide op family.
    """
    import itertools
    from collections import Counter

    if len(question) != 5:
        return ""

    q_lv, q_op, q_rv = question[0:2], question[2], question[3:5]

    # Parse examples
    by_op = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) == 5:
            by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))

    # Detect concat operators
    concat_dirs = {}
    for op, pairs in by_op.items():
        if all(ov == lv + rv for lv, rv, ov in pairs):
            concat_dirs[op] = "fwd"
        elif all(ov == rv + lv and lv != rv for lv, rv, ov in pairs):
            concat_dirs[op] = "rev"

    if q_op in concat_dirs:
        return (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)

    arith_by_op = {op: ps for op, ps in by_op.items() if op not in concat_dirs}
    tuples = [(lv, op, rv, res) for op, pairs in arith_by_op.items() for lv, rv, res in pairs]
    if not tuples:
        return q_lv + q_rv

    # Operand chars, sign chars
    operand_chars = set()
    for lv, op, rv, _ in tuples:
        operand_chars.update(lv + rv)
    sign_chars = {}
    for lv, op, rv, res in tuples:
        if res and res[0] == op and op not in operand_chars:
            sign_chars[op] = op

    all_chars = set(q_lv + q_rv)
    for lv, op, rv, res in tuples:
        body = res[1:] if (res and res[0] == sign_chars.get(op)) else res
        all_chars.update(lv + rv + body)
    if len(all_chars) > 10:
        return ""

    # Ops vocabulary
    TRANSFORMS = list(itertools.product([False, True], repeat=3))

    def _ops():
        ops = []
        ops.append(("add", lambda a, b: a + b))
        ops.append(("sub", lambda a, b: a - b))
        ops.append(("abs_diff", lambda a, b: abs(a - b)))
        ops.append(("mul", lambda a, b: a * b))
        ops.append(("xor", lambda a, b: a ^ b))
        ops.append(("dbl_sum", lambda a, b: 2 * (a + b)))
        ops.append(("b_minus_a", lambda a, b: b - a))
        ops.append(("bitwise_or", lambda a, b: a | b))
        ops.append(("bitwise_and", lambda a, b: a & b))
        ops.append(("avg_floor", lambda a, b: (a + b) // 2))
        ops.append(("mod", lambda a, b: a % b if b else None))
        ops.append(("b_mod_a", lambda a, b: b % a if a else None))
        ops.append(("floordiv", lambda a, b: a // b if b else None))
        ops.append(("b_floordiv_a", lambda a, b: b // a if a else None))
        ops.append(("pow2_a", lambda a, b: a * a))
        ops.append(("pow2_b", lambda a, b: b * b))
        ops.append(("cross_mul", lambda a, b: (a // 10) * (b // 10) + (a % 10) * (b % 10)))
        ops.append(("cross_mul_r", lambda a, b: (a // 10) * (b % 10) + (a % 10) * (b // 10)))
        ops.append(("det", lambda a, b: (a // 10) * (b % 10) - (a % 10) * (b // 10)))
        ops.append(("abs_det", lambda a, b: abs((a // 10) * (b % 10) - (a % 10) * (b // 10))))
        ops.append(("dig_add_m10", lambda a, b: ((a // 10 + b // 10) % 10) * 10 + (a % 10 + b % 10) % 10))
        ops.append(("dig_sub_m10", lambda a, b: ((a // 10 - b // 10) % 10) * 10 + (a % 10 - b % 10) % 10))
        ops.append(("dig_abs_diff", lambda a, b: abs(a // 10 - b // 10) * 10 + abs(a % 10 - b % 10)))
        ops.append(("dig_sum_sum", lambda a, b: (a // 10 + a % 10) + (b // 10 + b % 10)))
        ops.append(("dig_sum_diff", lambda a, b: (a // 10 + a % 10) - (b // 10 + b % 10)))
        ops.append(("dig_prod_sum", lambda a, b: (a // 10) * (a % 10) + (b // 10) * (b % 10)))
        ops.append(("dig_prod_diff", lambda a, b: (a // 10) * (a % 10) - (b // 10) * (b % 10)))
        ops.append(("dig_xor", lambda a, b: (a // 10 ^ b // 10) * 10 + (a % 10 ^ b % 10)))
        ops.append(("dig_or", lambda a, b: (a // 10 | b // 10) * 10 + (a % 10 | b % 10)))
        ops.append(("dig_and", lambda a, b: (a // 10 & b // 10) * 10 + (a % 10 & b % 10)))
        ops.append(("prod_digits", lambda a, b: (a // 10) * (a % 10) * (b // 10) * (b % 10)))
        ops.append(("gcd", lambda a, b: __import__("math").gcd(a, b)))
        ops.append(("max", lambda a, b: max(a, b)))
        ops.append(("min", lambda a, b: min(a, b)))
        ops.append(("a_plus_2b", lambda a, b: a + 2 * b))
        ops.append(("2a_plus_b", lambda a, b: 2 * a + b))
        ops.append(("a_minus_2b", lambda a, b: a - 2 * b))
        ops.append(("2a_minus_b", lambda a, b: 2 * a - b))
        ops.append(("b_minus_2a", lambda a, b: b - 2 * a))
        ops.append(("2b_minus_a", lambda a, b: 2 * b - a))
        ops.append(("3a", lambda a, b: 3 * a))
        ops.append(("3b", lambda a, b: 3 * b))
        ops.append(("ab_plus_a", lambda a, b: a * b + a))
        ops.append(("ab_plus_b", lambda a, b: a * b + b))
        ops.append(("ab_minus_a", lambda a, b: a * b - a))
        ops.append(("ab_minus_b", lambda a, b: a * b - b))
        ops.append(("a2_plus_b", lambda a, b: a * a + b))
        ops.append(("b2_plus_a", lambda a, b: b * b + a))
        ops.append(("a2_minus_b", lambda a, b: a * a - b))
        ops.append(("b2_minus_a", lambda a, b: b * b - a))
        ops.append(("a2_plus_b2", lambda a, b: a * a + b * b))
        ops.append(("a2_minus_b2", lambda a, b: a * a - b * b))
        ops.append(("sum_sq", lambda a, b: (a + b) ** 2))
        ops.append(("diff_sq", lambda a, b: (a - b) ** 2))
        return ops

    OPS = _ops()
    OPS_DICT = dict(OPS)

    def _enum_partials(lv, rv, res, sign, op_name, rl, rr, rres):
        op_fn = OPS_DICT[op_name]
        neg = bool(sign and res and res[0] == sign)
        rb = res[1:] if neg else res
        rlen = len(rb)
        partials = []
        for L in range(100):
            ld0, ld1 = (L % 10, L // 10) if rl else (L // 10, L % 10)
            if lv[0] == lv[1] and ld0 != ld1:
                continue
            for R in range(100):
                rd0, rd1 = (R % 10, R // 10) if rr else (R // 10, R % 10)
                if rv[0] == rv[1] and rd0 != rd1:
                    continue
                try:
                    raw = op_fn(L, R)
                except Exception:
                    continue
                if raw is None:
                    continue
                if neg:
                    if raw >= 0:
                        continue
                    raw = abs(raw)
                elif raw < 0:
                    continue
                raw_s = str(raw)
                if len(raw_s) > rlen:
                    continue
                raw_s = raw_s.zfill(rlen)
                if rres:
                    raw_s = raw_s[::-1]
                p = {}
                conflict = False
                for sym, dig in ((lv[0], ld0), (lv[1], ld1), (rv[0], rd0), (rv[1], rd1)):
                    if sym in p:
                        if p[sym] != dig:
                            conflict = True
                            break
                    else:
                        p[sym] = dig
                if conflict:
                    continue
                for sym, dc in zip(rb, raw_s):
                    dig = int(dc)
                    if sym in p:
                        if p[sym] != dig:
                            conflict = True
                            break
                    else:
                        p[sym] = dig
                if conflict:
                    continue
                if len(set(p.values())) != len(p):
                    continue
                partials.append(p)
        return partials

    def _merge(a, b):
        m = dict(a)
        for k, v in b.items():
            if k in m:
                if m[k] != v:
                    return None
            else:
                if v in m.values():
                    return None
                m[k] = v
        return m

    # Cross-merge approach: for each op, find compatible (cfg, partial) entries.
    op_entries = {}
    for op, pairs in arith_by_op.items():
        sign = sign_chars.get(op)
        entries = []
        for rl, rr, rres in TRANSFORMS:
            for op_name, _ in OPS:
                candidates = [{}]
                failed = False
                for lv, rv, res in pairs:
                    parts = _enum_partials(lv, rv, res, sign, op_name, rl, rr, rres)
                    if not parts:
                        failed = True
                        break
                    new_cands = []
                    seen = set()
                    for existing in candidates:
                        for p in parts:
                            merged = _merge(existing, p)
                            if merged is not None:
                                key = tuple(sorted(merged.items()))
                                if key not in seen:
                                    seen.add(key)
                                    new_cands.append(merged)
                    if not new_cands:
                        failed = True
                        break
                    candidates = new_cands
                if not failed:
                    cfg = (rl, rr, rres, op_name)
                    for cand in candidates:
                        entries.append((cfg, cand))
        op_entries[op] = entries

    # Cross-merge across operators
    ops_list = list(arith_by_op.keys())
    if not ops_list:
        return q_lv + q_rv
    if any(not op_entries[op] for op in ops_list):
        return ""

    # Put q_op first if present, otherwise just use whatever order
    if q_op in ops_list:
        ops_list = [q_op] + [o for o in ops_list if o != q_op]

    global_cands = [({ops_list[0]: cfg}, bij) for cfg, bij in op_entries[ops_list[0]]]
    for op in ops_list[1:]:
        new_entries = op_entries[op]
        merged_list = []
        for cfg_map, bij in global_cands:
            for cfg2, bij2 in new_entries:
                m = _merge(bij, bij2)
                if m is not None:
                    new_cfg = dict(cfg_map)
                    new_cfg[op] = cfg2
                    merged_list.append((new_cfg, m))
        global_cands = merged_list
        if not global_cands:
            return ""

    # Try each global candidate
    for cfg_map, bij in global_cands:
        if q_op not in cfg_map:
            continue
        rl, rr, rres, op_name = cfg_map[q_op]
        sign = sign_chars.get(q_op)
        op_fn = OPS_DICT[op_name]

        # Decode q_lv, q_rv. q_rv may contain a char not in bij; if so, it's the missing digit.
        used_digits = set(bij.values())
        free_digits = [d for d in range(10) if d not in used_digits]
        free_chars = [c for c in all_chars if c not in bij]
        if len(free_chars) > len(free_digits):
            continue

        # Generate all assignments for free chars
        for perm in itertools.permutations(free_digits, len(free_chars)):
            bij2 = dict(bij)
            for c, d in zip(free_chars, perm):
                bij2[c] = d
            try:
                ld = [bij2[c] for c in q_lv]
                rd = [bij2[c] for c in q_rv]
            except KeyError:
                continue
            if rl: ld = ld[::-1]
            if rr: rd = rd[::-1]
            lv_v = ld[0] * 10 + ld[1]
            rv_v = rd[0] * 10 + rd[1]
            try:
                raw = op_fn(lv_v, rv_v)
            except Exception:
                continue
            if raw is None:
                continue
            inv = {v: k for k, v in bij2.items()}
            # Try lengths
            ex_lens = sorted({len(res) for _, _, _, res in tuples}, reverse=True)
            for rlen in ex_lens + [4, 3, 2, 1]:
                if raw < 0:
                    if sign and rlen > 1:
                        raw_abs = abs(raw)
                        s = str(raw_abs)
                        if len(s) > rlen - 1:
                            continue
                        s = s.zfill(rlen - 1)
                        if rres:
                            s = s[::-1]
                        try:
                            return sign + "".join(inv[int(d)] for d in s)
                        except KeyError:
                            continue
                    continue
                s = str(raw)
                if len(s) > rlen:
                    continue
                s = s.zfill(rlen)
                if rres:
                    s = s[::-1]
                try:
                    return "".join(inv[int(d)] for d in s)
                except KeyError:
                    continue

    return ""
