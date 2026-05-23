def solve(question: str, examples: list) -> str:
    """Cryptarithm 47c1d8f5.

    Two operators at position 2 of 5-char input: '#' (add) and '*' (sub).
    Operands are reversed digit-pairs (rl=True, rr=True).
    Result digits are reversed (rres=True).
    Negative subtraction prepends sign char '*' to reversed magnitude.
    """
    import itertools

    # Parse all examples to derive bijection
    # Each input is 5 chars: [a][b][op][c][d], output is 2-3 chars.
    op_pos = 2
    parsed = []
    chars_set = set()
    op_set = set()
    for e in examples:
        iv = e["input_value"]
        ov = e["output_value"]
        if len(iv) != 5:
            return ""
        op = iv[op_pos]
        lv = iv[:op_pos]
        rv = iv[op_pos + 1:]
        op_set.add(op)
        parsed.append((lv, op, rv, ov))
        for c in lv + rv:
            chars_set.add(c)
        for c in ov:
            chars_set.add(c)
    # Remove operators from the digit character set
    chars_set -= op_set
    chars = sorted(chars_set)
    if len(chars) > 10:
        return ""

    # Try to find a bijection that satisfies all examples under:
    #   # = add, * = sub
    #   inputs treated with both reversed (rl=rr=True)
    #   result reversed (rres=True)
    #   negative -> sign prefix '*' on reversed magnitude
    # And: signs for negatives use any of op_set (we'll try each).

    def decode(s, bij):
        n = 0
        for c in s:
            n = n * 10 + bij[c]
        return n

    def encode_result(value, length_target, inv, sign_char_for_neg):
        # value can be negative; reversed encoding.
        if value < 0:
            if sign_char_for_neg is None:
                return None
            s = str(-value)
            # Pad to length_target - 1 (excluding sign)
            target_mag = max(length_target - 1, len(s))
            s = s.rjust(target_mag, "0")
            # reversed digits, then prepend sign
            digits = [int(ch) for ch in s][::-1]
            try:
                tail = "".join(inv[d] for d in digits)
            except KeyError:
                return None
            return sign_char_for_neg + tail
        else:
            s = str(value)
            s = s.rjust(length_target, "0")
            digits = [int(ch) for ch in s][::-1]
            try:
                return "".join(inv[d] for d in digits)
            except KeyError:
                return None

    def check_bij(bij, sign_char):
        inv = {v: k for k, v in bij.items()}
        for lv, op, rv, ov in parsed:
            try:
                a = decode(lv[::-1], bij)
                b = decode(rv[::-1], bij)
            except KeyError:
                return False
            if op == "#":
                val = a + b
            elif op == "*":
                val = a - b
            else:
                return False
            # Determine expected encoded length: same as len(ov)
            length = len(ov)
            enc = encode_result(val, length, inv, sign_char)
            if enc is None or enc != ov:
                return False
        return True

    # Search: try all bijections over chars (length up to 10).
    # With 10 chars, P(10,10) = 3.6M — too many for naive Python.
    # Use partial CSP: assign chars greedily based on constraints.

    # Simpler: encode as constraint check. With small num chars, brute force.
    n = len(chars)
    if n <= 8:
        for perm in itertools.permutations(range(10), n):
            bij = dict(zip(chars, perm))
            for sc in ("*", "#"):
                if sc in op_set and check_bij(bij, sc):
                    bijection = bij
                    sign_char_used = sc
                    break
            else:
                continue
            break
        else:
            bijection = None
            sign_char_used = None
    else:
        # CSP-style search using constraint propagation.
        # For 9-10 chars over P(10,n), iterate but with pruning by partial constraint.
        # Heuristic: order chars by usage frequency in examples.
        from collections import Counter
        freq = Counter()
        for lv, op, rv, ov in parsed:
            for c in lv + rv + ov:
                if c in chars_set:
                    freq[c] += 1
        order = sorted(chars, key=lambda c: -freq[c])

        # Build constraint structure: each example with positions.
        # We'll backtrack assigning digit to order[i].
        bijection = None
        sign_char_used = None

        for sc_try in ("*", "#"):
            if sc_try not in op_set:
                continue
            assignment = {}
            used = [False] * 10

            def partial_check():
                # Verify each example as much as possible given current assignment.
                for lv, op, rv, ov in parsed:
                    if not all(c in assignment for c in lv + rv):
                        continue
                    a = decode(lv[::-1], assignment)
                    b = decode(rv[::-1], assignment)
                    if op == "#":
                        v = a + b
                    elif op == "*":
                        v = a - b
                    else:
                        return False
                    # Check the output portion
                    length = len(ov)
                    # Determine the magnitude string
                    if v < 0:
                        if ov[0] != sc_try:
                            return False
                        mag = str(-v).rjust(length - 1, "0")
                        if len(mag) != length - 1:
                            return False
                        digits = [int(x) for x in mag][::-1]
                        ov_tail = ov[1:]
                        for i, d in enumerate(digits):
                            c = ov_tail[i]
                            if c in assignment:
                                if assignment[c] != d:
                                    return False
                            # Else: c not yet assigned — we can't check yet
                    else:
                        if ov[0] == sc_try and length > 1:
                            return False  # positive shouldn't have sign prefix
                        mag = str(v).rjust(length, "0")
                        if len(mag) != length:
                            return False
                        digits = [int(x) for x in mag][::-1]
                        for i, d in enumerate(digits):
                            c = ov[i]
                            if c in assignment:
                                if assignment[c] != d:
                                    return False
                return True

            def backtrack(idx):
                if idx == len(order):
                    return check_bij(assignment, sc_try)
                c = order[idx]
                for d in range(10):
                    if used[d]:
                        continue
                    assignment[c] = d
                    used[d] = True
                    if partial_check():
                        if backtrack(idx + 1):
                            return True
                    del assignment[c]
                    used[d] = False
                return False

            if backtrack(0):
                bijection = dict(assignment)
                sign_char_used = sc_try
                break

    if bijection is None:
        return ""

    # Now solve question.
    if len(question) != 5:
        return ""
    op = question[op_pos]
    if op not in op_set:
        return ""
    lv = question[:op_pos]
    rv = question[op_pos + 1:]
    try:
        a = decode(lv[::-1], bijection)
        b = decode(rv[::-1], bijection)
    except KeyError:
        return ""
    if op == "#":
        val = a + b
    elif op == "*":
        val = a - b
    else:
        return ""
    inv = {v: k for k, v in bijection.items()}
    # We don't know the target length; try natural length, then +1 (for carry) handled.
    # For positive: just use len(str(val)).
    # For negative: sign + len(str(-val)).
    if val < 0:
        s = str(-val)
        digits = [int(ch) for ch in s][::-1]
        try:
            tail = "".join(inv[d] for d in digits)
        except KeyError:
            return ""
        return sign_char_used + tail
    else:
        s = str(val)
        digits = [int(ch) for ch in s][::-1]
        try:
            return "".join(inv[d] for d in digits)
        except KeyError:
            return ""
