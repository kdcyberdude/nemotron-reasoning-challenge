def solve(question: str, examples: list) -> str:
    """Cryptarithm with per-operator bijections.
    Each operator uses its own char->digit bijection and operand/result transform.
      '+': add, no reversal
      '-': sub, no reversal
      '*': mul, with lv reversed, rv reversed, result reversed
    """
    # Per-op bijection: char -> digit
    _maps = {
        '+': {'#': 1, '&': 2, ')': 3, '/': 5, '{': 4},
        '-': {'!': 1, '#': 4, '&': 9, ')': 7, '/': 8, '@': 2, ']': 3, '{': 0, '}': 6},
        '*': {'!': 9, '#': 1, '&': 6, ')': 8, '/': 4, '@': 7, '{': 2, '}': 3, '$': 5, ']': 0},
    }
    # Per-op transform: (reverse_lv, reverse_rv, reverse_result)
    _trs = {
        '+': (False, False, False),
        '-': (False, False, False),
        '*': (True, True, True),
    }
    # Per-op arithmetic
    _ops = {
        '+': lambda a, b: a + b,
        '-': lambda a, b: a - b,
        '*': lambda a, b: a * b,
    }

    if len(question) != 5:
        return ""
    lv = question[0:2]
    op = question[2]
    rv = question[3:5]
    if op not in _maps:
        return ""

    m = _maps[op]
    inv = {v: k for k, v in m.items()}
    rl, rr, rres = _trs[op]
    fn = _ops[op]

    # Decode operand
    def _dec(s, rev):
        if rev:
            s = s[::-1]
        try:
            return m[s[0]] * 10 + m[s[1]]
        except KeyError:
            return None

    a = _dec(lv, rl)
    b = _dec(rv, rr)
    if a is None or b is None:
        return ""
    raw = fn(a, b)

    # Encode raw value at its natural digit count
    sign = ''
    mag = raw
    if raw < 0:
        sign = op  # cryptarithm convention: prefix is the op symbol when result is negative
        mag = -raw

    s_digits = str(mag)
    if rres:
        s_digits = s_digits[::-1]
    try:
        body = ''.join(inv[int(d)] for d in s_digits)
    except KeyError:
        return ""
    return sign + body
