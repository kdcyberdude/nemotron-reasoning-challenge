def solve(question: str, examples: list) -> str:
    """Cryptarithm cc92d89f.

    Input form: LL op RR (5 chars).
    Bijection (10 letters -> digits 0..9) and op map deduced from examples:
      examples:
        '^(-^(' -> '>'      (49-49 = 0  -> '>')
        '^[+`[' -> '^[`['   (91 concat 81 -> 9181)
        '[[-(}' -> '-|)'    (11-46 = -35 -> '-' + '|)')
        '?"*([' -> '"^)|'   (72*41+1 = 2953 -> '"^)|')
      so '+' acts as concat_ab(a,b) = a*100 + b
         '-' acts as subtraction (signed, with literal '-' prefix when negative)
         '*' acts as mul_plus_1 (a*b + 1)
    All values use forward digit order (no reverse).
    """
    # Deduced bijection
    _map = {
        '>': 0, '[': 1, '"': 2, '|': 3, '(': 4, ')': 5,
        '}': 6, '?': 7, '`': 8, '^': 9,
    }
    _inv = {v: k for k, v in _map.items()}

    if len(question) != 5:
        return ""
    q_op = question[2]
    if q_op not in ('+', '-', '*'):
        return ""
    q_lv, q_rv = question[0:2], question[3:5]

    def _dec(s):
        try:
            v = 0
            for c in s:
                v = v * 10 + _map[c]
            return v
        except KeyError:
            return None

    def _enc(v):
        # v >= 0 integer; encode digits forward, no zero-padding (natural length).
        if v is None or v < 0:
            return None
        s = str(v)
        try:
            return "".join(_inv[int(d)] for d in s)
        except KeyError:
            return None

    a = _dec(q_lv)
    b = _dec(q_rv)
    if a is None or b is None:
        return ""

    if q_op == '+':
        # concat_ab: a*100 + b
        r = a * 100 + b
        body = _enc(r)
        return body if body is not None else ""
    if q_op == '*':
        # mul_plus_1
        r = a * b + 1
        body = _enc(r)
        return body if body is not None else ""
    # q_op == '-': signed subtraction with literal '-' prefix when negative
    r = a - b
    if r < 0:
        body = _enc(-r)
        return ("-" + body) if body is not None else ""
    body = _enc(r)
    return body if body is not None else ""
