def solve(question: str, examples: list) -> str:
    _map = {"|": 3, "\\": 2, "?": 7, "@": 4, '"': 5, "^": 6, "}": 1, "/": 0, "#": 9, "<": 8}
    _inv = {v: k for k, v in _map.items()}

    def _sub_signed(d0, d1, d3, d4, op):
        a, b = d0 * 10 + d1, d3 * 10 + d4
        if a >= b:
            return tuple(int(x) for x in str(a - b))
        return (op,) + tuple(int(x) for x in str(b - a))

    def _mul_plus_1(d0, d1, d3, d4, op):
        a, b = d0 * 10 + d1, d3 * 10 + d4
        return tuple(int(x) for x in str(a * b + 1))

    def _plus_cross(d0, d1, d3, d4, op):
        return ((d1 + d3) % 10, (d4 + d0) % 10)

    _rules = {
        "-": _sub_signed,
        "*": _mul_plus_1,
        "#": _mul_plus_1,
        "+": _plus_cross,
    }

    if len(question) != 5:
        return ""
    op = question[2]
    if op not in _rules:
        return ""
    try:
        d0, d1, d3, d4 = (
            _map[question[0]],
            _map[question[1]],
            _map[question[3]],
            _map[question[4]],
        )
    except KeyError:
        return ""
    r = _rules[op](d0, d1, d3, d4, op)
    return "".join(x if isinstance(x, str) else _inv[x] for x in r)
