def solve(question: str, examples: list) -> str:
    _map = {"/": 3, "{": 4, ":": 6, "$": 1, "-": 9, "<": 5, "^": 8, ")": 2, "+": 0, ">": 7}
    _rules = {
        "-": lambda d0, d1, d3, d4, op: ((d0 + d3) % 10, (d1 + d4) % 10),
        "*": lambda d0, d1, d3, d4, op: ((d1 + d4) % 10, (d0 + d4) % 10, abs(d1 - d4), d1),
        "+": lambda d0, d1, d3, d4, op: (d3, d3),
    }
    if len(question) != 5:
        return ""
    op = question[2]
    if op not in _rules:
        return ""
    try:
        d0, d1, d3, d4 = _map[question[0]], _map[question[1]], _map[question[3]], _map[question[4]]
    except KeyError:
        return ""
    res = _rules[op](d0, d1, d3, d4, op)
    if res is None:
        return ""
    inv = {}
    for k, v in _map.items():
        inv[v] = k
    try:
        return "".join(inv[x] for x in res)
    except KeyError:
        return ""
