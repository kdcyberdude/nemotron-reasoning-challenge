def solve(question: str, examples: list) -> str:
    _map = {"$": 6, ")": 7, "/": 0, ">": 4, "<": 2, "\\": 8, "|": 9, "!": 5, "[": 1, '"': 3}
    _inv = {v: k for k, v in _map.items()}
    if len(question) != 5:
        return ""
    op = question[2]
    try:
        a = _map[question[0]] * 10 + _map[question[1]]
        b = _map[question[3]] * 10 + _map[question[4]]
    except KeyError:
        return ""

    def enc(v, length, sign=None, prefix=None, mod=None):
        if v < 0:
            if sign and length > 1:
                body = enc(-v, length - 1)
                return sign + body if body else None
            return None
        if mod is not None:
            v = v % mod
        s = str(v).zfill(length)
        try:
            body = "".join(_inv[int(d)] for d in s)
        except KeyError:
            return None
        return (prefix + body) if prefix else body

    if op == "-":
        raw = a - b
        ex_lens = sorted(
            {
                len(str(e["output_value"]))
                for e in examples
                if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == "-"
            },
        )
        for L in ex_lens or [2, 3]:
            out = enc(raw, L, sign="-")
            if out:
                return out
    elif op == "*":
        raw = a * b + 1
        ex_lens = sorted(
            {
                len(str(e["output_value"]))
                for e in examples
                if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == "*"
            },
        )
        for L in ex_lens or [3, 4]:
            out = enc(raw, L)
            if out:
                return out
    elif op == "+":
        raw = a + b
        ex_lens = sorted(
            {
                len(str(e["output_value"]))
                for e in examples
                if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == "+"
            },
            reverse=True,
        )
        for L in ex_lens or [3]:
            body_len = max(1, L - 1)
            out = enc(raw, body_len, prefix="[", mod=10**body_len)
            if out:
                return out
    return ""
