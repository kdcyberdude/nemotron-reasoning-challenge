"""8-bit operator library. Every op returns an int in [0, 255]."""
from __future__ import annotations

MASK8 = 0xFF


def _b8(x: int) -> int:
    return x & MASK8


def shl(x: int, n: int) -> int:
    return _b8(x << n)


def shr(x: int, n: int) -> int:
    return _b8(x) >> n


def rol(x: int, n: int) -> int:
    x = _b8(x)
    n = n % 8
    if n == 0:
        return x
    return _b8((x << n) | (x >> (8 - n)))


def ror(x: int, n: int) -> int:
    x = _b8(x)
    n = n % 8
    if n == 0:
        return x
    return _b8((x >> n) | (x << (8 - n)))


def xor(x: int, y: int) -> int:
    return _b8(x ^ y)


def and_(x: int, y: int) -> int:
    return _b8(x & y)


def or_(x: int, y: int) -> int:
    return _b8(x | y)


def not_(x: int) -> int:
    return _b8(~x)


def maj(a: int, b: int, c: int) -> int:
    """Bitwise majority: 1 where at least 2 of {a,b,c} have a 1 in that position."""
    a, b, c = _b8(a), _b8(b), _b8(c)
    return _b8((a & b) | (b & c) | (a & c))


def choose(c: int, a: int, b: int) -> int:
    """Per-bit if-then-else: c=1 picks a, c=0 picks b. Equals (c & a) | (~c & b)."""
    c, a, b = _b8(c), _b8(a), _b8(b)
    return _b8((c & a) | ((~c) & b))


def mask(x: int, m: int) -> int:
    return and_(x, m)


OP_TABLE = {
    "shl":    {"arity": 1, "has_n": True,  "n_range": range(1, 8), "fn": shl},
    "shr":    {"arity": 1, "has_n": True,  "n_range": range(1, 8), "fn": shr},
    "rol":    {"arity": 1, "has_n": True,  "n_range": range(1, 8), "fn": rol},
    "ror":    {"arity": 1, "has_n": True,  "n_range": range(1, 8), "fn": ror},
    "not":    {"arity": 1, "has_n": False, "fn": not_},
    "xor":    {"arity": 2, "has_n": False, "fn": xor},
    "and":    {"arity": 2, "has_n": False, "fn": and_},
    "or":     {"arity": 2, "has_n": False, "fn": or_},
    "maj":    {"arity": 3, "has_n": False, "fn": maj},
    "choose": {"arity": 3, "has_n": False, "fn": choose},
    "mask":   {"arity": 1, "has_const": True, "const_range": [0x0F, 0xF0, 0x33, 0xCC, 0x55, 0xAA, 0x3C, 0xC3], "fn": mask},
}
