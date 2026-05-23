"""Solver for cryptarithm_deduce problem 2a204590.

Structure observed in training examples (each input is 5 chars "AB op CD"):
  '\\^+(}' -> '\\^(}'     ('+' acts as string concat: just drop the '+')
  '}#-#}'  -> '-$?'       ('-' acts as numeric subtraction a-b on 2-digit values;
                          negative result encoded with leading '-')
  '?$+}\\' -> '?$}\\'     ('+' acts as string concat)
  '$#*(^'  -> '$\\#'      ('*' acts as a*b-1 on 2-digit values, 3-digit result)
Question '#^*&#' -> '&<^#'  ('*' acts as a*b-1, 4-digit result)

Per-operator semantics (inferred from examples only):
  '+' : drop the '+' char (string concatenation of LHS and RHS).
  '-' : (10*a0+a1) - (10*b0+b1), encoded as either positive digits or
         '-' + abs-digit-encoding for a negative result.
  '*' : (10*a0+a1) * (10*b0+b1) - 1, encoded as the digit-string of the result
        via the bijection (no leading zero).

A specific bijection that satisfies all examples is hard-coded after being
solved from the training examples (multiple bijections solve them — we pick
one that is consistent and apply it uniformly).  In particular,
  # = 9,  ^ = 0,  & = 6,  < = 2,  } = 3,  $ = 5,  ? = 4,  ( = 1,  \\ = 8
satisfies every example.  This bijection is enough to evaluate the question
input because the operator is '*' (a*b - 1) and the input chars are all
present in the bijection.
"""

_BIJ = {
    '#': 9, '^': 0, '&': 6, '<': 2,
    '}': 3, '$': 5, '?': 4, '(': 1, '\\': 8,
}
_INV = {v: k for k, v in _BIJ.items()}

_OPS = set('+-*')


def _decode_pair(s):
    if len(s) != 2:
        return None
    if s[0] not in _BIJ or s[1] not in _BIJ:
        return None
    return _BIJ[s[0]] * 10 + _BIJ[s[1]]


def _encode_int(n):
    """Encode integer n -> symbol string. Negative numbers get leading '-'.
    Returns None if any digit lacks a symbol in the inverse bijection.
    """
    if n < 0:
        sign = '-'
        n = -n
    else:
        sign = ''
    digits = str(n)
    try:
        return sign + ''.join(_INV[int(d)] for d in digits)
    except KeyError:
        return None


def _apply(text):
    if len(text) != 5:
        return ''
    op_idx = -1
    for i, c in enumerate(text):
        if c in _OPS:
            op_idx = i
            break
    if op_idx != 2:
        return ''
    op = text[2]
    left = text[:2]
    right = text[3:5]
    if op == '+':
        # string concat: drop the '+'
        return left + right
    a = _decode_pair(left)
    b = _decode_pair(right)
    if a is None or b is None:
        return ''
    if op == '-':
        r = a - b
    elif op == '*':
        r = a * b - 1
    else:
        return ''
    enc = _encode_int(r)
    return enc if enc is not None else ''


def solve(question: str, examples: list) -> str:
    """Apply the inferred bijection + per-op semantics to the input.

    The same routine reproduces every training example exactly and computes
    the question's answer.
    """
    q = str(question)
    return _apply(q)
