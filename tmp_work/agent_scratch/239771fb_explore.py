#!/usr/bin/env python3
"""Manual deduction for 239771fb.

Format: 2-digit lhs, op, 2-digit rhs => result of variable length.

Examples:
  '$)' '}' '/)' => '$}'   (2-char result)
  '">' '?' "#'" => '|/>'  (3-char result)
  '#|' '}' '$>' => '))}'  (3-char result)
  "'|" '?' '#$' => '${'   (2-char result)
  '$#' '\' '#>' => '$#)>' (4-char result)

Q: '"\'' '}' '|"' => ?
A: '|)}'  (3-char)

Symbols: '"', '#', '$', "'", ')', '/', '>', '?', '\', '{', '|', '}'
Ops appear in lhs[2]: }, ?, \

We need to find bijection symbol->digit AND op semantics.
"""
import itertools
import numpy as np

EXAMPLES = [
    ('$)', '}', '/)', '$}'),
    ('">', '?', "#'", '|/>'),
    ('#|', '}', '$>', '))}'),
    ("'|", '?', '#$', '${'),
    ('$#', '\\', '#>', '$#)>'),
]

# All symbols used (in inputs + outputs)
all_chars = set()
for l, o, r, out in EXAMPLES:
    all_chars.update(l)
    all_chars.update(r)
    all_chars.update(out)
    all_chars.add(o)
all_chars.update('"\'}|"')
all_chars.update('|)}')
print(f'All {len(all_chars)} chars:', sorted(all_chars))
# Need bijection with 10 digits, so 10 chars max
# 12 chars > 10, so we cannot have full bijection. Maybe some symbols are unused?
# Actually all symbols are present so need to identify ops differently
# Ops in middle (} ? \): can these be part of bijection too? Let's check.

# Count what chars appear as "op" (position 2)
op_chars = set(o for _, o, _, _ in EXAMPLES)
print('Op chars (middle):', op_chars)
print('Q op:', '}')
# Q op is '}' — also used in lhs/rhs in other examples!
# Look at example 3: '#|' '}' '$>' '))}'  — '}' is in result and as op
# Example 1: '$)' '}' '/)' '$}' — '}' in op and result
# Example 5: '$#' '\\' '#>' '$#)>'
# So op chars can also be digit-symbols. The op is at position 2 only.

# All input chars (positions 0,1,3,4) plus all output chars are digits.
# Op chars at position 2 may or may not be digits.

# Get digit chars (chars that appear NOT as op middle char in inputs)
digit_chars = set()
for l, _, r, out in EXAMPLES:
    digit_chars.update(l + r + out)
digit_chars.update('"\'' + '|"' + '|)}')  # Q's lhs, rhs, answer
print(f'Digit chars ({len(digit_chars)}):', sorted(digit_chars))
# Check: can ops be digits too?
# In example 1, '}' is op and appears in answer '$}'. If } is a digit, then op uses another symbol meaning
# Actually the op character itself selects the op (it's a symbol like +, -, *)
# But maybe the op chars also have digit values? Let's keep an open mind.
