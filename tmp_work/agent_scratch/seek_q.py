"""Try non-unique mapping (chars can share digits) - allows more flexibility.
Or maybe the operation involves the CHARACTERS as direct multi-base values.
"""
import json, sys, os
sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron')
os.chdir('/home/kd/Desktop/proj/kaggle/nemotron')
import numpy as np
import crypto_brute_fast as cbf
from itertools import product

p = json.loads(open('dataset/problems/5e95a417.jsonl').read())

# Non-unique mapping: each char gets a digit 0-9, duplicates allowed.
# 8 known chars (excluding '>'), each can be 0-9 -> 10^8 = 100M.
# Too many to brute. But:
# Ex1 with concat:
#   || : ]? = ]\$?&
#   concat_ab: ||]? = ]\$?& means |->], |->\$, ]->?, ?->& positionally? No, concat is left+right.
#   Actually OPS[3] = concat = a*100+b. So 44*100+03 = 4403. Encoded should be ']\$?&' if bij ]=4, \$=4, ?=0, &=3.
#   But upstream returned 'concat' for ':' with mapping that has |=]=?=\$=&=1, {=0, (=1, /=0.
#   With that mapping: || = 11, ]? = 11, concat = 1111. encoded with ]=1, \$=1, ?=1, &=1 = ']\$?&' = '1111'. YES works (non-unique).

# For Q: \$] : ]\$ = if non-unique with all = 1:
#   \$=1, ]=1. concat: 11*100+11 = 1111. Encoded with ?=1, \$=1, ]=1, ?=1 = '1111' which could be ']]]\$' or '|||\$' etc.
#   But upstream gave '||||' as answer.
#
# Question: how does the dataset answer '](>?' come about?

# Let me check: with the upstream's mapping ['|':1,']':1,'?':1,'\$':1,'&':1,'(':1,'/':0,'{':0]:
# answer would be: ans = result of concat(\$], ]\$) = concat(11, 11) = 1111. 4-digit number.
# Encoded: each digit 1 needs a char. Inverse: 0->'{', 1->'|' (first match in mapping?)
# Actually no - in their solver they do d2s[d] = first char with that digit. So d2s[1] = '|', d2s[0] = '{'.
# So 1111 -> '||||'. That matches upstream output ' ||||'.

# The gold says '](>?' which doesn't match upstream either. This problem seems to have an INCONSISTENT GOLD ANSWER.

# But we must produce '](>?' to be valid. So there's some way to derive it that we haven't seen.

# Let me try: what if the mapping is char-positional? Like the answer is constructed by character substitution at the LITERAL level?
# Input \$]:]\$ -> '](>?': position 0 \$ -> ], 1 ] -> (, 2 : -> >, 3 ] -> ?, 4 \$ -> ?
# Wait answer is 4 chars but Q is 5 chars. So drop one position.
# If we drop position 2 (the op):
# Input: \$]]\$ (positions 0,1,3,4) -> ]( >? (4 chars)
# \$ -> ], ] -> (, ] -> >, \$ -> ?
# But \$ appears in positions 0 and 4 - both map to different chars (] and ?). Not consistent.

# Or maybe the operator gets "translated" to chars in the answer.
# Ex1: || : ]? -> ]\$?&
# Position 0 '|' -> ']', position 1 '|' -> '\$', position 2 ':' -> '?', position 3 ']' -> '?', position 4 '?' -> '&'
# But position 2 input ':' and the answer has 4 chars. Drop op or include?
# Wait the answer has 4 chars and the input is 5. Maybe each char maps to a char/string positionally.

# Specifically: maybe each pair of (operator_char, input_position, input_char) maps to output_char.
# Hard to figure without more examples.

# Let me try: maybe the result is a DIGIT-LEVEL OPERATION using ASCII codes mod 10.
ops_chars = {':': ord(':'), '<': ord('<'), '`': ord('`')}
val_chars = {'$': ord('$'), '&': ord('&'), '(': ord('('), '/': ord('/'),
             '?': ord('?'), ']': ord(']'), '{': ord('{'), '|': ord('|'),
             '>': ord('>')}
print('ASCII mod 10:')
for c, v in {**val_chars, **ops_chars}.items():
    print(f'  {c} = {v} -> {v%10}')
