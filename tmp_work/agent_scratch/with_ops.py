"""What if op chars are ALSO part of the bijection?
Total chars in all examples + Q + answer (including op chars):
Ex1: ||:]? = ]\$?&  : |, :, ], ?, \$, &
Ex2: |?<{| = (|     : |, ?, <, {, (
Ex3: ?(\`&/ = ]]{   : ?, (, \`, &, /, ], {
Q:   \$]:]\$ = ](>?  : \$, ], :, (, >, ?

Total: $, &, (, /, :, <, >, ?, ], `, {, | = 12 chars > 10 -> too many for bij of 10.

Unless ops are excluded.

Let me consider: maybe SOME ops are in bij and others aren't.
Or: maybe the encoding allows some "free" chars that don't map to digits.

What if 2 of the op chars share a digit with some value char? But that conflicts with bijection.

What if the encoding has duplicates allowed? (Multiple chars -> same digit)
"""
import json, sys, os
sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron')
os.chdir('/home/kd/Desktop/proj/kaggle/nemotron')
import numpy as np
import crypto_brute_fast as cbf
from itertools import permutations

p = json.loads(open('dataset/problems/5e95a417.jsonl').read())

# Approach: Use non-unique mapping (multiple chars can share digit).
# Brute over 9 chars (including '>') each chosen from 0-9 (10^9 = 1B too many)
# Too many. Try: 9 chars to 10 digits but allow duplicates - 10^9 = 1B.
# Reduce: each char gets one of 10 digits. Way too many.

# Alternative: Maybe the structure is "transform char by char": each example is a string transform.
# || -> ]$ maybe? Or other mapping per-character.

# Examples:
# ||:]? -> ]\$?&
# |?<{| -> (|
# ?(\`&/ -> ]]{
# Q: \$]:]\$ -> ?

# Look for char-level mapping (each input char -> some output char or sequence)
# Ex1: position 0 '|' -> position 0 ']'? Hmm
# But output lengths vary.

# Let me check: examples have output lengths 4, 2, 3. Q has length 4.

# What if the result is something computed from the LITERAL CHARACTERS, not their digit values?
# Like sort, reverse, deduplicate, etc.?
# Ex1: ||:]? -> sort('||:]?') = ":?]||" or some permutation. Not matching ']\$?&'
# Or maybe each char gets replaced by some other char in a fixed mapping?
# Map: | -> ?, but ex1 has 2 '|' -> first is ']' second is '\$'? No, that's positional.

# Let me try Caesar-shift on ASCII values:
# ex1 input: ord(|)=124, ord(|)=124, ord(:)=58, ord(])=93, ord(?)=63
# output: ord(])=93, ord(\$)=36, ord(?)=63, ord(&)=38
# differences: 93-124 = -31, 36-124 = -88, 63-58 = 5, 38-93 = -55
# No consistent shift.

# Let me try: is the answer maybe transposition+something?

# Actually: what if the answer ' ](>?' has SIGNIFICANCE related to ASCII?
# >? has ord 62, 63 = consecutive
# (> has ord 40, 62 — random
#
# What if the operation is bitwise XOR on ASCII values?
# Ex1: 124 ^ 93 = ?
# 124 = 0b01111100
# 093 = 0b01011101
# XOR= 0b00100001 = 33 = '!'  -- not in alphabet

# Or maybe MD5 hash or some such crypto. Unlikely for a deterministic puzzle.

# OK let me just verify if my standard search ran for run1 and got nothing.
# And accept that this might be unsolvable in 8min.

# Try one more thing: maybe '>' is a SIGN char meaning negative, and result is negative number.
# Ex1: 44 * 3 = 132 (positive). No sign.
# Ex2: 43 ? 54 = 48 (positive)
# Ex3: 38 ? 27 = 5 (positive)
# Q: \$] : ]\$  = 10 ? 1 = ? could be negative
# 10 - 1 = 9, no negative
# 1 - 10 = -9, sign + '9' = '>9' if > = neg sign. Then answer = '>9' but it's 4 chars.

# If '>' is sign char and answer is '](>?' = ']' + '(' + '>' + '?' - hmm '>' not at start.
# Unless answer has TWO signs or weird format. Unlikely.

# OK I'll just write a generic solver that uses the brute_fast approach.
print("Falling back to generic solver")
