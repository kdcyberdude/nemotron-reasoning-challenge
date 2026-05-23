import json
# 12 total chars. 3 ops + 9 data chars (including '>') = 12.
# But we have only 8 known data chars from examples+question (excluding answer).
# '>' is in answer ONLY. We need bijection of all 9 chars to 9 distinct digits.

# Let me explore: maybe ops are 4 chars (one being '>')? No, op is the middle char.

# Maybe a fresh look: the brute_fast bij explained examples but the question result
# must yield 4 chars including '>'.

# Let me search more systematically. Forget mul. Let me see all (op_func, transform, padding)
# that explain ex1.

# Or: maybe ':' is concat-like operation.
# 44 op 3 -> 0132 (4 digits). What if 132 is just 44 + 88, with 88 = ?
# 44 + 88 = 132. Or 44*3 = 132. Or 132 = 44 * 3. Or 44 = 132 / 3.
# Or sum of digits: 4+4+0+3 = 11, no. Or product of all digits 4*4*0*3 = 0, no.
# 132 = (44 * 3) yes
# Concat 44 and 3 = 443 or 344
# What if interleave: 44 and 03 interleaved = 4043 = no
# 44 and 03 interleaved BA = 0434 or 4034

# Hmm let me try: maybe op is dependent on LV+RV, like:
# LV is interpreted as having one digit, RV as one digit, or something else
# Actually the only forced thing is the bij: |=4, ]=0, ?=3, $=1, &=2

# Now Q: $] : ]$ = 10 ? 1
# Result should be 4 chars: '](>?' = 0,8,X,3 where X = '>'
# So result number is 0,8,X,3 = 100*8 + 10X + 3 = 803 + 10X
# X is one of {0..9} \ {0,1,2,3,4,8} - the used digits
# Already used: ]=0, $=1, &=2, ?=3, |=4, (=8 from known examples
# Plus other chars in question/answer: { = 5, / = 7
# So used = {0,1,2,3,4,5,7,8}. Free: 6, 9
# So '>' is 6 or 9.
# If '>'=6: 803 + 60 = 863
# If '>'=9: 803 + 90 = 893
# We need 10 ? 1 = 863 or 893

# 10 ^ 1 = 10 no
# 10 + 1 = 11 no
# 10 * 1 = 10 no
# What about something exotic?
# 10 * 1 + something? Or maybe LV is interpreted as $] = $*10 + ] = 1*10+0 = 10
# What if the operator does something like LV^RV or factorial...
# 10^3 = 1000, but RV=1. 10^1=10.
#

# Maybe op ':' produces a 4-char result that contains BOTH LV*RV  AND something else
# Like the result is LV*RV * 10 + (sum_digit)?
# Ex1: 44*3 = 132. 132 = 0132 (padded).
# Q: 10*1 = 10. 10 padded = 0010. But actual is 0863 or 0893

# Could op ':' be: result = LV * RV * (some factor)?
# Ex1: 44 * 3 * k = something padded
# Q: 10 * 1 * k = 863 or 893. k=86.3 or 89.3 not integer.

# Maybe op ':' is something involving digits of LV and RV
# LV digits: 4,4. RV digits: 0,3.
# Ex1 result digits: 0,1,3,2
# Sum LV digs = 8, sum RV digs = 3
# (4+4) ? (0+3) = 132??
# Concat 8 and 3 = 83 or 38. Neither is 132.

# Actually look at ex1 more carefully:
# 44, 03 -> 0132
# What if LV is reversed (no change for 44) and RV is reversed (30)?
# 44 * 30 = 1320. Then output 1320 = '$?&]'. Not match.
# Reverse result: 0231 = ']?&$'. Not match.

# What about 44 + 03 = 47, 44*03 = 132.
# Concat: 4403 or 0344.
# 0344 -> with bij: 0=']', 3='?', 4='|'. '0344' = ']?||'? But answer is ']$?&'. Not match.
# 4403 -> ']'..'|','|','$','?' wait... '4','4','0','3' -> '||]?' not match.

# Hmm. Let me check if op could be different and ex1 has different bij.
# Maybe ]=2 instead of 0?
# Output ']$?&' = ?,?,?,? -> some 4-digit number
# (10|+|)(10]+?) = 11| * (10]+?)
# Output = 1000] + 100$ + 10? + &

# Try various assignments:
# Maybe |=2, ]=1, ?=3, then 22 * 13 = 286. Output 1,?,?,? = 1286? But max single-digit ?=9 so max output digit = 9.
# 11|(10]+?) = 1000] + 100$ + 10? + &
# For | = 1..9 except a, b, c, d, e all distinct:
# Let me just iterate
import itertools
chars = ['|','?','$','&',']']
for perm in itertools.permutations(range(10), 5):
    p_,q_,d_,e_,b_ = perm  # | ? $ & ]
    LV = 11*p_
    RV = 10*b_ + q_
    Result = 1000*b_ + 100*d_ + 10*q_ + e_
    if LV*RV == Result:
        print(f'|={p_} ?={q_} $={d_} &={e_} ]={b_}: 11*{p_} * (10*{b_}+{q_}) = {LV*RV} == {Result}')
