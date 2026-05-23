"""Try '<' = mul and find consistent bijection."""
from itertools import permutations

# Constraints from '<' examples:
# Ex 3: ):<{$ -> ]${&
#   LV digits: a=`)`, b=`:`. RV digits: c=`{`, d=`$`.
#   L = 10a+b, R = 10c+d. L*R must be 4 digit number XYZW where:
#     X=`]`, Y=`$`, Z=`{`, W=`&`.
#   Note: Y = d, Z = c. So L*R's middle two digits == [d, c] = reverse(RV digits).
#
# Ex 4: :'<{/ -> |@''
#   LV digits: b=`:`, e=`'`. RV digits: c=`{`, f=`/`.
#   L = 10b+e, R = 10c+f. L*R must be 4-digit XYZW where:
#     X=`|`, Y=`@`, Z=`'`, W=`'`.
#   Z = W = e (since `'`=e).

# Also from '*' examples giving 1-char output:
# Ex 1: /:*:] -> ]
#   L0=`/`=g, L1=`:`=b, R0=`:`=b, R1=`]`=h.  OUT=`]`=h.
#   Some function gives single digit h.
# Ex 2: @]*]| -> )
#   L0=`@`=i, L1=`]`=h, R0=`]`=h, R1=`|`=j.  OUT=`)`=a.

# Try various transforms for '*'.
# Let's enumerate ALL bijections satisfying '<' constraints first.

# 10 chars: ), :, {, $, ], /, @, |, ', &
chars = [')', ':', '{', '$', ']', '/', '@', '|', "'", '&']
char_idx = {c: i for i, c in enumerate(chars)}

print("=== '<' = mul (no transforms) ===")
sols = []
for perm in permutations(range(10)):
    mp = dict(zip(chars, perm))
    # Ex 3
    L3 = 10*mp[')'] + mp[':']
    R3 = 10*mp['{'] + mp['$']
    raw3 = L3 * R3
    # Must be 4 digit
    if not (1000 <= raw3 <= 9999):
        continue
    s3 = str(raw3)
    # X=`]`, Y=`$`, Z=`{`, W=`&`
    if int(s3[0]) != mp[']']: continue
    if int(s3[1]) != mp['$']: continue
    if int(s3[2]) != mp['{']: continue
    if int(s3[3]) != mp['&']: continue
    # Ex 4
    L4 = 10*mp[':'] + mp["'"]
    R4 = 10*mp['{'] + mp['/']
    raw4 = L4 * R4
    if not (1000 <= raw4 <= 9999):
        continue
    s4 = str(raw4)
    if int(s4[0]) != mp['|']: continue
    if int(s4[1]) != mp['@']: continue
    if int(s4[2]) != mp["'"]: continue
    if int(s4[3]) != mp["'"]: continue
    sols.append(dict(mp))

print(f"Found {len(sols)} '<' = mul solutions")
for s in sols[:10]:
    print(f"  {s}")
