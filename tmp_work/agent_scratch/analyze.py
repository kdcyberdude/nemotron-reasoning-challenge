import json

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/5e95a417.jsonl').read())

bij = {'$': 1, '&': 2, '?': 3, ']': 0, '|': 4, '(': 8, '{': 5, '/': 7}
def num(s, b):
    n = 0
    for c in s:
        if c not in b: return None
        n = n*10+b[c]
    return n

print('Ex1: || * ]? = ]$?&')
print('  44 * 3 =', 44*3, '-> 0132 = ]$?&  matches (4-char zero-pad)')

print('Ex2: |? avg_floor {| = (|')
print('  |?=', num('|?', bij), '{|=', num('{|', bij), 'avg=', (num('|?', bij)+num('{|', bij))//2)
# 43, 54 -> (43+54)//2 = 48. '(|' = 84 - reversed!

print('Ex3: ?( det &/ = ]]{')
print('  ?(=', num('?(', bij), '&/=', num('&/', bij), 'det=', 3*7 - 8*2)
# 38, 27 det = 21-16 = 5. ']]{' = 005, zero-pad to 3

# Q: $] : ]$ - if same op as ex1 but for mul:
print('Q: $]:]$  op=:')
print('  $]=', num('$]', bij), ']$=', num(']$', bij), 'mul=', num('$]', bij)*num(']$', bij))
# 10*1 = 10. Expected '](>?' which is 4 chars
# 10 zero-padded to 4 = '0010' = ']]?$'... but actual is ](>?
print('Actual answer:', p['answer'])
