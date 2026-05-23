import json, collections

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/f7828fc1.jsonl').read())
print('Q:', repr(p['question']), '->', repr(p['answer']))
for e in p['examples']:
    print(repr(e['input_value']), '->', repr(e['output_value']))
print()
# Analyze positions
pos_chars = [collections.Counter() for _ in range(5)]
for e in p['examples']:
    for i,c in enumerate(e['input_value']):
        pos_chars[i][c] += 1
for i,c in enumerate(pos_chars):
    print(f'pos {i}:', dict(c))
print('Question chars:', list(p['question']))

# Likely positions 1 and 3 are operators (like a OP1 b OP2 c)
# Or positions 2 (middle): operator
# All examples: pos 2 is '*', '-', '+', '-' ...
# Actually let me look at the data:
# '&/*\`>' - pos 0=&, 1=/, 2=*, 3=\`, 4=>
# '{$-/&' - pos 0={, 1=$, 2=-, 3=/, 4=&
# ']{+]{' - pos 0=], 1={, 2=+, 3=], 4={
# '\"@-\"$' - pos 0=\", 1=@, 2=-, 3=\", 4=$
# Q: '$\"*{/' - pos 0=$, 1=\", 2=*, 3={, 4=/
# So position 2 chars: *, -, +, -, * - these LOOK like operators!
# Could be form: a OP b where a is positions [0,1] and b is positions [3,4]
# That gives 2-digit a OP 2-digit b
