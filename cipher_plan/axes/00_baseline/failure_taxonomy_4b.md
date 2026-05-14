# Cipher failure taxonomy

Source: cipher_plan/eval/results/baseline_4b_held_out_real.json
Failures examined: 188 of 188 total failures

## Category counts

| Category | Count | Pct |
|---|---|---|
| a | 7 | 3.7% |
| b | 4 | 2.1% |
| c | 175 | 93.1% |
| d | 2 | 1.1% |

## Sample failures (first 20)

| id | cat | extracted | answer |
|---|---|---|---|
| 017a161b | c | follows | rabbit creates in ocean |
| 028fed0d | c | wizard | cat draws inside castle |
| 03249403 | c | rabbit | dragon imagines the dark treasure |
| 03deaa1c | c | kly rbyjyqry | the silver mouse imagines |
| 049be61b | c | curious turtle dreams | the mysterious student imagines |
| 058b2d19 | c | mountain | king follows through ocean |
| 071d7301 | c | sticks near toser | rabbit studies near tower |
| 0866671e | c | r r they | the strange alice follows |
| 08ad3b0b | c | the | the silver cat reads |
| 08bc3a02 | d |  | rabbit sees near cave |
| 09b6b813 | c | discovers | wizard watches the silver puzzle |
| 0a1d7306 | c | student chases the bright king draws | student chases the bright garden |
| 0d753b10 | c | dreams | dragon draws inside village |
| 0e46fd1d | c | the clever studies chase | the clever student chases |
| 0eba0e15 | c | iqueuo | the bright turtle writes |
| 0fa58210 | c | stundnt | the golden student chases |
| 100c650a | c | aeikul | rabbit creates around ocean |
| 103b4e09 | c | under | teacher follows the wise door |
| 12a79912 | c | the curious book | mouse draws the curious story |
| 14c7561e | c | pnfk?cdfx | the mysterious king found |

## Legend

- a: wrong mapping (consistent σ but the inferred σ is incorrect)
- b: inconsistent mapping within one query
- c: skipped/duplicated letter (length mismatch)
- d: output format wrong (no \boxed{} and no quoted fallback)
- e: ran out of tokens
- f: other