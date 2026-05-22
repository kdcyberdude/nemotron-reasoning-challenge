# equation_numeric_deduce dataset profile

- Total deduce problems: 596
- Ambiguous (multiple configs from examples): 251
- Dual format (fmt_ex ≠ answer presentation): 6

## Operator alphabet (single-char ops in questions)

- `'-'`: 99 problems
- `'+'`: 90 problems
- `'*'`: 85 problems
- `'$'`: 22 problems
- `'"'`: 21 problems
- `'!'`: 19 problems
- `'{'`: 17 problems
- `'^'`: 17 problems
- `'['`: 17 problems
- `'/'`: 16 problems
- `'}'`: 16 problems
- `'`'`: 15 problems
- `'@'`: 15 problems
- `'<'`: 14 problems
- `'?'`: 14 problems
- `':'`: 13 problems
- `'&'`: 13 problems
- `'%'`: 13 problems
- `']'`: 12 problems
- `'>'`: 12 problems
- `'#'`: 12 problems
- `')'`: 11 problems
- `'('`: 11 problems
- `"'"`: 10 problems
- `'\\'`: 8 problems
- `'|'`: 4 problems

## Formula prior P(formula | op) — from gold fit

- `'-'` (n=93): abs_diff:39%, sub_ab:29%, maxmod_min:8%, sub_ba:5%, mul_m1:3%
- `'+'` (n=90): add:38%, rconcat:22%, add_p1:16%, add_m1:16%, abs_diff:6%
- `'*'` (n=85): mul:25%, mul_p1:16%, mul_m1:16%, rconcat:15%, abs_diff:7%
- `'$'` (n=22): add:23%, mul:18%, abs_diff:14%, mul_m1:14%, concat:9%
- `'"'` (n=21): mul:33%, abs_diff:19%, maxmod_min:14%, add_m1:10%, rconcat:5%
- `'!'` (n=19): mul_p1:26%, abs_diff:21%, mul:21%, add_p1:11%, mod_ab:5%
- `'{'` (n=17): abs_diff:24%, concat:18%, mul_m1:18%, mul:18%, add:12%
- `'^'` (n=17): add:29%, abs_diff:29%, add_m1:12%, mul:12%, concat:6%
- `'['` (n=17): abs_diff:35%, add_p1:24%, concat:18%, mul:12%, add:6%
- `'/'` (n=16): abs_diff:25%, add:25%, mul:12%, concat:12%, mod_ba:6%
- `'}'` (n=16): mul_p1:19%, add:19%, mul:19%, abs_diff:19%, add_m1:6%
- `'`'` (n=15): abs_diff:20%, mul:20%, mul_p1:13%, mul_m1:13%, add:13%
- `'@'` (n=15): mul:27%, add:13%, mul_m1:13%, abs_diff:13%, add_p1:7%
- `'<'` (n=14): add:43%, mul:21%, mul_p1:7%, sub_ab:7%, abs_diff:7%
- `'?'` (n=14): add:29%, concat:21%, mul:14%, sub_ab:7%, add_m1:7%
- `':'` (n=13): abs_diff:38%, mul:15%, concat:15%, maxmod_min:8%, mod_ab:8%
- `'&'` (n=13): add:31%, abs_diff:23%, add_m1:15%, mul_p1:8%, sub_ab:8%
- `'%'` (n=13): mul:38%, add_p1:15%, sub_ba:15%, add_m1:8%, abs_diff:8%
- `']'` (n=12): mul_p1:17%, abs_diff:17%, add_m1:17%, add:8%, maxmod_min:8%
- `'>'` (n=12): mul:25%, add:17%, mul_p1:17%, abs_diff:17%, add_m1:8%
- `'#'` (n=12): abs_diff:25%, mul_m1:25%, add:17%, concat:17%, mul:8%
- `')'` (n=11): add:36%, mul:18%, sub_ab:18%, concat:9%, abs_diff:9%
- `'('` (n=11): sub_ab:27%, abs_diff:27%, concat:18%, mul:18%, mul_m1:9%
- `"'"` (n=10): add_p1:30%, add:30%, abs_diff:30%, mul_m1:10%
- `'\\'` (n=8): mul:38%, add_p1:25%, maxmod_min:12%, sub_ab:12%, concat:12%

## When ambiguous — gold formula distribution

- `'-'` ambiguous (n=64): abs_diff:55%, sub_ab:19%, maxmod_min:6%, sub_ba:6%
- `'+'` ambiguous (n=30): rconcat:67%, abs_diff:13%, add:10%, concat:3%
- `'*'` ambiguous (n=30): rconcat:43%, add:17%, abs_diff:17%, concat:13%
- `'$'` ambiguous (n=8): concat:25%, abs_diff:25%, add:12%, maxmod_min:12%
- `'"'` ambiguous (n=8): abs_diff:50%, rconcat:12%, concat:12%, sub_ab:12%
- `'!'` ambiguous (n=8): abs_diff:38%, mul_p1:25%, mul:12%, mod_ab:12%
- `'{'` ambiguous (n=7): abs_diff:57%, concat:43%
- `'^'` ambiguous (n=8): abs_diff:50%, concat:12%, add_m1:12%, mul_p1:12%
- `'['` ambiguous (n=9): abs_diff:67%, concat:33%
- `'/'` ambiguous (n=7): abs_diff:57%, concat:29%, mod_ba:14%
- `'}'` ambiguous (n=6): abs_diff:33%, add_m1:17%, add:17%, mul_p1:17%
- `'`'` ambiguous (n=4): abs_diff:75%, rconcat:25%
- `'@'` ambiguous (n=5): abs_diff:40%, add:20%, maxmod_min:20%, concat:20%
- `'<'` ambiguous (n=3): abs_diff:33%, add:33%, add_p1:33%
- `'?'` ambiguous (n=8): add:38%, concat:38%, abs_diff:12%, rconcat:12%
- `':'` ambiguous (n=9): abs_diff:56%, concat:22%, maxmod_min:11%, mod_ab:11%
- `'&'` ambiguous (n=5): abs_diff:60%, concat:20%, add:20%
- `'%'` ambiguous (n=2): abs_diff:50%, mod_ab:50%
- `']'` ambiguous (n=5): abs_diff:40%, maxmod_min:20%, concat:20%, sub_ab:20%
- `'>'` ambiguous (n=3): abs_diff:67%, concat:33%

## Answer format by operator (top)

- `'-'`: plain:99
- `'+'`: plain:89, op_prefix:1
- `'*'`: plain:83, op_prefix:2
- `'$'`: plain:20, op_prefix:2
- `'"'`: plain:20, op_prefix:1
- `'!'`: plain:17, op_suffix:1, op_prefix:1
- `'{'`: plain:16, op_prefix:1
- `'^'`: plain:15, op_prefix:2
- `'['`: plain:16, op_prefix:1
- `'/'`: plain:13, op_prefix:2, op_suffix:1
- `'}'`: plain:14, op_prefix:2
- `'`'`: plain:14, op_suffix:1
- `'@'`: plain:13, op_prefix:2
- `'<'`: plain:14
- `'?'`: plain:13, op_prefix:1

## Dual-format conditional counts (ex=plain → decorated answer)

