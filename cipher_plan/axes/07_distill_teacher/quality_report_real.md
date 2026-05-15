# Real-problem teacher distillation — quality report

- Source problems: cipher_plan/axes/07_distill_teacher/real_problems_100.jsonl
- Source traces: cipher_plan/axes/07_distill_teacher/traces_real/
- Output (correct only): cipher_plan/data/corpora/teacher_real_correct.jsonl
- Output (all): cipher_plan/data/corpora/teacher_real_all.jsonl

## Overall

- Total problems in dataset: 100
- Traces produced (file exists): 100
- Correct (boxed answer matches ground truth): 97/100 = 97.0%
- Mean correct trace length: 2912 chars

## Failures (boxed answer != ground truth)

| id | expected | extracted |
|---|---|---|
| 00189f6a | cat imagines book | cat imagines hook |
| 005ad22a | king chases castle | bing chases castle |
| 0c93ecfc | king follows the secret map | wing follows the secret map |

## Per-problem summary

| id | correct | answer | extracted |
|---|---|---|---|
| 00189f6a | ✗ | cat imagines book | cat imagines hook |
| 001c63cb | ✓ | wizard creates secret | wizard creates secret |
| 005ad22a | ✗ | king chases castle | bing chases castle |
| 00674059 | ✓ | alice watches under wonderland | alice watches under wonderland |
| 00a3fd23 | ✓ | wizard watches through library | wizard watches through library |
| 00efa37c | ✓ | turtle watches the mysterious garden | turtle watches the mysterious garden |
| 0184a864 | ✓ | wizard reads in village | wizard reads in village |
| 018c6f61 | ✓ | the wise dragon watches | the wise dragon watches |
| 01c5cb71 | ✓ | student follows book | student follows book |
| 01fa1f37 | ✓ | king studies beyond valley | king studies beyond valley |
| 02102281 | ✓ | rabbit explores above island | rabbit explores above island |
| 0224a397 | ✓ | queen sees the hidden book | queen sees the hidden book |
| 022b5f8b | ✓ | the secret cat sees | the secret cat sees |
| 024678e0 | ✓ | bird sees in wonderland | bird sees in wonderland |
| 02e2589e | ✓ | wizard follows mirror | wizard follows mirror |
| 02fb9923 | ✓ | the curious mouse imagines | the curious mouse imagines |
| 03135557 | ✓ | dragon follows the colorful book | dragon follows the colorful book |
| 033d2b33 | ✓ | mouse dreams near cave | mouse dreams near cave |
| 03e2bedc | ✓ | rabbit dreams in castle | rabbit dreams in castle |
| 03fba6b6 | ✓ | alice watches potion | alice watches potion |
| 0422aab3 | ✓ | the mysterious bird sees | the mysterious bird sees |
| 044cac3d | ✓ | queen dreams the clever puzzle | queen dreams the clever puzzle |
| 044de524 | ✓ | the secret turtle dreams | the secret turtle dreams |
| 04768bb8 | ✓ | knight dreams in garden | knight dreams in garden |
| 04c1e45b | ✓ | teacher explores near castle | teacher explores near castle |
| 05aa40de | ✓ | queen draws in valley | queen draws in valley |
| 05d90bdf | ✓ | king writes inside mountain | king writes inside mountain |
| 05d979c3 | ✓ | bird follows door | bird follows door |
| 067a0668 | ✓ | alice follows near castle | alice follows near castle |
| 0698da5a | ✓ | the colorful mouse studies | the colorful mouse studies |
| 06d682ea | ✓ | bird discovers around cave | bird discovers around cave |
| 06f838d4 | ✓ | mouse watches through castle | mouse watches through castle |
| 0734d679 | ✓ | knight dreams key | knight dreams key |
| 073c40ce | ✓ | alice follows above garden | alice follows above garden |
| 074f618a | ✓ | student explores near palace | student explores near palace |
| 0771aa25 | ✓ | turtle follows potion | turtle follows potion |
| 079c8d4f | ✓ | turtle dreams around ocean | turtle dreams around ocean |
| 07c09384 | ✓ | cat imagines the bright potion | cat imagines the bright potion |
| 07faa7e3 | ✓ | the secret bird follows | the secret bird follows |
| 08324468 | ✓ | turtle found above wonderland | turtle found above wonderland |
| 0858c338 | ✓ | king dreams around tower | king dreams around tower |
| 08705b5e | ✓ | alice creates under ocean | alice creates under ocean |
| 08b0ee54 | ✓ | alice found under mountain | alice found under mountain |
| 091e3793 | ✓ | king studies the wise treasure | king studies the wise treasure |
| 0925e4c0 | ✓ | teacher draws above forest | teacher draws above forest |
| 093da3ad | ✓ | dragon imagines under mountain | dragon imagines under mountain |
| 0956453a | ✓ | the mysterious alice draws | the mysterious alice draws |
| 095b3eab | ✓ | knight draws the curious potion | knight draws the curious potion |
| 098c2ba5 | ✓ | teacher watches under wonderland | teacher watches under wonderland |
| 099cb6bf | ✓ | hatter dreams the clever message | hatter dreams the clever message |
| 09bb197a | ✓ | wizard dreams the curious potion | wizard dreams the curious potion |
| 0a41eb96 | ✓ | the bright king reads | the bright king reads |
| 0ac6606b | ✓ | hatter chases through forest | hatter chases through forest |
| 0af037a5 | ✓ | student studies near valley | student studies near valley |
| 0b2e6a46 | ✓ | princess discovers castle | princess discovers castle |
| 0b32a4fc | ✓ | turtle dreams story | turtle dreams story |
| 0b632ea3 | ✓ | king reads around wonderland | king reads around wonderland |
| 0b701abd | ✓ | rabbit writes the clever mirror | rabbit writes the clever mirror |
| 0b7cf346 | ✓ | wizard chases the bright book | wizard chases the bright book |
| 0ba75bf1 | ✓ | rabbit studies the silver puzzle | rabbit studies the silver puzzle |
| 0c0adfe3 | ✓ | wizard discovers through village | wizard discovers through village |
| 0c1ce16d | ✓ | teacher draws around school | teacher draws around school |
| 0c2243ff | ✓ | bird writes inside garden | bird writes inside garden |
| 0c93ecfc | ✗ | king follows the secret map | wing follows the secret map |
| 0ca688d9 | ✓ | king studies around palace | king studies around palace |
| 0cb16796 | ✓ | mouse explores beyond school | mouse explores beyond school |
| 0cbdf547 | ✓ | alice watches the bright door | alice watches the bright door |
| 0d55039a | ✓ | knight found under forest | knight found under forest |
| 0d6d428a | ✓ | the clever princess dreams | the clever princess dreams |
| 0d7269a5 | ✓ | dragon chases the magical map | dragon chases the magical map |
| 0da71d35 | ✓ | dragon draws the hidden crystal | dragon draws the hidden crystal |
| 0dad87bf | ✓ | the dark princess imagines | the dark princess imagines |
| 0dc5fa8a | ✓ | turtle imagines the hidden castle | turtle imagines the hidden castle |
| 0de6c2ae | ✓ | knight draws the strange door | knight draws the strange door |
| 0e0b13ac | ✓ | king creates above island | king creates above island |
| 0e25b790 | ✓ | the secret king follows | the secret king follows |
| 0e865577 | ✓ | teacher found the silver garden | teacher found the silver garden |
| 0f2fa7dd | ✓ | mouse draws through mountain | mouse draws through mountain |
| 0fa2efa8 | ✓ | queen follows the dark key | queen follows the dark key |
| 0ff72554 | ✓ | student follows the clever book | student follows the clever book |
| 10899bee | ✓ | bird writes potion | bird writes potion |
| 10a7cc36 | ✓ | the clever dragon draws | the clever dragon draws |
| 10cac3bd | ✓ | bird studies book | bird studies book |
| 10f1809a | ✓ | cat draws key | cat draws key |
| 10f9fc82 | ✓ | the clever turtle imagines | the clever turtle imagines |
| 11084f88 | ✓ | turtle draws story | turtle draws story |
| 1111a663 | ✓ | the secret dragon draws | the secret dragon draws |
| 111e5397 | ✓ | the golden alice discovers | the golden alice discovers |
| 11324eed | ✓ | alice discovers above palace | alice discovers above palace |
| 1135c3bb | ✓ | bird creates above castle | bird creates above castle |
| 1149ec8f | ✓ | mouse chases forest | mouse chases forest |
| 11538779 | ✓ | turtle watches the colorful story | turtle watches the colorful story |
| 115de3e2 | ✓ | the colorful princess discovers | the colorful princess discovers |
| 11b7435d | ✓ | the clever cat follows | the clever cat follows |
| 11bfb329 | ✓ | the magical alice discovers | the magical alice discovers |
| 11d16271 | ✓ | queen creates under school | queen creates under school |
| 11d6c32f | ✓ | student sees book | student sees book |
| 121ab697 | ✓ | king studies door | king studies door |
| 12470e5a | ✓ | wizard explores the bright secret | wizard explores the bright secret |
| 1271e669 | ✓ | the clever dragon creates | the clever dragon creates |