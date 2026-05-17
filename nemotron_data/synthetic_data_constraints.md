# Synthetic Data Constraints — All Categories

**Date:** 2026-05-17  
**Source:** Full analysis of 9,500 problems across 9 categories  
**Solver interface:** `def solve(input_value: str) -> str`  
Takes one example's `input_value`, returns the `output_value`. Must be correct on all examples AND the question.

---

## Table of Contents
1. [bit_manipulation](#1-bit_manipulation) — 1,602 problems
2. [gravity](#2-gravity) — 1,597 problems
3. [unit_conversion](#3-unit_conversion) — 1,594 problems
4. [numeral](#4-numeral) — 1,576 problems
5. [cipher](#5-cipher) — 1,576 problems
6. [equation_numeric_deduce](#6-equation_numeric_deduce) — 596 problems
7. [equation_numeric_guess](#7-equation_numeric_guess) — 136 problems
8. [cryptarithm_deduce](#8-cryptarithm_deduce) — 659 problems
9. [cryptarithm_guess](#9-cryptarithm_guess) — 164 problems

---

## 1. bit_manipulation

### Problem structure
- **Input:** exactly 8 binary characters (`'0'`, `'1'` only) — no exceptions across all 15,224 pairs
- **Output:** exactly 8 binary characters — no exceptions
- **No duplicate inputs** within a single problem; 0 conflicts across all problems (fully deterministic)
- Every problem is a function `{0,1}^8 → {0,1}^8` with no noise

### Examples per problem
| Metric | Excluding question | Including question as extra example |
|---|---|---|
| Min | 7 | 8 |
| Max | 10 | 11 |
| Modal | 9 | 10 |

The question+answer pair is always a valid consistent example. Problems are over-determined relative to the 256-row truth table — only 8–11 rows are sampled.

### Underlying function
Each output bit is a deterministic Boolean function of 1–3 input bits (per-bit truth table):
- **2-variable truth table:** output_bit = f(input_bit_i, input_bit_j) — 16 possible Boolean functions
- **3-variable truth table:** output_bit = f(input_bit_i, input_bit_j, input_bit_k) — 256 possible Boolean functions
- Bit positions (i, j, k) chosen per output bit, per problem — independent across output bits
- **Minimum explanation per problem:** 8 × (bit positions + truth table index)

### Difficulty distribution
| Type | Count | % |
|---|---|---|
| Simple permutation / NOT (each out_bit depends on exactly 1 in_bit) | 95 | 5.9% |
| Rotation (cyclic shift of entire 8-bit string, k=1..7) | 86 | 5.4% |
| Complex multi-bit (2-var or 3-var truth table required) | 1,507 | 94.1% |
| XOR-with-constant (output = input XOR fixed_byte) | 0 | 0% |

### Hamming distance distribution (over all example pairs)
| HD | Count | % |
|---|---|---|
| 0 (identity-like) | 96 | 0.6% |
| 1 | 418 | 2.7% |
| 2 | 1,838 | 12.1% |
| 3 | 3,005 | 19.7% |
| **4 (modal)** | **4,418** | **29.0%** |
| 5 | 3,038 | 20.0% |
| 6 | 1,859 | 12.2% |
| 7 | 459 | 3.0% |
| 8 (full invert) | 93 | 0.6% |

Distribution ≈ Binomial(8, 0.5) — random Boolean functions naturally peak at 4. Hamming distance is per example pair and can vary across examples of the same problem (not fixed per problem).

### Independent vs oracle solvability
| Class | Count | Description |
|---|---|---|
| Independently solvable (2-var unanimous) | ~1,562 | All 2-var consistent rules agree on query row |
| Independently solvable (3-var pinned) | ~26 | 3-var rules pin the query row from training |
| **Oracle required** | **14** | Query row unobserved in training — oracle needed to disambiguate |

The 14 oracle-only problems are precisely those where the 3-var truth table row for the query input was not covered by any training example for at least one output bit. With 3-var tables (8 rows) and only 8–11 training examples, some rows are inevitably unobserved.

### Synthetic generation rules
1. Pick 8 output-bit functions: each is a random 2-var or 3-var truth table
2. Assign input bit positions (i,j) or (i,j,k) per output bit — positions can repeat across output bits
3. Sample 9–10 inputs ensuring the truth table rows relevant to the query are covered in training
4. The query input must have a unique correct output (all consistent truth tables agree)
5. **Difficulty targeting:**
   - Easy (~6%): use pure permutations/rotations
   - Medium (~40%): 2-var truth tables (AND, OR, XOR, NAND, etc.)
   - Hard (~54%): 3-var truth tables; some rows left unobserved
6. **Hamming distance balance:** target ~29% of problems at HD=4; avoid HD=0 (identity) and HD=8 (full invert)
7. To create oracle-required problems: use 3-var tables and leave the query row unsampled in training

---

## 2. gravity

### Problem structure
- **Input:** time `t` as a decimal string (1–2 decimal places, range **1.0 – 5.0**)
- **Output:** distance `d` as a decimal string (1–2 decimal places)
- **Examples per problem:** 4–6 (modal: 5)
- **One unique `g` per problem** (continuous float, not discretized)

### Formula
```
d = 0.5 * g * t²
output = str(round(d, 2))  # trailing zeros stripped (e.g. 9.60 → "9.6")
```

### Parameter ranges
| Parameter | Min | Max | Notes |
|---|---|---|---|
| `g` | ~4.91 | ~19.58 | Continuous float; NOT rounded to 2dp; stored exactly |
| `t` | 1.0 | 5.0 | Mostly 2dp (≈89%), some 1dp (≈10%) |
| `d` | ~2.6 | ~237.84 | Mostly 2dp (89%), some 1dp (10%) — trailing zero stripped |

### Synthetic generation rules
1. Draw `g` uniformly from [4.91, 19.58] as a precise float (NOT rounded)
2. Draw `t` values with 1–2 dp in [1.0, 5.0]; prefer distinct values per problem
3. Compute `d = round(0.5 * g * t², 2)` with standard floating-point rounding; strip trailing zeros
4. Generate 4–6 examples; vary `t` across the range
5. The solver for a given problem: `d = round(0.5 * g * t², 2)` where `g` is inferred from examples (use median of `2*d/t²` across all examples)

### Rounding note
The output rounding is NOT perfectly reproducible from rounded `g` values — the dataset stores `g` at full float precision. For synthetic data, always use the exact `g` chosen at generation time.

---

## 3. unit_conversion

### Problem structure
- **Input:** value `x` as a decimal string (1–2 decimal places, range **5.0 – 49.99**)
- **Output:** value `y` as a decimal string (always 2 decimal places)
- **Examples per problem:** 4–6 (modal: 5)
- **One unique conversion factor `k` per problem** (continuous float)

### Formula
```
y = k * x
output = str(round(y, 2))  # always 2dp; trailing zeros NOT stripped (always shown)
```

### Parameter ranges
| Parameter | Min | Max | Notes |
|---|---|---|---|
| `k` | ~0.502 | ~2.000 | Continuous float; NOT rounded; range covers common unit ratios |
| `x` | 5.0 | 49.99 | Mostly 2dp (≈91%), some 1dp (≈9%) |
| `y` | ~2.63 | ~98.57 | Always 2dp (trailing zeros kept, e.g. "3.00") |

### Key constraint
- **k range [0.5, 2.0]**: designed so that y stays within a reasonable range given x ∈ [5, 50]
- `k > 1.0` means y > x; `k < 1.0` means y < x; balanced: mean k ≈ 1.26

### Synthetic generation rules
1. Draw `k` uniformly from [0.50, 2.00] as a precise float
2. Draw `x` values with 1–2 dp in [5.0, 49.99]
3. Compute `y = round(k * x, 2)` — always show 2dp
4. Generate 4–6 examples
5. Solver: `k = median(y/x for each example)`, then `y = round(k * x, 2)`

---

## 4. numeral

### Problem structure
- **Input:** Arabic integer as string (no leading zeros, no decimal point)
- **Output:** Roman numeral string (uppercase letters only)
- **Examples per problem:** 4–6 (modal: 5)
- **Fully deterministic bijection** — no ambiguity

### Value ranges
| Range | # example pairs | Notes |
|---|---|---|
| 1–9 | 700 | ~9% of pairs |
| **10–99** | **7,033** | **~90% of pairs — dominant** |
| 100 | 65 | ~1%; exactly 100 only (no 101+) |

### Roman numeral constraints
- **Characters used:** `C`, `I`, `L`, `V`, `X` only — **no D, no M** (max is 100 = C)
- **Output length:** 1 (`I`) to 8 (`LXXXVIII` = 88) characters
- Standard subtractive notation: IX (9), XL (40), XC (90), etc.

### Synthetic generation rules
1. Sample integer uniformly from [1, 100] (heavily weight 10–99 to match distribution)
2. Convert via standard Roman numeral algorithm
3. Use **exactly** these subtractive pairs: IV, IX, XL, XC (no CD, CM — values won't reach them)
4. Solver: standard Arabic-to-Roman function

---

## 5. cipher

### Problem structure
- **Input:** cipher text — space-separated lowercase English words, all characters in `a-z`
- **Output:** plain text — space-separated lowercase English words, same word count
- **Examples per problem:** 3–5 (modal: 4–5)
- **Words per sentence:** 3–5 (modal: 4)

### Cipher structure
- **Bijective character substitution:** each letter `a-z` maps to exactly one other letter `a-z`
- One unique 26-letter permutation per problem
- Every cipher word has the same length as its plain word (same letter count)
- Spaces are preserved (not encoded)

### Vocabulary — exactly 77 words
```
above, alice, ancient, around, beyond, bird, book, bright, castle, cat, cave,
chases, clever, colorful, creates, crystal, curious, dark, discovers, door,
dragon, draws, dreams, explores, follows, forest, found, garden, golden, hatter,
hidden, imagines, in, inside, island, key, king, knight, library, magical, map,
message, mirror, mountain, mouse, mysterious, near, ocean, palace, potion,
princess, puzzle, queen, rabbit, reads, school, secret, sees, silver, story,
strange, student, studies, teacher, the, through, tower, treasure, turtle, under,
valley, village, watches, wise, wizard, wonderland, writes
```

### Word length distribution in vocabulary
| Length | Words |
|---|---|
| 2 | in |
| 3 | cat, key, map |
| 4 | bird, book, cave, dark, door, drew, king, near, sees, wise |
| 5 | above, alice, draws, found, queen, reads, story, tower, under |
| 6 | 28 words (most common length) |
| 7 | 15 words |
| 8 | 6 words |
| 9 | mysterious |
| 10 | wonderland, discovered... |

### Sentence structure patterns
- Almost always: `[article "the"] + NOUN + VERB + [LOCATION/ADJECTIVE + NOUN]`
- `the` appears in 96% of problems across at least one example
- Subject nouns: alice, bird, cat, dragon, hatter, king, knight, mouse, princess, queen, rabbit, student, teacher, turtle, wizard
- Verbs: chases, creates, discovers, draws, dreams, explores, follows, imagines, reads, sees, studies, watches, writes
- Locations/objects: above, around, beyond, castle, cave, door, forest, garden, island, library, mountain, ocean, palace, school, tower, valley, village, wonderland
- Adjectives: ancient, bright, clever, colorful, crystal, curious, dark, golden, hidden, magical, mysterious, secret, silver, strange, wise

### Synthetic generation rules
1. Draw a random bijection σ: {a..z} → {a..z}
2. Construct sentences from the 77-word vocabulary using natural grammar
3. Apply σ to each letter in the plain text (preserve spaces) to get cipher text
4. Generate 4–5 examples with 3–5 words each
5. Include at least one sentence with "the" (96% of problems do)
6. Solver: build character map from examples (cipher_char → plain_char), apply to query

---

## 6. equation_numeric_deduce

### Problem structure
- **Input format:** `LVopRV` — exactly 5 characters: 2-digit LV + 1-char operator + 2-digit RV
- **Output:** arithmetic result encoded per operator's transform (see below)
- **Examples per problem:** 4–6 (modal: 5)
- **Operators per problem:** 2–3 distinct operator chars in training (97.5% have 2+; median: 3)
- **Query operator:** one of the operators already seen in training examples

### Value ranges
| Field | Min | Max |
|---|---|---|
| LV | 01 | 99 (zero-padded 2 digits) |
| RV | 01 | 99 (zero-padded 2 digits) |
| result (integer) | -92 | 9,983 |

### Operator pool
All 26 printable special characters are used as cipher operators:
```
+ - * / $ " ` { ! % ^ ? < [ # ' } \ : ( > @ ) ] & |
```

### Arithmetic operations (per operator, per problem)
Each operator in a problem maps to one combination of:
- **Operation:** `add`, `sub`, `mul`, `floordiv`, `mod`, `abs_diff`, `concat`
- **Transform:** (rev_lv ∈ {T,F}) × (rev_rv ∈ {T,F}) × (rev_result ∈ {T,F}) = 8 combinations

Total space per operator: 7 ops × 8 transforms = 56 possible configs.

### Output encoding formats
| Format | Example | When used |
|---|---|---|
| **Plain integer** | `153` | result ≥ 0, rev_result=False |
| **Standard negative** | `-9` | result < 0, op=standard `-` char |
| **Op-prefix negative** | `{17` | result < 0, op-char used as sign prefix, abs(result) shown |
| **Rev-suffix** | `14(` | rev_result=True; output = `str(rev(result)) + op_char` |

- Plain integer: ~88% of outputs
- Signed (negative or op-prefix): ~11.6%
- Rev-suffix: ~2.3%

### Synthetic generation rules
1. Choose 2–3 operator chars for the problem
2. Assign each a random (operation, transform) combination
3. Generate LV, RV ∈ [01, 99]; compute result using the assigned (transform, operation)
4. Format output according to rev_result flag and sign of result
5. Query uses one of the assigned operators with new LV, RV values
6. Solver: infer (operation, transform) for each operator from examples, apply to query

---

## 7. equation_numeric_guess

### Problem structure
- Identical to `equation_numeric_deduce` in input format, value ranges, operator pool, and output encoding
- **Key difference:** query operator is ALWAYS different from training operators (introduces a new cipher char)
- **Always 2–3 operators in training** (100% have multi-op examples)
- **Examples per problem:** 4–6 (modal: 5)

### Generation difference from deduce
1. Choose 3–4 operators total (2–3 for training, 1 new for query)
2. All operators get assigned (operation, transform) configs
3. Training examples use only the training operators; query uses the new one
4. Solver must: (1) learn the operation→cipher_char mapping from training, (2) apply the new query op by recognizing its operation from context or deduction

---

## 8. cryptarithm_deduce

### Problem structure
- **Input format:** `LVopRV` — exactly 5 cipher characters: 2-char LV + 1-char op + 2-char RV
- **Output format:** 1–4 cipher characters (the arithmetic result, cipher-encoded)
- **Examples per problem:** 4–6 (modal: 5)
- **Cipher symbols per problem:** 6–11 unique symbols (modal: 10)
- **Operators in training:** 2–3 (modal: 3; 97% have 2+)

### Cipher alphabet
All 26 symbols used: `! " # $ % & ' ( ) * + - / : < > ? @ [ \ ] ^ ` { | }`

These are the printable special characters (ASCII 33–126 range subset, excluding letters/digits/space).

### Cipher→digit mapping
- **Bijective:** each cipher symbol maps to a unique digit 0–9
- Only 10 of the 26 symbols appear per problem (the ones used in LV/RV/result)
- 6–11 symbols used per problem; modal ~10 (because 2-digit LV + 1-char op + 2-digit RV uses 5 unique chars, and 1–4 char results add more)

### Arithmetic structure per operator
Same as equation_numeric:
- Each operator char in the problem encodes one (operation, transform) configuration
- **Operations:** add, sub, abs_diff, mul, floordiv, mod, concat, dsum_add, dsum_mul
- **Transforms:** (rev_lv, rev_rv, rev_result) ∈ {T,F}^3

### Output encoding
- ALL output characters are cipher symbols (the result integer is bijectively mapped to cipher chars)
- Negative results: prefixed with the operator's cipher char (or standard `-` cipher char) as sign indicator
- Result length: 1 cipher char (≤9) to 4 cipher chars (≤9999)

### Result length distribution
| Length | # occurrences | % |
|---|---|---|
| 1 | 163 | ~4.9% |
| 2 | 941 | ~28.1% |
| 3 | 1,108 | ~33.0% |
| **4** | **1,141** | **~34.0%** |

### Synthetic generation rules
1. Draw 10 unique cipher symbols; assign 1 as operator, 2 pairs for LV/RV digits, rest for results
2. Assign (operation, transform) per operator
3. Generate examples: random 2-digit LV, RV (as integers 0–99); encode as 2-char cipher strings
4. Compute result; encode result integer as 1–4 cipher chars
5. Query uses one of the known operators with new LV/RV
6. Solver: find bijective mapping from training, apply to decode query inputs, compute, encode output

---

## 9. cryptarithm_guess

### Problem structure
- Identical to `cryptarithm_deduce` in format, ranges, cipher alphabet
- **Key difference:** query operator is NEW (not seen in training); query must be solved using oracle or prior knowledge
- **Cipher symbols per problem:** 7–11 (slightly more than deduce due to new query op symbol)
- **Operators in training:** 2–3 (modal: 3; all 100% have 2+ operators in training)
- **Examples per problem:** 4–6 (modal: 5)

### Generation difference from deduce
1. Assign (operation, transform) to training operators AND the new query operator
2. Training examples never use the query operator
3. The solver must identify the query operator's mapping without having seen it in training

---

## Cross-Category Summary

| Category | n | Input format | Output format | Unique k/g per problem | Examples |
|---|---|---|---|---|---|
| bit_manipulation | 1,602 | 8-bit binary | 8-bit binary | No (function, not constant) | 8–11 |
| gravity | 1,597 | float (t) | float (d) | Yes (g) | 4–6 |
| unit_conversion | 1,594 | float (x) | float (y) | Yes (k) | 4–6 |
| numeral | 1,576 | integer 1–100 | Roman numeral | No (deterministic) | 4–6 |
| cipher | 1,576 | cipher words | plain words | Yes (permutation) | 3–5 |
| eq_num_deduce | 596 | NNopNN | integer variants | Yes (op configs) | 4–6 |
| eq_num_guess | 136 | NNopNN | integer variants | Yes (op configs) | 4–6 |
| crypto_deduce | 659 | cipher arith | cipher result | Yes (mapping + op configs) | 4–6 |
| crypto_guess | 164 | cipher arith | cipher result | Yes (mapping + op configs) | 4–6 |

### Common generation patterns across categories
- **4–6 examples per problem** is the norm for all non-bit categories (bit: 8–11)
- **One hidden parameter per problem** (g, k, cipher permutation, or op assignment) — the "rule" to learn
- **Query uses the same format as examples** — no format shift between examples and test case
- **Solvers are pure functions** of a single input string with no external state

---

## Appendix: Output Format Edge Cases

### Trailing-zero stripping (gravity)
- `d = 9.60` → output `"9.6"` (trailing zero removed)
- `d = 60.00` → output `"60.0"` (one decimal kept) or `"60"` — check dataset

### Zero-padding (equation_numeric)
- LV and RV are always 2 digits: `01`, `09`, etc.
- Results are NOT zero-padded: `01?` means result=1, padded to 2 digits + op char

### equation_numeric result formats at a glance
```
op = '+', transform = (rev_lv=T, rev_rv=T, rev_result=T)
  LV=43, RV=09  → lv'=34, rv'=90, 34+90=124, rev(124)=421  → output: "421"
  (plain: 421 → no suffix since result is 3 digits, not 2)

op = '{', transform = (rev_lv=F, rev_rv=F, rev_result=F, op=sub)
  LV=37, RV=54  → 37-54=-17, result < 0 → output: "{17"  (op-prefix format)

op = '(', transform = (rev_lv=T, rev_rv=T, rev_result=T, op=sub)
  LV=96, RV=82  → lv'=69, rv'=28, 69-28=41, rev(41)=14 → output: "14("  (rev-suffix format)
```
