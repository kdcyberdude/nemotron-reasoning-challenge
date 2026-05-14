# Axis 0 — Tokenizer Probe: BPE Merge Behavior on Cipher Inputs

## Setup

- Tokenizer: `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`
- Tokenizer class: `TokenizersBackend` (Hugging Face tokenizers library)
- Vocab size: 131,072
- Model max length: 262,144
- Probe script: `cipher_plan/scripts/probe_tokenizer.py`
- Data: 10 random prompts from `cipher_plan/eval/held_out_real.csv`

The tokenizer was downloaded via `AutoTokenizer.from_pretrained(..., trust_remote_code=True)`.
The download fetches only the tokenizer files (~17.1 MB `tokenizer.json`), not model weights.

## Aggregate statistics (n=10 samples)

| Metric | Value |
|---|---|
| Mean total tokens / full prompt | 108.4 |
| Mean tokens / query ciphertext (as-is) | 11.7 |
| Mean tokens / query ciphertext (space-separated) | 23.7 |
| Space-separation token multiplier | **2.03x** |
| Mean tokens / demo ciphertext | 12.8 |

## BPE merge-length distribution

Measured over all cipher strings (query + demo ciphertexts) in the 10 samples.

| Token spans (chars) | Count | Fraction |
|---|---|---|
| 1-char tokens | 238 | 40.2% |
| 2-char tokens | 294 | 49.7% |
| 3+-char tokens | 60 | 10.1% |
| **Total** | **592** | **100%** |

## Detailed first-sample inspection

Query ciphertext: `pbvgltb qinnikp owzpbhn`

Tokens (as-is, 12 tokens):
```
['pb', 'vg', 'lt', 'b', 'Ġq', 'inn', 'ik', 'p', 'Ġow', 'z', 'pb', 'hn']
```

Tokens (space-separated, 23 tokens):
```
['p', 'Ġb', 'Ġv', 'Ġg', 'Ġl', 'Ġt', 'Ġb', 'ĠĠ',
 'Ġq', 'Ġi', 'Ġn', 'Ġn', 'Ġi', 'Ġk', 'Ġp', 'ĠĠ',
 'Ġo', 'Ġw', 'Ġz', 'Ġp', 'Ġb', 'Ġh', 'Ġn']
```

Demo ciphertexts and their token sequences:
```
'bcl onljlw bvwbnl xdhrxtlp'  ->  ['b','cl','Ġon','lj','l','w','Ġb','vw','bn','l','Ġx','d','hr','xt','lp']
'gwhrit khboclp xt qiwlpb'    ->  ['g','wh','rit','Ġkh','b','ocl','p','Ġ','xt','Ġqi','w','lp','b']
'ohb xdhrxtlp bcl onljlw ohpbnl' -> ['oh','b','Ġx','d','hr','xt','lp','Ġb','cl','Ġon','lj','l','w','Ġoh','p','bn','l']
'mxtr gwlhdp dxwwiw'           ->  ['mx','tr','Ġgw','l','hd','p','Ġdx','ww','iw']
```

Earlier quick test for reference — `'trb wzrswvog hffk'` (9 tokens):
```
['tr', 'b', 'Ġwz', 'rs', 'w', 'vog', 'Ġh', 'ff', 'k']
```

## Key observations

**1. The tokenizer is a standard BPE tokenizer (not SentencePiece).**
It uses `tokenizer.json` (HF fast-tokenizer format backed by the `tokenizers`
library). Byte-level fallback is available through the `<unk>` token (id=0),
but in practice the tokenizer handles all lowercase ASCII without hitting
unknown tokens — cipher characters never fall through to byte fallback.

**2. The dominant merge is 2-char (49.7%), with 40.2% single-char.**
Common 2-char BPE merges observed: `pb`, `vg`, `lt`, `cl`, `lj`, `vw`, `bn`,
`hr`, `xt`, `wh`, `lp`, `hn`, `qi`, `oh`, `mx`, `tr`, `gw`, `hd`, `dx`, `ww`,
`ff`, `rs`. These are random-looking lowercase bigrams that happened to appear
frequently in the BPE training corpus (likely from code, URLs, abbreviations).

**3. 3+-char merges are real but uncommon (10.1%).**
Examples: `inn`, `rit`, `ocl`, `vog`. These are 3-char sequences. No 4+ char
merges were observed in this sample.

**4. Cipher characters are NOT isolated to single tokens.**
~60% of cipher characters are merged with at least one neighbor (2-char or
3-char tokens). This is the core problem for Axis 2: the model's internal
representation of a cipher word like `wzrswvog` is NOT character-level —
it's a mixture of bigrams and isolated chars (`Ġwz`, `rs`, `w`, `vog`).

**5. Space-separation costs exactly 2.03x tokens.**
Each character becomes its own token (plus a `Ġ` prefix marker). This is
essentially the worst-case bound for token expansion.

## Recommendation for Axis 2

**Priority: MEDIUM-HIGH** (but not blocking — do after Axis 1 CoT structure)

### Why it matters

With ~60% of cipher characters merged across token boundaries, the model
must learn to "undo" BPE merges when doing character-level cipher decoding.
For simple Caesar-style shifts this can be learned implicitly. For more
complex character-level substitutions (where patterns span characters), the
merged representation makes reasoning harder.

### Concrete evidence

Query `pbvgltb` → tokens `['pb', 'vg', 'lt', 'b']`. The model sees 4 units,
not 7 characters. If the cipher rule operates on individual characters, the
model must first "see through" the merge `pb → p+b` before applying the rule.
The probe shows this merger is consistent: `pb` always merges the same way
(it's a BPE merge rule, not context-dependent), so the model can learn the
mapping. But CoT prompting that explicitly lists characters one-by-one would
help bridge this gap.

### Recommended Axis 2 intervention

**Char-space format:** insert a space between every cipher character in the
prompt (not the answer). E.g., `t r b  w z r s w v o g  h f f k` instead of
`trb wzrswvog hffk`. This costs 2.03x tokens per cipher field:

- Mean query cipher tokens: 11.7 → ~23.7 (cost: +12 tokens per prompt)
- Mean demo cipher tokens: 12.8 → ~26 each; with 4 demos: +52 tokens
- Full prompt: 108 → ~170 tokens
- At MAX_SEQ=16000, this adds no meaningful context pressure.

**Byte fallback path:** not needed. All cipher chars tokenize cleanly; no
unknown-token issues exist.

**Alternative:** instruct the model in the system prompt to "treat each
letter independently" without changing the input format. Cheaper but
less direct.

### When to implement

Test Axis 1 (CoT structure) first at baseline tokenization. If per-character
reasoning still fails on the 4B proxy, add Axis 2 char-space format and
compare. The 2x token cost is affordable, but adding it complicates the
data generator and SFT format without a clear baseline measurement first.

## Reproducibility

```bash
# From repo root on a machine with network access:
uv run python cipher_plan/scripts/probe_tokenizer.py
# Results also saved to: cipher_plan/scripts/probe_tokenizer_results.json
```
