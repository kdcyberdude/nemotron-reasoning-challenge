# Cipher failure taxonomy — synthesis

**Sources**:
- 4B baseline on `held_out_real.csv` (198 problems, 10 correct → **5.05% accuracy**, Wilson 95% CI [2.77%, 9.05%])
- Auto-classification on 188 failures in [failure_taxonomy_4b.md](failure_taxonomy_4b.md)
- Manual inspection of 5 representative failures (notes below)

## Headline finding

The 4B base scores **5.05%** on real cipher problems. Massive headroom — almost any working SFT recipe should yield a large absolute improvement.

## Auto-classifier distribution

| Category | Count | Pct |
|---|---|---|
| c — length/word-count mismatch | 175 | 93.1% |
| a — wrong σ but consistent | 7 | 3.7% |
| b — inconsistent σ within query | 4 | 2.1% |
| d — no `\boxed{}` / no quoted fallback | 2 | 1.1% |

## Real root cause (from manual inspection)

The "length mismatch" label is technically correct but does **not** describe what's actually happening. Looking at the actual generations, the model exhibits three distinct failure spirals:

### Spiral 1 — Repetition loop on a wrong hypothesis

Example (id `028fed0d`, answer `cat draws inside castle`):

> "... No. plain b appears in 'wizard'? No. plain b appears in 'wizard'? No. plain b appears in 'wizard'? No. plain b appears in 'wizard'? No. plain b appears in 'wizard'? No..." (repeating)
>
> Final extracted: `wizard`

The model latches onto an incorrect hypothesis (some letter must map to 'b'), can't disprove it, and falls into a self-loop. The token budget (max_tokens=7680) drains and the model emits a single-word partial guess.

### Spiral 2 — Hypothesis-flip thrashing

Example (id `017a161b`, answer `rabbit creates in ocean`):

> "... mapping is not consistent: n maps to o in first n of 'follows', and to e in second n of 'follows'. That suggests mapping is not one-to-one; maybe it's a shift per position? Or maybe the cipher is not substitution but something else like reversing each word? Let's test..."
>
> Final extracted: `follows`

The model correctly identifies an inconsistency in its own intermediate work, then **abandons the substitution hypothesis entirely** and flails through other hypotheses (Caesar shift, word reversal, etc.). Never converges.

### Spiral 3 — Pure placeholder spam

Example (id `03deaa1c`, answer `the silver mouse imagines`):

> "... ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ?..." (continues)
>
> Final extracted: `kly rbyjyqry`

The model gives up entirely and emits placeholder spam until token limit, then a random short string.

### Common thread

In all three spirals the model:

1. **Knows** it's a substitution cipher (often explicitly says so)
2. **Lacks a disciplined step-by-step procedure** to execute the inference
3. **Discovers an apparent inconsistency in its own work** (because it lost track of intermediate state — tokenization makes letter-tracking error-prone)
4. **Flips hypotheses or loops** instead of correcting the bookkeeping
5. **Burns the token budget** and emits a truncated single-word answer

The auto-classifier sees only the truncated answer, hence `c` (length mismatch) dominates.

## Implications for axis prioritization

| Axis | Targets which spiral? | Priority |
|---|---|---|
| **1 — CoT structure (mapping-first, hypothesize-verify)** | Spirals 1, 2 — a structured procedure prevents the loops and ensures completion in fewer tokens. | **P0 — must do first** |
| **2 — Tokenization (in-CoT space-out)** | Root cause of "I lost track of letters" — fixes the inconsistency the model fabricates from BPE blindness. | **P1 — high** |
| **6 — Internal verification (decrypt then re-encrypt)** | Spiral 2 — re-encryption catches the false inconsistency before the model abandons σ. | **P1 — high** |
| **7 — Teacher distillation** | All — provides correct example traces with disciplined procedure for SFT corpora. | **P0 — unblocks 1, 4, 6** |
| **5 — RL GRPO** | All — exact-match reward + format reward should push out the spiral-2 abandonment. | **P2 — after SFT baseline** |
| **3 — Synthetic data** | All — needed for SFT corpora at scale. | **P0 — already partly built** |

## What the model NEEDS to learn

Concretely, a successful CoT trace should:

1. **Enumerate the alphabet** present in the demos (≤ 26 letters).
2. **Build σ** from demos: for each demo (ct, pt), align character-by-character (same length), record mapping cipher_char → plain_char.
3. **Detect and resolve conflicts** (a cipher char mapping to two different plain chars) — if conflict, **assume the demo example is misaligned and retry** rather than abandon substitution.
4. **Verify σ is consistent** across all demos by re-encrypting each plaintext.
5. **Apply σ⁻¹ to the query** character-by-character, preserving spaces.
6. **Emit final plaintext** in `\boxed{...}` only after verification passes.

This is a 6-step procedure that fits in ~500–1500 tokens, well within budget. The 4B model has the capability to follow it once SFT'd on traces that demonstrate it consistently.

## Decision

**Next step**: kick off Axis 7 (teacher distillation) using a strong reasoning model (Claude Opus 4.7 or DeepSeek-R1) to produce ~3000 cipher CoT traces following the 6-step procedure above. Then SFT 4B on those traces as Axis 1's first variant (`1a_mapping_first`).

This decision is locked once synthetic_eval also completes and confirms the failure mode generalizes beyond the real distribution (i.e., not specific to Wonderland surface form).
