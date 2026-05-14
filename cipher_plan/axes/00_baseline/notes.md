# Axis 0 baseline notes

## Demo count distribution — wider than spec assumed

The spec assumed "~5 demos for the vast majority" of cipher problems.
Actual distribution from `data_profile.md`:

- 3 demos: 516  (32.7%)
- 4 demos: 544  (34.5%)
- 5 demos: 516  (32.7%)

All three values are essentially equally common. There is no majority at 5.

**Impact on Axis 3 generator (`demo_count` parameter):**
The synthetic data generator must sample `demo_count` uniformly from {3, 4, 5}
rather than fixing it at 5. Fixing at 5 would over-represent the 5-demo format
and under-represent 3- and 4-demo problems, which make up ~67% of the real data.

## Other observations

- Total cipher problems: 1576 (matches spec expectation).
- Parse failures: 0 — every problem has demos and a query.
- Query length is tight: p90 = 5 words / 32 chars. Max is only 5 words.
  This confirms queries are short fixed-length phrases.
- Plaintext vocab: only 77 unique words, all Wonderland-themed
  (alice, queen, rabbit, hatter, knight, turtle, dragon, cat, mouse, king, …).
  The generator should draw from this 77-word vocab rather than a generic
  English word list to stay in-distribution.
- Answer length mirrors query length (same p10/p50/p90: 3/4/5 words), confirming
  the cipher is a word-level substitution (1-to-1 word mapping, no length change).
