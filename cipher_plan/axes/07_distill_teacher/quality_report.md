# Teacher distillation — smoke test quality report

- Source problems: cipher_plan/axes/07_distill_teacher/smoke_problems.jsonl
- Source traces: cipher_plan/axes/07_distill_teacher/traces_raw/
- Output corpus: cipher_plan/data/corpora/teacher_traces_smoke.jsonl

## Overall

- Total problems: 20
- Correct (boxed answer matches ground truth): 20/20 = 100.0%
- Mean trace length: 2478 chars

## Per-bin breakdown

| bin | total | correct | pct | avg chars |
|---|---|---|---|---|
| bin1 | 4 | 4 | 100.0% | 3313 |
| bin2 | 4 | 4 | 100.0% | 2844 |
| bin3 | 4 | 4 | 100.0% | 2551 |
| bin4 | 4 | 4 | 100.0% | 1722 |
| bin5 | 4 | 4 | 100.0% | 1958 |

## Per-problem summary

| id | bin | correct | answer | extracted |
|---|---|---|---|---|
| dst_0000_bin1 | bin1 | ✓ | dragon mirror | dragon mirror |
| dst_0001_bin1 | bin1 | ✓ | the wise | the wise |
| dst_0002_bin1 | bin1 | ✓ | chases dragon | chases dragon |
| dst_0003_bin1 | bin1 | ✓ | bird near | bird near |
| dst_0004_bin2 | bin2 | ✓ | student princess reads | student princess reads |
| dst_0005_bin2 | bin2 | ✓ | hidden turtle queen | hidden turtle queen |
| dst_0006_bin2 | bin2 | ✓ | sees mouse imagines | sees mouse imagines |
| dst_0007_bin2 | bin2 | ✓ | writes cat near | writes cat near |
| dst_0008_bin3 | bin3 | ✓ | book old dragon knight mirror | book old dragon knight mirror |
| dst_0009_bin3 | bin3 | ✓ | student door across mouse dragon | student door across mouse dragon |
| dst_0010_bin3 | bin3 | ✓ | key turtle remembers student dreams | key turtle remembers student dreams |
| dst_0011_bin3 | bin3 | ✓ | wise hatter turtle valley mysterious | wise hatter turtle valley mysterious |
| dst_0012_bin4 | bin4 | ✓ | draws into tea | draws into tea |
| dst_0013_bin4 | bin4 | ✓ | reads bird valley | reads bird valley |
| dst_0014_bin4 | bin4 | ✓ | valley draws into | valley draws into |
| dst_0015_bin4 | bin4 | ✓ | rose key reads | rose key reads |
| dst_0016_bin5 | bin5 | ✓ | wizard writes creates memory inside | wizard writes creates memory inside |
| dst_0017_bin5 | bin5 | ✓ | moon chases wind wish gift | moon chases wind wish gift |
| dst_0018_bin5 | bin5 | ✓ | remembers wind magical dream feather | remembers wind magical dream feather |
| dst_0019_bin5 | bin5 | ✓ | candle young finds writes forgets | candle young finds writes forgets |

## Interpretation

At 20/20 = 100% correctness from Sonnet sub-agents on a mixed-difficulty sample, the teacher
pipeline produces high-quality SFT traces. Each trace follows the 6-step procedure: alphabet
enumeration → σ construction by character alignment → conflict resolution → forward verification
→ inverse application to query → boxed answer.

## Recommendation for scale-up

Sonnet is reliable across all 5 difficulty bins. Scale-up options:

- **Conservative (100 problems)**: ~5 minutes of dispatching, ~20-40 min wall via parallelism.
- **Moderate (500 problems)**: ~25 minutes of dispatching, ~3-4 hours wall. Suitable for a
  serious first SFT corpus.
- **Aggressive (1000+ problems)**: requires more sustained dispatching, likely overnight.

Per the research doc, ~5k–10k high-quality traces was sufficient for cipher SFT on 32B models.
Given our 4B target and the strong pass rate, **500–1000 traces is a reasonable first target**.