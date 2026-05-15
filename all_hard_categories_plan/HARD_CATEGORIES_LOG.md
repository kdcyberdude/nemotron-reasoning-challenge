# All-Hard-Categories Uplift — Experiments Log

Append-only. One entry per experiment.

Format: `## EXP-<axis>-<variant> — <one-line title> — <UTC timestamp>`

Entry template:

```markdown
## EXP-A1-50_50 — A1 data ratio 50% real / 50% synth — 2026-05-16T12:34:56Z

- **Hypothesis**: Real puzzles from train.csv help more than synth alone but not 100% real.
- **Job**: JOB-AHC-007 (approved 2026-05-16, ran on 5090:0, wall 3h12m)
- **Adapter**: all_hard_categories_plan/runs/A1_50_50/adapter/
- **Eval**: all_hard_categories_plan/runs/A1_50_50/eval.json
- **Result**: cipher +6.2% / bit_manip +4.8% / eq_num_d +5.1% / eq_num_g +3.4% / crypta_d +5.5% / crypta_g +2.9% — avg +4.65%
- **Gate**: ❌ FAIL synth (+5.1% real avg, +4.65% on weakest synth bin)
- **Decision**: Try A1_70_30 with skewed real-heavy mix; do not promote this variant.
- **Followups**: queue JOB-AHC-008 for A1_70_30
```

---

## EXP-F6-baseline_4b — Nemotron-3-Nano-4B no-LoRA baseline on real + synth holdouts — 2026-05-15T00:22:00Z

- **Hypothesis**: Establishes the AHC accuracy anchor for every Group A-D axis. No training; pure measurement.
- **Job**: JOB-AHC-001 (approved 2026-05-15, ran on 4090:3 with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3`, wall = 918s real + 363s synth = ~21m total). Initial launch picked the wrong physical GPU because vLLM uses `FASTEST_FIRST` ordering by default — fix: set `CUDA_DEVICE_ORDER=PCI_BUS_ID` before `CUDA_VISIBLE_DEVICES`.
- **Engine**: vLLM 0.20.2, model `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, greedy decode, `enable_thinking=True`, `\boxed{}` answer extraction.
- **Eval real**: `all_hard_categories_plan/runs/baseline_4b/eval_real.json` (864 prompts, one per hard category aggregated)
- **Eval synth**: `all_hard_categories_plan/runs/baseline_4b/eval_synth.json` (300 prompts, 50/category)

### Real holdout — overall 6.83% (59/864), Wilson 95% [5.33, 8.71]

| Category | Correct | Total | Accuracy | Wilson 95% |
|---|---:|---:|---:|---|
| cipher | 0 | 200 | **0.00%** | [0.00, 1.88] |
| bit_manipulation | 16 | 200 | 8.00% | [4.98, 12.60] |
| equation_numeric_deduce | 39 | 178 | 21.91% | [16.46, 28.54] |
| equation_numeric_guess | 3 | 40 | 7.50% | [2.58, 19.86] |
| cryptarithm_deduce | 1 | 197 | **0.51%** | [0.09, 2.82] |
| cryptarithm_guess | 0 | 49 | **0.00%** | [0.00, 7.27] |

### Synth holdout — overall 20.67% (62/300), Wilson 95% [16.47, 25.61]

| Category | Correct | Total | Accuracy | Wilson 95% | Real-vs-Synth gap |
|---|---:|---:|---:|---|---|
| cipher | 1 | 50 | 2.00% | [0.35, 10.50] | +2.00pp (both ~zero) |
| bit_manipulation | 15 | 50 | 30.00% | [19.10, 43.75] | **+22.00pp** (synth easier) |
| equation_numeric_deduce | 24 | 50 | 48.00% | [34.80, 61.49] | **+26.09pp** (synth easier) |
| equation_numeric_guess | 3 | 50 | 6.00% | [2.06, 16.22] | -1.50pp (essentially same) |
| cryptarithm_deduce | 12 | 50 | 24.00% | [14.30, 37.41] | **+23.49pp** (synth easier) |
| cryptarithm_guess | 7 | 50 | 14.00% | [6.95, 26.19] | +14.00pp |

### Findings

1. **Cipher is completely broken on real puzzles** (0/200). The 4B base model decodes ZERO real cipher problems. This is the highest-priority lift opportunity — even a small absolute lift moves the needle most.
2. **Cryptarithm is essentially zero on real** (0.51% deduce, 0.00% guess). Same priority as cipher.
3. **Synth-vs-real gap is +22 to +26pp on three categories** (bit_manip, eq_num_d, crypta_d). Our generators are far easier than real puzzles. Risk: axes that train on synth-only and clear the synth gate may not transfer to real. Mitigation: A1 (data-ratio axis) becomes critical; also re-examine generator difficulty distributions.
4. **The two `_guess` variants stand out as different failure modes**: they get a small but non-zero accuracy on both real and synth, and the real-vs-synth gap is small. The default abs-diff fallback is at least sometimes right by chance.
5. **Equation_numeric_deduce is the strongest real category** (21.91%) — likely because some example operators (like `+`, `-`) align with conventional arithmetic the base model already knows.

### Implications for axis design

- **Cipher (0% real)**: needs the most aggressive intervention. Likely candidates: structured CoT template (axis C3), tokenization handling, character-level decoding traces.
- **Cryptarithm (~0% real)**: same — needs structured trace template + bijection inference scaffolding.
- **Synth gap**: A1 (real-data inclusion) and a generator-difficulty rebalance need to land BEFORE Group B/C axes; otherwise we'll be optimising for synth and missing real.
- **Promotion gate is +5pp on each**: means cipher needs to clear ≥5% on real (doable from 0%) and ≥5% on synth (needs +3pp). Cryptarithm similar. The hardest categories have the most room.
- **Easy-anchor mix (axis A4)**: not measured here — I should add a "no regression" cell on the easy categories (gravity / numeral / unit_conversion) to the baseline, OR accept it as a per-axis check.

### Decision

- ✅ Baseline accepted as the anchor for Group A-C axes.
- 🔄 Next: write the Group A-C axis plan (and possibly insert a generator-difficulty rebalance task before A axes).
- ⚠ Open item: the synth gap is large enough that a synth-only axis might over-fit. Recommend the FIRST Group A axis to run is A1 (real-data inclusion ratio) so we can measure transfer before committing more compute to synth-only axes.

---
