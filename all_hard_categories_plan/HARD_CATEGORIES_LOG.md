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
