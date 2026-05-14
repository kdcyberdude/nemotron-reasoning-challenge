# Axis 7 — Teacher distillation (per-axis plan)

> Per-axis plan for Axis 7 of the cipher initiative.
> Spec: [docs/superpowers/specs/2026-05-15-cipher-axes-plan-design.md](../../../docs/superpowers/specs/2026-05-15-cipher-axes-plan-design.md)
> Foundation plan: [docs/superpowers/plans/2026-05-15-cipher-foundation-axis0.md](../../../docs/superpowers/plans/2026-05-15-cipher-foundation-axis0.md)
> Status: **pending API budget approval**

## Why this is the next axis

From the [failure taxonomy](../00_baseline/failure_taxonomy.md): the 4B model knows cipher problems exist but **collapses into repetition loops or hypothesis-flip thrashing** because it has no disciplined procedure to follow. The only way to teach a disciplined procedure is to SFT on traces that demonstrate it.

Axis 7 produces those traces. It **unblocks Axes 1, 4, 6** (all SFT-based axes). Without good teacher traces, every downstream SFT axis is starved.

## Hypothesis

A 4B model SFT'd on ~3,000 correct teacher CoT traces (following the 6-step procedure documented in the failure taxonomy) will solve cipher with ≥ 5× the base accuracy, i.e., **≥ 25%** on `held_out_real` (vs 5.05% base). This is conservative — likely outcome is 40–70%.

## Teacher choice

| Teacher | Why | Cost (5k traces, ~1500 out tok ea) | Quality risk |
|---|---|---|---|
| **Claude Sonnet 4.6** | Strong reasoning, very low cost, easy API | ~**$115** | Low — handles substitution ciphers correctly |
| Claude Opus 4.7 | Strongest reasoning available | ~**$580** | None — overkill for this task |
| Claude Haiku 4.5 | Cheapest | ~**$30** | Higher — may struggle on long ciphertext / few demos |
| DeepSeek-R1 (open API) | Open weights, strong on reasoning | Similar to Sonnet via API | Same as Sonnet |
| Local 30B Nemotron | Free | ~28 h wall time on home rig | High — base model itself scores poorly on cipher |
| Self-distillation (4B teacher) | Free | Instant | Useless — 4B scores 5% |

**Recommendation**: start with **Claude Sonnet 4.6** at ~$115 for 5k traces. If quality is high after spot-checking ~100 traces, scale to full corpus. If quality is mixed, escalate to Opus.

## Pipeline

```
┌─────────────────────────┐
│ 1. Generate 5000        │   cipher_plan/data/generator.py
│    synthetic problems   │   (already exists; bin1..5 stratification)
└─────────┬───────────────┘
          ▼
┌─────────────────────────┐
│ 2. Render teacher prompt│   each problem → user message with explicit
│    with 6-step recipe   │   step-by-step instructions
└─────────┬───────────────┘
          ▼
┌─────────────────────────┐
│ 3. Call API (async,     │   target throughput: 5–10 req/s
│    rate-limited, retry) │
└─────────┬───────────────┘
          ▼
┌─────────────────────────┐
│ 4. Filter to correct    │   apply verifier.py: keep only traces where
│    answer (rejection    │   the boxed answer == ground truth
│    sampling)            │
└─────────┬───────────────┘
          ▼
┌─────────────────────────┐
│ 5. Save as JSONL        │   {prompt, teacher_cot, answer} — ready for
│                         │   SFT corpus
└─────────────────────────┘
```

## Expected yield

A strong teacher should get 60–90% correct on cipher problems (humans get 95%+). With 5000 generated problems and 70% correctness, we get ~3500 correct traces. If we want exactly 3000 we generate 5000 / 0.7 ≈ 7150, but 5000 → ~3500 is plenty for a first SFT.

## Tasks

### Task A — Write the teacher prompt template

**File**: `cipher_plan/axes/07_distill_teacher/teacher_prompt.txt`

Contains the **system + user template** that gives the teacher the 6-step recipe:

1. Enumerate the alphabet present in the demos
2. Build σ from demos, character-by-character
3. Detect and resolve conflicts (don't abandon σ)
4. Verify σ is consistent across all demos
5. Apply σ⁻¹ to the query
6. Emit `\boxed{plaintext}`

This is a fixed template; one teacher per axis variant could vary the prompt to change CoT structure (Axis 1 variants).

### Task B — Write the distillation script

**File**: `cipher_plan/axes/07_distill_teacher/distill.py`

CLI:
```bash
uv run python cipher_plan/axes/07_distill_teacher/distill.py \
  --teacher claude-sonnet-4-6 \
  --n 5000 \
  --output cipher_plan/data/corpora/teacher_sonnet46_5k.jsonl \
  --concurrency 8
```

Per-call: generate (problem) → render template → API call (with retry) → parse `\boxed{}` → verify → write {prompt, full_response, answer, correct} as JSONL line.

### Task C — Verify on small sample (sanity check)

Run with `--n 50` first to spot-check trace quality before launching the full 5000.

### Task D — Launch full distillation

Estimated wall: 5000 problems / 8 concurrency / ~3 sec per call = **~30 min**.

### Task E — Quality report

Compute and write `cipher_plan/axes/07_distill_teacher/quality_report.md`:
- Pass rate (% correct answers)
- Avg trace length (tokens)
- Histogram: by difficulty bin
- 10 sampled correct traces, 5 sampled wrong traces — manually inspect format

## Resource ask

This is the first non-GPU resource ask: **API budget**.

| Item | Estimate |
|---|---|
| Sonnet 4.6 input | ~1M tokens × $3/M = $3 |
| Sonnet 4.6 output | ~7.5M tokens × $15/M = $112 |
| Total | **~$115** |

If the small sample (50 problems, ~$1.20) shows >60% correctness with clean step-by-step traces, expand to full 5000. Otherwise iterate on the prompt and stay small.

## Success criterion

- ≥ 3000 correct traces in JSONL ready for Axis 1 SFT
- Quality report: ≥ 60% pass rate, avg trace length 800–2500 tokens, no spiral-style failures in the kept traces
- Cost stays under $150 total

## Out of scope

- Multi-teacher comparison (deferred — start with one, validate, then consider alternatives)
- Curriculum-shaped distillation (deferred to Axis 3)
- Adversarial distillation on hard examples only (deferred — flat distribution first)
