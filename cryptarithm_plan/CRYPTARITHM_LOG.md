# Cryptarithm Uplift Experiments Log

Append-only. One entry per experiment.
Format: `## EXP-<id> — <one-line title> — <UTC timestamp>`.
See [spec §6.1](spec.md#61-rolling-experiments-log) for the entry template.

---

## EXP-F-RELOC — Relocated all cryptarithm artifacts under `cryptarithm_plan/` — 2026-05-15

**Why:** mirror the `cipher_plan/` pattern so the cryptarithm workstream is auditable in isolation and does not entangle with the existing SFT HP-search work or the parallel cipher workstream.

**What moved:**
- `scripts/crypta/` → `cryptarithm_plan/crypta/`
- `tests/crypta/` → `cryptarithm_plan/tests/`
- `docs/superpowers/specs/2026-05-15-cryptarithm-uplift-design.md` → `cryptarithm_plan/spec.md`
- `docs/superpowers/plans/2026-05-15-cryptarithm-foundation.md` → `cryptarithm_plan/plan.md`
- `docs/experiments/CRYPTARITHM_LOG.md` → `cryptarithm_plan/CRYPTARITHM_LOG.md` (this file)
- `dataset/synth_smoke.jsonl` → `cryptarithm_plan/data/synth_smoke.jsonl`
- `dataset/crypta_train_classified.parquet` (new artifact) → `cryptarithm_plan/data/crypta_train_classified.parquet`
- Removed top-level `conftest.py` and `scripts/__init__.py` (replaced by `cryptarithm_plan/tests/conftest.py` sys-path hack).

**Side-effect of working on a repo shared with a sibling session:** the bulk of the file moves landed in commit `196d3cb` ("cipher: 4B-only home workflow") and the test-import rewrites + README + parquet landed in commit `92f9bab` ("cipher: JOB-001 retarget to GPU 5"). Both commit messages are misleading because git's index is not per-session — my staged changes were absorbed into the cipher session's commit. Content is correct; just expect to look at the actual diff rather than relying on the message.

**Verification:** `uv run pytest cryptarithm_plan/tests/ -v` → 33/33 green.

