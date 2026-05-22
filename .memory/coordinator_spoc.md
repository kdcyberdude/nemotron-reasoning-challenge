# Coordinator SPOC — nemotron / cryptarithm_guess

## Current State

- **Goal:** Generic `cryptarithm_guess` solver from examples (no reward hacking).
- **Dataset:** 164 puzzles in `dataset/problems/*.jsonl`; `dataset/solver_dataset.jsonl` has per-problem `python_solver`.
- **Verified solvers:** 59/164 pass all examples + question (no fast-path hack).
- **Failing:** 105 use `csp_template` with example lookup cheat — pass examples only, fail question.
- **Automated search:** `_bt_crypto` (gold-anchor CSP), `crypto_brute_fast`, extended CSP find **0/105** on failing set; these need idiosyncratic rules (~85% per SOLVER_FINDINGS.md).

## Active Work (2026-05-22)

- `nemotron_data/scripts/cryptarithm_guess_indep.py` — pipeline to rebuild solvers (CSP / fast brute / gold-anchor embed).
- `cryptarithm_guess_plan/data/indep_solvers/` — per-problem manual solvers from parallel subagents.
- `cryptarithm_guess_plan/scripts/integrate_solvers.py` — merge `.py` → jsonl.
- `nemotron_data/solvers/cryptarithm_guess_generic.py` — runtime cascade (concat → CSP → fast brute).
- Parallel subagents dispatched for first 24 failing IDs.

## Delegate Index

| Topic | Location |
|-------|----------|
| Guess experiments log | `cryptarithm_guess_plan/CRYPTARITHM_GUESS_LOG.md` |
| Investigation findings | `cryptarithm_guess_plan/docs/SOLVER_FINDINGS.md` |
| Shared crypto CSP | `nemotron_data/solvers/cryptarithm.py` |
| Fast numpy brute | `crypto_brute_fast.py` |

## Decisions & Rationale

- Per-problem solvers first, then synthesize generic (user plan).
- Gold at **build time** only to disambiguate embed is OK; **solve()** must not reference gold or example lookup.
- Failing 105 are disjoint from gold-anchor CSP — require manual/subagent solvers.

## Session Log

- 2026-05-22: Baseline audit — 59 verified, 105 hacked; launched indep solver pipeline + 4×6 subagents.
