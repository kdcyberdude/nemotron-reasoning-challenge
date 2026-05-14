# Cryptarithm GUESS Plan

Focused workstream for the **`cryptarithm_guess`** subset of the NVIDIA Nemotron Kaggle competition. Parallel to `cryptarithm_plan/` (broader cryptarithm uplift) and `cipher_plan/` (cipher category). Each workstream is auditable in isolation.

**Goal:** Push 4B Nemotron `cryptarithm_guess` accuracy from ~6.71% (30B baseline) toward 95–100% on a held-out subset of the 164 `cryptarithm_guess` rows, then transfer cold to 30B for submission.

**Why this is a separate initiative.** `cryptarithm_guess` puzzles use a query operator that doesn't appear in the example equations, often with mixed-operator examples. The existing `cryptarithm_plan/crypta/solver.py` assumes single-operator examples and fails on most guess puzzles ("Known Issue #1" in the sibling README). This initiative builds a mixed-operator-aware solver and uses it as both teacher (for SFT CoT) and verifier (for RL).

**Operating principles**
- **Solver-first**: F2 solver is foundational. SFT teaches the model to emit solver-style reasoning; RL uses the solver as a verifier.
- **Hybrid parallelism**: Non-GPU sub-agents run in parallel; ALL GPU training jobs go through `queue/` with user approval.
- **Testable everywhere**: Every Phase 0 artifact has tests; every Phase 1+ experiment has a hypothesis + pass criterion + per-operator breakdown.
- **No abstention at submission**: Kaggle metric is plain accuracy with no abstention bonus, so we never bail out on a puzzle. Abstention is reinterpreted as an internal disagreement signal during prompt-variation ensembling only.

## Where things live

| Path | Purpose |
|---|---|
| [`spec.md`](spec.md) | Full design — goal, 5-phase structure, axis catalogs, queue protocol, risks |
| [`CRYPTARITHM_GUESS_LOG.md`](CRYPTARITHM_GUESS_LOG.md) | Append-only experiments log |
| `cryptag/` | Python package — solver, op semantics, synth, eval, splits (forked from `cryptarithm_plan/crypta/` where useful) |
| `tests/` | Pytest tests (`uv run pytest cryptarithm_guess_plan/tests/`) |
| `scripts/` | Bash launchers (baseline runners, training drivers) |
| `data/` | Synthetic puzzles + split JSONs + classified parquets |
| `runs/` | Per-experiment run artifacts (`runs/exp-s1/{adapter, eval.json, ...}`) |
| `queue/{pending,approved,done,rejected}/` | GPU job approval queue |
| `docs/` | Initiative-specific scratch docs (decisions, deep dives) |

## Five-phase summary

| Phase | Name | GPU | Parallelism |
|---|---|---|---|
| 0 | Foundation: solver, op semantics, synth, eval, baselines | None | 4-5 CPU sub-agents in parallel |
| 1 | SFT axes: CoT design (S), data mix (D), HP sweep (H) | Queue-approved | 3 axes in parallel, sequential within axis |
| 2 | RL/RLVR: GRPO with solver-verifier | Queue-approved | Sequential, gated on Phase 1 plateau |
| 3 | Inference-time: prompt variation, format engineering | Mostly eval-only | Multiple sub-agents in parallel |
| 4 | Combine + 30B transfer | Queue-approved | Sequential |

See [`spec.md`](spec.md) §4-8 for the full axis catalogs and pass criteria.

## How to dispatch work

1. **Phase 0** — orchestrator (main session) dispatches sub-agents in parallel:
   - F0: 4B baseline (1 queued eval-only GPU job)
   - F1: 30B baseline (1 queued GPU job)
   - F2: Solver (CPU sub-agent)
   - F3: Op semantics (CPU sub-agent)
   - F4: Synth generator (CPU sub-agent; depends on F2)
   - F5: Eval harness (CPU sub-agent; depends on F2 + F4)
   - F6: Splits (CPU sub-agent)
   - F8: Non-guess regression monitor (CPU sub-agent — sampling; baseline runs are GPU)
2. **Each sub-agent** must:
   - Read this README + `spec.md` for context
   - Read its task's section in `spec.md`
   - Write code + tests with TDD
   - Run tests to green
   - Commit (sub-agent commits its own slice)
   - Append a log entry to `CRYPTARITHM_GUESS_LOG.md`
   - Return a one-paragraph summary
3. **Phase 0 gate:** orchestrator checks all F* tasks committed + green + log entry present. Only then does Phase 1 fire.

## GPU job approval (queue protocol)

All training jobs:
1. Sub-agent writes `queue/pending/JOB-XXX-<short-name>.md` with the manifest (see `spec.md` §9.2 for template).
2. Sub-agent STOPS and reports the queued job to the user.
3. User reviews the manifest. To approve, moves to `queue/approved/`. To reject, moves to `queue/rejected/` with `## Rejection rationale` appended.
4. Orchestrator (separate sub-agent or main session) polls `queue/approved/` and dispatches.
5. On completion, manifest moves to `queue/done/` with `## Result` section appended (eval JSON pointer).

Eval-only jobs (≤30 min, no training) are exempt from the queue and may be dispatched directly with a one-line user notification.

## Quickstart (when Phase 0 work begins)

Tests:
```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run pytest cryptarithm_guess_plan/tests/ -v
```

Solver (after F2 lands):
```bash
cd cryptarithm_guess_plan
uv run python -m cryptag.solver \
  --puzzle '<json>' \
  --out -
```

Synthetic puzzles (after F4 lands):
```bash
uv run python -m cryptag.synth --n 10000 --seed 42 \
  --operator-quota '{"+":0.10,"-":0.10,"*":0.10,"/":0.10,"%":0.10,"|":0.10,"&":0.10,"^":0.10,"<":0.10,">":0.10}' \
  --mixed-op-fraction 0.5 --ood-query-fraction 1.0 \
  --out data/synth_v1.jsonl
```

Eval (after F5 lands):
```bash
uv run python -m cryptag.eval \
  --split guess_test \
  --model nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8 \
  --adapter runs/exp-s1/adapter \
  --backend vllm \
  --out runs/exp-s1/eval.json
```

## Current state (2026-05-15)

| Phase 0 task | Status |
|---|---|
| F0. 4B baseline (eval) | ⏸ pending — queued |
| F1. 30B baseline (eval) | ⏸ pending — queued |
| F2. Mixed-op-aware solver | ⏸ pending — sub-agent |
| F3. Operator semantics | ⏸ pending — sub-agent |
| F4. Synth generator | ⏸ pending — sub-agent (depends F2) |
| F5. Eval harness | ⏸ pending — sub-agent (depends F2+F4) |
| F6. Splits | ⏸ pending — sub-agent |
| F7. Grader re-export | ⏸ trivial smoke test |
| F8. Non-guess regression monitor | ⏸ pending — sub-agent |

Spec just landed. No experiments yet.
