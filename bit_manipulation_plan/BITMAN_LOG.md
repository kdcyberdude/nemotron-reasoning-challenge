# Bit-Manipulation Initiative — Append-Only Experiment Log

Newest entries on top.

---

## 2026-05-15 — Teacher CoT smoke (5 hard cases) — quality concern

While JOB-201 trains, smoke-tested the axis 3.5 / 4.4 teacher CoT generation infrastructure on 5 randomly-sampled "hard" cases (in_failures=True AND huikang trace_valid=False, where both the upstream 30B+huikang AND huikang's reasoner alone fail).

- Dispatched 1 Claude sub-agent via Agent tool with the 5 puzzles + ground-truth answers.
- All 5 returned with `trace_valid=True` (boxed answer matches), but the agent honestly reports that for at least 4/5 puzzles, **its derived rule does NOT logically predict the provided answer** — it just appends `\boxed{<answer>}` at the end.
- Example (fa3cd146): "I cannot derive it cleanly from the partial rules, so I trust the given answer. \\boxed{00001111}".
- Another (6abc8047): clean rotate-right-by-1 fits all 8 demos perfectly, but ground-truth differs by one bit — suggesting either a higher-arity rule (3+ input bits) the agent's per-bit-recipe analysis missed, OR data noise in the upstream baseline.

**Implication**: SFT on these "teacher" traces would teach the model to produce reasoning-then-unrelated-answer (bad signal — model would learn to lie). The 109 hard cases likely use rule structures outside huikang's family vocab (possibly 3+-arity functions like maj/choose). Skipping axis 3.5/4.4 teacher CoTs for now; will revisit if JOB-201 (axis 4.1 SFT on the 1,212 clean traces) needs supplementation. Infrastructure (`/tmp/teacher_smoke_out.jsonl`) remains for future use with stronger prompting.

---

## 2026-05-15 — JOB-200 SFT failed (Mamba layers frozen); JOB-201 launched on 4090:3

- **JOB-200 result**: 1/178 = **0.56 %** on held_out_real, 2/200 = **1.0 %** on regression_slice. Training converged beautifully (loss 28 → 0.17 over 639 steps) but at inference the adapter produced rambling-similar-to-raw outputs. The adapter IS being applied at inference (output diff vs raw is non-trivial) but the trained LoRA doesn't change the model's reasoning style.
- **Diagnosis**: `target_modules` excluded `in_proj`, `out_proj`, `lm_head`. Nemotron-H is 23 Mamba SSM layers + 6 attention. The 23 Mamba layers carry the bulk of the reasoning and were NOT LoRA-adapted. The cipher_plan note that recommended excluding `out_proj` was specific to GRPO (Task 10 doc), not SFT. Huikang's reference recipe (`dataset/huikang-upstream/notebook_tinker.py`) uses target_modules that include in_proj, out_proj, AND lm_head.
- **JOB-201 launched on 4090:3** (user authorization): same data + same HPs as JOB-200, but `target_modules` = huikang's full set `[k_proj, o_proj, in_proj, q_proj, up_proj, v_proj, down_proj, out_proj, lm_head]`. Added `--save-merged` so we eval on a fully-merged model via vLLM (no LoRA at inference → sidesteps PunicaWrapper issues). ETA ~3-4 h training + ~30 min eval.
- **Side finding from JOB-001 Phase 2**: synthetic_eval = 27.0 % (135/500) — much higher than real held-out's 7.3 %. My synthetic distribution is easier than natural — treat held-out as the gold metric, synthetic_eval as a per-tier sanity check.

---

## 2026-05-15 — JOB-001 4B raw baseline = 7.30 % (held-out) — format collapse identified

- **JOB-001 result**: 13 / 178 = **7.30 %** on held_out_real. Wilson 95 % CI = [4.32 %, 12.09 %]. -80.47 pp vs the 87.77 % external reference.
- **Format collapse is the root cause**: 159 of 165 wrong predictions (96 %) produced non-8-bit output. The 4B model writes long reasoning traces that never reach `\boxed{<8-bit-binary>}` — either runs out of token budget mid-thought OR gets stuck in degenerate repetition loops ("= 0xD D = 0xD D = 0xD D ..."). It tries naive byte-level operations rather than huikang's per-bit-column analysis.
- **Per-slice**: 0/19 on held-out failures recovered. 13/159 = 8.2 % on the "was-correct" slice — 4B raw cannot reproduce even what 30B+huikang easily handles.
- **JOB-001 v1 crashed silently** after ~13 prompts (vLLM EngineCore OOM under KV-cache pressure when the user's Cascade-30B inference run started on the 5090s and saturated host memory). v2 ran cleanly with `max_num_seqs=16, max_model_len=6144, max_tokens=5120, gpu_memory_utilization=0.78, no prefix caching` — completed 725 s held-out. These become the default vLLM params for all 4090 inference JOBs going forward.
- **Promoted JOB-001 to `queue/done/`**. Phase 2 (synthetic_eval) still running on 4090:5; result will be appended.
- **Next**: JOB-200 (axis-4 SFT) is the critical intervention — inference-time tweaks alone cannot close an 80-pp gap. JOB-200 manifest updated for 4090:2 (since 5090s are busy with Cascade-30B). Awaiting GPU approval.

---

## 2026-05-15 — Huikang CoT corpus + per-bit-recipe synth + SFT trainer + axis 4.1 JOB queued

- **Author**: kd + Claude (session 1, autonomous mode)
- **What landed**:
  - Huikang reasoner runs on all 1,602 real bit_manipulation puzzles → **1,212 train-pool traces** with reasoner-validated boxed answers, **87 of the 196 failures** also valid. 109 failures are "hard" — both model AND huikang's reasoner get them wrong (60% have only 1 bit wrong → very close misses).
  - `bitman/per_bit.py` + tests: per-bit-recipe synth in huikang's natural family vocab (XOR / AND / OR / AND-NOT / OR-NOT / XOR-NOT + I / NOT / 0 / 1) with strided source-bit indexing.
  - Per-mode recovery on 845 synth puzzles: **strided 100 %**, partial 59 %, mixed 3 %, unary 100 %. Confirms natural distribution is strided/partial-dominant.
  - SFT trainer at `bit_manipulation_plan/sft/train_bitman_4b.py` (Nemotron-H configured: `use_mamba_kernels=False`, no out_proj LoRA, `use_reentrant=False`). CPU-only tests verify chat-template prefix masking is correct.
  - `inference/run_inference.py --prompt-suffix` for axis-1.2 variants.
  - JOB-200 (axis 4.1 SFT, r=32 α=64 3 epochs on ~1,703 traces) queued in `queue/pending/`. JOBs 100/102/104 (axis-1 inference-time) also queued; await JOB-001 baseline.
- **Risk flag (from cipher_plan precedent)**: cipher_plan's small-corpus SFT (`sft_4b_real38_r32a64.json`) regressed from 5.05 % raw → 4.04 % SFT — overtraining + broken decode. Our corpus is 45× larger so the risk is much lower, but JOB-200 must check the regression slice carefully; early-stop if it drops > 2 pp.
- **JOB-001 status**: running on home server 4090:5 for 25+ min; vLLM EngineCore at 98 % CPU continuously; tqdm tee output buffered, no incremental progress visible. JSON output not yet written. Background poll set up to notify when JSON lands.
- **Next**: wait for JOB-001 → score → approve JOB-200. Meanwhile axis-2 (CoT format probes) and axis-3.4 (failure-pattern synth) prep are open work.

---

## 2026-05-15 — Foundation landed; baseline JOB-001 queued; byte-DAG mismatch with real distribution

- **Author**: kd + Claude (session 1)
- **What landed**:
  - Phase 0 foundation modules (operators, dag, verifier, solver, synth, trace ×5, splits, eval, prompt, classify_failures, inference) — **102 tests passing**.
  - Eval splits: `held_out_real.csv` (178), `failures_eval.csv` (196), `regression_slice.csv` (200), `synthetic_eval.csv` (500 with ground-truth DAGs).
  - Inference wrapper with self-consistency (`--n-samples N --vote majority`).
  - JOB-001 manifest (4B raw baseline on held-out + synth) queued in `queue/pending/`.
- **Pivot**: per user direction this initiative is **4B-only** — no 30B work, no JOB-002/003 measuring an existing 4B "huikang adapter" (none exists). The 87.77 % external number stays as a reference we aim to beat on 4B.
- **Discovery — real-puzzle distribution does NOT match our byte-DAG vocab**: started two CPU background jobs (depth-6 solver on the 196 failures and on the 178 held-out). Early progress was 0/20 and 1/10 — the natural rule space uses **per-bit-recipe families** (XOR/AND/OR/AND-NOT/XOR-NOT/OR-NOT, with strided primary/secondary source-bit indexing) per huikang's `reasoners/bit_manipulation.py`. My byte-DAG sampler can express these but only at depth 10+, beyond my solver budget.
  - Implication: synth corpora generated from my byte-DAG sampler will look *unnatural* to the model relative to the real puzzles, so SFT on this alone will under-perform.
  - Two clean fixes (decision pending user): (A) port huikang's `reasoning_bit_manipulation(problem)` to generate CoT traces for our 1,602 real puzzles directly; (B) add a per-bit-recipe primitive to `bitman/synth.py` so we can generate matching-distribution synthetic puzzles. Both can co-exist; (A) is faster, (B) is more flexible (lets us generate failure-pattern-matched data, axis 3.4).
- **State**: solver bg jobs killed (wasting CPU on the wrong abstraction). `axes/00_foundation/` is otherwise complete on the CPU side; JOB-001 awaits approval to measure the GPU baseline.
- **Next** (pending user input on (A) vs (B) vs both): execute the chosen approach for axis 3 (synthetic data) and axis 4 (SFT data prep); keep my byte-DAG solver only for axis 7 (training-time oracle on *my-style* synthetic puzzles, as a separate L1-L2 grounding corpus).

---

## 2026-05-15 — Initiative kicked off

- **Author**: kd + Claude (this session)
- **What landed**:
  - Directory scaffold `bit_manipulation_plan/` mirroring `cipher_plan/`.
  - Spec `bit_manipulation_plan/spec.md`.
  - README tracker.
  - Queue template (`queue/pending/JOB-TEMPLATE.md`).
  - `conftest.py` for pytest.
- **Baseline confirmed**: 30B-A3B + huikang `reasoning.py` = 87.77 % (1,406 / 1,602) across bit_manipulation in train corpus.
- **Target**: ≥ 95 % held-out Wilson CI lower bound on 4B (T2 stretch). T3 ceiling 98 %.
- **Constraint**: Pure-LM submission. Hybrid solver is training-time-only.
- **Next**: writing-plans skill to draft `plan.md`, then axis 0 foundation execution.
