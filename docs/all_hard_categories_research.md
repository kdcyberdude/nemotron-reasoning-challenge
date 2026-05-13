# LLM Puzzle-Task Training: Unified Reading List & Method Map

> **Scope:** Six task families — (1) word substitution ciphers, (2–3) digit equation rule inference ±unseen operators, (4) 8-bit bitwise rule inference, (5–6) symbolic equation variants ±unseen operators. 30B-class causal LM, LoRA rank ≤ 32, exact-match scoring, greedy eval at test time.

***

## Method Map at a Glance

| Column | Theme | Task Fit |
|--------|-------|----------|
| **A** | SFT / LoRA / Curriculum | All 6 tasks — cold-start & capacity |
| **B** | Synthetic Data + Verifier Pipelines | All 6 tasks — data generation & filtering |
| **C** | RL algorithms (PPO / GRPO / DAPO / DPO / RLVR) | Tasks 2–6 where gold verifiers exist |
| **D** | RL Gym / Env Libraries | Infrastructure for C |

***

## Column A — SFT, LoRA & Curriculum Best Practices

### SFT Cold-Start Before RL

For all six task types, SFT on a seed set of solved exemplars (even 200–1 000 per task) is the recommended first stage. Research on multimodal and mathematical reasoning consistently shows that a SFT "cold start" providing structured chain-of-thought patterns before RL leads to better final performance than RL-from-scratch on base models. The cold start teaches the model *output format* (where to place the answer token, how to structure intermediate steps), which matters enormously for exact-match scoring.[1][2]

The two-stage **SFT → RLVR** paradigm — supervised fine-tuning on correct demonstrations, then GRPO or PPO with exact-match reward — is the dominant recipe from DeepSeek-R1 and its follow-ons. Ablations show SFT-only already provides a strong performance boost, often outperforming RL-only; the combination yields the best results.[3][4][2]

### LoRA Configuration for 30B Models

At rank ≤ 32, target **all linear layers** (q\_proj, k\_proj, v\_proj, o\_proj, gate\_proj, up\_proj, down\_proj) for maximum expressivity without expanding beyond budget. A practical shortcut: *o\_proj alone* is the single strongest default for accuracy–latency balance across diverse task types, while *o\_proj + fc2 (down\_proj/ffn\_down)* adds ~2% accuracy at ~23% inference cost — worth it for the harder "unseen operator" variants (tasks 3 and 6). Alpha should be set equal to rank (α = r = 16 or 32) for LoRA; higher alpha / rank ratios can destabilise learning. For RL fine-tuning specifically, recent work shows that RL is significantly *more* parameter-efficient than SFT in the low-rank regime — LoRA rank 1 to 8 plus GRPO can match much higher-rank SFT adapters.[5][6][7][8]

### Curriculum Learning

Curriculum ordering by difficulty dramatically improves RL fine-tuning efficiency. Three concrete strategies:[9]

- **AdaRFT** — dynamically adjusts problem difficulty based on the model's recent reward signal, ensuring problems are always "challenging but solvable".[9]
- **SEC (Self-Evolving Curriculum)** — formulates curriculum selection as a multi-armed bandit; uses absolute policy-gradient advantage as a proxy for learning gain, selects problem categories to maximise it, and updates via TD(0). Shown to work well on inductive reasoning and mathematics simultaneously, which mirrors tasks 2–6.[10]
- **Reverse Curriculum (R3)** — starts RL from *near-solution* states and works backward to the start, giving the model guaranteed positive reward signal early; particularly useful when reward is sparse (e.g., task 3/6 with unseen operators).[11]

For your word-substitution cipher (task 1), plain difficulty-sorted SFT (short alphabet → full 26-symbol cipher) is sufficient before adding RL.

***

## Column B — Synthetic Data + Verification Pipelines

### Generation Strategies

**Evol-Instruct / complexity scaling**: Starting from a seed set of solved task instances, prompt a capable LLM to rewrite them into harder variants — more obscure operators, longer equations, larger alphabets. WizardLM showed this produces superior diversity compared to human-curated data and scales instruction complexity automatically. For tasks 2–6, valid application: auto-generate digit equations with random operator definitions, verify with your Python solver, discard invalid.[12][13]

**Phi-1 "textbook quality" principle**: Filtering or generating *high-educational-value* examples (well-structured, clearly solvable, pedagogically ordered) outperforms raw volume. For cipher tasks (task 1), generate plaintext/ciphertext pairs with explicit substitution tables as the "textbook" context.[14]

**STaR (Self-Taught Reasoner)**: Iterative loop — (1) few-shot prompt → generate CoT rationale + answer, (2) check exact match against verifier, (3) if wrong, re-generate rationale *given* the gold answer (rationalisation), (4) fine-tune on all correct-trajectory outputs, (5) repeat. This directly maps onto your Python verifier setup: the verifier replaces human oracle, and the loop runs over your generated puzzle instances. STaR significantly outperforms SFT on direct prediction across multiple reasoning benchmarks.[15][16]

**Rejection Sampling / RAFT**: A simpler but surprisingly competitive baseline — generate K responses per prompt (K=8–16), run your verifier, keep only correct solutions for SFT. Recent ablations show RAFT (training only on positively-rewarded samples) matches GRPO and PPO in many settings, with better stability.[17]

### Verification Pipeline Design

For all six task families, a Python verifier is the natural oracle:

```
generate(prompt) → candidate_answer
verifier(candidate_answer, gold_answer) → {1, 0}  # exact-match
```

For tasks 2–6, a symbolic executor (eval or AST-based) that applies the inferred rule to held-out inputs is ideal, testing *generalisation* not just memorisation. Verifiable Process Rewards (VPR) can upgrade this to per-step dense rewards by checking intermediate steps against an oracle — particularly valuable for the multi-step bitwise tasks (task 4).[18]

Key pipeline practices from the literature:[19]
- **Filtering + weighting**: Score synthetic examples, up-weight boundary cases (near-correct but wrong).
- **Blending synthetic and real**: ~30% synthetic in training mix performs optimally at scale; at your task-specific fine-tuning scale, 100% synthetic is acceptable.[20]
- **Iterative self-refinement**: Feed model failures back into the generator; each iteration improves difficulty calibration.[19]

***

## Column C — RL Algorithms and When Each Is Worth the Complexity

### Decision Framework

```
Has a Python verifier?
  ├── YES → Use GRPO / DAPO / RLVR (skip reward model)
  │         then PPO if you need value-function credit assignment
  └── NO  → Use DPO on preference pairs from STaR / RAFT rationales
```

### GRPO — Recommended Default

**Group Relative Policy Optimization** (DeepSeekMath, 2024) eliminates the critic/value network of PPO by normalising rewards within a group of responses to the same prompt. It is the algorithm behind DeepSeek-R1 and DAPO. For your tasks with exact-match verifiers, GRPO is the right starting point:[21][4][22]

- Halves GPU memory vs PPO (no value model).
- Exact-match binary reward (0/1) is stable; no reward hacking.
- Well-supported in TRL (`GRPOTrainer`) and veRL.[23][24]

**Watch out for**: response-length inflation on incorrect outputs (GRPO's known bias). Fix with Dr. GRPO (removes length normalisation and std-normalisation from advantage estimate), or DAPO's *overlong reward shaping* and *dynamic sampling*.[25][22]

### DAPO — Best for 30B + Long-Chain Tasks

**Decoupled Clip and Dynamic Sampling Policy Optimization** (ByteDance, 2025) specifically targets large-scale RL on 30B+ models. Four key techniques:[22][26]

1. **Clip-Higher**: raises the upper clip threshold to allow low-probability exploration tokens to grow — critical for discovering novel operator rules (tasks 3, 6).
2. **Dynamic Sampling**: drops prompts where all K responses are correct (wasted compute) or all wrong (zero learning signal).
3. **Token-level policy gradient**: computes loss per token rather than per response — important for long symbolic derivations.
4. **Overlong reward shaping**: penalty for truncated/runaway generations.

DAPO achieves state-of-the-art on AIME 2024 with Qwen2.5-32B using only 50% of GRPO's training steps. For 30B LoRA fine-tuning on your puzzle tasks, DAPO is the preferred RL algorithm.[22]

### PPO — When to Use

Classic PPO with KL regularisation makes sense when:
- You have a **reward model** (not just binary exact-match) — e.g., partial-credit scoring for tasks 3/6.
- You want **value-function credit assignment** for multi-step symbolic derivations (task 4, 5, 6).
- You are using process rewards (step-level verifier) via PRIME (Process Reinforcement through Implicit Rewards).[27]

At 30B + LoRA, PPO requires a separate critic adapter (matching size to actor), doubling LoRA parameter count. Worth it only if greedy exact-match plateaus with GRPO/DAPO.

### DPO — When to Use

**Direct Preference Optimization** (offline, no rollouts) is appropriate when:
- Online RL is too expensive (no GPU headroom for rollouts).
- You have *contrastive pairs* from STaR: (correct rationale, incorrect rationale) for the same prompt.
- Task 1 (cipher): pairs of correct vs. incorrect substitution attempts share the same prompt structure and are easy to collect from STaR rationalisations.

DPO has no reward model and no environment; it fine-tunes the LM directly on preference data. Online DPO (using the model itself to generate pairs) closes much of the gap with GRPO at lower memory cost.[24][28]

### Outcome RLHF vs. RLVR

Standard outcome RLHF (with a learned reward model) is **not recommended** for these tasks — your Python verifier *is* a perfect deterministic reward function, making a learned reward model unnecessary and introducing noise. RLVR (Reinforcement Learning with Verifiable Rewards) replaces both the reward model and (in GRPO) the value model, yielding 2–3× faster training.[29][30]

RLVR incentivises correct reasoning even when rewards are based *solely* on answer correctness — the intermediate reasoning process improves as a byproduct. This is directly applicable to tasks 2–6 where your Python verifier provides the ground truth signal.[30]

***

## Column D — RL Gym / Env Libraries for LLM+RL

| Library | Paradigm | Algorithms | Notes |
|---------|----------|------------|-------|
| **TRL** (HuggingFace) | Single-GPU to multi-GPU | GRPOTrainer, PPOTrainer, DPOTrainer, RLOOTrainer, SFTTrainer | Native PEFT/LoRA/QLoRA integration; vLLM rollout support; simplest entry point[31][24] |
| **veRL / HybridFlow** (ByteDance) | Multi-node distributed | PPO, GRPO, DAPO, REINFORCE++ | 1.5×–20× throughput vs baselines; used in DAPO experiments on 30B+; ideal for production[23][32] |
| **OpenRLHF** | Ray + vLLM + DeepSpeed | PPO, GRPO, DPO, RLOO, RewardTrainer | 1.22×–1.68× speedup over alternatives; clear code structure, excellent for custom reward functions[33][34] |
| **GEM** (General Experience Maker) | Multi-env agentic | PPO, GRPO, REINFORCE+ReBN | 24 built-in environments; standardised environment–agent interface (analogous to OpenAI Gym for LLMs); supports dense per-turn rewards[35] |
| **AgentGym-RL** | Multi-turn interactive | Supports mainstream RL algorithms | 27 diverse tasks; ScalingInter-RL for exploration–exploitation balance[36] |

**Recommendation for your setup**: Start with **TRL's GRPOTrainer** (fastest to prototype, native LoRA/QLoRA). Graduate to **veRL** when scaling to 30B multi-GPU training with DAPO. Use **GEM** only if you want to wrap your puzzle tasks as a gym environment with multi-turn agent interactions (not necessary for single-turn exact-match tasks).

***

## Deduplicated arXiv Paper List (18 Papers)

| # | Paper | Link | Columns |
|---|-------|------|---------|
| 1 | **STaR: Self-Taught Reasoner** (Zelikman et al., 2022) | [2203.14465](https://arxiv.org/abs/2203.14465) | A, B |
| 2 | **WizardLM / Evol-Instruct** (Xu et al., 2023) | [2304.12244](https://arxiv.org/abs/2304.12244) | B |
| 3 | **Textbooks Are All You Need / phi-1** (Gunasekar et al., 2023) | [2306.11644](https://arxiv.org/abs/2306.11644) | B |
| 4 | **DeepSeekMath + GRPO** (Shao et al., 2024) | [2402.03300](https://arxiv.org/abs/2402.03300) | C |
| 5 | **R3: Reverse Curriculum RL** (2024) | [2402.05808](https://arxiv.org/abs/2402.05808) | A, C |
| 6 | **Synthetic Data Generation Survey** (2025) | [2503.14023](https://arxiv.org/abs/2503.14023) | B |
| 7 | **Theoretical Understanding of Synthetic Data** (2024) | [2410.01720](https://arxiv.org/abs/2410.01720) | B |
| 8 | **HybridFlow / veRL** (Sheng et al., 2024) | [2409.19256](https://arxiv.org/abs/2409.19256) | D |
| 9 | **DeepSeek-R1** (Guo et al., 2025) | [2501.12948](https://arxiv.org/abs/2501.12948) | A, C |
| 10 | **Understanding R1-Zero / Dr. GRPO** (Liu et al., 2025) | [2503.20783](https://arxiv.org/abs/2503.20783) | C |
| 11 | **DAPO: Open-Source LLM RL at Scale** (Yu et al., 2025) | [2503.14476](https://arxiv.org/abs/2503.14476) | C, D |
| 12 | **PRIME: Process Reinforcement via Implicit Rewards** (2025) | [2502.01456](https://arxiv.org/abs/2502.01456) | C |
| 13 | **AdaRFT: Adaptive Curriculum Reinforcement Finetuning** (Shi et al., 2025) | [2504.05520](https://arxiv.org/abs/2504.05520) | A |
| 14 | **SEC: Self-Evolving Curriculum for LLM Reasoning** (2025) | [2505.14970](https://arxiv.org/abs/2505.14970) | A |
| 15 | **RLVR Incentivises Correct Reasoning** (Wen et al., 2025) | [2506.14245](https://arxiv.org/abs/2506.14245) | C |
| 16 | **Minimalist Approach: RAFT vs GRPO/PPO** (2025) | [2504.11343](https://huggingface.co/papers/2504.11343) | B, C |
| 17 | **GEM: A Gym for Agentic LLMs** (Liu et al., 2025) | [2510.01051](https://arxiv.org/abs/2510.01051) | D |
| 18 | **OpenRLHF Framework** (Hu et al., 2024/2025) | [2405.11143](https://arxiv.org/abs/2405.11143) | D |

***

## Task-to-Method Mapping

| Task | Cold Start (A) | Synthetic Data (B) | RL Algorithm (C) | Library (D) |
|------|---------------|-------------------|-----------------|-------------|
| 1. Word substitution cipher | SFT on plaintext↔ciphertext pairs, difficulty by alphabet size | Evol-Instruct: grow alphabet, add decoys | DPO on STaR correct/incorrect pairs | TRL SFTTrainer → DPOTrainer |
| 2. Digit equation rule (seen ops) | SFT on rule derivation traces | Rejection sampling with Python verifier | GRPO exact-match reward | TRL GRPOTrainer |
| 3. Digit equation + unseen ops | SFT cold start; Reverse Curriculum (R3) | Evol-Instruct on operator complexity | DAPO (Clip-Higher for exploration) | veRL with DAPO |
| 4. 8-bit bitwise rule inference | SFT on bit-manipulation CoT | Generate all 256 input combos, filter valid | GRPO / PRIME (dense step rewards) | TRL GRPOTrainer |
| 5. Symbolic equations (seen ops) | SFT on symbolic traces | STaR loop with symbolic verifier | GRPO | TRL GRPOTrainer |
| 6. Symbolic equations + unseen ops | SFT cold start; AdaRFT difficulty ramp | Evol-Instruct → harder operator semantics | DAPO (dynamic sampling + overlong shaping) | veRL with DAPO |

***

## Key Cross-Cutting Principles

### On LoRA Rank at 30B

Rank 16–32 is sufficient for all six tasks given exact-match binary reward. Studies confirm RL is far more parameter-efficient than SFT in the low-rank regime — GRPO with rank 8 can outperform SFT at rank 128 on symbolic tasks. Prefer rank 16 with α = 16, targeting all linear layers; increase to rank 32 only for tasks 3 and 6 (unseen operator generalisation).[5]

### On Reward Design for Exact-Match

Binary 0/1 reward is stable and sufficient for tasks 1–5. For tasks 3 and 6 (unseen operators), consider adding a *format reward* (+0.1) for producing a well-formed rule expression even when the answer is wrong — this prevents entropy collapse in early training. DAPO's *overlong reward shaping* (negative reward for truncated responses) is essential at 30B to prevent runaway chain-of-thought.[1][22]

### On the SFT → RL Transition

Do not skip SFT cold-start even when targeting pure RL. Base models without SFT tend to produce poorly-formatted outputs that confuse the verifier, giving zero reward signal and stalling RL. 500–2 000 high-quality SFT examples per task (from STaR or rejection sampling) are sufficient to establish format adherence before switching to GRPO/DAPO.[37][2]

### On Generalisation to Unseen Operators (Tasks 3, 6)

The central challenge is *inductive* rule generalisation. The literature on inductive reasoning for LLMs confirms that SFT + RL training sets that include examples with novel operator definitions (forcing the model to describe rules, not memorise answers) substantially improve out-of-distribution accuracy. Generate held-out test operators at data synthesis time (column B) and never include them in training — treat them exactly like a code generation held-out test suite.[38][39]

***

## Reading Order Recommendation

1. **Start**: STaR  → phi-1  → WizardLM  (foundations of iterative synthetic data)[40][10][21]
2. **Core RL**: DeepSeekMath/GRPO  → DeepSeek-R1  → Dr. GRPO  (understand GRPO lineage)[41][11][9]
3. **Advanced RL**: DAPO  → PRIME  → RLVR theory  (production-level RL)[42][43][27]
4. **Curriculum**: R3  → AdaRFT  → SEC  (difficulty scheduling)[44][45][19]
5. **Infrastructure**: veRL  → OpenRLHF  → GEM  (pick your stack)[46][36][47]
6. **Baselines**: RAFT/minimalist  (always compare against this before investing in full GRPO)[48]