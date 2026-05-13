# Training LMs on 8-Bit Bitwise Puzzles: Synthetic Data, SFT, RL, and Gym Design

## Executive Summary

Training a language model to reverse-engineer hidden bitwise operator DAGs from 8-bit input/output examples sits at the intersection of neural algorithmic reasoning, program synthesis from examples, and reinforcement learning with verifiable rewards. The most effective recipe combines synthetic DAG enumeration with difficulty-tiered SFT, followed by GRPO-style RLVR against a Python reference verifier. Nemotron-3-Nano-30B's hybrid Mamba-Transformer MoE architecture introduces specific LoRA constraints that differ from pure-attention models of similar size and must be planned for explicitly. This report organizes engineering decisions across all five requested dimensions.

***

## 1. Synthetic Data: DAG Enumeration, Canonicalization, and Difficulty Tiers

### Operator DAG Sampling

Because the hidden rule is a composition of bitwise operators, the natural data model is a DAG where each node is an operator (shift-left/right, rotate, XOR, AND, OR, NOT, MASK) and edges carry 8-bit wire values. For 8-bit inputs the input space is only 256 points, so for any DAG of fixed topology a complete truth-table enumeration is tractable. The ETH Zürich group (Belcak & Wattenhofer, arXiv:2210.16606) showed that a differentiable relaxation of logic gates can synthesize combinatorial circuits from complete and incomplete input/output listings, recovering arithmetic, bitwise, and signal-routing operations by gradient descent on gate parameters. Their framework is directly reusable as a reference implementation to verify that a candidate DAG produces the correct 8-bit truth table.[1][2]

For larger DAGs, sampling is preferred over exhaustive enumeration. Sample a random DAG topology (Erdos-Renyi DAG conditioned on being acyclic, or a layered structure), assign operators from the allowed set, then simulate. For the AIG (And-Inverter Graph) family, the logic synthesis literature has developed highly optimized DAG-aware traversal algorithms for rewriting and minimization; those canonicalization procedures translate directly to bitwise operator DAGs.[3]

### Canonicalization

Two circuits are functionally equivalent if they compute the same 8-bit Boolean function. Canonical forms prevent the training set from containing semantically identical puzzles with structurally different traces, which would produce contradictory gradient signals. Practical strategies:

- **Functional hash**: Run all 256 8-bit inputs through the reference implementation and store the 256-bit truth table as a canonical key; deduplicate by this key.
- **BDD/AIG normal form**: Compile each DAG to a reduced ordered BDD or AIG. The Circuit Transformer (arXiv:2403.13838) enforces logical equivalence at generation time via cutoff properties that block tokens once equivalence is invalidated; its MDP formulation can be adapted to search for more compact equivalent circuits.[4]
- **Structural canonicalization**: Sort commutative operators (XOR, AND, OR) by canonical argument order and inline NOT gates where possible.

### Difficulty Tiers

Difficulty is a function of DAG depth, operator variety, and the number of intermediate wires in the reasoning trace.

| Tier | DAG depth | Operator count | Representative rule |
|------|-----------|----------------|---------------------|
| L1   | 1         | 1              | `y = x XOR 0x5A` |
| L2   | 2–3       | 2–3            | `y = (x AND 0xF0) >> 4` |
| L3   | 4–6       | 3–5            | Nested shift + XOR + rotate |
| L4   | 7+        | 5+             | Multi-path fan-in with AND/OR merge |

Start with L1 where a single operator fully explains all 256 input/output pairs before adding depth. The STaR bootstrapping work demonstrated that curriculum-by-difficulty strongly benefits models learning arithmetic scratchpads.[5]

### Verifying Traces with a Reference Implementation

Implement each operator in Python using `int` with 8-bit masking via `& 0xFF`, then execute the model's proposed gate trace step-by-step. This symbolic verifier checks each intermediate wire value; a mismatch at wire k localizes the error and can feed process-supervised rewards. The execution-guided synthesis approach from neural program synthesis demonstrated that feeding execution state back into the model improved task accuracy from approximately 77% to over 90% on benchmark tasks.[6]

***

## 2. SFT: Long CoT for Bit-Wise Simulation

### Trace Format for Bitwise Scratchpads

Each training example should present the hidden circuit as a sequence of explicitly labeled gate evaluations, with both binary and hex representations to reduce bit-counting errors:

```
Input: 0b10110100 (0xB4)
Step 1: w1 = input AND 0xF0  => 0b10110000 (0xB0)
Step 2: w2 = w1 SHR 4        => 0b00001011 (0x0B)
Step 3: w3 = w2 XOR 0x05     => 0b00001110 (0x0E)
Output: 0x0E
```

This is the bitwise analogue of the arithmetic scratchpad from STaR. The CoT must be strictly serial: each step depends on the result of the previous. This matters theoretically — constant-depth transformers with constant-bit precision can only solve problems in AC0 without CoT, but with T steps of CoT they can solve any problem solvable by Boolean circuits of size T. For an 8-step DAG the model needs at least 8 CoT steps.[7][5]

### Curriculum: Shallow to Deep Circuits

Three-phase curriculum:

1. **Phase 1 — SFT on L1/L2**: Teach the model to simulate single and two-gate circuits perfectly using dense, reference-verified traces with 3–8 input/output demonstrations per puzzle.
2. **Phase 2 — SFT on L3**: Introduce multi-gate circuits. From "Demystifying Long CoT" (arXiv:2502.03373): SFT is not strictly necessary for RL to eventually work, but it dramatically simplifies and speeds up training. STaR-style rationalization — conditioning on the correct answer and asking the model to generate a valid trace backward — is effective here.[8][9][5]
3. **Phase 3 — RL on L4**: Full-depth circuits. SFT alone degrades on long compositions; RL is needed to stabilize and extend trace length. The Light-R1 series validated this two-stage SFT followed by GRPO recipe.[10][11][8]

### Token Budget Tricks

Long CoTs for 8+ gate circuits can run to thousands of tokens. Key techniques:

- **LCPO (Length-Controlled Policy Optimization)**: Trains the model to produce correct traces within a specified token budget using a length penalty that discourages padding without degrading accuracy, achieving smooth accuracy-compute tradeoffs.[12]
- **Token-Budget-Aware Reasoning** (arXiv:2412.18547): Dynamically estimates a per-problem token budget based on difficulty, expressed as a natural-language prefix like "Think for at most 200 tokens"; applicable at inference time without retraining.[13]
- **Budget Guidance** (ICLR 2026, OpenReview): Introduces a lightweight gamma-distribution predictor that soft-guides token generation toward a target budget, achieving up to 26% accuracy improvement on tight budgets while using only 63% of full-thinking tokens.[14]
- **Universal tradeoff principle**: There is a universal accuracy-length tradeoff curve with a per-task "token complexity" threshold; beyond this threshold more tokens give no benefit. Empirically locate this threshold per difficulty tier and use it as the SFT token ceiling.[15]
- **DLER (Doing Length pEnalty Right)**: Identifies three RL failure modes under naive length penalties — large bias in advantage estimation, entropy collapse, and sparse reward — and addresses them jointly.[16]
- **Reward shaping for CoT stability**: Reward shaping is essential for stabilizing CoT length growth, as reasoning capabilities tend to emerge with training compute but are not guaranteed without it.[11][9]

***

## 3. RL: Reward Design, Hackability, and Code Execution

### Exact 8-Bit String Reward (Outcome Reward)

The cleanest reward is binary: the final predicted output bitstring matches the reference answer exactly. This is a crisp Python check (`predicted_byte == reference_byte`). RLVR using this signal has demonstrated reliable improvement on algorithmic and math tasks. The binary signal is robust against the most common reward hacking forms because it leaves no room for verbosity exploitation or format gaming. Use GRPO rather than PPO where possible — it is critic-free and memory-efficient, which matters for a 30B MoE model.[17][18][19][10]

### Per-Bit Correctness Reward — Hackability Analysis

Giving partial credit based on Hamming distance `r = (8 - popcount(y_hat XOR y)) / 8` is tempting for dense feedback but introduces hackability risks:

- **Bit-flip shortcuts**: The model can learn to output the all-zeros or all-ones byte and collect approximately 50% reward on average for uniformly random 8-bit functions.
- **ORM/PRM danger**: Research on math RL showed that even well-trained reward models can be exploited by repeating correct but unnecessary steps, worsening RL training. Per-bit rewards are softer targets with the same failure mode.[20][21]

Mitigations:

- **Wire-state process rewards**: Rather than rewarding correct output bits, reward correct intermediate wire values in the gate trace verified by the reference implementation. This is a PRM grounded in deterministic execution that cannot be hacked via bit-counting shortcuts. The K2V framework extends RLVR to process-level dense rewards by generating sub-task checklists, overcoming sparse-reward instability without human supervision.[22][20]
- **Entropy-based token weighting**: GTPO/GRPO-S (arXiv:2508.04349) assigns entropy-weighted per-token rewards, giving higher signal at pivotal junctures where model uncertainty is highest.[23][24]
- **Reward clipping (Delta technique)**: Cap the accumulative shaped reward to prevent runaway exploitation.[21][20]
- **PSPO (Potential-Shaped Policy Optimization, ICLR 2026)**: A critic-free framework that converts coarse scalar feedback into dense context-aware signals via a trainable 22.7M-parameter potential network, outperforming PPO/DPO/GRPO by up to 10 accuracy points on benchmarks.[25]

### RL with Code Execution as Verifier

The recommended reward pipeline:

1. Model emits a gate trace in structured format
2. Parse each gate declaration into a Python operator call
3. Execute against all K demonstration inputs in a sandbox
4. Compute fraction of wires correct across all demonstrations as dense intermediate reward
5. Run the query input through the trace; binary exact-match is the terminal reward

This combines RLVR's verifiability properties with execution-guided feedback from program synthesis. The TIPS paper showed that information-potential shaping — rewarding reasoning segments by how much they increase a teacher model's likelihood of the correct answer — improves stability significantly without a separate reward model.[26][19][27][17][6]

***

## 4. RL Gym Design

### Environment Specification

| Component | Design |
|-----------|--------|
| **State** | K demonstration pairs (x_i, y_i) plus query input x_q, all as 8-bit strings |
| **Action: direct** | Final 8-bit answer as binary or hex string |
| **Action: structured** | Sequential gate trace ending with answer token |
| **Reward: terminal** | Binary exact-match on query output |
| **Reward: dense** | Fraction of intermediate wire values correct across all demonstrations |
| **Episode done** | Answer token emitted or token budget exhausted |
| **Difficulty control** | K (number of demonstrations), DAG depth, operator set size |

### Action Representation Trade-offs

**Direct bitstring prediction** (action = `"0b10110100"`) is simple and provides a clean terminal reward, but gives the model no incentive to produce checkable intermediate reasoning. Under RL with only terminal rewards, the model may learn lookup-table shortcuts rather than generalizable simulation.

**Structured gate trace** (action = sequential gate declarations + final answer) forces explicit computation and enables wire-level process rewards. The CLRS Algorithmic Reasoning Benchmark (Velickovic et al., 2022) showed that intermediate "hint" supervision dramatically improves neural algorithmic reasoning accuracy, and the analogy to gate wire states is direct. The SAT CDCL scratchpad work at AITP 2025 showed that LLMs trained on structured solver traces achieve over 95% next-token accuracy in distribution and can solve approximately 35% of out-of-distribution instances.[28][29][30]

### Public Benchmarks Most Analogous to This Task

**Reasoning Gym (arXiv:2505.24760)** is the closest public match. It provides over 100 procedurally generated, algorithmically verifiable tasks spanning algebra, arithmetic, computation, cognition, geometry, graph theory, logic, and games. Its key innovation is generating virtually infinite training data with adjustable complexity. RLVR training on Reasoning Gym algorithmic tasks improves held-out algebra performance by up to 12% and overall algorithmic task performance by 7.4%. Bitwise operator puzzles would fit naturally in the "computation" category. The library is open source (`reasoning-gym` on GitHub/PyPI).[31][32][33]

**CLRS Algorithmic Reasoning Benchmark** (Google DeepMind, arXiv:2205.15659) covers 30 classical algorithms from CLRS with intermediate hint trajectories. It does not include bitwise operator inference specifically but includes bit manipulation-adjacent tasks. The hint format maps well to the gate trace design above.[29][30]

**ARC-AGI** (Chollet, 2019) requires deducing hidden transformation rules from a small number of input/output grid examples — structurally isomorphic to your bitwise puzzle setup. ARC-AGI remained unsolved by AI for five years; o3 reached 87% accuracy only with high-compute settings in late 2024. Neurally-guided program induction approaches for ARC (Ouellette, 2024) demonstrated that execution-guided feedback during program synthesis significantly improves out-of-distribution generalization.[34][35][36][37]

**LMRL-Gym** (arXiv:2022) provides multi-turn RL benchmarks for LLMs with offline and online value-based and policy-based RL methods, useful for adapting the bitwise puzzle to a multi-turn interactive format where the model can query additional examples.[38]

***

## 5. Key arXiv Papers

| Paper | arXiv ID | Relevance |
|-------|----------|-----------|
| Neural Combinatorial Logic Circuit Synthesis from Input-Output Examples (Belcak & Wattenhofer) | [2210.16606](https://arxiv.org/abs/2210.16606) | Differentiable gate synthesis from I/O examples; directly applicable as reference impl[1][2] |
| Circuit Transformer: A Transformer That Preserves Logical Equivalence | [2403.13838](https://arxiv.org/abs/2403.13838) | Generative LLM for circuits with equivalence-preserving decoding; MDP for circuit optimization[4] |
| Learning Boolean Circuits with Neural Networks (NeurIPS-adjacent) | [1910.11923](https://arxiv.org/abs/1910.11923) | Gradient-based learning of tree-structured Boolean circuits; local correlation theory[39][40] |
| Chain of Thought Empowers Transformers to Solve Inherently Serial Problems (ICLR 2024) | [2401.xxxx / OpenReview](https://openreview.net/pdf?id=3EWTEy9MTM) | CoT gives constant-depth transformers Boolean-circuit-size expressiveness[7] |
| Demystifying Long Chain-of-Thought Reasoning in LLMs | [2502.03373](https://arxiv.org/abs/2502.03373) | SFT + RL recipe; reward shaping for CoT length stability[9][8] |
| Reasoning Gym | [2505.24760](https://arxiv.org/abs/2505.24760) | 100+ procedurally generated RL tasks with verifiable rewards; closest public gym[32][33] |
| The CLRS Algorithmic Reasoning Benchmark | [2205.15659](https://arxiv.org/abs/2205.15659) | 30 classical algorithms with hint trajectories; neural algorithmic reasoning baseline[30][29] |
| RLVR Incentivizes Correct Reasoning in Base LLMs | [2506.14245](https://arxiv.org/abs/2506.14245) | RLVR extends reasoning boundary; CoT-Pass@K metric; training dynamics analysis[18] |
| On Designing Effective RL Reward at Training Time | [2410.15115](https://arxiv.org/abs/2410.15115) | Reward clipping and Delta techniques against reward hacking from shaped rewards[20][21] |
| Neural Algorithmic Reasoning (Velickovic et al., 2021) | [2105.02761](https://arxiv.org/abs/2105.02761) | Foundational survey of neural networks learning to execute algorithmic computation[41] |
| Generalization of LLMs in SAT Reasoning via Structured Scratchpad | AITP 2025 | Structured CDCL scratchpad with read/write actions; 95%+ in-distribution trace accuracy[28] |
| Neuro-Symbolic Data Generation for Math Reasoning (NeurIPS 2024) | [2412.04857](https://arxiv.org/abs/2412.04857) | Projected MCMC sampling in symbolic space for diverse, valid synthetic problems[42] |

***

## 6. Nemotron-3-Nano-30B: Architecture-Specific Considerations

### Architecture

Nemotron-3-Nano-30B is not a standard dense transformer. It is a **hybrid Mamba-2 + Transformer + MoE** architecture: 23 Mamba-2 and MoE layers combined with 6 Attention layers, with 128 experts per MoE layer plus 1 shared expert, activating 5 experts per token. Total parameters: 31.6B; active per token: approximately 3.5B. This hybrid structure supports a stated 1M-token context window, though in practice the NIM API enforces a 131K hard limit, with reliable performance below 128K tokens.[43][44][45][46]

### LoRA Target Modules and Limits

The default LoRA target modules for Nemotron-3-Nano are:

```
["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2", "in_proj", "out_proj"]
```

where `in_proj` and `out_proj` cover the Mamba-2 SSM layers and `linear_qkv`/`linear_proj` cover the 6 attention layers. This is a critical difference from pure-attention models: **LoRA must cover both transformer and Mamba layer projections to affect the full model**, because the 23 Mamba-2 layers handle the bulk of long-context sequence processing.[46]

Key LoRA constraints:

- **Mamba-2 LoRA support is experimental**: Some fine-tuning frameworks (Unsloth, NeMo Megatron Bridge) support it as of late 2025/early 2026, but merging LoRA back into Mamba layers requires special handling. Users have reported failures during LoRA merge for Mamba layers; the recommended workaround is to convert to Hugging Face format post-training before merging.[47][46]
- **MoE expert layers**: LoRA applied to `linear_fc1` and `linear_fc2` targets all 128 experts per layer but only updates the adapters, which is efficient. However, expert routing (the gating mechanism) is not typically LoRA-adapted, which means the model's expert selection behavior is frozen during fine-tuning. For a domain as specialized as bitwise simulation, this may limit adaptation.
- **Rank selection**: For a 30B MoE model with only 3.5B active parameters per token, ranks of 16–64 are appropriate. Rank 128 may cause instability. Amazon research on LoRA module selection found that `fc1`-only LoRA outperforms `qkv`-only for reasoning-intensive tasks, suggesting that targeting the feed-forward layers is more effective than attention-only adaptation.[48]
- **Memory**: 16-bit LoRA fine-tuning of Nemotron-3-Nano uses approximately 60GB VRAM. At rank 64 with all 6 target module types, this is feasible on 2x A100 80GB.[49]
- **Context length for long CoTs**: The model's architecture can theoretically handle the 1M token context; practically, limit training sequences to 32K–64K tokens for stability. For bitwise puzzles where traces are hundreds to low thousands of tokens, this is not a bottleneck.[50]

### Practical Recommendations for Nemotron Fine-Tuning

- Use **NeMo Megatron Bridge** or **Unsloth** for LoRA fine-tuning; both have verified support with the required Mamba-2 and MoE module handling.[51][52]
- Target all six module types: `["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2", "in_proj", "out_proj"]`.
- Use **rank 16–32** for L1/L2 curriculum SFT, scaling to **rank 64** for RL fine-tuning on L4.
- Use `use_gradient_checkpointing = "unsloth"` to handle long context efficiently.[50]
- Nemotron's built-in **reasoning ON/OFF mode and configurable thinking budget** can be used at inference to cap reasoning token length without additional training.[44]
- The MoE architecture means batch sizes are more flexible than a dense 30B model — throughput can be 3–4x higher than equivalent dense models, which helps RL rollout generation speed.[45][44]

***

## Summary of Recommendations

| Dimension | Recommended Approach |
|-----------|---------------------|
| Synthetic data | Enumerate L1/L2 exhaustively; sample DAGs for L3/L4; deduplicate by 256-bit truth-table hash |
| Canonicalization | Functional hash + structural sort of commutative operators |
| Difficulty tiers | 4 tiers by DAG depth (1, 2-3, 4-6, 7+) |
| Trace format | Step-labeled gate evaluations with binary + hex representation |
| SFT curriculum | 3-phase: L1/L2 SFT, L3 SFT+rationalization, L4 GRPO |
| Token budget | LCPO or Budget Guidance; target threshold per tier |
| RL reward | Binary exact-match terminal + wire-state process rewards; no raw Hamming shaping |
| Reward hacking | Use K2V/wire-process PRM; apply Delta clipping to any shaped signal |
| Code verifier | Python sandbox executing gate trace against all K demonstrations |
| Gym | Reasoning Gym-style with structured gate trace actions; K demonstration state |
| Nemotron LoRA | Rank 16–64; all 6 module types including in_proj/out_proj for Mamba; NeMo or Unsloth |