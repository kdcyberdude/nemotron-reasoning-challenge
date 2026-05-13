# Fake Calculator Puzzles with Unseen Operators: Handling Missing Information in LM Training

## Overview

The variant described here adds a qualitatively harder epistemic challenge to the base puzzle: the **test equation uses an operator symbol that never appeared in the k-shot exemplar block**. The model cannot deduce the operator from examples — it must recognize that deduction is impossible and reason under genuine ignorance. This report covers (1) data labeling and generation for "guess vs. deduce" splits, (2) SFT strategies for calibrated fallback reasoning, (3) RL under hypothesis ambiguity, (4) multi-step propose-verify gym design, and (5) 10 directly relevant arXiv papers.

***

## 1. Data: Guess vs. Deduce Splits and Calibrated Uncertainty Labels

### Defining the Split at Generation Time

The cleanest approach encodes the split as a **structural property of the episode** rather than a post-hoc annotation. Three episode types cover the full spectrum:

| Episode Type | Definition | Target behavior |
|---|---|---|
| **Deduce** | All k+1 equations share the same operator symbol | Infer rule from k exemplars, apply |
| **Ambiguous** | Multiple operators from the taxonomy are consistent with the k exemplars | Enumerate plausible hypotheses, hedge |
| **OOD/Guess** | Test symbol ∉ {training operator symbols} | Acknowledge ignorance, apply explicit default |

For the OOD/Guess class, annotate the gold answer with a **meta-label** distinguishing *"operator is recognized but unseen in exemplars"* (the model should state a default rule) from *"operator symbol is genuinely novel"* (the model should express uncertainty before guessing). This mirrors the epistemic/aleatoric uncertainty decomposition framework: epistemic uncertainty arises from model ignorance about the hidden rule, whereas aleatoric uncertainty arises from genuine under-specification of the task.[1][2]

A Python generator implementing this distinction:

```python
def sample_episode(taxonomy, known_ops, mode):
    if mode == "deduce":
        op = random.choice(known_ops)
        return build_episode(op, op)          # same op in exemplars and probe
    elif mode == "ood_guess":
        seen_op = random.choice(known_ops)
        unseen_sym = sample_novel_symbol()    # symbol not in training set
        return build_episode(seen_op, unseen_sym, swap_symbol=True)
    elif mode == "ambiguous":
        ops = find_consistent_ops(taxonomy, sample_k_equations())
        return build_ambiguous_episode(ops)
```

### Training on Calibrated Uncertainty Rather than a Single Default

Collapsing ambiguous episodes into a single hard label (e.g., "apply concat as default") forces false confidence on genuinely underdetermined inputs. The Soft-Label Training paper (arXiv:2511.14117) demonstrates empirically that training on the full annotation distribution rather than a collapsed majority label achieves 32% lower KL divergence from human annotations and 61% stronger correlation between model and annotation entropy, while matching hard-label accuracy. Applied here: for OOD/Guess episodes, annotate with a **distribution over candidate answers** (one per plausible default rule) rather than a single answer, and train with cross-entropy against the soft distribution.[3]

Alternatively, use the **Iterative Prompting epistemic uncertainty metric** (NeurIPS 2024): generate multiple completions of the probe equation, measure their mutual information (a computable lower bound on epistemic uncertainty), and attach this as a scalar confidence label. Train the model to verbalize a confidence score that correlates with this metric.[2][4]

### Recommended Dataset Split Ratios

For a balanced corpus of ~50K episodes:
- 60% **Deduce** (anchors in-distribution rule-following behavior)
- 20% **Ambiguous** (multi-hypothesis hedging behavior)
- 20% **OOD/Guess** (default/fallback behavior)

Within the OOD/Guess split, further distinguish by how recognizable the novel symbol is (e.g., a rotated known symbol vs. a completely alien glyph) to create a difficulty gradient.

***

## 2. SFT: Teaching Explicit Fallback Reasoning in CoT

### CoT Template for the OOD Case

The CoT format must include an **explicit recognition step** that the test operator was not demonstrated in the examples:

```
Given:
  17 ★ 34 = 1734
  9 ★ 5 = 95
  Probe: 12 ∇ 8 = ?

Step 1 – Identify operators in examples: only "★" appears.
Step 2 – Check: "∇" was NOT observed in the examples.
Step 3 – Rule deduction is impossible for "∇".
Step 4 – Apply default meta-rule: assume "∇" behaves like the most
          recent operator seen ("★" → digit-concat).
Step 5 – Apply: concat("12","8") = "128"
Answer: 128   [CONFIDENCE: LOW — operator ∇ was not demonstrated]
```

The explicit `[CONFIDENCE: LOW]` tag is trainable and can be evaluated at test time without a separate calibration head. This pattern is consistent with the IDEA framework (arXiv:2408.10455), which decomposes rule application into abduction–deduction–induction and explicitly models failure modes of each step.[5]

### Inductive Bias Risks and Mitigations

Teaching "if unseen op, apply concat as default" creates a **local inductive bias** that generalizes poorly if the actual test distribution has multiple plausible defaults. Three risks and mitigations:

| Risk | Symptom | Mitigation |
|---|---|---|
| **Default fixation** | Model always answers "concat" for any novel symbol | Randomize the default operator family per episode during training; no single family should be the universal default |
| **CoT faithfulness collapse** | Model writes "operator unseen → apply default" but the CoT is post-hoc rationalization of a memorized answer | Evaluate using causal CoT interventions: replace step 4's default rule with a wrong one and check if the final answer changes[6] |
| **Over-hedging** | Model expresses CONFIDENCE: LOW even on clearly deducible cases | Include explicit "deducibility check" in CoT: count how many distinct operators appear in exemplars vs. the test; hedge only when test op ∉ exemplar ops |

The compositional generalization analysis in arXiv:2502.04667 (ICLR 2026) provides theoretical support for the mitigation: CoT training enables OOD generalization by decomposing novel problems into compositions of simpler learned skills. If each operator family is a "skill," then an unseen operator can trigger compositional inference ("this resembles concat + offset, so try that combination") rather than a hard default rule — but only if the CoT was trained to explicitly compose sub-skills.[7]

***

## 3. RL: Ambiguous Hypotheses, Exploration, and Rejection Sampling

### Reward Design Under Multi-Hypothesis Ambiguity

When multiple operators \( h_1, h_2, \ldots, h_m \) are each consistent with all k training exemplars, the correct RL signal is **not** a single scalar +1/0 from one oracle answer. Instead:

1. **Set-valued reward**: generate the answer set \( \{f_{h_i}(\text{probe}) : i = 1 \ldots m\} \); award +1 if the model's output matches *any* element of this set. This avoids penalizing perfectly valid hypotheses that happen not to match the held-out "gold" one.[8]
2. **Hypothesis-conditioned reward**: award +1 for stating a consistent hypothesis *and* applying it correctly, even if the chosen hypothesis differs from the generator's ground truth.

For the pure OOD case (novel symbol), no element of the hypothesis set covers the test equation, so the reward must be **partial credit-based**: +0.5 for correctly recognizing non-deducibility + 0.3 for applying a consistent default + 0.2 for exact numeric match.

### Exploration vs. Exploitation in Ambiguous Rule Space

The VERL paper (arXiv:2509.23808, ACL 2026) reframes RLVR's exploration–exploitation trade-off entirely in hidden-state space. Rather than relying on token entropy (which measures next-token uncertainty, not hypothesis diversity), VERL uses **Effective Rank (ER)** of the hidden-state trajectory to quantify representational exploration. High ER means the model is activating diverse semantic directions — which maps exactly to "considering multiple competing hypotheses." VERL's key finding is that at the hidden-state level, exploration and exploitation can be *decoupled* and improved simultaneously. In practice: add VERL's ER/ERV auxiliary advantage signal on top of a standard GRPO loop; this discourages premature convergence to a single hypothesis when examples are genuinely ambiguous.[9][10][11]

### Rejection Sampling Fine-Tuning (RAFT) for Ambiguous Episodes

The RAFT/Reinforce-Rej analysis (arXiv:2504.11343) shows that GRPO's main advantage over vanilla policy gradient comes from discarding prompts where *all* rollouts are incorrect — not from reward normalization itself. For ambiguous episodes this has an important implication: prompts where *all* rollouts yield different answers (none matching any oracle in the hypothesis set) should still be retained rather than discarded, because the diversity of rollouts is itself a learning signal. The recommended recipe:[12]

```
1. Generate G=8 rollouts per ambiguous episode
2. Compute per-rollout reward (set-valued or partial credit)
3. Keep prompts where 1 ≤ # correct rollouts ≤ G−1 (frontier range)
4. For OOD episodes: also keep prompts where model correctly flags non-deducibility,
   even if final numeric answer is wrong
```

The **EEF (Exploring Expert Failures)** extension (arXiv:2504.13145) provides a complementary technique: mine failed rollouts for *beneficial intermediate actions* (e.g., a rollout that correctly identified the operator as unseen but then chose the wrong default). Include these partial-credit trajectories as positive examples up to the failure step. This is especially valuable for the OOD case where fully correct rollouts may be rare early in training.[13][14]

***

## 4. Multi-Step Propose-Verify Gym Environment

### Core Architecture

The environment should expose a **three-action API** that mirrors the natural reasoning decomposition:

```
Actions:
  1. PROPOSE_RULE(rule_string)   → env verifies rule on all k exemplars
                                   → returns: (n_consistent, n_total, counterexample | None)
  2. APPLY_RULE(rule_string, probe) → env executes rule on probe
                                      → returns: candidate answer
  3. SUBMIT(answer, confidence)  → env computes reward

Reward:
  +1.0  exact match on probe
  +0.5  correct non-deducibility flag for OOD episode
  +0.1  per exemplar successfully covered by PROPOSE_RULE
  −0.1  per PROPOSE step exceeding budget (≤3 proposals)
```

This three-phase structure directly maps to the abduction-deduction-induction loop. The counterexample returned by PROPOSE_RULE makes the verifier *informative* — not just a binary oracle but a feedback provider that steers hypothesis refinement. The PhysGym benchmark (arXiv:2507.15550) implements exactly this pattern for interactive physics-law discovery, controlling how much prior knowledge the agent has and evaluating performance separately across prior-knowledge levels. The 4-level prior-knowledge control (from "full prior" to "zero prior") maps cleanly to the deduce/ambiguous/OOD/guess episode types.[15][16][17][18]

### Python Tool Step for Operator Execution

Allowing the model to emit executable Python code as the APPLY_RULE action provides two advantages over text-only rule application: (a) the verifier can evaluate the code on all k exemplars simultaneously and return rich error messages; (b) the model can express complex operators (modular arithmetic, digit interleaving) that are error-prone to apply manually. The action-observation trajectory becomes:

```
Obs:   "17 ★ 34 = 1734 | 9 ★ 5 = 95 | Probe: 12 ∇ 8 = ?"
Act:   PROPOSE_RULE("lambda a,b: int(str(a)+str(b))")
Obs:   "Rule consistent with 2/2 exemplars. No counterexample."
Act:   APPLY_RULE("lambda a,b: int(str(a)+str(b))", probe=(12,8))
Obs:   "Result: 128"
Act:   SUBMIT(128, confidence="LOW: ∇ not observed in examples")
Reward: +0.8  (correct answer +1.0, but operator ∇ is novel → only +0.8
         because 'deduction impossible' was not explicitly stated first)
```

The ProRL Agent framework (arXiv:2503.18815) demonstrates that this test-driven, multi-turn tool-use training loop — where the agent iteratively writes verification scripts and validates against expected outputs — steadily improves performance under RL training. Pass@1 on Codeforces improved from 0.23 to 0.42 through this loop alone.[19]

***

## 5. Key arXiv Papers

| Paper | arXiv ID | Relevance |
|---|---|---|
| **OOD Generalization via Composition** — Induction heads in Transformers achieve OOD rule generalization by composing two self-attention layers; a shared latent subspace bridges in-dist and out-of-dist symbol mappings. Published in PNAS 2025. | [arXiv:2408.09503](https://arxiv.org/abs/2408.09503)[20] | Mechanistic explanation of why compositional CoT helps for unseen operators |
| **Compositional Generalization via CoT Training** — Formal proof that CoT-trained models decompose OOD tasks into compositions of learned sub-skills; non-CoT models fail on unseen compositions. ICLR 2026. | [arXiv:2502.04667](https://arxiv.org/abs/2502.04667)[7] | Theoretical grounding for CoT design with unseen operators |
| **Soft-Label Training Preserves Epistemic Uncertainty** — Training on annotation distributions (vs. collapsed hard labels) achieves 32% lower KL and 61% better correlation with human uncertainty on ambiguous inputs. | [arXiv:2511.14117](https://arxiv.org/abs/2511.14117)[3] | Data labeling strategy for ambiguous/OOD episodes; alternative to hard default annotation |
| **From Entropy to Calibrated Uncertainty** — Three-stage pipeline: entropy-based uncertainty scoring → Platt calibration → RL post-training with calibrated verifiable reward; generalizes to unseen tasks. | [arXiv:2603.06317](https://arxiv.org/abs/2603.06317)[21] | Calibrated uncertainty as a trainable RL reward; matches the confidence-tagging CoT template |
| **Iterative Prompting for Epistemic Uncertainty** — Information-theoretic metric (mutual information of iterative responses) reliably detects high epistemic uncertainty; distinguishes hallucinations from genuine multi-answer ambiguity. NeurIPS 2024. | [arXiv:2406.02543](https://arxiv.org/abs/2406.02543)[2][22] | Epistemic uncertainty measurement for "guess" annotation without human labels |
| **A Survey on Hypothesis Discovery and Rule Learning with LLMs** — Comprehensive taxonomy of abduction-deduction-induction methods; covers multi-hypothesis verification, program execution loops, and calibration gaps. | [arXiv:2505.21935](https://arxiv.org/abs/2505.21935)[15][16] | Literature map; covers propose-and-verify gym architectures |
| **VERL: Beyond the Exploration-Exploitation Trade-off** — Uses hidden-state Effective Rank to decouple exploration and exploitation in RLVR; 21.4% gain on Gaokao 2024; plugs into GRPO/PPO. ACL 2026 Findings. | [arXiv:2509.23808](https://arxiv.org/abs/2509.23808)[9][11] | Exploration strategy for ambiguous rule spaces where multiple hypotheses are valid |
| **A Minimalist Approach to LLM Reasoning (RAFT / Reinforce-Rej)** — Shows rejection sampling (RAFT) matches GRPO; proposes Reinforce-Rej that filters both all-correct and all-incorrect prompts; improves KL efficiency. | [arXiv:2504.11343](https://arxiv.org/abs/2504.11343)[12][23] | Practical RL recipe for ambiguous episodes where some rollouts are partially correct |
| **PhysGym: Interactive Physics Discovery with Controlled Priors** — Benchmark for LLM agents that must discover physical laws by probing environments, with 4 levels of prior knowledge control; evaluates what is learned from interaction vs. memorized. | [arXiv:2507.15550](https://arxiv.org/abs/2507.15550)[17][24] | Direct gym architecture template for propose-verify environments with prior-knowledge levels |
| **EEF: Exploring Expert Failures for Rejection Sampling Fine-Tuning** — Mines beneficial intermediate actions from failed expert trajectories; solves previously unsolvable OOD subtasks; 62% win on WebShop vs. 53.6% for standard RFT. | [arXiv:2504.13145](https://arxiv.org/abs/2504.13145)[13][14] | Training on partial-credit trajectories where rule recognition is correct but default is wrong |
| **On the OOD Generalization of CoT Reasoning in Multimodal LLMs** — Rigorous evaluation of CoT OOD generalization on planning tasks; finds combining multiple text formats yields the best non-trivial OOD generalization; purely text models outperform vision. | [arXiv:2602.15460](https://arxiv.org/abs/2602.15460)[25] | Empirical evidence that CoT OOD generalization is limited; motivates explicit fallback training |

***

## Implementation Checklist for the Unseen-Operator Variant

1. **Episode tagging**: attach `episode_type ∈ {deduce, ambiguous, ood_guess}` to every training example at generation time, driven by structural properties of the operator sets.
2. **Gold labels**: use soft-label distributions (one probability per plausible default) rather than single hard labels for ambiguous and OOD episodes; train with soft cross-entropy.
3. **CoT template**: include an explicit "deducibility check" step that names the test operator and checks its presence in the exemplar block; append `[CONFIDENCE: HIGH/LOW/UNKNOWN]` to all answers.
4. **SFT bias check**: after each SFT epoch, evaluate the rate of CONFIDENCE: LOW on *deduce* episodes (should be < 5%) and CONFIDENCE: HIGH on *ood_guess* episodes (should be < 5%). Over-hedging is as harmful as overconfidence.
5. **RL reward**: implement set-valued reward for ambiguous episodes and partial-credit reward for OOD episodes; do not discard OOD episodes from GRPO groups even when all rollouts are numerically wrong.
6. **Gym**: implement three-action API (PROPOSE_RULE, APPLY_RULE, SUBMIT) with Python exec oracle; return counterexamples from PROPOSE_RULE to make the verifier informative; track prior-knowledge level (deduce/ambiguous/ood) as a separate axis in evaluation.