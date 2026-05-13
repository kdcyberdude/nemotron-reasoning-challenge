# OOD / Unknown-Operator Generalization for Symbolic Puzzle LMs

## Executive Summary

The core challenge addressed here is harder than the standard symbolic puzzle training problem: at inference time, a query may use an operator or pattern that was **never demonstrated** in the puzzle's I/O examples and was not present in any training puzzle. The model must either (a) apply a correct default rule or (b) emit a calibrated abstention rather than a hallucinated confident answer. This is strong out-of-distribution (OOD) behavior. The Kaggle competition framing adds a hard constraint: the base model is frozen, and only a LoRA adapter is tunable, making architectural solutions (e.g., adding gating heads at pretraining time) unavailable. The strategies below are organized to respect this constraint throughout.

***

## 1. Data: Safe Fallbacks Without Wrecking the Deduction Cases

### 1.1 The Core Tension

A naïve fix — adding many "unknown operator → UNKNOWN" training examples — reliably suppresses false positives on OOD queries but simultaneously **teaches the model to hedge on easy in-distribution cases**, dragging down deduction accuracy. The literature frames this as the helpfulness–truthfulness trade-off, formalized by the F1-rel metric (harmonic mean of F1-ans and F1-abs).[1][2]

The key insight is that the model should learn *when* it does not know, not just *that* it sometimes does not know. This requires fine-grained signals, not a coarse "add negative examples" approach.

### 1.2 Data Construction for the Fallback Class

Construct a separate **OOD-trigger dataset** alongside the normal deduction dataset:

- **Underspecified I/O puzzles**: generate puzzles where the provided examples are consistent with 2+ equally valid rules (e.g., the same I/O set could arise from a rotate rule *or* a mirror rule). Label these as `AMBIGUOUS` rather than forcing a single correct answer.
- **Out-of-grammar queries**: after defining the operator vocabulary used in training, generate queries where the query symbol belongs to a held-out operator class. Label these `UNKNOWN`.
- **Adversarial near-misses**: take a known rule and perturb one I/O pair to be inconsistent with it, but consistent with no clean rule. Label `CONTRADICTION`.

The proportion of these fallback examples in the SFT mix matters enormously. Research on SFT dataset mixtures shows that general abilities saturate and conflicts emerge when a minority class exceeds ~20–25% of the total training data. A safe starting ratio is 10–15% fallback examples, with this fraction held fixed across epochs and not allowed to grow via oversampling.[3]

### 1.3 Mixture-of-Experts / Gated Heads (LoRA-Compatible Variants)

Full MoE architectures require pretraining and are unavailable in a frozen-base Kaggle setting. However, a **LoRA-level routing mechanism** is feasible:

- **Symbolic-MoE with LoRA adapters**: train multiple LoRA adapters, each specialized on a different operator family (e.g., one for positional transforms, one for lookup-based operators, one for the fallback class). At inference, a lightweight router — a separate small MLP or even a cosine similarity score over the prompt embedding — selects which adapter to apply or combines them via a weighted sum. This approach has been validated: instance-level expert selection via skill-based routing substantially improves performance on heterogeneous reasoning tasks compared to single-adapter baselines.[4]
- **LoRA rank differentiation**: allocate higher rank to the adapter covering the fallback / OOD class, since it must cover a wider variety of behaviors (abstain, hedge, explain absence). A Mixture of Rank-Wise Experts (MoRE) decomposition exploits this, activating fine-grained rank-level sub-experts based on input semantics.[5]
- **Practical limitation**: routing adds inference-time overhead and a new hyperparameter (number of adapters). For a Kaggle competition with a leaderboard timeout, a single LoRA adapter trained with a balanced mixture (Section 1.2) is usually more practical; multi-adapter routing is a secondary refinement worth ~1–2% accuracy.

### 1.4 Overfitting Risk in the Small Fallback Regime

With only ~few hundred OOD training examples, a LoRA adapter can memorize specific OOD puzzle surface forms rather than learning the abstract "I cannot determine the rule" behavior. Counter-measures:

- Use **distinct symbol vocabularies** for training vs. validation OOD puzzles so the model cannot memorize which symbols trigger abstention.
- Include OOD examples where the *query format* is identical to in-distribution but the *rule family* is novel — this ensures the model learns to read evidence rather than trigger on surface cues.
- The meta-learning result from MIND/MAML literature is directly applicable here: models fine-tuned with explicit meta-learning objectives (learn-to-generalize across tasks) substantially outperform standard SFT for OOD deductive reasoning, especially in low-data regimes. A MAML-style inner-outer loop over LoRA adapters is achievable on a Kaggle-scale budget.[6][7]

***

## 2. SFT vs. RL: The Plateau and When RL Helps

### 2.1 The SFT Plateau

The SFT plateau for structured symbolic tasks is empirically well-documented: training loss continues to decrease while validation accuracy on hard cases (OOD operator, ambiguous evidence) stops improving or regresses. This happens because:[8]

1. SFT on a static dataset exhausts the high-confidence I/O-to-rule mappings quickly; remaining hard cases require reasoning steps not represented in the training data.
2. The model begins to fit the *format* of the CoT trace (correct tag structure, correct answer token) rather than the *content*, allowing it to mimic the output distribution without internalizing the rule-checking procedure.
3. In the OOD class specifically, the "correct" fallback answer (`UNKNOWN`) has no distinctive surface features — the model has no statistical advantage from memorization and must genuinely reason about evidence absence.

A practical diagnostic: run your SFT checkpoint on a held-out rule-family set and plot the confusion matrix. If the off-diagonal mass concentrates in "predicted deduced rule → actually unknown operator" cells, you have a false-confidence plateau requiring RL intervention.

### 2.2 When RL with a Verifier Helps

RLVR lifts the SFT plateau for OOD/unknown-operator behavior in three specific ways:

1. **It rewards correct abstentions explicitly**: a Python checker that returns +1 for correct `UNKNOWN` outputs on OOD puzzles creates a training signal that SFT cannot provide through cross-entropy alone, since the model never observes these examples in the teacher's rollouts.[9][10]
2. **It provides counterfactual credit assignment**: GRPO's group-relative advantage estimator means the policy is penalized not just for wrong answers but for *less confident* correct answers relative to its own group. This pushes the policy toward cleaner, more decisive outputs on both deduction and abstention cases.[11][9]
3. **It avoids catastrophic forgetting of deduction cases**: unlike auxiliary SFT loss, RLVR naturally maintains the deduction-accuracy floor via the KL penalty against the SFT reference policy. BeamPERL (frozen base + LoRA RLVR) achieves 66.7% Pass@1 improvement over the base model with exactly this setup, though the paper also warns that *continued* optimization past the sweet spot degrades robustness.[12][13]

**The key finding from BeamPERL directly relevant here**: intermediate checkpoints yield the strongest reasoning; over-training a LoRA adapter with binary RL rewards produces procedural templates that generalize compositionally (e.g., to more examples of the same operator) but fail under topological shifts (new operator family). **Stop RL training at the checkpoint that maximizes the harmonic mean of deduction F1 and abstention F1**, not pure reward.[13]

### 2.3 Pessimistic / Conservative Decoding

Conservative decoding is a practical inference-time technique that does not require retraining and is Kaggle-safe (no adapter changes):

- **Best-of-N with disagreement filter**: sample N completions (typically 8–16), extract the answer token from each, and output the majority answer *only if* disagreement is below a threshold. If answers split (e.g., 5 say "rotate", 3 say "UNKNOWN"), output `UNKNOWN` or a low-confidence answer rather than the plurality. This approach is supported by conformalized abstention research: treating uncertainty as an RL-tunable threshold (conformal abstention policy, CAP) rather than a fixed quantile significantly improves AUROC for OOD detection.[14][15]
- **G-NLL pessimistic scoring**: instead of greedy decoding, score completions by the negative log-likelihood of the most likely output sequence and reject low-confidence completions. G-NLL is a theoretically principled uncertainty measure that achieves SOTA uncertainty estimation with a single decode pass, making it practical within Kaggle time limits.[16]
- **Contrastive Search**: research shows Contrastive Search produces better uncertainty estimates than standard beam search on average across alignment-tuned models. It can be dropped in as a decoding parameter swap (no retraining required).[17][18]

***

## 3. RL Environments That Expose "Unknown Operator"

### 3.1 Including Unknown-Operator in the Observation Space

Standard RL gym designs (as in Reasoning Gym) expose only the I/O examples as the observation. For OOD behavior, the observation should additionally include:

- **A grammar token set**: a list of operator names seen during training, passed explicitly in the system prompt. The model can then actively check whether the inferred rule falls within the known grammar.
- **A confidence channel**: after each reasoning step, the model emits a self-assessed confidence token ("sure" / "unsure") alongside its candidate rule. The verifier scores not just the final answer but the alignment between this confidence token and the actual correctness of the answer — exactly the FISCORE mechanism.[19][1]
- **A tool call for rule validation**: the optional REPL tool (discussed in the previous report) is particularly valuable here. The model can call `check_rule_in_grammar("operator_name")` before committing to an answer, and the gym returns a boolean. This prevents the model from outputting a rule it has hallucinated from pretraining.

### 3.2 Reward Design for OOD Episodes

The reward function for a gym that includes OOD puzzles:

```
R = 1.0   if answer == ground_truth  (deduction correct OR abstention correct)
R = -0.5  if answer is a confident deduction AND ground_truth is UNKNOWN  (false confidence)
R = -0.2  if answer is UNKNOWN AND ground_truth is a specific rule  (over-abstention)
R = 0.0   for format violations
```

The asymmetric penalty (-0.5 for false confidence vs. -0.2 for over-abstention) reflects competition scoring: a wrong confident answer in a puzzle with a hidden rule is typically penalized more heavily than a cautious abstention. Adjust this asymmetry to match the actual competition scoring function.

One critical pitfall: if the OOD fraction is small (~10%), GRPO's group-relative advantage will effectively zero out the learning signal on OOD episodes because the group variance is dominated by in-distribution outcomes. **Force-mix OOD and in-distribution prompts within each GRPO group** by constructing each group of G completions to include at least one OOD prompt. This ensures OOD episodes always have non-zero relative advantage.

### 3.3 Meta-Learning as the RL Outer Loop

For stronger OOD generalization, structure the RL training as a meta-RL problem rather than standard RLVR:

- **Inner loop**: GRPO updates the LoRA adapter on a batch of same-family puzzles.
- **Outer loop**: evaluates the updated adapter on a held-out *different* family (including OOD) and backpropagates a meta-gradient through the inner update.

This MAML-style setup for LLMs has been shown to produce substantially stronger OOD generalization in low-data regimes for syllogistic reasoning tasks (1.5B–7B models outperforming GPT-4o and o3-mini on held-out rule families). The LoRA constraint is compatible with MAML-style first-order approximations (FOMAML), which avoid computing second-order gradients.[6]

In-context meta-learning (no gradient update at inference) is the simpler alternative: MIND (Meta-learning for In-context Deduction) shows that meta-training an LLM to apply deductive rules from demonstrations generalizes effectively to novel rule structures. For a frozen base, this means curating the in-context demonstration set to include at least one explicit "unknown operator → abstain" example per prompt, which serves as a soft prior toward conservative behavior.[7]

***

## 4. arXiv Reading List: OOD, Incomplete Specs, Option Models

### OOD Generalization for LLMs

**1. Out-of-distribution generalization via composition: induction heads in Transformers** (arXiv:2408.09503, PNAS 2025)
The mechanistic explanation for how LLMs handle OOD tasks involving hidden rules, including symbolic reasoning: OOD generalization is *tied to compositional structure* achieved through induction heads (attention circuits that compose two self-attention layers via a shared latent subspace). The key actionable finding: LLMs that perform well on OOD symbolic I/O tasks do so by matching latent subspaces between layers. This means the LoRA adapter should be placed on attention layers, not just FFN layers, to support this mechanism.[20][21]
Link: https://arxiv.org/abs/2408.09503

**2. On the Out-of-Distribution Generalization of Reasoning in Multimodal LLMs** (arXiv:2602.15460)
Finds that CoT reasoning improves in-distribution generalization but OOD generalization remains "very limited in most cases when controlling for trivial matches with the ID data". Crucially, reasoning traces that **combine multiple text formats** yield the best non-trivial OOD generalization. For symbolic puzzles, this suggests diversifying CoT format (table form, step-by-step prose, and structured rule hypothesis) rather than standardizing to a single template.[22]
Link: https://arxiv.org/abs/2602.15460

**3. Can In-Context Learning Really Generalize to OOD Tasks?** (OpenReview, ICLR)
Proves theoretically and empirically that ICL selects a function within the *pretraining hypothesis space* rather than learning genuinely novel functions. For unknown operators outside the pretraining vocabulary, this implies ICL alone will fail. Fine-tuning (even LoRA) is necessary to expand the hypothesis space toward new operator families.[23]
Link: https://github.com/NOVAglow646/ICL-OOD

### Abstention and Conservative Decoding

**4. Teaching LLMs to Abstain via Fine-Grained Semantic Confidence Reward (FISCORE)** (arXiv:2510.24020, ICLR 2026 under review)
Proposes an RL framework using GRPO where the reward is based on semantic clustering of G rollouts: if the model's expressed confidence ("sure"/"unsure") matches the semantic consensus across rollouts, it receives a positive reward. Importantly, an accuracy reward prevents reward hacking (the model cannot abstain on everything). The F1-rel metric (harmonic mean of helpfulness F1 and truthfulness F1) is the cleanest evaluation framework for mixed deduction + abstention tasks.[1][19]
Link: https://arxiv.org/abs/2510.24020

**5. CAP: Conformalized Abstention Policies for Context-Adaptive Risk Management** (OpenReview)
Integrates conformal prediction with deep RL to learn per-instance abstention policies that dynamically select the conformal risk level for each input, rather than using a globally fixed threshold. Maintains 90% coverage while improving hallucination detection AUROC by 22.2% and reducing calibration error by 70%+. The key insight for symbolic puzzles: the abstention threshold should be *input-specific*, not a fixed scalar, and can be learned with RL.[15]
Link: https://openreview.net/forum?id=DA1ELJTudh

**6. Rethinking Uncertainty Estimation in LLMs (G-NLL)** (OpenReview)
Shows that the negative log-likelihood of the most likely output sequence (G-NLL, computable from greedy decoding) is a theoretically principled uncertainty measure that matches or exceeds ensemble-based methods while requiring only a single forward pass. Directly actionable: use G-NLL as the abstention trigger at inference time in a Kaggle competition where compute budget is limited.[16]
Link: https://openreview.net/pdf?id=wdhruVcRx1

### Meta-Learning for OOD Rule Induction

**7. Teaching Small LLMs to Learn Logic through Meta-Learning (MIND)** (arXiv:2505.14313, NeurIPS 2025)
Shows that few-shot meta-learning applied to syllogistic reasoning tasks causes small models (1.5B–7B parameters) to extract abstract inference rules rather than memorizing within-task patterns. Meta-learned models outperform GPT-4o and o3-mini on OOD rule families. Especially pronounced in low-data regimes — the primary regime of concern here. The method uses MAML-style task batching, compatible with LoRA.[7][6]
Link: https://arxiv.org/abs/2505.14313

**8. The Hidden Cost of Meta-Training with Excessive CoT Examples** (arXiv:2512.05318)
Demonstrates that meta-training LLMs (Qwen-2.5 series) to perform symbolic reasoning *without* requiring CoT exemplars at test time improves OOD generalization for domain-specific symbolic queries. Excessive CoT during meta-training creates brittle reasoning that fails when the query pattern departs from the CoT format. Actionable: meta-train some fraction of examples with a "silent" reasoning budget (forced short CoT), not just full chain-of-thought.[24]
Link: https://arxiv.org/abs/2512.05318

### RL with Incomplete / Underspecified Rewards

**9. BeamPERL: Parameter-Efficient RL with Verifiable Rewards** (arXiv:2603.04124)
The closest existing paper to the exact Kaggle setup: a 1.5B-parameter frozen base model with a LoRA adapter trained via binary RLVR. The central finding is that outcome-level RL induces *procedural templates* rather than true rule internalization. Generalization is *anisotropic*: compositional generalization (more examples of known operators) works well; topological shifts (unknown operators) fail. Intermediate checkpoints generalize better than fully-converged ones. The paper recommends pairing verifiable rewards with structured reasoning scaffolding (CoT templates that explicitly enumerate rule candidates) to move beyond template matching.[12][13]
Link: https://arxiv.org/abs/2603.04124

**10. Reward Modeling for RL-Based LLM Reasoning: RARL Framework** (arXiv:2602.09305)
Provides a taxonomy of reward mechanisms and analyzes reward hacking as a pervasive failure mode in RLVR. The RARL (Reasoning-Aligned RL) framework is most relevant for the incomplete-specification problem: when the verifier only checks the final answer token and the operator category is unknown, the verifier effectively has an incomplete specification. The paper recommends process-level reward signals (verify intermediate reasoning steps, not just final answers) as a partial fix, though it notes their advantage over outcome-level rewards is limited at scale.[25]
Link: https://arxiv.org/abs/2602.09305

### Option Models / Hierarchical RL

**11. LLM as Meta-Controller with Option Policies** (arXiv:2502.19500)
Proposes a hierarchical agent where an LLM meta-controller selects macro-actions (options), and tool-augmented LLM sub-policies execute them. For the OOD symbolic puzzle setting, this maps directly: the meta-controller decides at the episode level whether to (a) execute a deduction option, (b) execute an ambiguity-resolution option (request more examples), or (c) emit an abstention. This is a principled alternative to a single flat policy and is especially valuable when the competition allows multiple answer attempts.[26]
Link: https://arxiv.org/abs/2502.19500

**12. Rule-Based Rewards for Language Model Safety** (arXiv:2411.01111)
Proposes fine-grained, composable RL rewards using rule descriptions and an LLM grader. Achieves F1 = 97.1 on safety behavior vs. 91.7 for human-feedback baselines. Directly applicable to the fallback class: instead of a single binary reward for correct abstention, define a small set of composable rules ("abstain when no rule covers all examples", "abstain when examples are mutually inconsistent") and grade each separately. This provides a richer reward signal than binary 0/1 without the partial-credit hacking risks described in the companion report.[27]
Link: https://arxiv.org/abs/2411.01111

***

## Actionable Summary for Kaggle (Frozen Base, LoRA Adapter)

| Stage | Action | Key Risk | Mitigation |
|---|---|---|---|
| Data | 10–15% fallback examples with distinct symbol vocab | Fallback class triggers on surface features, not evidence | Use unseen symbols for OOD; test with known-symbol OOD puzzles |
| SFT | Meta-learning task batching (MAML/FOMAML over LoRA) | LoRA overfits to task format, not rule structure | Low-data meta-batching; monitor OOD validation set independently |
| SFT | Include "silent" (short CoT) examples alongside full CoT | Over-reliance on long CoT format fails on novel operators | 20–30% short-CoT examples in training mix |
| RL | GRPO with asymmetric rewards (-0.5 for false confidence) | Group signal collapses; OOD episodes under-weighted | Force-mix OOD + in-distribution within each group |
| RL | Stop at intermediate checkpoint, not max reward | Over-trained LoRA produces procedural templates (BeamPERL finding) | Track harmonic mean of deduction F1 and abstention F1; early stop on that |
| Inference | Best-of-N with disagreement filter OR G-NLL threshold | Fixed threshold miscalibrated across puzzle families | Learn per-family thresholds if evaluation permits; otherwise use G-NLL |
| Inference | In-context meta-learning: include 1 "unknown → abstain" demo per prompt | Model ignores the demo if it conflicts with memorized rule | Use a demo from a structurally distinct rule family as the OOD exemplar |