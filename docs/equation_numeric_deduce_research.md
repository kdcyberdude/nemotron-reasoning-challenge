# Training LMs on Fake Calculator Puzzles: Synthetic Data, SFT/LoRA, RL, and Gym Design

## Overview

"Fake calculator" puzzles — digit-level equations with a hidden operator (concat, digit-reverse, modular arithmetic, etc.) — are a compact instance of **few-shot rule induction**: the model must deduce a latent transform from k exemplar equations and apply it to a held-out probe. This report synthesizes best-practice methods for (1) synthetic data generation, (2) SFT/LoRA fine-tuning with chain-of-thought, (3) RL with sparse/shaped rewards, (4) RL gym environment design, and (5) directly relevant arXiv papers — with a bias toward single-GPU, LoRA ≤ rank-32 setups.

***

## 1. Synthetic Data: Sampling, Difficulty Balancing, and Program Verification

### Rule Family Design

The cleanest architecture mirrors Enigmata and Reasoning Gym: separate each puzzle type into a **generator** (samples a concrete instance) and a **verifier** (deterministically checks the answer). For fake-calculator puzzles, define an explicit **operator taxonomy** first:[1][2]

- **Concatenation family**: digit-concat, reverse-concat, interleave digits
- **Position family**: take Nth digit, sum of digits, digit product
- **Modular family**: sum mod k, XOR of digits, digit-wise wrap
- **Mixed family**: compose two simpler operators (concat then reverse)

Within each family, parameterize by operand magnitude (2-digit vs. 4-digit), number of examples k shown (2–8), and whether the operator is unary or binary. Sampling one random operator per episode and generating equations via a Python expression evaluator creates a reproducible, program-verified dataset — the exact strategy used by Reasoning Gym's 100+ generators.[3]

### Difficulty Balancing

Difficulty in this domain has three axes:
- **Equation complexity**: number of distinct operands, digit length
- **k (shots)**: fewer exemplars increase ambiguity
- **Operator compositionality**: single vs. chained operators

The **Self-Evolving Curriculum (SEC)** paper (arXiv:2505.14970) treats difficulty categories as arms in a non-stationary Multi-Armed Bandit problem and uses absolute policy-gradient advantage as a proxy for immediate learning gain. This is directly applicable: track per-category rolling accuracy; when a category saturates (accuracy > 0.85), shift probability mass toward harder categories. The result is better generalization to out-of-distribution, harder instances compared to random or manual curricula.[4][5]

For initial SFT warm-up, the CRV system (EMNLP 2025) showed that training on *medium-difficulty* CoT samples — neither too easy nor too hard for the student model — maximizes downstream reasoning improvement for small models like Qwen2.5-7B. Filter your dataset into easy/medium/hard strata using a cheap reference model's pass@1, then oversample the medium stratum.[6]

### Program Checker / Verifier

Always verify every training example with a Python oracle before inclusion in the corpus:

```python
def verify_example(operator_fn, operands, claimed_answer):
    return operator_fn(*operands) == claimed_answer

# Example for digit-concat operator
def digit_concat(a, b):
    return int(str(a) + str(b))
```

Run this as a post-generation filter. Because the operators are fully deterministic, the verifier costs microseconds and achieves 100% precision — far better than asking an LLM to verify. Set a consistency flag: discard any problem where **all** k exemplars are satisfiable by more than one operator family from your taxonomy (ambiguous supervision). In practice, adding one "confounding near-miss" equation forces the model to distinguish subtly different rules, which hardens the dataset productively.[7]

### Anti-Memorization Sampling

To prevent the model from memorizing specific operand pairs, sample operands from a held-out numerical range for the test split (e.g., train uses operands 10–499, test uses 500–999). Additionally, randomize surface presentation: swap operand order, vary how the equation is verbalized (``"17 ★ 34 = 1734"`` vs ``"The result of applying the rule to 17 and 34 is 1734"``), and shuffle the k exemplars. This mirrors the deduplication and pattern-based filtering strategies shown to reduce memorization by up to 80% in fine-tuning settings.[8][9]

***

## 2. SFT / LoRA Training

### Chain-of-Thought Format

The training target should mirror a human solver's internal monologue. A canonical CoT for one example:

```
Given:
  3 ★ 5 = 35
  12 ★ 7 = 127
  4 ★ 22 = 422

Step 1 – Hypothesize: outputs look like the digits of A followed by digits of B.
Step 2 – Verify on example 1: concat("3","5") = "35" ✓
Step 3 – Verify on example 2: concat("12","7") = "127" ✓
Step 4 – Verify on example 3: concat("4","22") = "422" ✓
Step 5 – Apply to probe: 9 ★ 18 = concat("9","18") = "918"
Answer: 918
```

The explicit *verify-each-example* loop is critical: it teaches the model the abduction–induction–deduction cycle formalized in the IDEA framework (ACL 2025, arXiv:2408.10455). Without this, SFT models short-circuit to pattern-matching the answer without articulating the rule.[10]

### LoRA Configuration for Single GPU

For 7B–14B models on a single A100/4090 (24–40 GB):

| Parameter | Recommended Value |
|---|---|
| LoRA rank (r) | 16–32 |
| LoRA alpha | 2× rank |
| Target modules | `q_proj`, `v_proj`, `up_proj`, `gate_proj` |
| Quantization | 4-bit QLoRA (bitsandbytes) |
| Batch size | 4–8 with gradient accumulation × 4 |
| Sequence length | ≤ 1024 tokens |

LoRA rank ≤ 32 with 4-bit QLoRA keeps memory under 16 GB even for Qwen2.5-14B. One key finding from the GRPO + reflection paper (arXiv:2603.14041): full-parameter SFT outperforms LoRA on reasoning benchmarks if compute allows, but LoRA + GRPO is a strong alternative when parameter budgets are constrained.[11][12][13][14]

### Hard-Example Mining

After an initial SFT pass, compute per-example **min-logprob** (the log probability of the lowest-probability token in the gold CoT). Examples with very low min-logprob are the hardest for the model — exactly the ones where it is most uncertain about which reasoning step to take. Collect these into a "hard replay" buffer and upsample in subsequent training epochs. This is analogous to hard negative mining in retrieval and has direct support in the CogPO framework.[6]

An alternative: use the model's own pass@k (k=4–8 rollouts) to classify each puzzle. Examples where pass@k is in [0.2, 0.8] are "on the frontier" — not trivial, not impossible. This is the heuristic used to select training problems in the SEC curriculum.[15]

### Avoiding Memorization of Operand IDs

Beyond range-splitting, three additional techniques are relevant:

1. **Randomized Masked Fine-Tuning (RMFT)** (arXiv:2512.03310): randomly mask 15–25% of operand tokens during training with a `[MASK]` placeholder, forcing the model to rely on operator structure rather than memorizing (A, B) → answer mappings. Achieves >80% reduction in extraction rate with only ~6% perplexity increase.[9]
2. **Semantic deduplication**: remove training instances where the (operator, digit-pattern) combination is identical to a test instance.[8]
3. **Operand jitter**: at training time, add ±1 perturbation to operands and recompute answers programmatically, then treat the perturbed version as a new training example. This doubles data diversity at zero annotation cost.

***

## 3. Reinforcement Learning

### Sparse Exact-Match Reward (Baseline)

The simplest and most robust reward is binary: +1 if the final answer exactly matches the oracle, 0 otherwise. This is the Reinforcement Learning with Verifiable Rewards (RLVR) paradigm pioneered by DeepSeekMath (arXiv:2402.03300) and used in DeepSeek-R1. Because fake-calculator answers are integers (no floating-point ambiguity), exact match is unambiguous and immune to reward hacking.[16][7]

### GRPO vs PPO for Single GPU

GRPO (introduced in arXiv:2402.03300) eliminates the separate value network (critic) that PPO requires. For PPO, the training loop requires four models simultaneously: policy, reference policy, reward model, and critic — consuming ~4× VRAM of a single model. GRPO replaces the critic with group-normalized advantages:[17][16]

\[
\hat{A}_i = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r})}
\]

where \(\mathbf{r}\) is the vector of rewards for a group of G rollouts from the same prompt. At rank-16 LoRA on a 7B model, GRPO fits comfortably on a single 24 GB GPU while PPO typically requires at least two.[18][19]

**Practical GRPO setup with TRL:**

```python
from trl import GRPOTrainer, GRPOConfig

config = GRPOConfig(
    num_generations=8,          # G rollouts per prompt
    max_new_tokens=512,
    reward_funcs=[exact_match_reward],
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
)
trainer = GRPOTrainer(model=model, ref_model=ref_model, config=config,
                      train_dataset=dataset, peft_config=lora_config)
```

Hugging Face's TRL provides a ready GRPO implementation tested on math tasks.[18]

### DPO / Step-DPO as RL Alternative

If GRPO training is unstable on your hardware, **Step-DPO** (arXiv:2406.18629) treats each CoT reasoning step as a preference unit. Given two rollouts for the same puzzle — one that arrives at the correct rule, one that doesn't — construct step-level preference pairs. With as few as 10K step-level pairs, Step-DPO achieves ~3% MATH accuracy gains on 70B models. At 7B scale with 1–2K puzzle operators, this is very achievable. **MDPO** (arXiv:2506.15706) extends this to three granularities simultaneously (solution, inference chain, step), improving Qwen2 by 2.3% on MATH.[20][21]

### Process Supervision vs. Outcome

The PROGRS paper (arXiv:2604.02341) provides the clearest guidance: outcome-only reward is safe but gives sparse signal on long chains; naive process reward models (PRMs) can reward locally fluent but ultimately wrong chains ("reward hacking"). The recommended setup for your task:[22]

- **Default**: outcome-only exact-match reward (safe, avoids PRM training cost)
- **Enhancement**: use outcome-conditioned centering — shift PRM scores of incorrect trajectories to zero mean within each prompt group, preserving relative rankings without amplifying failure modes[22]
- **Lightweight proxy**: use number of correctly verified exemplar equations as a step reward. This is program-checkable (free oracle) and gives denser signal than final-answer-only.

***

## 4. RL Gym Environment Design

### Core Interface

Model your environment on the OpenAI Gymnasium API with a minimal state space:[23]

```python
class FakeCalcEnv(gym.Env):
    def reset(self):
        self.rule_fn = sample_rule()
        self.exemplars = generate_exemplars(self.rule_fn, k=random.randint(2,6))
        self.probe = generate_probe(self.rule_fn)
        obs = format_prompt(self.exemplars, self.probe)
        return obs, {}

    def step(self, action: str):  # action = model's text output
        correct = verify(action, self.rule_fn, self.probe)
        reward = 1.0 if correct else 0.0
        return obs, reward, done=True, truncated=False, info={}
```

**GEM: A Gym for Agentic LLMs** (arXiv:2510.01051) provides a production-grade reference with vectorized async execution, GRPO/PPO/REINFORCE support, and built-in Python execution tooling — directly usable for fake-calculator environments. The paper finds REINFORCE with Return Batch Normalization often matches or beats PPO/GRPO in multi-turn tasks at lower overhead.[24]

### Sparse vs. Shaped Rewards

| Reward Design | When to Use | Tradeoff |
|---|---|---|
| Binary +1/0 on exact answer | Default; clean gradient signal | Very sparse for long CoT; slow early learning |
| +0.1 per correctly verified exemplar | Early training warm-up | Risk of partial-rule shortcuts |
| +1 exact + −0.5 format penalty | Enforce structured output | Easy to tune away from valid paraphrases |
| PRM step reward (outcome-conditioned) | When CoT length > 10 steps | Requires a frozen PRM checkpoint |

For fake-calculator tasks with short answers, sparse +1/0 is usually sufficient — the answer is an integer, so the verifier is instantaneous and unambiguous. If the model struggles to get any reward in early episodes (reward = 0 for > 500 steps), add a *warm-start* shaped reward: +0.2 if the model's output passes **at least one** held-out exemplar equation as a check (test the purported rule on the k+1'th example that wasn't shown).[7]

### Tool Use: Python Execution as Action Space

Allowing the model to **emit Python code** and observe its stdout transforms the problem from text-only to tool-augmented program induction — the approach that achieves state-of-the-art on ARC-AGI. The action space becomes:[25][26]

```
Action space: {text_answer, python_snippet}
Reward:
  - If python_snippet: execute, compare output to oracle → +1/0
  - If text_answer: exact-match compare → +1/0
```

This mirrors the SOAR framework (arXiv:2507.14172) where LLMs interleave code generation with execution feedback in an evolutionary loop, achieving 52% on ARC-AGI public test. For fake-calculator puzzles, the Python exec oracle also **explains** why a rule fails, providing richer reward shaping without a learned PRM. GEM's built-in Python exec tooling makes this straightforward to integrate.[27][24]

***

## 5. Key arXiv Papers

| Paper | arXiv ID | Relevance |
|---|---|---|
| **DeepSeekMath: GRPO for Math Reasoning** — Introduces GRPO eliminating the critic; 7B model on MATH benchmark; foundational RL-for-LLM paper. | [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)[16] | GRPO algorithm reference, PPO comparison, memory-efficient RL |
| **Enigmata: Synthetic Verifiable Puzzles** — 36 puzzle generators + verifiers; multi-task RLVR trains Qwen2.5-32B to beat o3-mini on ARC-AGI (32.8%); NeurIPS 2025 spotlight. | [arXiv:2505.19914](https://arxiv.org/abs/2505.19914)[28] | Direct template for fake-calculator generator-verifier design |
| **Reasoning Gym (RG)** — 100+ procedural RL environments with verifiable rewards; adjustable complexity; RLVR on RG improves 3B models on standard benchmarks. | [arXiv:2505.24760](https://arxiv.org/abs/2505.24760)[2] | Reusable environment library; curriculum and verifier patterns |
| **IDEA: Induction-Deduction-Abduction Rule Learning** — Framework that cycles abduction → deduction → induction in interactive environments; ACL 2025 Findings. | [arXiv:2408.10455](https://arxiv.org/abs/2408.10455)[10] | CoT structure for rule-hypothesis generation |
| **SOAR: Self-Improving Evolutionary Program Synthesis** — Self-improving LLM alternates evolutionary search and hindsight fine-tuning; 52% on ARC-AGI public set. | [arXiv:2507.14172](https://arxiv.org/abs/2507.14172)[27] | Self-play loop for program synthesis; hindsight relabeling |
| **Self-Evolving Curriculum (SEC)** — MAB-based curriculum selection using policy-gradient advantage; improves inductive reasoning and math; Yoshua Bengio lab. | [arXiv:2505.14970](https://arxiv.org/abs/2505.14970)[5] | Curriculum balancing difficulty levels during RL fine-tuning |
| **Step-DPO** — Per-step preference optimization for long-chain reasoning; 10K pairs yield ~3% MATH gain; self-generated data outperforms GPT-4 data. | [arXiv:2406.18629](https://arxiv.org/abs/2406.18629)[21] | DPO alternative to RL; step-level preference pairs |
| **PROGRS: Process Rewards + GRPO** — Outcome-conditioned centering of PRM scores; prevents reward hacking; improves Pass@1 over outcome-only across MATH/AMC/AIME. | [arXiv:2604.02341](https://arxiv.org/abs/2604.02341)[22] | Process vs. outcome reward design; safe PRM integration |
| **GEM: A Gym for Agentic LLMs** — OpenAI Gym-style framework with async vectorized envs, Python exec tooling, multi-turn and multi-agent support; REINFORCE-RBN baseline. | [arXiv:2510.01051](https://arxiv.org/abs/2510.01051)[24] | RL gym infrastructure with tool-use action space |
| **LLM-SR: Equation Discovery via Programming** — LLM proposes symbolic equation skeletons, evolutionary search fits parameters; outperforms genetic-programming SR baselines. | [arXiv:2404.18400](https://arxiv.org/abs/2404.18400)[29] | Equation/operator induction from data; LLM-as-hypothesis-generator |
| **Survey of Inductive Reasoning for LLMs** — Comprehensive taxonomy of rule-induction frameworks (SSR, ARISE, HRI, REST); distinguishes hypothesis-search vs. program-generation. | [arXiv:2510.10182](https://arxiv.org/html/2510.10182v1)[30] | Literature map for rule-learning approaches |
| **Analysis of Error Sources in LLM Hypothesis Search** — Compares LLM hypothesis search vs. direct program generation on few-shot rule induction; hypothesis search ≈ human, program gen falls behind. | [arXiv:2509.01016](https://arxiv.org/html/2509.01016v1)[31] | Direct comparison for your deduce-and-apply task |

***

## Single-GPU Implementation Checklist

1. **Data pipeline**: Python generator + verifier per operator family → filter duplicates → stratify by difficulty → export JSONL with `{"system":…, "user":…, "assistant":…}` format.
2. **SFT warm-up**: 1–3 epochs on medium-difficulty stratum using Qwen2.5-7B or Llama-3.1-8B with QLoRA rank-16; use `trl.SFTTrainer` with `packing=True`.
3. **Hard-example mining**: evaluate pass@4 on training set; collect frontier examples (0.2 < pass@4 < 0.8) into a reweighted dataset; optional second SFT pass.
4. **GRPO RL loop**: use `trl.GRPOTrainer` with G=8 rollouts, exact-match reward function, KL penalty β=0.01; run for 500–1000 steps with the same LoRA adapter as SFT init.
5. **Curriculum integration**: wrap the dataset in a MAB sampler that updates arm weights based on rolling GRPO advantage per difficulty bucket (SEC approach).
6. **Evaluation**: held-out operand range + novel operator compositions not seen in training; report pass@1 and pass@8 (self-consistency).