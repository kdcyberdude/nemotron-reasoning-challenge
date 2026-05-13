# Training a Small LM on Substitution-Cipher Puzzles: A Complete Playbook

***

## Executive Summary

Training a small language model to solve substitution-cipher puzzles touches almost every hard corner of modern LLM post-training: character-level tokenization mismatch, long-context credit assignment, verifiable reward design, and curriculum scheduling. This report synthesizes the latest research across five pillars—data engineering, supervised fine-tuning (SFT), reinforcement learning (RL), RL environment design, and relevant literature—and closes with practical stack recommendations for two resource tiers.

***

## 1. Data & Synthetic Data Engineering

### Generating Diverse Ciphers

A substitution cipher is fully specified by a permutation of the alphabet (26! ≈ 4 × 10²⁶ possible keys). For training diversity, generate instances by:

- **Key sampling**: sample a uniformly random bijection `σ: Σ → Σ` per example; do not re-use the same key across examples within a batch.
- **Plaintext diversity**: draw from multiple domains (natural language, code, numbers, punctuation-heavy text) to prevent models from exploiting n-gram statistics of a single domain.
- **Cipher family expansion**: CipherBank (2025) establishes a principled difficulty taxonomy across substitution, transposition, and custom ciphers—from Rot13 and Atbash (Tier 1) up to Vigenère polyalphabetic ciphers (Tier 5). Adding Vigenère (key-dependent, multi-alphabet) alongside simple mono-alphabetic ciphers ensures curriculum spread.[1][2]
- **Prompt format variants**: vary how many ciphertext→plaintext word examples precede the decryption query (1-shot, 5-shot, 26-shot). A 26-shot prompt that shows the full key implicitly is easy; a 3-shot prompt requiring key inference is hard.

A clean generator pattern, as codified in Enigmata, pairs each task with: (1) a **generator** that produces unlimited examples with controllable difficulty, and (2) a **rule-based verifier** for exact-match evaluation. This is directly applicable to ciphers—the verifier simply checks `decode(ciphertext, σ) == plaintext`.[3][4]

### Curriculum Scheduling

Raw random sampling mixes easy and impossible examples, leading to sparse rewards and slow convergence. Several graduated strategies have been validated:[5]

- **Easy-to-Hard (E2H) Reasoner**: start with short, fully-keyed (26-shot) examples; transition to partial-key inference; graduate to longer ciphertexts and poly-alphabetic variants. The paper proves convergence and shows that *fading out easy tasks* through scheduling is essential—keeping too many easy examples causes overfitting to trivial patterns.[6][5]
- **DUMP (Distribution-level curriculum)**: treats each difficulty bucket as an arm in a multi-armed bandit and uses the expected absolute advantage as a learnability proxy to adaptively re-weight sampling. This avoids manual epoch-based schedules.[7]
- **Reverse Curriculum RL** (ICML 2024): starts from states near the goal (nearly-solved partial ciphers) and gradually increases task difficulty backward—particularly useful when random starts yield zero reward in early RL training.[8]

### Deduplication and Train/Eval Splits

Since ciphers are algorithmically generated, leakage takes a different form than for static benchmarks: the risk is **key leakage** (the same σ appears in both train and eval) and **plaintext leakage** (the same sentence appears under a different cipher).

- Use a **key fingerprint hash** (e.g., SHA-256 of the sorted mapping string) to deduplicate at the cipher-instance level.
- Hold out 10–20% of *plaintext source domains* (e.g., reserve one news corpus for eval) to test true generalization.
- For a competition setting, further hold out one full cipher *family* (e.g., all Vigenère variants) as out-of-distribution test; Enigmata showed its trained model generalizes well to out-of-domain puzzle benchmarks.[3]
- At SFT stage, deduplicate training Chain-of-Thought (CoT) traces by checking if two prompts share both the same σ and the same ciphertext prefix—these are near-duplicates even if the prompts differ cosmetically.

***

## 2. Supervised Fine-Tuning: LoRA/SFT on Long CoT Traces

### Generating Long CoT Traces

The single most reproducible finding from 2024–2025 is that **structure, not content, of CoT traces is what matters**: training on shuffled or structurally broken CoT degrades accuracy sharply, but training on CoT with incorrect intermediate steps loses only ~3.2% accuracy compared to fully correct traces. This means:[9][10]

- Generate traces that have the right *form*: (a) explicate a hypothesis for σ, (b) check against one example pair, (c) revise, (d) verify all given examples, (e) apply σ to the query. This reflection-backtrack-verify structure is what the model is actually learning to replicate.
- You do not need human-written traces; distill from a larger reasoning model (e.g., DeepSeek-R1 or Qwen-QwQ) via rejection sampling on your cipher generator, keeping only correct final answers.[11]
- As few as 17k Long CoT samples was sufficient to dramatically improve reasoning on Qwen2.5-32B. For a domain-specific cipher task with a small base model, 5k–10k high-quality traces likely suffices.[12][9]

### LoRA vs. Full Fine-Tuning

Prior work suggested LoRA underperforms full fine-tuning for knowledge-intensive tasks. However, for *reasoning structure acquisition* (the goal here), LoRA updating fewer than 5% of parameters achieves similar or superior performance. The key settings:[10][9]

- Target `q_proj`, `k_proj`, `v_proj`, `o_proj`, and the `gate/up/down` MLP projections.
- Rank `r = 32–64`, `alpha = 2r`, `dropout = 0.0` (reasoning fine-tunes benefit from no dropout).[13]
- Full-parameter SFT is justified if you intend a subsequent GRPO RL phase—the cold-start SFT model gives RL a better initialization.[14][11]

### Tokenization-Aware Training

This is the central structural challenge for ciphers. BPE tokenizers routinely merge cipher characters (e.g., `XKP` → single token), making the model blind to individual letter mappings. Proven mitigations:[15][16]

1. **Space-separation**: insert spaces between every cipher character in the prompt (`C I P H E R T E X T` instead of `CIPHERTEXT`). This forces each letter to its own token at the cost of 5× sequence length.
2. **TIPA (Token Internal Position Awareness, ACL 2025)**: a lightweight auxiliary pre-training task that trains the model to predict characters at each position within a merged token, using the tokenizer's own vocabulary. This does not require architectural changes.[16][17]
3. **Train a domain-specific tokenizer** on your cipher corpus: a BPE tokenizer trained on space-separated cipher data will learn single-character tokens for all 26 letters as the most frequent units.[18]
4. **Byte-level models** (e.g., ByT5, MegaByte): process raw UTF-8 bytes, giving guaranteed single-token-per-character. This eliminates the merging problem entirely but increases sequence length ~3–5×.[19]

For a weekend experiment, space-separation is the fastest fix. For a serious run, combine space-separation with a retrained BPE tokenizer or TIPA pre-training.

### Best Practices Summary

| Practice | Evidence |
|---|---|
| Cold-start SFT before RL | DeepSeek-R1[14]; faster RL convergence |
| Structure of CoT > correctness of content | [9][10] |
| LoRA r=32–64 with no dropout | [10][20] |
| Rejection-sampling on generator for trace curation | [21][11] |
| Space-separate cipher characters | [15][16] |
| Curriculum from 26-shot → 3-shot → 0-shot | [5][1] |

***

## 3. Reinforcement Learning: Reward Design and Credit Assignment

### Reward Design When Only the Final String Is Scored

The cleanest reward for a cipher task is **exact-match outcome reward**: `reward = 1.0` if `prediction == plaintext`, `0.0` otherwise. This is the paradigm used by DeepSeek-R1 and Enigmata—rule-based, deterministic, no learned reward model required. Refinements that help:[22][23][24][3]

- **Partial credit reward**: character-level edit-distance normalized score `(1 - editdistance(pred, target) / len(target))`. This produces denser learning signal but can be gamed (padding, repeating characters); use it only in early curriculum stages.
- **Format reward**: reward `0.1` if the model correctly emits a `<think>...</think>` block before the answer. This incentivizes visible reasoning without forcing specific content.[24][22]
- **Length penalty**: explicitly penalize responses exceeding a token budget; GRPO implementations support `mask_truncated_completions=True` in TRL v0.17.0.[13]
- **Avoid RLHF (human preference model)** for this task—a preference model cannot reliably rank cipher outputs, and rule-based verifiers are both cheaper and more accurate.[25][23]

### RLHF vs. Outcome-Only RL

For tasks with **verifiable ground truth** (cipher decryption being the textbook case), outcome-only RL (RLVR) consistently outperforms RLHF:[26][27][25]

- RLHF requires a separately trained reward model, which adds both training cost and reward hacking risk.
- DeepSeek-R1-Zero demonstrated that pure RLVR with accuracy + format rewards is sufficient to induce chain-of-thought reasoning, self-correction, and even "aha moments" without any SFT.[28][23]
- The recommendation is: `SFT cold-start → GRPO with exact-match reward` rather than any human-preference stage.

### Credit Assignment for Long Chains

This is the most active open research area (2025–2026). Standard GRPO applies a single scalar reward uniformly to all tokens in the output—the "reward broadcast" problem—which dilutes signal at high-entropy (reasoning) positions while over-crediting deterministic (formatting) tokens.[29]

**GRPO-λ (arXiv:2510.00194)**: extends GRPO with λ-return eligibility traces using token-level log-probabilities. It provides 30–40% improved performance during training and >3 points average improvement on math reasoning benchmarks over standard GRPO. Directly applicable to long cipher-decryption traces.[30][31]

**EAPO (arXiv:2604.11056)**: proves that credit a token can carry is upper-bounded by its entropy; proposes Entropy-Aware Policy Optimization which modulates token-level learning signals based on positional entropy. Outperforms strong GRPO baselines across multiple model families.[29]

**TreeRL (ACL 2025)**: uses on-policy tree search to provide intermediate rewards at reasoning branch points, reducing long-chain credit assignment to shorter sub-chains.[32]

**Practical minimum**: use GRPO with format reward (dense, immediate) + outcome reward (sparse, terminal). The format reward acts as a proxy per-step signal that stabilizes early training while the model learns the cipher-solving structure.

***

## 4. RL Environments: Gyms, Patterns, and Wrapping LLMs as Policies

### Existing RL Gyms for Symbolic/Puzzle Tasks

| Library | API | Cipher/Symbolic Support |
|---|---|---|
| **GEM** (axon-rl/gem)[33] | Gymnasium-compatible; training-framework-agnostic; async vectorized rollouts | Includes GuessTheNumber; custom env wrappers trivial |
| **RLP** (Reasoning Logic Puzzles)[34] | Gymnasium API; C/Python backend; seeded initialization | Bridges, logic puzzles; custom reward via `gym.Wrapper` |
| **AgentGym-RL**[35] | HTTP-based decoupled env servers; PPO/REINFORCE++ support; ScalingInter-RL curriculum | TextCraft, SciWorld; HTTP API allows any text env |
| **TRL GRPOTrainer**[36][37] | Hugging Face-native; supports custom reward functions | No built-in envs but trivial to plug in a cipher verifier |
| **verl (ByteDance)**[38] | FSDP/Megatron/vLLM integration; GRPO/PPO in a few lines | Production-grade; for serious runs |

### Wrapping an LLM as a Gymnasium Policy

The standard pattern for a cipher RL env:

```python
import gymnasium as gym
from gymnasium import spaces

class CipherEnv(gym.Env):
    def __init__(self, generator, verifier, max_examples=5):
        self.generator = generator   # samples (σ, plaintext, ciphertext)
        self.verifier = verifier     # checks predicted == plaintext
        # observation: string prompt; action: string completion
        self.observation_space = spaces.Text(min_length=0, max_length=4096)
        self.action_space = spaces.Text(min_length=1, max_length=512)
    
    def reset(self, seed=None):
        self.current = self.generator.sample(seed=seed)
        return self._build_prompt(self.current), {}
    
    def step(self, action):   # action = LLM's decoded string
        reward = self.verifier(action, self.current.plaintext)
        return self._build_prompt(self.current), reward, True, False, {}
    
    def _build_prompt(self, instance):
        return "\n".join(
            [f"Cipher: {ct}  Plain: {pt}" for ct, pt in instance.examples]
            + [f"Decrypt: {instance.query_ct}"]
        )
```

In practice, TRL's `GRPOTrainer` abstracts the env loop: you provide a dataset of prompts and a reward function; the trainer handles rollout, advantage computation, and gradient updates. The cipher verifier (`reward = int(pred.strip() == target.strip())`) can be passed directly as a reward function callable.[36][20][37]

For multi-turn envs where the model asks clarifying questions (e.g., "What does 'X' map to?"), PettingZoo or AgentGym's HTTP server model is more appropriate than single-turn Gymnasium.[35]

### Practical Setup (TRL/GRPO)

```python
from trl import GRPOConfig, GRPOTrainer

def cipher_reward(completions, targets, **kwargs):
    return [1.0 if c.strip() == t.strip() else 0.0 
            for c, t in zip(completions, targets)]

config = GRPOConfig(
    num_generations=8,       # group size G
    max_completion_length=512,
    learning_rate=1e-6,
    use_vllm=True,           # fast rollouts
    mask_truncated_completions=True,
)
trainer = GRPOTrainer(model, config, reward_funcs=[cipher_reward], train_dataset=ds)
trainer.train()
```

This reflects TRL v0.17.0 patterns with custom reward functions, which is the minimal viable RL loop for cipher training.[36][13]

***

## 5. Key Papers (Last ~5 Years)

| Paper | Venue / Date | One-Line Takeaway |
|---|---|---|
| **Enigmata: Scaling Logical Reasoning with Synthetic Verifiable Puzzles** (arXiv:2505.19914)[3][4] | NeurIPS 2025 Spotlight | 36 puzzle tasks with generator+verifier design; Qwen2.5-32B-Enigmata beats o3-mini-high on ARC-AGI via multi-task RLVR—the closest existing work to a cipher training suite. |
| **LLMs Can Easily Learn to Reason from Demonstrations** (arXiv:2502.07374)[9][10][12] | EMNLP 2025 | CoT structure, not correctness, is what SFT teaches; 17k R1-distilled samples + LoRA boosts AIME by 40 points on Qwen2.5-32B. |
| **DeepSeek-R1: Incentivizing Reasoning Capability via RL** (arXiv:2501.12948)[23][39] | Nature / Jan 2025 | Pure outcome-reward GRPO on a base model induces spontaneous chain-of-thought; SFT cold-start + iterative RL is the production recipe. |
| **GRPO-λ: Credit Assignment Improves LLM Reasoning** (arXiv:2510.00194)[30][31] | ICLR 2026 | λ-return eligibility traces for token-level credit assignment in GRPO; 30–40% training speed improvement and +4.5 points on 7B models. |
| **Rethinking Token-Level Credit Assignment in RLVR** (arXiv:2604.11056)[29] | Apr 2026 | Entropy-Aware Policy Optimization proves credit ∝ token entropy; fixes GRPO's uniform reward broadcast problem. |
| **CipherBank: LLM Reasoning via Cryptography Challenges** (ACL 2025 Findings)[1][2] | ACL 2025 | First systematic benchmark of 9 classical cipher algorithms across 5 difficulty tiers; reasoning models > chat models, but all fail on poly-alphabetic and custom ciphers. |
| **E2H Reasoner: Curriculum RL from Easy to Hard** (arXiv:2506.06632)[5][6] | ICLR 2026 | Easy-to-hard curriculum with fading schedule; convergence proof + finite-sample complexity bounds; especially effective for sparse-reward tasks. |
| **DUMP: Automated Distribution-Level Curriculum** (arXiv:2504.09710)[7] | Apr 2025 | UCB multi-armed bandit for automatic curriculum; uses policy advantage magnitude as learnability proxy; no manual difficulty scheduling needed. |
| **Enhancing Character-Level Understanding via Token Internal Position Awareness** (ACL 2025)[16][17] | ACL 2025 | TIPA auxiliary objective (reverse character prediction over tokenizer vocabulary) fixes BPE's character-position blindness without architectural changes. |
| **Enigme: Generative Text Puzzles for Evaluating Reasoning** (arXiv:2505.04914)[40] | May 2025 | Open-source library for ASCII-based procedural puzzle generation; directly applicable to cipher and anagram reasoning benchmarks. |
| **SWiRL: Synthetic Data + Step-Wise RL for Multi-Step Reasoning** (arXiv:2504.04736)[41] | Apr 2025 | Step-wise trajectory decomposition for multi-step RL; 12–21% relative gains across QA and math tasks; shows cross-task generalization from RL training. |
| **Learning to Combine Per-Example Solutions for Neural Program Synthesis** (arXiv:2106.07175)[42] | NeurIPS 2021 | Cross Aggregator module learns to combine single-example program solutions into a global solution; directly applicable to "learn σ from each word pair, merge" inductive structure. |

***

## 6. Recommended Stack

### Weekend Experiment (single GPU, 16–24 GB VRAM)

| Component | Choice | Rationale |
|---|---|---|
| **Base model** | Qwen2.5-1.5B-Instruct or Qwen2.5-3B-Instruct | Small enough for fast iteration; already trained with long-context CoT structure |
| **Tokenization fix** | Space-separate every cipher character in prompts | Zero-cost, immediate improvement |
| **SFT data** | ~2k examples: generate with Python, distill CoT from DeepSeek-R1 API via rejection sampling | Cheapest cold-start; structure matters more than volume[9] |
| **SFT training** | TRL `SFTTrainer` + LoRA r=32, QLoRA 4-bit | Fits on 16GB; converges in a few hours |
| **RL** | TRL `GRPOTrainer`, G=4 generations, exact-match reward + format reward | Minimal configuration; straightforward reward function[20][37] |
| **Curriculum** | Manual 3-stage: 26-shot → 10-shot → 5-shot | Enough gradient over the weekend |
| **Eval** | 200 held-out keys × 3 difficulty tiers; exact-match accuracy | Fast and deterministic |

### Serious Competition Run (multi-GPU cluster, 80 GB+ VRAM × 4–8)

| Component | Choice | Rationale |
|---|---|---|
| **Base model** | Qwen2.5-7B or Qwen2.5-14B full fine-tune | Larger model benefits more from RL[14]; full SFT enables better RL initialization |
| **Tokenization fix** | TIPA auxiliary objective during cold-start SFT + space-separation | TIPA fixes character-level blindness durably[16] |
| **SFT data** | 10k–20k examples with rejection-sampled long CoT; verify structural quality | Match Enigmata's generator-verifier design[3] |
| **SFT training** | Full fine-tune with Flash Attention 2, packing, no dropout | Stronger initialization for RL[10] |
| **RL algorithm** | GRPO-λ (arXiv:2510.00194) or EAPO for token-level credit | Addresses long-chain credit problem directly[30][29] |
| **Curriculum** | DUMP automated bandit scheduling over 5 cipher tiers | Removes manual schedule tuning[7] |
| **RL framework** | verl (ByteDance) with vLLM rollout server | Production-grade throughput[38] |
| **Multi-task RL** | Mix ciphers with anagram/string-manipulation tasks from Enigme[40] | Cross-task generalization observed in Enigmata[3] |
| **Eval** | CipherBank 9-algorithm suite + held-out Vigenère family OOD test | Benchmarks against published model results[1] |
| **Test-time** | Best-of-N sampling (N=8–16) with deterministic verifier | Shown to approach SFT quality gains at no training cost[12] |

> **Key insight bridging both tiers**: the tokenization problem must be solved before either SFT or RL can make meaningful progress on long ciphertext. Fix it first, at the data level (space-separation), and everything downstream becomes dramatically more tractable.