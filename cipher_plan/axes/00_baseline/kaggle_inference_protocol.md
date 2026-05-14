# Kaggle Inference Protocol Findings

Source: `nemotron-inference.ipynb` (Cell 4 = helpers, Cell 6 = main inference loop)

---

## 1. Prompt Wrapping

**The raw `prompt` field is NOT passed as-is.** The notebook appends a hard-coded suffix
and then wraps everything through the model's chat template with `enable_thinking=True`.

The suffix appended to every prompt:

```python
BOXED_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)
```

The final prompt passed to vLLM is the result of `tokenizer.apply_chat_template(...)`,
not the raw CSV string.

---

## 2. Exact Prompt Template

```python
def build_prompts(df, tokenizer):
    prompts = []
    for prompt in df["prompt"].tolist():
        user_content = prompt + BOXED_SUFFIX
        try:
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        except Exception:
            prompt_text = user_content   # bare fallback (no template)
        prompts.append(prompt_text)
    return prompts
```

Key points:
- `role="user"` only — no system message.
- `add_generation_prompt=True` — appends the model's generation-start tokens.
- `enable_thinking=True` — activates the Nemotron extended-thinking token/mode.
- Fallback (if `apply_chat_template` throws) is just `user_content` with no template.

---

## 3. vLLM SamplingParams

```python
sampling_params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=7680)
```

LLM engine settings:

```python
llm = LLM(
    model=str(MODEL_PATH),
    tensor_parallel_size=1,
    max_num_seqs=64,
    gpu_memory_utilization=0.85,
    dtype="auto",
    max_model_len=8192,
    trust_remote_code=True,
    enable_lora=True,
    max_lora_rank=32,
    enable_prefix_caching=True,
    enable_chunked_prefill=True,
)
```

- `temperature=0.0` (greedy)
- `top_p=1.0`
- `max_tokens=7680`
- `max_model_len=8192` (hard context window)
- `max_num_seqs=64` (batch concurrency)
- `max_lora_rank=32`
- No `top_k`, `repetition_penalty`, `n`, or `stop` parameters set.
- Batch size over the CSV: `BATCH_SIZE = 32`.

---

## 4. `\boxed{}` Extraction

```python
def extract_final_answer(text: str | None) -> str:
    if text is None:
        return "NOT_FOUND"

    # Primary: last non-empty \boxed{...} match
    matches = re.findall(r"\\boxed\{([^}]*)(?:\}|$)", text)
    if matches:
        non_empty = [m.strip() for m in matches if m.strip()]
        return non_empty[-1] if non_empty else matches[-1].strip()

    # Fallback 1: "The final answer is: ..."
    patterns = [
        r"The final answer is:\s*([^\n]+)",
        r"Final answer is:\s*([^\n]+)",
        r"Final answer\s*[:：]\s*([^\n]+)",
        r"final answer\s*[:：]\s*([^\n]+)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return matches[-1].strip()

    # Fallback 2: last numeric token in the text
    matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    if matches:
        return matches[-1]

    # Fallback 3: last non-empty line
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "NOT_FOUND"
```

Differences from naive `\\boxed\{([^{}]*)\}`:
- The regex is `\\boxed\{([^}]*)(?:\}|$)` — note `[^}]*` (allows `{` inside the content)
  and the `(?:\}|$)` allows an unclosed `\boxed{` at end-of-text to still match.
- Takes the **last** non-empty match, not the first.
- Multiple fallback tiers (phrase patterns → numeric → last line).

Comparison function uses `math.isclose(rel_tol=1e-2, abs_tol=1e-5)` for numerics,
and case-insensitive string equality as fallback:

```python
def verify(stored_answer: str, predicted: str) -> bool:
    stored_answer = stored_answer.strip()
    predicted = predicted.strip()
    try:
        return math.isclose(float(stored_answer), float(predicted), rel_tol=1e-2, abs_tol=1e-5)
    except Exception:
        return predicted.lower() == stored_answer.lower()
```

---

## 5. LoRA Loading

```python
lora_req = LoRARequest("adapter", 1, str(adapter_dir))
outputs = llm.generate(prompts, sampling_params=sampling_params, lora_request=lora_req)
```

- Uses `LoRARequest("adapter", 1, <adapter_dir>)`.
- `enable_lora=True` and `max_lora_rank=32` on the `LLM(...)` constructor.
- Adapter directory is located by scanning `/kaggle/input` recursively for
  `adapter_config.json`, then confirming `adapter_model.safetensors` is present alongside it.

---

## 6. Submission File Structure

The adapter discovery logic:

```python
REQUIRED_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")

def find_adapter_dir() -> Path:
    candidates = []
    for config_path in Path("/kaggle/input").rglob("adapter_config.json"):
        adapter_dir = config_path.parent
        if all((adapter_dir / name).exists() for name in REQUIRED_ADAPTER_FILES):
            size = (adapter_dir / "adapter_model.safetensors").stat().st_size
            candidates.append((adapter_dir, size))
    if not candidates:
        raise FileNotFoundError("No adapter directory found under /kaggle/input")
    candidates.sort(key=lambda item: ("tinker" not in str(item[0]).lower(), -item[1]))
    adapter_dir = candidates[0][0]
    return adapter_dir
```

Required files (both must exist in the same directory):
- `adapter_config.json`
- `adapter_model.safetensors`

Selection preference: directories whose path contains `"tinker"` (case-insensitive) are
preferred first; among ties, larger safetensors file wins.

No other adapter files (e.g., `tokenizer_config.json`, training args) are required by the
discovery logic.

---

## 7. Tokenizer-Side Handling

No explicit pre-processing (whitespace trimming, truncation) is performed on the raw
`prompt` column before building the user message. The only transformation is:

1. `user_content = prompt + BOXED_SUFFIX`
2. Passed through `tokenizer.apply_chat_template(...)` as a single-turn user message.

There is no truncation guard — if the tokenized prompt + generation budget exceeds
`max_model_len=8192`, vLLM will raise or silently truncate depending on its own limits.

---

## Implications for cipher_plan

### Critical issue: prompt wrapping missing in `run_inference.py`

`cipher_plan/inference/run_inference.py` currently passes raw prompts:

```python
prompts = [r["prompt"] for r in rows]
```

Kaggle applies:
1. `BOXED_SUFFIX` appended to each prompt.
2. `tokenizer.apply_chat_template(..., enable_thinking=True)`.

**This is a training/inference mismatch.** If SFT training also passes raw prompts (no
chat template, no suffix), it may be fine internally, but eval scores computed by
`run_inference.py` will not match Kaggle's actual scoring. More importantly, any SFT
data that was formatted with the chat template at training time must be served the same
way at inference time — and vice versa.

**Action required:** `run_inference.py` must be updated to apply the same
`build_prompts` logic (suffix + `apply_chat_template` + `enable_thinking=True`).

### `max_tokens` matches

Our `KAGGLE_PARAMS["max_tokens"] = 7680` matches exactly.

### `max_model_len` matches

Our `KAGGLE_PARAMS["max_model_len"] = 8192` matches exactly.

### `max_lora_rank` matches

Both use `max_lora_rank=32`.

### `dtype` discrepancy

Kaggle uses `dtype="auto"`. Our `run_inference.py` hardcodes `dtype="bfloat16"`.
This is unlikely to cause a numerical difference for Nemotron-BF16 weights but should
be changed to `"auto"` for strict parity.

### Additional LLM flags not in `run_inference.py`

Kaggle uses:
- `trust_remote_code=True`
- `enable_prefix_caching=True`
- `enable_chunked_prefill=True`
- `max_num_seqs=64`

These are performance flags and do not affect output correctness, but `trust_remote_code=True`
may be required for the model to load at all.
