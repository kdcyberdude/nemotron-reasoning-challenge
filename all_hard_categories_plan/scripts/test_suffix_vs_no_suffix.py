"""Quick A/B test: does suffix injection sabotage the baseline?

Hypothesis: appending `Therefore, the final answer is \\boxed{` to a chat
template that ends with `<think>\\n` forces the model to commit *inside* the
think block, preventing reasoning.

Compares 100 prompts (mix of categories) with and without suffix; reports
per-category accuracy and mean output length for both modes.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from all_hard_categories_plan.ahc.score import compare, extract_boxed, score_split  # noqa: E402

df = pd.read_parquet(REPO / "all_hard_categories_plan" / "data" / "splits" / "holdout_all.parquet")
sample = pd.concat([g.head(15) for _, g in df.groupby("category")], ignore_index=True)
print(f"Sample: {len(sample)} rows", sample["category"].value_counts().to_dict())

from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM(
    model="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
    trust_remote_code=True,
    gpu_memory_utilization=0.80,
)
tok = llm.get_tokenizer()


def run(mode: str) -> tuple[dict, list[dict], float, list[int]]:
    full_prompts = []
    for p in sample["prompt"]:
        msgs = [{"role": "user", "content": p}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        if mode == "with_suffix":
            text = text + "Therefore, the final answer is \\boxed{"
        full_prompts.append(text)
    sp = SamplingParams(temperature=0.0, max_tokens=7680, top_p=1.0)
    t0 = time.time()
    outs = llm.generate(full_prompts, sp)
    wall = time.time() - t0
    rows = []
    for i, row in sample.iterrows():
        raw = outs[i].outputs[0].text
        completion = ("\\boxed{" + raw) if mode == "with_suffix" else raw
        ext = extract_boxed(completion)
        ok = ext is not None and compare(ext, row["answer"])
        rows.append({
            "id": row["id"],
            "category": row["category"],
            "answer": row["answer"],
            "model_output": completion,
            "extracted": ext,
            "correct": ok,
        })
    s = score_split(rows)
    return s, rows, wall, [len(r["model_output"]) for r in rows]


print("\n=== RUN 1: WITH SUFFIX (current F6 protocol) ===")
s1, r1, w1, L1 = run("with_suffix")
ov = s1["overall"]
print(f"overall: {ov['correct']}/{ov['total']} = {ov['accuracy']*100:.2f}%; wall={w1:.0f}s; mean_len={sum(L1)/len(L1):.0f}")
for c, v in s1["by_category"].items():
    print(f"  {c}: {v['correct']}/{v['total']} = {v['accuracy']*100:.1f}%")

print("\n=== RUN 2: NO SUFFIX (free thinking, model produces \\boxed{} itself) ===")
s2, r2, w2, L2 = run("no_suffix")
ov = s2["overall"]
print(f"overall: {ov['correct']}/{ov['total']} = {ov['accuracy']*100:.2f}%; wall={w2:.0f}s; mean_len={sum(L2)/len(L2):.0f}")
for c, v in s2["by_category"].items():
    print(f"  {c}: {v['correct']}/{v['total']} = {v['accuracy']*100:.1f}%")

print("\n=== SUMMARY ===")
diff = s2["overall"]["accuracy"] - s1["overall"]["accuracy"]
print(f"overall delta (no-suffix - with-suffix): {diff*100:+.2f}pp")
for c in s1["by_category"]:
    a = s1["by_category"][c]["accuracy"]
    b = s2["by_category"][c]["accuracy"]
    print(f"  {c}: with={a*100:5.2f}%  no={b*100:5.2f}%  Δ={(b-a)*100:+5.2f}pp")

Path("/tmp/no_suffix_test_with.json").write_text(json.dumps(r1, indent=2))
Path("/tmp/no_suffix_test_without.json").write_text(json.dumps(r2, indent=2))
print("\nSaved per-row outputs to /tmp/no_suffix_test_{with,without}.json")
