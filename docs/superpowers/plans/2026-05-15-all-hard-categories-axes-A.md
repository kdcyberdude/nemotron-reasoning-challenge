# All-Hard-Categories Group A Axes — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run Group A axis experiments (SFT data composition) on the 4B Nemotron proxy to find the best training-data recipe, gated by the +5% real / +5% synth promotion criterion versus the F6 baseline (real 6.83%, synth 20.67%).

**Architecture:** Each axis ships a `train_<axis>_<variant>.jsonl` corpus, a YAML config, a queue manifest, and (after approval) a `runs/<exp-id>/` artifact directory with `adapter/`, `train.log`, and `eval_{real,synth}.json`. The shared training entry point is `all_hard_categories_plan.ahc.train_sft` (already built in F7); we only add data-prep scripts. Each axis is one sub-agent dispatch.

**Tech stack:** Same as the foundation plan — `transformers`, `peft`, `trl`, `vllm`, `pandas`, `pyarrow`, `pytest`, tmux on the home rig.

**Reference spec:** [docs/superpowers/specs/2026-05-15-all-hard-categories-design.md](../specs/2026-05-15-all-hard-categories-design.md)
**Reference baseline:** `all_hard_categories_plan/HARD_CATEGORIES_LOG.md` — entry `EXP-F6-baseline_4b`.

**Out of scope for this plan:** Group B axes (synth strategy), Group C axes (CoT trace shape), Group D axes (RL escalation, test-time rerank), Combination phase, 30B transfer. Those are deferred to a follow-up plan written after Group A results land.

**Baseline-driven scope adjustment** (from EXP-F6 findings):
- Cipher is 0% on real — the model emits short fabricated answers. Different failure mode from eq_num/cryptarithm which loop.
- Cryptarithm_deduce: 17/197 (8.6%) produce no `\boxed{}` at all (max_tokens trap).
- Synth-vs-real gap of +22-26pp on bit_manip / eq_num_d / crypta_d suggests our generators are too easy.
- This plan reorders axes so **A1 (real-data inclusion) runs first** to measure whether synth-trained axes transfer to real.

---

## Task 1: Build training-data composer `ahc/compose.py`

**Files:**
- Create: `all_hard_categories_plan/ahc/compose.py`
- Create: `all_hard_categories_plan/tests/test_compose.py`

A reusable function that, given a recipe (per-category synth count + per-category real count + optional easy-anchor count), composes a deterministic shuffled JSONL training corpus. Each line is `{"id", "category", "prompt", "answer", "source": "synth"|"real"|"easy"}`.

- [ ] **Step 1: Write failing test**

Create `all_hard_categories_plan/tests/test_compose.py`:

```python
"""Tests for ahc.compose."""
import json
from pathlib import Path

import pandas as pd
import pytest

from all_hard_categories_plan.ahc import compose
from all_hard_categories_plan.ahc.categories import Category


def _make_real_splits(tmp_path: Path) -> Path:
    """Build minimal per-category train_<cat>.parquet files."""
    splits = tmp_path / "splits"
    splits.mkdir()
    for cat in Category:
        df = pd.DataFrame([
            {"id": f"r_{cat.value}_{i}", "prompt": f"real prompt {cat.value} #{i}", "answer": str(i), "category": cat.value}
            for i in range(50)
        ])
        df.to_parquet(splits / f"train_{cat.value}.parquet", index=False)
    return splits


def test_compose_synth_only(tmp_path):
    out = tmp_path / "train.jsonl"
    recipe = {c.value: {"synth": 10, "real": 0} for c in Category}
    n = compose.build(recipe=recipe, out_path=out, splits_dir=_make_real_splits(tmp_path), seed=42)
    assert n == 60
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(lines) == 60
    assert all(l["source"] == "synth" for l in lines)


def test_compose_synth_plus_real(tmp_path):
    out = tmp_path / "train.jsonl"
    recipe = {c.value: {"synth": 5, "real": 5} for c in Category}
    n = compose.build(recipe=recipe, out_path=out, splits_dir=_make_real_splits(tmp_path), seed=7)
    assert n == 60
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    by_src = {}
    for l in lines:
        by_src.setdefault(l["source"], 0)
        by_src[l["source"]] += 1
    assert by_src == {"synth": 30, "real": 30}


def test_compose_deterministic(tmp_path):
    out1 = tmp_path / "t1.jsonl"
    out2 = tmp_path / "t2.jsonl"
    recipe = {c.value: {"synth": 5, "real": 5} for c in Category}
    sd = _make_real_splits(tmp_path)
    compose.build(recipe=recipe, out_path=out1, splits_dir=sd, seed=99)
    compose.build(recipe=recipe, out_path=out2, splits_dir=sd, seed=99)
    assert out1.read_text() == out2.read_text()


def test_compose_easy_anchor_optional(tmp_path):
    # easy-anchor pool can be passed; if not given, easy_count must be 0
    splits = _make_real_splits(tmp_path)
    easy = tmp_path / "easy.parquet"
    pd.DataFrame([
        {"id": f"e{i}", "prompt": f"easy {i}", "answer": str(i), "category": "gravity"}
        for i in range(30)
    ]).to_parquet(easy, index=False)
    out = tmp_path / "t.jsonl"
    recipe = {c.value: {"synth": 5, "real": 5} for c in Category}
    n = compose.build(recipe=recipe, out_path=out, splits_dir=splits, easy_pool=easy, easy_count=10, seed=1)
    assert n == 70
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    assert sum(1 for l in lines if l["source"] == "easy") == 10
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest all_hard_categories_plan/tests/test_compose.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement compose.py**

Create `all_hard_categories_plan/ahc/compose.py`:

```python
"""Training-data composer for Group A axes.

A 'recipe' is a per-category dict:
  recipe[cat] = {'synth': <int>, 'real': <int>}

build() produces a deterministic shuffled JSONL training file that mixes:
  * <synth> generator-produced rows per category (calls ahc.generators)
  * <real> real-puzzle rows per category sliced from data/splits/train_<cat>.parquet
  * <easy_count> easy-anchor rows from an optional easy_pool parquet

Every line has fields: id, category, prompt, answer, source.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

from .categories import Category
from .generators import cipher as cipher_gen
from .generators import bit_manip as bit_manip_gen
from .generators import eq_numeric as eq_numeric_gen
from .generators import cryptarithm as cryptarithm_gen


_GENERATORS = {
    Category.CIPHER.value: ("cipher", None),
    Category.BIT_MANIPULATION.value: ("bit_manip", None),
    Category.EQUATION_NUMERIC_DEDUCE.value: ("eq_numeric", "deduce"),
    Category.EQUATION_NUMERIC_GUESS.value: ("eq_numeric", "guess"),
    Category.CRYPTARITHM_DEDUCE.value: ("cryptarithm", "deduce"),
    Category.CRYPTARITHM_GUESS.value: ("cryptarithm", "guess"),
}


def _gen_batch(cat: str, n: int, seed: int) -> list[dict]:
    """Generate n rows of synth data for the given category."""
    if n == 0:
        return []
    kind, variant = _GENERATORS[cat]
    if kind == "cipher":
        rows = cipher_gen.generate_batch(n=n, seed=seed)
    elif kind == "bit_manip":
        rows = bit_manip_gen.generate_batch(n=n, seed=seed)
    elif kind == "eq_numeric":
        rows = eq_numeric_gen.generate_batch(n=n, seed=seed, variant=variant)
    elif kind == "cryptarithm":
        rows = cryptarithm_gen.generate_batch(n=n, seed=seed, variant=variant)
    else:
        raise ValueError(f"unknown category {cat}")
    return [
        {"id": r["id"], "category": cat, "prompt": r["prompt"], "answer": r["answer"], "source": "synth"}
        for r in rows
    ]


def _real_batch(cat: str, n: int, splits_dir: Path, seed: int) -> list[dict]:
    """Sample n rows from the real per-category training split."""
    if n == 0:
        return []
    df = pd.read_parquet(splits_dir / f"train_{cat}.parquet")
    rng = random.Random(seed + hash(cat) % 1000)
    indices = list(range(len(df)))
    rng.shuffle(indices)
    take = indices[: min(n, len(df))]
    return [
        {"id": row["id"], "category": cat, "prompt": row["prompt"], "answer": str(row["answer"]), "source": "real"}
        for row in df.iloc[take].to_dict(orient="records")
    ]


def _easy_batch(easy_pool: Path, n: int, seed: int) -> list[dict]:
    if n == 0:
        return []
    df = pd.read_parquet(easy_pool)
    rng = random.Random(seed + 17)
    indices = list(range(len(df)))
    rng.shuffle(indices)
    take = indices[: min(n, len(df))]
    return [
        {"id": row["id"], "category": row["category"], "prompt": row["prompt"], "answer": str(row["answer"]), "source": "easy"}
        for row in df.iloc[take].to_dict(orient="records")
    ]


def build(
    recipe: dict[str, dict[str, int]],
    out_path: Path,
    splits_dir: Path,
    seed: int = 20260515,
    easy_pool: Path | None = None,
    easy_count: int = 0,
) -> int:
    """Materialise a JSONL training file matching `recipe`.

    Returns the total row count written.
    """
    rng = random.Random(seed)
    rows: list[dict] = []
    for cat, counts in recipe.items():
        synth_n = counts.get("synth", 0)
        real_n = counts.get("real", 0)
        rows.extend(_gen_batch(cat, synth_n, seed + hash(cat) % 100000))
        rows.extend(_real_batch(cat, real_n, splits_dir, seed))
    if easy_count and easy_pool is not None:
        rows.extend(_easy_batch(easy_pool, easy_count, seed))

    rng.shuffle(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest all_hard_categories_plan/tests/test_compose.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add all_hard_categories_plan/ahc/compose.py all_hard_categories_plan/tests/test_compose.py
git commit --only all_hard_categories_plan/ahc/compose.py all_hard_categories_plan/tests/test_compose.py -m "$(cat <<'EOF'
ahc: A-infra compose.py — training data composer per recipe

Deterministic JSONL training-file builder; one recipe -> one shuffled
multi-category mix of synth-generated + real-sliced + optional easy-anchor
rows. Used by all Group A axes (A1 real ratio, A3 cold-start size, A4 easy
anchor).

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: Build easy-anchor pool for A4

**Files:**
- Create: `all_hard_categories_plan/data/easy_anchor_pool.parquet` (data artifact)

Sample 200 rows from each of the 3 easy categories (gravity, numeral, unit_conversion) from `dataset/train.csv`, write to a single parquet for use as the easy-anchor source.

- [ ] **Step 1: Materialise the parquet**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run python -c "
import pandas as pd
import csv
cat_map = {row['id']: row['category'] for row in csv.DictReader(open('dataset/train_categories.csv'))}
df = pd.read_csv('dataset/train.csv')
df['category'] = df['id'].map(cat_map)
easy = df[df['category'].isin(['gravity', 'numeral', 'unit_conversion'])].copy()
sampled = easy.groupby('category').head(200)
sampled.to_parquet('all_hard_categories_plan/data/easy_anchor_pool.parquet', index=False)
print('easy anchor pool:', len(sampled), 'rows')
print(sampled['category'].value_counts().to_dict())
"
```

Expected: 600 rows, 200 per easy category.

- [ ] **Step 2: Commit**

```bash
git add all_hard_categories_plan/data/easy_anchor_pool.parquet
git commit --only all_hard_categories_plan/data/easy_anchor_pool.parquet -m "$(cat <<'EOF'
ahc: A-infra easy_anchor_pool.parquet — 200/cat * 3 easy categories

Source for axis A4 (easy-anchor mix). 600 rows sampled from gravity,
numeral, unit_conversion in dataset/train.csv.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: A1 — Real-data inclusion ratio (3 variants)

Hypothesis: Real puzzles from `train.csv` help more than synth alone, but a 100% real recipe is too small. Test three mix points and find the sweet spot.

The three variants:
- **A1_synth_only**: 800 synth/cat (no real). Total ~4800 rows.
- **A1_50_50**: 400 synth + 400 real/cat (where 400 real may exceed actual real-row count for small cats — cap at min(400, available)). Aim ~ 4800 rows but smaller in practice.
- **A1_30_70**: 200 synth + 800 real/cat (capped at available real). Real-heavy.

All three use the same training config (rank=32, all-linear, α=64, 2 epochs, lr=2e-4, bs=2, grad-accum=4, max-seq=4096) and the same combined real holdout for eval.

**Files:**
- Create: `all_hard_categories_plan/scripts/build_A1_data.sh` (or inline commands; use the latter for simplicity)
- Create: `all_hard_categories_plan/runs/A1_synth_only/config.yaml`
- Create: `all_hard_categories_plan/runs/A1_50_50/config.yaml`
- Create: `all_hard_categories_plan/runs/A1_30_70/config.yaml`
- Create: `all_hard_categories_plan/queue/pending/JOB-AHC-A1-synth_only.md`
- Create: `all_hard_categories_plan/queue/pending/JOB-AHC-A1-50_50.md`
- Create: `all_hard_categories_plan/queue/pending/JOB-AHC-A1-30_70.md`

- [ ] **Step 1: Build the three training corpora**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
mkdir -p all_hard_categories_plan/data/axes/A1 all_hard_categories_plan/runs/A1_synth_only all_hard_categories_plan/runs/A1_50_50 all_hard_categories_plan/runs/A1_30_70
uv run python -c "
from pathlib import Path
from all_hard_categories_plan.ahc.compose import build
from all_hard_categories_plan.ahc.categories import Category

splits = Path('all_hard_categories_plan/data/splits')
data = Path('all_hard_categories_plan/data/axes/A1')

# synth_only: 800 synth/cat, 0 real
recipe = {c.value: {'synth': 800, 'real': 0} for c in Category}
n = build(recipe=recipe, out_path=data/'train_synth_only.jsonl', splits_dir=splits, seed=20260515)
print('A1_synth_only:', n, 'rows')

# 50_50: 400 synth + 400 real (capped at available)
recipe = {c.value: {'synth': 400, 'real': 400} for c in Category}
n = build(recipe=recipe, out_path=data/'train_50_50.jsonl', splits_dir=splits, seed=20260516)
print('A1_50_50:', n, 'rows')

# 30_70: 200 synth + 800 real
recipe = {c.value: {'synth': 200, 'real': 800} for c in Category}
n = build(recipe=recipe, out_path=data/'train_30_70.jsonl', splits_dir=splits, seed=20260517)
print('A1_30_70:', n, 'rows')
"
```

Expected output: three row counts. The 50_50 and 30_70 counts will be less than 4800 because some categories have < 400 / 800 real rows. Note actual sizes for the YAML configs.

- [ ] **Step 2: Convert JSONL to parquet (the trainer expects parquet)**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run python -c "
import pandas as pd
from pathlib import Path
for fname in ['train_synth_only', 'train_50_50', 'train_30_70']:
    df = pd.read_json(Path(f'all_hard_categories_plan/data/axes/A1/{fname}.jsonl'), lines=True)
    df.to_parquet(Path(f'all_hard_categories_plan/data/axes/A1/{fname}.parquet'), index=False)
    print(f'{fname}: {len(df)} rows -> parquet')
"
```

- [ ] **Step 3: Write the three YAML configs**

Write `all_hard_categories_plan/runs/A1_synth_only/config.yaml`:

```yaml
exp_id: A1_synth_only
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
data: all_hard_categories_plan/data/axes/A1/train_synth_only.parquet
output_dir: all_hard_categories_plan/runs/A1_synth_only
lora:
  r: 32
  alpha: 64
  dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
training:
  num_train_epochs: 2
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 4
  learning_rate: 0.0002
  warmup_ratio: 0.05
  logging_steps: 25
  save_steps: 500
  seed: 42
  bf16: true
  max_seq_length: 4096
```

Write the same content to `A1_50_50/config.yaml` and `A1_30_70/config.yaml` with appropriate `exp_id`, `data`, and `output_dir` substitutions.

- [ ] **Step 4: Write the three queue manifests**

For each variant, write `all_hard_categories_plan/queue/pending/JOB-AHC-A1-<variant>.md` using the template at `all_hard_categories_plan/queue/JOB-TEMPLATE.md`. Example for `synth_only`:

```markdown
---
id: JOB-AHC-A1-synth_only
axis: A1_data_ratio
variant: synth_only
hypothesis: "Establishes the floor of synth-only multi-task SFT lift over the F6 baseline. If this doesn't clear +5%/+5%, the synth distribution is too off-distribution from real."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "<choose at approval, e.g. 5090:0>"
estimated_wall: "<~1.5h synth_only training + ~25m eval on 864+300 = ~2h total>"
training_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.train_sft \
    --config all_hard_categories_plan/runs/A1_synth_only/config.yaml
eval_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/splits/holdout_all.parquet \
    --backend vllm \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter all_hard_categories_plan/runs/A1_synth_only/adapter \
    --output all_hard_categories_plan/runs/A1_synth_only/eval_real.json \
    --exp-id A1_synth_only_real \
    --store-per-row
followup_eval_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/synth/baseline_holdout.parquet \
    --backend vllm \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter all_hard_categories_plan/runs/A1_synth_only/adapter \
    --output all_hard_categories_plan/runs/A1_synth_only/eval_synth.json \
    --exp-id A1_synth_only_synth \
    --store-per-row
success_criterion: "Real holdout per-category accuracy >= F6 baseline + 5pp on at least 3 of 6 categories AND synth holdout per-category >= F6 + 5pp on at least 3 of 6. Combined report committed to HARD_CATEGORIES_LOG."
rollback: "rm -rf all_hard_categories_plan/runs/A1_synth_only/{adapter,checkpoints,eval_*.json,train.log}"
---

# Notes

- A1 is the FIRST axis to run because the +22-26pp synth-vs-real gap from F6 makes synth-only-trained axes risk not transferring. If A1_synth_only clears the gate on synth but not real, that diagnoses the issue cleanly.
- 4800 rows total; rank=32 all-linear LoRA on 4B with bs=2 ga=4 max-seq=4096 -> ~600 effective batches/epoch x 2 = ~1200 steps. Estimate ~1.5h on a 5090 or 4090.
- Use the same `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<n>` pattern from JOB-AHC-001 (baseline) — this is mandatory.

# Risks / failure modes

- vLLM may need explicit `enable_lora=True` for adapter eval — `make_vllm_backend` already passes it when --adapter is set; verify before launch.
- 4096 max_seq may truncate some Nemotron-thinking outputs at train time. If train loss spikes, lower to 2048 + revisit.

# Result (filled when moved to done/)
- accuracy_real_per_category: TBD
- accuracy_synth_per_category: TBD
- gate: TBD
- per_category_lift_vs_baseline: TBD
- artifact: all_hard_categories_plan/runs/A1_synth_only/
```

Replicate for `A1_50_50` and `A1_30_70` with variant names substituted, the hypothesis adjusted ("50/50 synth/real should bridge the synth-real gap" / "real-heavy should transfer best to real but may underfit synth").

- [ ] **Step 5: Surface the three manifests to the user (chat output, not a code step)**

After committing, send:

> Three JOB-AHC-A1-* manifests queued in `all_hard_categories_plan/queue/pending/`. They share the same training topology (rank=32, all-linear, α=64, 2 epochs, lr=2e-4) and differ only in data mix. Each takes ~2h on one 5090/4090. They can run sequentially on the same GPU or in parallel on three different GPUs. Reply with `approve JOB-AHC-A1-<variant> on <gpu-idx>` for each (or all three together).

- [ ] **Step 6: Commit**

```bash
git add all_hard_categories_plan/data/axes/A1/ all_hard_categories_plan/runs/A1_synth_only/config.yaml all_hard_categories_plan/runs/A1_50_50/config.yaml all_hard_categories_plan/runs/A1_30_70/config.yaml all_hard_categories_plan/queue/pending/JOB-AHC-A1-*.md
git commit --only <those files> -m "$(cat <<'EOF'
ahc: A1 axis — real-data inclusion ratio (3 variants queued)

JOB-AHC-A1-synth_only / 50_50 / 30_70. Same LoRA + training settings;
differ only in synth-vs-real mix. Probes the +22-26pp synth-real gap
identified in the F6 baseline.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: A3 — Cold-start size sweep (deferred until A1 winner picked)

A3 sweeps total training rows: 1k / 5k / 15k per category at the A1-winning ratio. Hold this task pending A1 results so we know the right mix ratio. Add a placeholder note in the README that A3 follows A1.

(No new code; this is a queue entry.)

---

## Task 5: A4 — Easy-anchor mix (parallel to A1 if budget allows)

Three variants, each at the A1_50_50 ratio plus an easy anchor:
- **A4_0pct**: 0 easy rows (control = A1_50_50 itself).
- **A4_10pct**: ~480 easy rows mixed in (10% of total).
- **A4_30pct**: ~1440 easy rows mixed in (30%).

Same training config and same eval splits as A1, with one addition: the eval reports easy-category accuracy too (so we detect regression). To do this, augment the combined real holdout with 100 random rows from `data/easy_anchor_pool.parquet` (deduplicating vs training set).

(Implementation deferred to a follow-up task — only queue if A1 reveals easy-regression as a problem.)

---

## Task 6: Final pytest sweep + README update

After A1 (and A4) data + manifests land:

- [ ] **Step 1: Run full pytest**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run pytest all_hard_categories_plan/tests/ -v
```

Expected: 65 (foundation) + 4 (compose) = 69 passed.

- [ ] **Step 2: Update README status table**

Mark Group A axes as `queued — awaits JOB-AHC-A1-* approval` and add a Recent JOBs section linking to the three pending manifests.

- [ ] **Step 3: Commit**

```bash
git add all_hard_categories_plan/README.md
git commit --only all_hard_categories_plan/README.md -m "ahc: README updates Group A status to queued

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

## Self-Review

- **Spec coverage**: Group A axes A1, A3, A4 covered; A2 (per-category specialist + merge) explicitly deferred. Task 4 / Task 5 explicitly placeholders for after A1 lands.
- **Placeholder scan**: `<choose at approval, e.g. 5090:0>` in the manifests is the only intentional placeholder — it's user-filled at approval time, mirroring the cipher_plan / cryptarithm_plan / AHC F6 pattern.
- **Type consistency**: `build()` signature consistent; `_GENERATORS` dict keys match `Category.value` enum values; recipe shape (`{cat: {'synth': int, 'real': int}}`) is the same in tests and runtime.
- **Cross-axis consistency**: All variants use the same LoRA hyperparameters (rank=32 all-linear α=64), same eval splits (combined real holdout + synth holdout), same prompt-suffix protocol as F6 baseline.
- **Scope check**: Focused on A1 + supporting infrastructure. A3 and A4 explicitly held until A1 winner emerges.

---

## Execution Handoff

Plan saved to [docs/superpowers/plans/2026-05-15-all-hard-categories-axes-A.md](.). Two execution paths:

**Option 1 (recommended — inline since most work is CPU-only):** I execute Tasks 1-3 + 6 inline; you approve the three A1 GPU manifests when ready.

**Option 2:** Dispatch a sub-agent to execute Tasks 1-3 + 6, then surface the manifests.

Both end at the same point: three queue/pending/JOB-AHC-A1-* manifests awaiting user approval.
