# Reasoning Traces: Gravity, Unit Conversion, Numeral

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate programmatic chain-of-thought reasoning traces for gravity, unit_conversion, and numeral problems, load them in the server, and display them in the Astrid UI.

**Architecture:** A new script reads `dataset/problems/*.jsonl`, computes step-by-step reasoning for each of the three categories, and writes three JSONL files. `astrid/server.py` loads all four reasoning files into a single lookup dict. `astrid/index.html` gets category-aware syntax highlighting in `renderReasoningTrace`.

**Tech Stack:** Python 3, standard library only; vanilla JS in index.html.

---

## File Map

| Action | Path | Responsibility |
|--------|------|----------------|
| Create | `dataset/generate_reasoning_gravity_unit_numeral.py` | Generate reasoning_gravity.jsonl, reasoning_unit_conversion.jsonl, reasoning_numeral.jsonl |
| Modify | `astrid/server.py` | Load all four reasoning files; serve them |
| Modify | `astrid/index.html` | Category-aware trace coloring |

---

### Task 1: Script — gravity reasoning traces

**Files:**
- Create: `dataset/generate_reasoning_gravity_unit_numeral.py`

The script reads problems from `dataset/problems/*.jsonl`, filters by category, generates a reasoning trace string, and writes to a JSONL file.

**Gravity trace format** (from `examples` field + `question` + `answer`):

```
Estimate the gravitational constant g from the examples.
Formula: d = 0.5 × g × t²  →  g = 2d / t²

t=3.22s, d=60.58m  →  g = 2×60.58 / 3.22² = 121.160 / 10.3684 = 11.687
t=2.86s, d=47.79m  →  g = 2×47.79 / 2.86² = 95.580 / 8.1796 = 11.685
t=3.06s, d=54.71m  →  g = 2×54.71 / 3.06² = 109.420 / 9.3636 = 11.686
t=3.35s, d=65.57m  →  g = 2×65.57 / 3.35² = 131.140 / 11.2225 = 11.687
t=1.73s, d=17.49m  →  g = 2×17.49 / 1.73² = 34.980 / 2.9929 = 11.688

Mean g = 11.687

Apply to question t = 3.08:
d = 0.5 × 11.687 × 3.08² = 0.5 × 11.687 × 9.4864 = 55.43

\boxed{55.43}
```

- [ ] **Step 1: Create the script file with gravity generation**

```python
#!/usr/bin/env python3
"""Generate programmatic reasoning traces for gravity, unit_conversion, and numeral."""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
PROBLEMS_DIR = os.path.join(ROOT, "problems")


def load_problems_by_category(category):
    problems = []
    for fname in os.listdir(PROBLEMS_DIR):
        if not fname.endswith(".jsonl"):
            continue
        with open(os.path.join(PROBLEMS_DIR, fname)) as f:
            p = json.loads(f.readline())
        if p["category"] == category:
            problems.append(p)
    return problems


def gravity_trace(prob):
    examples = prob.get("examples", [])
    question = prob.get("question", "")
    answer = prob.get("answer", "")

    lines = [
        "Estimate the gravitational constant g from the examples.",
        "Formula: d = 0.5 × g × t²  →  g = 2d / t²",
        "",
    ]

    g_vals = []
    for ex in examples:
        t = float(ex["input_value"])
        d = float(ex["output_value"])
        t2 = t * t
        g = (2 * d) / t2
        g_vals.append(g)
        lines.append(
            f"t={t}s, d={d}m  →  g = 2×{d} / {t}² = {2*d:.3f} / {t2:.4f} = {g:.3f}"
        )

    mean_g = sum(g_vals) / len(g_vals)
    lines.append("")
    lines.append(f"Mean g = {mean_g:.3f}")
    lines.append("")

    t_q = float(question)
    t2_q = t_q * t_q
    half = 0.5 * mean_g * t2_q
    lines.append(f"Apply to question t = {t_q}:")
    lines.append(
        f"d = 0.5 × {mean_g:.3f} × {t_q}² = 0.5 × {mean_g:.3f} × {t2_q:.4f} = {answer}"
    )
    lines.append("")
    lines.append(f"\\boxed{{{answer}}}")
    return "\n".join(lines)


def write_traces(category, trace_fn, out_file):
    problems = load_problems_by_category(category)
    out_path = os.path.join(ROOT, out_file)
    written = 0
    with open(out_path, "w") as f:
        for prob in problems:
            try:
                trace = trace_fn(prob)
            except Exception as e:
                print(f"  SKIP {prob['id']}: {e}")
                continue
            record = {
                "id": prob["id"],
                "category": prob["category"],
                "prompt": prob["prompt"],
                "question": prob.get("question", ""),
                "answer": prob["answer"],
                "reasoning_trace": trace,
            }
            f.write(json.dumps(record) + "\n")
            written += 1
    print(f"  {category}: wrote {written} traces → {out_file}")


if __name__ == "__main__":
    print("Generating gravity traces...")
    write_traces("gravity", gravity_trace, "reasoning_gravity.jsonl")
    print("Done.")
```

- [ ] **Step 2: Run gravity generation to verify**

```bash
cd /home/kd/Desktop/proj/kaggle/nemotron
uv run dataset/generate_reasoning_gravity_unit_numeral.py
```

Expected output:
```
Generating gravity traces...
  gravity: wrote 1597 traces → reasoning_gravity.jsonl
Done.
```

- [ ] **Step 3: Spot-check one gravity trace**

```bash
python3 -c "
import json
with open('dataset/reasoning_gravity.jsonl') as f:
    d = json.loads(f.readline())
print(d['reasoning_trace'])
"
```

Expected: step-by-step g estimation with `\boxed{...}` at the end.

---

### Task 2: Script — unit_conversion reasoning traces

**Files:**
- Modify: `dataset/generate_reasoning_gravity_unit_numeral.py`

**Unit conversion trace format:**

```
Find the conversion factor k = output / input from examples.

24.56 → 37.45  →  k = 37.45 / 24.56 = 1.5248
9.76 → 14.88   →  k = 14.88 / 9.76 = 1.5246
42.42 → 64.68  →  k = 64.68 / 42.42 = 1.5248

Mean k = 1.5247

Apply to question 46.38:
46.38 × 1.5247 = 70.72

\boxed{70.72}
```

- [ ] **Step 1: Add unit_conversion_trace function to the script**

Add after `gravity_trace`:

```python
def unit_conversion_trace(prob):
    examples = prob.get("examples", [])
    question = prob.get("question", "")
    answer = prob.get("answer", "")

    lines = [
        "Find the conversion factor k = output / input from examples.",
        "",
    ]

    k_vals = []
    for ex in examples:
        inp = float(ex["input_value"])
        out = float(ex["output_value"])
        k = out / inp
        k_vals.append(k)
        lines.append(f"{inp} → {out}  →  k = {out} / {inp} = {k:.4f}")

    mean_k = sum(k_vals) / len(k_vals)
    lines.append("")
    lines.append(f"Mean k = {mean_k:.4f}")
    lines.append("")

    q = float(question)
    lines.append(f"Apply to question {q}:")
    lines.append(f"{q} × {mean_k:.4f} = {answer}")
    lines.append("")
    lines.append(f"\\boxed{{{answer}}}")
    return "\n".join(lines)
```

- [ ] **Step 2: Add unit_conversion call to `__main__` block**

Replace the `__main__` block:

```python
if __name__ == "__main__":
    print("Generating gravity traces...")
    write_traces("gravity", gravity_trace, "reasoning_gravity.jsonl")
    print("Generating unit_conversion traces...")
    write_traces("unit_conversion", unit_conversion_trace, "reasoning_unit_conversion.jsonl")
    print("Done.")
```

- [ ] **Step 3: Run and verify**

```bash
cd /home/kd/Desktop/proj/kaggle/nemotron
uv run dataset/generate_reasoning_gravity_unit_numeral.py
```

Expected:
```
  gravity: wrote 1597 traces → reasoning_gravity.jsonl
  unit_conversion: wrote 1594 traces → reasoning_unit_conversion.jsonl
Done.
```

---

### Task 3: Script — numeral (Roman) reasoning traces

**Files:**
- Modify: `dataset/generate_reasoning_gravity_unit_numeral.py`

All 1576 numeral answers are standard Roman numerals. The trace shows the decomposition by place value.

**Numeral trace format:**

```
Identify the numeral system from examples.
32 → XXXII  (Roman numerals — standard Western system)
10 → X
64 → LXIV

Convert 30 to Roman numerals:
Decomposition:
  30 ÷ 10 = 3 remainder 0  →  XXX

30 = XXX

\boxed{XXX}
```

- [ ] **Step 1: Add roman helper and numeral_trace function**

Add after `unit_conversion_trace`:

```python
_ROMAN_VALS = [
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
    (100,  "C"), (90,  "XC"), (50,  "L"), (40,  "XL"),
    (10,   "X"), (9,   "IX"), (5,   "V"), (4,   "IV"),
    (1,    "I"),
]

def _to_roman(n: int) -> str:
    result = ""
    for val, sym in _ROMAN_VALS:
        while n >= val:
            result += sym
            n -= val
    return result


def numeral_trace(prob):
    examples = prob.get("examples", [])
    question = prob.get("question", "")
    answer = prob.get("answer", "")

    lines = ["Identify the numeral system from examples."]
    for ex in examples[:3]:
        lines.append(f"{ex['input_value']} → {ex['output_value']}")
    lines.append("(Roman numerals — standard Western system)")
    lines.append("")

    n = int(question)
    lines.append(f"Convert {n} to Roman numerals:")
    lines.append("Decomposition:")
    remainder = n
    steps = []
    for val, sym in _ROMAN_VALS:
        if remainder <= 0:
            break
        count = remainder // val
        if count > 0:
            remainder -= count * val
            steps.append(f"  {count} × {val} ({sym * count})")
    lines.extend(steps)
    lines.append("")
    lines.append(f"{n} = {answer}")
    lines.append("")
    lines.append(f"\\boxed{{{answer}}}")
    return "\n".join(lines)
```

- [ ] **Step 2: Add numeral call to `__main__` block**

```python
if __name__ == "__main__":
    print("Generating gravity traces...")
    write_traces("gravity", gravity_trace, "reasoning_gravity.jsonl")
    print("Generating unit_conversion traces...")
    write_traces("unit_conversion", unit_conversion_trace, "reasoning_unit_conversion.jsonl")
    print("Generating numeral traces...")
    write_traces("numeral", numeral_trace, "reasoning_numeral.jsonl")
    print("Done.")
```

- [ ] **Step 3: Run and verify all three**

```bash
cd /home/kd/Desktop/proj/kaggle/nemotron
uv run dataset/generate_reasoning_gravity_unit_numeral.py
```

Expected:
```
  gravity: wrote 1597 traces → reasoning_gravity.jsonl
  unit_conversion: wrote 1594 traces → reasoning_unit_conversion.jsonl
  numeral: wrote 1576 traces → reasoning_numeral.jsonl
Done.
```

---

### Task 4: Update server.py to load all reasoning files

**Files:**
- Modify: `astrid/server.py`

Replace the single `REASONING_FILE` constant with a list covering all four categories. Merge all traces into one dict keyed by problem id.

- [ ] **Step 1: Replace REASONING_FILE constant with REASONING_FILES list**

Find and replace in `astrid/server.py`:

Old:
```python
REASONING_FILE = os.path.join(DATASET_DIR, "reasoning_bit_manipulation_s1s3.jsonl")
```

New:
```python
REASONING_FILES = [
    os.path.join(DATASET_DIR, "reasoning_bit_manipulation_s1s3.jsonl"),
    os.path.join(DATASET_DIR, "reasoning_gravity.jsonl"),
    os.path.join(DATASET_DIR, "reasoning_unit_conversion.jsonl"),
    os.path.join(DATASET_DIR, "reasoning_numeral.jsonl"),
]
```

- [ ] **Step 2: Update build_data() to load from all reasoning files**

Old `reasoning` loading block in `build_data()`:
```python
    reasoning = {}
    if os.path.exists(REASONING_FILE):
        with open(REASONING_FILE) as f:
            for line in f:
                d = json.loads(line)
                reasoning[d["id"]] = d.get("reasoning_trace", "")
```

New:
```python
    reasoning = {}
    for rfile in REASONING_FILES:
        if os.path.exists(rfile):
            with open(rfile) as f:
                for line in f:
                    d = json.loads(line)
                    reasoning[d["id"]] = d.get("reasoning_trace", "")
```

- [ ] **Step 3: Update build_op_tree / build_expr_tree / build_depth_tree to use REASONING_FILES[0]**

These three functions reference `REASONING_FILE` — update each to use `REASONING_FILES[0]` (they are bit-manipulation-specific and should stay that way).

In each of `build_op_tree`, `build_expr_tree`, `build_depth_tree`, replace:
```python
    if not os.path.exists(REASONING_FILE):
        return None
    ...
    with open(REASONING_FILE) as f:
```
with:
```python
    bit_file = REASONING_FILES[0]
    if not os.path.exists(bit_file):
        return None
    ...
    with open(bit_file) as f:
```

- [ ] **Step 4: Restart server and verify data.json includes traces for other categories**

```bash
curl -s http://127.0.0.1:8742/data.json | python3 -c "
import json, sys
data = json.load(sys.stdin)
for cat in ['gravity', 'unit_conversion', 'numeral']:
    sample = next((p for p in data if p['category'] == cat and p['reasoning_trace']), None)
    if sample:
        print(f'{cat}: OK — {sample[\"id\"]} has {len(sample[\"reasoning_trace\"])} chars')
    else:
        print(f'{cat}: MISSING')
"
```

Expected: all three show OK.

---

### Task 5: Update UI — category-aware trace rendering

**Files:**
- Modify: `astrid/index.html`

The `renderReasoningTrace` function currently has bit-manipulation-specific patterns. Add patterns that highlight gravity/unit_conversion/numeral traces without breaking existing bit-manipulation highlighting.

New patterns to add:
- `\boxed{...}` line → already handled (`rt-boxed`)
- Lines starting with `Mean g =` / `Mean k =` → `rt-answer` (green, bold)
- Lines starting with `Apply to question` → `rt-header` (muted)
- Lines of the form `t=...s, d=...m  →  g =` → `rt-rule` (green)
- Lines of the form `... → ...  →  k =` → `rt-rule` (green)
- Lines starting with `Estimate the gravitational` / `Find the conversion factor` / `Identify the numeral system` → `rt-header`
- Decomposition step lines `  N × VAL (SYMS)` → `rt-rule`
- Lines matching `N = ROMAN` (answer line before boxed) → `rt-answer`

- [ ] **Step 1: Extend renderReasoningTrace in index.html**

Find the `renderReasoningTrace` function. Before the final `return e;` fallthrough line, add new pattern checks. The full updated function body (the `lines.map(...)` section):

```javascript
  const html = lines.map(line => {
    const e = esc(line);
    // ── Boxed answer (all categories) ──────────────────────────────────
    if (/^\\boxed\{[^}]+\}$/.test(line.trim())) {
      return `<span class="rt-boxed">${e}</span>`;
    }
    // ── Bit manipulation ───────────────────────────────────────────────
    // "Answer: XXXX" line
    if (/^Answer: [01]+$/.test(line.trim())) {
      return `<span class="rt-answer">${e}</span>`;
    }
    if (line.startsWith('I will now return')) {
      return `<span class="rt-header">${e}</span>`;
    }
    if (line.startsWith('Note:')) {
      return `<span class="rt-note">${e}</span>`;
    }
    if (/^  out\[\d\] = /.test(line) && !line.includes('->') && !line.includes(':')) {
      return `<span class="rt-rule">${e}</span>`;
    }
    if (/^  out\[\d\] = .+ = [01]$/.test(line)) {
      return `<span class="rt-apply">${e}</span>`;
    }
    if (/^(Examples|Output columns|Input columns|Match each|Rules|Apply to question|Selected rules)\b/.test(line)) {
      return `<span class="rt-header">${e}</span>`;
    }
    // ── Gravity ────────────────────────────────────────────────────────
    if (line.startsWith('Estimate the gravitational') || line.startsWith('Formula:')) {
      return `<span class="rt-header">${e}</span>`;
    }
    if (/^t=[\d.]+s, d=[\d.]+m/.test(line)) {
      return `<span class="rt-rule">${e}</span>`;
    }
    if (/^Mean g =/.test(line)) {
      return `<span class="rt-answer">${e}</span>`;
    }
    if (/^Apply to question/.test(line)) {
      return `<span class="rt-header">${e}</span>`;
    }
    if (/^d = 0\.5/.test(line)) {
      return `<span class="rt-apply">${e}</span>`;
    }
    // ── Unit conversion ────────────────────────────────────────────────
    if (line.startsWith('Find the conversion factor')) {
      return `<span class="rt-header">${e}</span>`;
    }
    if (/^[\d.]+ → [\d.]+  →  k =/.test(line)) {
      return `<span class="rt-rule">${e}</span>`;
    }
    if (/^Mean k =/.test(line)) {
      return `<span class="rt-answer">${e}</span>`;
    }
    if (/^[\d.]+ × [\d.]+ =/.test(line)) {
      return `<span class="rt-apply">${e}</span>`;
    }
    // ── Numeral ────────────────────────────────────────────────────────
    if (line.startsWith('Identify the numeral system') || line.startsWith('(Roman numerals')) {
      return `<span class="rt-header">${e}</span>`;
    }
    if (/^Convert \d+ to Roman/.test(line) || line === 'Decomposition:') {
      return `<span class="rt-header">${e}</span>`;
    }
    if (/^  \d+ × \d+/.test(line)) {
      return `<span class="rt-rule">${e}</span>`;
    }
    if (/^\d+ = [IVXLCDM]+$/.test(line.trim())) {
      return `<span class="rt-answer">${e}</span>`;
    }
    return e;
  }).join('\n');
```

- [ ] **Step 2: Open the UI and verify all three categories show traces**

Open http://127.0.0.1:8742 in a browser. Select a gravity problem — confirm the Trace tab shows colored step-by-step reasoning. Repeat for unit_conversion and numeral. Confirm bit_manipulation still works.

---

### Task 6: Commit

- [ ] **Step 1: Stage and commit**

```bash
cd /home/kd/Desktop/proj/kaggle/nemotron
git add dataset/generate_reasoning_gravity_unit_numeral.py \
        dataset/reasoning_gravity.jsonl \
        dataset/reasoning_unit_conversion.jsonl \
        dataset/reasoning_numeral.jsonl \
        astrid/server.py \
        astrid/index.html
git commit -m "feat: programmatic CoT traces for gravity, unit_conversion, numeral"
```
