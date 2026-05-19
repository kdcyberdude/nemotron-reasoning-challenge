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
    lines.append(f"Apply to question t = {t_q}:")
    lines.append(
        f"d = 0.5 × {mean_g:.3f} × {t_q}² = 0.5 × {mean_g:.3f} × {t2_q:.4f} = {answer}"
    )
    lines.append("")
    lines.append(f"\\boxed{{{answer}}}")
    return "\n".join(lines)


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
    for val, sym in _ROMAN_VALS:
        if remainder <= 0:
            break
        count = remainder // val
        if count > 0:
            remainder -= count * val
            lines.append(f"  {count} × {val} ({sym * count})")
    lines.append("")
    lines.append(f"{n} = {answer}")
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
    print("Generating unit_conversion traces...")
    write_traces("unit_conversion", unit_conversion_trace, "reasoning_unit_conversion.jsonl")
    print("Generating numeral traces...")
    write_traces("numeral", numeral_trace, "reasoning_numeral.jsonl")
    print("Done.")
