#!/usr/bin/env python3
"""Generate step-by-step reasoning traces for gravity, unit_conversion, and numeral."""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
PROBLEMS_DIR = os.path.join(ROOT, "problems")


# ── Arithmetic helpers (ported from store_types) ──────────────────────────────

def _fmt_int_with_dp(value: int, dp: int) -> str:
    if dp == 0:
        return str(value)
    s = str(value).zfill(dp + 1)
    s = s[: len(s) - dp] + "." + s[len(s) - dp :]
    s = s.lstrip("0") or "0"
    if s.startswith("."):
        s = "0" + s
    return s


def truncate_3dp(s: str) -> str:
    if "." not in s:
        return s
    integer, frac = s.split(".")
    return integer + "." + frac[:3] if len(frac) > 3 else s


def _dp_count(s: str) -> int:
    return len(s.split(".")[1]) if "." in s else 0


def pad_dp(s: str, n: int) -> str:
    if "." not in s:
        s = s + "."
    integer, frac = s.split(".")
    return integer + "." + frac.ljust(n, "0")


def cast_dp_pair(a: str, b: str) -> tuple:
    da, db = _dp_count(a), _dp_count(b)
    target = max(da, db)
    return pad_dp(a, target), pad_dp(b, target), target, target


def long_multiplication_lines(a_str: str, b_str: str) -> tuple:
    a_dp = len(a_str.split(".")[1]) if "." in a_str else 0
    b_dp = len(b_str.split(".")[1]) if "." in b_str else 0
    total_dp = a_dp + b_dp

    a_int = int(a_str.replace(".", ""))
    b_int = int(b_str.replace(".", ""))

    lines: list = []
    b_digits_str = str(abs(b_int))
    b_num_digits = len(b_digits_str)

    components: list = []
    for i in range(b_num_digits - 1, -1, -1):
        d = int(b_digits_str[i])
        if d == 0:
            continue
        comp_scaled = d * (10 ** (b_num_digits - 1 - i))
        comp_display = _fmt_int_with_dp(comp_scaled, b_dp)
        if b_dp > 0:
            comp_display = pad_dp(comp_display, b_dp)

        product_int = a_int * comp_scaled
        product_display = _fmt_int_with_dp(product_int, total_dp)
        if total_dp > 0:
            product_display = pad_dp(product_display, total_dp)
        components.append((comp_display, product_int, product_display))

    for comp_display, _, product_display in components:
        lines.append(f"{a_str} * {comp_display} = {product_display}")

    if len(components) >= 2:
        running = components[0][1]
        for i in range(1, len(components)):
            running_display = _fmt_int_with_dp(running, total_dp)
            if total_dp > 0:
                running_display = pad_dp(running_display, total_dp)
            running += components[i][1]
            sum_display = _fmt_int_with_dp(running, total_dp)
            if total_dp > 0:
                sum_display = pad_dp(sum_display, total_dp)
            lines.append(f"{running_display} + {components[i][2]} = {sum_display}")

    total = a_int * b_int
    result_str = _fmt_int_with_dp(total, total_dp)
    return lines, result_str


def long_division_lines(numerator_str: str, denominator_str: str, max_decimal_digits: int = 3) -> tuple:
    n_dp = len(numerator_str.split(".")[1]) if "." in numerator_str else 0
    d_dp = len(denominator_str.split(".")[1]) if "." in denominator_str else 0
    max_dp = max(n_dp, d_dp)

    num = int(round(float(numerator_str) * 10**max_dp))
    den = int(round(float(denominator_str) * 10**max_dp))

    lines: list = []
    acc = 0
    decimal_digits = 0

    def fmt_acc() -> str:
        if decimal_digits == 0:
            return str(acc)
        s = str(acc).zfill(decimal_digits + 1)
        return s[:-decimal_digits] + "." + s[-decimal_digits:]

    def fmt_scale() -> str:
        if decimal_digits == 0:
            return "1"
        return "0." + "0" * (decimal_digits - 1) + "1"

    lines.append(f"= {fmt_acc()} + {fmt_scale()} * {num} / {den}")

    while decimal_digits <= max_decimal_digits:
        if num >= den:
            num -= den
            acc += 1
            lines.append(f"= {fmt_acc()} + {fmt_scale()} * {num} / {den}")
        else:
            decimal_digits += 1
            if decimal_digits > max_decimal_digits:
                break
            num *= 10
            acc *= 10
            lines.append(f"= {fmt_acc()} + {fmt_scale()} * {num} / {den}")

    if decimal_digits > max_decimal_digits:
        decimal_digits = max_decimal_digits
    return lines, fmt_acc()


# ── Trace generators ──────────────────────────────────────────────────────────

def gravity_trace(prob: dict) -> str | None:
    examples = prob.get("examples", [])
    question = prob.get("question", "")

    lines: list = []
    lines.append(
        "We need to determine the falling distance using d = k*t^2. "
        "Let me find k from the examples."
    )
    lines.append("I will put my final answer inside \\boxed{}.")
    lines.append("")

    k_strs: list = []
    for ex in examples:
        t_val = float(ex["input_value"])
        if t_val <= 0:
            continue
        t_sq_full = str(round(t_val * t_val, 4))
        t_sq_str = truncate_3dp(t_sq_full)
        d_str = truncate_3dp(ex["output_value"])

        lines.append(f"t = {ex['input_value']}s, d = {ex['output_value']}m:")
        lines.append(f"t^2 = {ex['input_value']} * {ex['input_value']}:")
        sq_lines, sq_result = long_multiplication_lines(ex["input_value"], ex["input_value"])
        lines.extend(sq_lines)
        if sq_result != t_sq_full:
            lines.append(f"= {t_sq_full}")
        d_cast, tsq_cast, _, _ = cast_dp_pair(d_str, t_sq_str)
        lines.append(
            f"k = {ex['output_value']} / {ex['input_value']}^2 "
            f"= {d_str} / {t_sq_full} = {d_cast} / {tsq_cast}"
        )
        div_lines, k_str = long_division_lines(d_cast, tsq_cast)
        lines.extend(div_lines)
        lines.append(f"= {k_str}")
        k_strs.append(k_str)
        lines.append("")

    if not k_strs:
        return None

    k_values = [float(s) for s in k_strs]
    k_list_str = ", ".join(k_strs)
    lines.append(f"k values: {k_list_str}")
    paired = sorted(zip(k_values, k_strs))
    sorted_k_str = ", ".join(s for _, s in paired)
    lines.append(f"k values (sorted): {sorted_k_str}")
    if len(paired) % 2 == 0 and len(paired) >= 2:
        _, k_fit_str = paired[len(paired) // 2 - 1]
    else:
        _, k_fit_str = paired[len(paired) // 2]
    lines.append(f"The median k is {k_fit_str}.")

    lines.append("")
    lines.append(f"For t = {question}:")
    lines.append(f"t^2 = {question} * {question}:")
    sq_lines, t_sq_str = long_multiplication_lines(question, question)
    lines.extend(sq_lines)
    lines.append(f"= {t_sq_str}")
    lines.append("")
    k_display = k_fit_str.rstrip("0").rstrip(".")
    lines.append(f"d = {k_display} * {t_sq_str}:")
    mult_lines, mult_result = long_multiplication_lines(k_display, t_sq_str)
    lines.extend(mult_lines)
    dot = mult_result.index(".")
    boxed_answer = mult_result[: dot + 4]
    lines.append(f"= {boxed_answer}")

    lines.append("")
    lines.append("I will now return the answer in \\boxed{}")
    lines.append(f"The answer in \\boxed{{–}} is \\boxed{{{boxed_answer}}}")
    return "\n".join(lines)


def unit_conversion_trace(prob: dict) -> str | None:
    examples = prob.get("examples", [])
    question = prob.get("question", "")

    lines: list = []
    lines.append(
        "We need to find a conversion rule that maps the inputs to outputs. "
        "Let me check if it's a linear factor."
    )
    lines.append("I will put my final answer inside \\boxed{}.")
    lines.append("")

    factor_strs: list = []
    for ex in examples:
        inp = float(ex["input_value"])
        if inp == 0:
            continue
        out_str = truncate_3dp(ex["output_value"])
        inp_str = truncate_3dp(ex["input_value"])
        lines.append(f"{ex['input_value']} -> {ex['output_value']}")
        inp_cast, out_cast, inp_dp, out_dp = cast_dp_pair(inp_str, out_str)
        lines.append(
            f"Casting input to {inp_dp} decimal places, "
            f"output to {out_dp} decimal places: "
            f"{inp_cast} -> {out_cast}"
        )
        lines.append(f"factor = {out_cast} / {inp_cast}")
        div_lines, factor_str = long_division_lines(out_cast, inp_cast)
        lines.extend(div_lines)
        lines.append(f"= {factor_str}")
        factor_strs.append(factor_str)
        lines.append("")

    if not factor_strs:
        return None

    factors = [float(s) for s in factor_strs]
    f_list_str = ", ".join(factor_strs)
    lines.append(f"factor values: {f_list_str}")
    paired = sorted(zip(factors, factor_strs))
    sorted_str = ", ".join(s for _, s in paired)
    lines.append(f"factor values (sorted): {sorted_str}")
    if len(paired) % 2 == 0 and len(paired) >= 2:
        _, med_factor_str = paired[len(paired) // 2 - 1]
    else:
        _, med_factor_str = paired[len(paired) // 2]
    lines.append(f"The median factor is {med_factor_str}.")

    q_str = question
    med_display = med_factor_str.rstrip("0").rstrip(".")
    lines.append("")
    lines.append(f"Converting {q_str}:")
    lines.append(f"{q_str} * {med_display}:")
    mult_lines, mult_result = long_multiplication_lines(q_str, med_display)
    lines.extend(mult_lines)
    dot = mult_result.index(".")
    boxed_answer = mult_result[: dot + 4]
    lines.append(f"= {boxed_answer}")

    lines.append("")
    lines.append("I will now return the answer in \\boxed{}")
    lines.append(f"The answer in \\boxed{{–}} is \\boxed{{{boxed_answer}}}")
    return "\n".join(lines)


_ROMAN_VALS = [
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
    (100,  "C"), (90,  "XC"), (50,  "L"), (40,  "XL"),
    (10,   "X"), (9,   "IX"), (5,   "V"), (4,   "IV"),
    (1,    "I"),
]

# Pre-build reference table for 1–100
_ROMAN_TABLE: list[tuple[int, str]] = []
for _n in range(1, 101):
    _rem = _n
    _parts = []
    for _val, _sym in _ROMAN_VALS:
        while _rem >= _val:
            _parts.append(_sym)
            _rem -= _val
    _ROMAN_TABLE.append((_n, "".join(_parts)))


def _to_roman(n: int) -> str:
    remaining = n
    parts: list = []
    for val, sym in _ROMAN_VALS:
        while remaining >= val:
            parts.append(sym)
            remaining -= val
    return "".join(parts)


def numeral_trace(prob: dict) -> str:
    examples = prob.get("examples", [])
    question = prob.get("question", "")
    n = int(question)

    lines: list = []
    lines.append("We need to determine the conversion rule from the examples:")
    for ex in examples[:3]:
        lines.append(f"  {ex['input_value']} -> {ex['output_value']}")
    lines.append("")
    lines.append("This is Arabic to Roman numeral conversion.")
    lines.append("")
    lines.append("Reference table (1-100):")
    for arabic, roman in _ROMAN_TABLE:
        lines.append(f"  {arabic} = {roman}")
    lines.append("")

    lines.append(f"Converting {n}:")
    remaining = n
    parts: list = []
    for val, sym in _ROMAN_VALS:
        while remaining >= val:
            lines.append(f"  {remaining} >= {val} -> {sym}, remainder {remaining - val}")
            parts.append(sym)
            remaining -= val

    computed = "".join(parts)
    lines.append("")
    spaced = " ".join(parts)
    lines.append(f"Result: {spaced} -> {computed}")
    lines.append("")
    lines.append("I will now return the answer in \\boxed{}")
    lines.append("The answer in \\boxed is")
    lines.append(f"\\boxed{{{computed}}}")
    return "\n".join(lines)


# ── I/O ───────────────────────────────────────────────────────────────────────

def load_problems_by_category(category: str) -> list:
    problems = []
    for fname in os.listdir(PROBLEMS_DIR):
        if not fname.endswith(".jsonl"):
            continue
        with open(os.path.join(PROBLEMS_DIR, fname)) as f:
            p = json.loads(f.readline())
        if p["category"] == category:
            problems.append(p)
    return problems


def write_traces(category: str, trace_fn, out_file: str) -> None:
    problems = load_problems_by_category(category)
    out_path = os.path.join(ROOT, out_file)
    written = skipped = 0
    with open(out_path, "w") as f:
        for prob in problems:
            try:
                trace = trace_fn(prob)
            except Exception as e:
                print(f"  SKIP {prob['id']}: {e}")
                skipped += 1
                continue
            if trace is None:
                skipped += 1
                continue
            record = {
                "id": prob["id"],
                "category": prob["category"],
                "prompt": prob["prompt"] + "\nPlease put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`",
                "question": prob.get("question", ""),
                "answer": prob["answer"],
                "reasoning_trace": trace,
            }
            f.write(json.dumps(record) + "\n")
            written += 1
    print(f"  {category}: wrote {written} traces → {out_file}" +
          (f" ({skipped} skipped)" if skipped else ""))


if __name__ == "__main__":
    print("Generating gravity traces...")
    write_traces("gravity", gravity_trace, "reasoning_gravity.jsonl")
    print("Generating unit_conversion traces...")
    write_traces("unit_conversion", unit_conversion_trace, "reasoning_unit_conversion.jsonl")
    print("Generating numeral traces...")
    write_traces("numeral", numeral_trace, "reasoning_numeral.jsonl")
    print("Done.")
