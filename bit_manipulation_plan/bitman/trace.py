"""CoT trace formatters — five variants for axis 2.

All formatters take a `Puzzle` and emit a CoT trace ending in
`\\boxed{<8-bit-binary>}`.
"""
from __future__ import annotations

from typing import List, Tuple

from bit_manipulation_plan.bitman import operators as op_lib
from bit_manipulation_plan.bitman.synth import Puzzle
from bit_manipulation_plan.bitman.verifier import format_binary


def _op_label(op: str, n: int) -> str:
    if op in {"shl", "shr", "rol", "ror"}:
        return f"{op.upper()} {n}"
    return op.upper()


def _arg_to_str(arg: str) -> str:
    if arg == "input":
        return "input"
    if arg.startswith("w"):
        return arg
    if arg.startswith("const:"):
        c = int(arg.split(":")[1], 16)
        return f"0x{c:02X}"
    return arg


def _trace_steps(p: Puzzle, x: int) -> List[Tuple[str, int]]:
    """Run the puzzle's DAG on input x; return (description, wire-value) pairs."""
    wires: list[int] = []
    out: List[Tuple[str, int]] = []
    for node in p.dag.nodes:
        meta = op_lib.OP_TABLE[node.op]
        fn = meta["fn"]
        resolved: list[int] = []
        for a in node.args:
            if a == "input":
                resolved.append(x)
            elif a.startswith("w"):
                resolved.append(wires[int(a[1:])])
            elif a.startswith("const:"):
                resolved.append(int(a.split(":")[1], 16))
        if meta.get("has_n"):
            val = fn(resolved[0], node.n)
        else:
            val = fn(*resolved)
        wires.append(val)
        arg_str = ", ".join(_arg_to_str(a) for a in node.args)
        desc = f"w{len(wires) - 1} = {_op_label(node.op, node.n)}({arg_str})"
        out.append((desc, val))
    return out


def format_step_labeled(p: Puzzle) -> str:
    """V1 — Step 1: w1 = AND(input, 0xF0)  => 0b10110000 (0xB0)"""
    lines = ["Input demonstrations:"]
    for inp, out in p.demos:
        lines.append(f"  {format_binary(inp)} -> {format_binary(out)}")
    lines.append("")
    lines.append(f"Query input: {format_binary(p.query_input)} (0x{p.query_input:02X})")
    lines.append("")
    lines.append("Applying the rule step-by-step:")
    for i, (desc, val) in enumerate(_trace_steps(p, p.query_input), 1):
        lines.append(f"Step {i}: {desc}  => {format_binary(val)} (0x{val:02X})")
    lines.append("")
    lines.append(f"Answer: \\boxed{{{format_binary(p.query_output)}}}")
    return "\n".join(lines)


def format_truth_table_first(p: Puzzle) -> str:
    """V2 — Tabulate demos, then deduce."""
    lines = ["Truth table from demonstrations:"]
    lines.append("  input    -> output")
    for inp, out in p.demos:
        lines.append(f"  {format_binary(inp)} -> {format_binary(out)}")
    lines.append("")
    lines.append("Deducing rule from the pattern, then applying to the query.")
    lines.append("")
    lines.append(f"Query: {format_binary(p.query_input)}")
    for i, (desc, val) in enumerate(_trace_steps(p, p.query_input), 1):
        lines.append(f"  {desc} => {format_binary(val)}")
    lines.append("")
    lines.append(f"Answer: \\boxed{{{format_binary(p.query_output)}}}")
    return "\n".join(lines)


def format_demo_by_demo(p: Puzzle) -> str:
    """V3 — After deducing, verify against EACH demo before answering."""
    lines = ["Hypothesizing a rule from the demos..."]
    lines.append("")
    for i, (inp, out) in enumerate(p.demos):
        steps = _trace_steps(p, inp)
        last = steps[-1][1]
        ok = "PASS" if last == out else "FAIL"
        lines.append(
            f"Verify against demo {i + 1}: input {format_binary(inp)} ; "
            f"expected {format_binary(out)} ; computed {format_binary(last)} ; {ok}"
        )
    lines.append("")
    lines.append("All demos pass. Applying rule to query.")
    for i, (desc, val) in enumerate(_trace_steps(p, p.query_input), 1):
        lines.append(f"Step {i}: {desc} => {format_binary(val)}")
    lines.append("")
    lines.append(f"Answer: \\boxed{{{format_binary(p.query_output)}}}")
    return "\n".join(lines)


def format_hex_binary_dual(p: Puzzle) -> str:
    """V4 — Every value annotated as both 0bXXXXXXXX and 0xXX."""
    lines = ["Demos:"]
    for inp, out in p.demos:
        lines.append(
            f"  0b{format_binary(inp)} (0x{inp:02X}) -> "
            f"0b{format_binary(out)} (0x{out:02X})"
        )
    lines.append("")
    lines.append(f"Query: 0b{format_binary(p.query_input)} (0x{p.query_input:02X})")
    for i, (desc, val) in enumerate(_trace_steps(p, p.query_input), 1):
        lines.append(
            f"Step {i}: {desc} => 0b{format_binary(val)} (0x{val:02X})"
        )
    lines.append("")
    lines.append(f"Answer: \\boxed{{{format_binary(p.query_output)}}}")
    return "\n".join(lines)


def format_pseudo_python(p: Puzzle) -> str:
    """V5 — Express the rule as Python expressions on each wire."""
    py_binary_op = {"and": "&", "or": "|", "xor": "^"}
    lines = ["Demos:"]
    for inp, out in p.demos:
        lines.append(f"  x={format_binary(inp)} -> {format_binary(out)}")
    lines.append("")
    lines.append("rule:")
    wire_exprs: list[str] = []
    for i, node in enumerate(p.dag.nodes):
        parts: list[str] = []
        for a in node.args:
            if a == "input":
                parts.append("x")
            elif a.startswith("w"):
                parts.append(f"({wire_exprs[int(a[1:])]})")
            elif a.startswith("const:"):
                parts.append(a.split(":")[1])
        if node.op in py_binary_op:
            wire_exprs.append(f"({parts[0]} {py_binary_op[node.op]} {parts[1]}) & 0xFF")
        elif node.op == "not":
            wire_exprs.append(f"(~{parts[0]}) & 0xFF")
        elif node.op == "shl":
            wire_exprs.append(f"({parts[0]} << {node.n}) & 0xFF")
        elif node.op == "shr":
            wire_exprs.append(f"({parts[0]} >> {node.n}) & 0xFF")
        elif node.op == "mask":
            wire_exprs.append(f"({parts[0]} & {parts[1]}) & 0xFF")
        else:
            # rol/ror/maj/choose: explicit function call
            extra = f", {node.n}" if op_lib.OP_TABLE[node.op].get("has_n") else ""
            wire_exprs.append(f"{node.op}({', '.join(parts)}{extra})")
        lines.append(f"  w{i} = {wire_exprs[i]}")
    lines.append(f"  y = w{len(p.dag.nodes) - 1}")
    lines.append("")
    lines.append(f"Apply to x = 0x{p.query_input:02X}:")
    for i, (desc, val) in enumerate(_trace_steps(p, p.query_input), 1):
        lines.append(f"  Step {i}: {desc} => 0b{format_binary(val)}")
    lines.append("")
    lines.append(f"Answer: \\boxed{{{format_binary(p.query_output)}}}")
    return "\n".join(lines)


VARIANTS = {
    "step_labeled": format_step_labeled,
    "truth_table_first": format_truth_table_first,
    "demo_by_demo": format_demo_by_demo,
    "hex_binary_dual": format_hex_binary_dual,
    "pseudo_python": format_pseudo_python,
}
