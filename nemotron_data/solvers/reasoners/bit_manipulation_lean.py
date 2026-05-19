"""Minimalist reasoning generator for 8-bit bit-manipulation tasks.

Same algorithm as the reference, but emits a compact trace (~30-60 lines).
Standalone: only stdlib + dataclasses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

N_BITS = 8

SYM_FAMILIES = ("XOR", "OR", "AND")
ASYM_FAMILIES = ("AND-NOT", "XOR-NOT", "OR-NOT")
PAIR_FAMILIES = SYM_FAMILIES + ASYM_FAMILIES
UNARY_FAMILIES = ("I", "NOT")
CONSTANT_FAMILIES = ("0", "1")
SECTION_ORDER = (
    "Identity", "NOT", "Constant", "AND", "OR", "XOR",
    "AND-NOT", "OR-NOT", "XOR-NOT",
)

RuleFamily = Literal[
    "I", "NOT", "0", "1", "XOR", "OR", "AND",
    "AND-NOT", "XOR-NOT", "OR-NOT", "DEFAULT",
]


@dataclass(frozen=True)
class RuleCandidate:
    family: RuleFamily
    primary: Optional[int]
    secondary: Optional[int]
    expr: str

    @property
    def is_default(self) -> bool:
        return self.family == "DEFAULT"


def _normalize(value: str) -> str:
    bits = "".join(ch for ch in str(value) if ch in {"0", "1"})
    return bits if len(bits) == N_BITS else ""


def _col(values: Sequence[str], bit: int) -> str:
    return "".join(v[bit] for v in values)


def _not_bit(b: str) -> str:
    return "1" if b == "0" else "0"


def _invert(bits: str) -> str:
    return "".join(_not_bit(b) for b in bits)


def _bin_op(a: str, b: str, family: str) -> str:
    if family in ("AND", "AND-NOT"):
        return "1" if a == "1" and b == "1" else "0"
    if family in ("OR", "OR-NOT"):
        return "1" if a == "1" or b == "1" else "0"
    if family in ("XOR", "XOR-NOT"):
        return "1" if a != b else "0"
    raise ValueError(family)


def _apply_family(a_bits: str, b_bits: str, family: str, invert_b: bool = False) -> str:
    b_eff = _invert(b_bits) if invert_b else b_bits
    return "".join(_bin_op(x, y, family) for x, y in zip(a_bits, b_eff))


def _eval_rule(bits: str, rule: RuleCandidate) -> str:
    if rule.family == "DEFAULT" or rule.family == "1":
        return "1"
    if rule.family == "0":
        return "0"
    if rule.family == "I":
        return bits[rule.primary]  # type: ignore[index]
    if rule.family == "NOT":
        return _not_bit(bits[rule.primary])  # type: ignore[index]
    a = bits[rule.primary]  # type: ignore[index]
    b = bits[rule.secondary]  # type: ignore[index]
    if "-NOT" in rule.family:
        b = _not_bit(b)
    return _bin_op(a, b, rule.family.split("-")[0])


def _find(cands: List[RuleCandidate], fam: str, ep, es) -> Optional[RuleCandidate]:
    for c in cands:
        if c.family != fam:
            continue
        if c.primary == ep and (fam not in PAIR_FAMILIES or c.secondary == es):
            return c
    return None


def _stride_runs(per_bit: List[List[RuleCandidate]], direction: str) -> List[List[RuleCandidate]]:
    """Find longest stride-1 run starting from bit 0 (left) or ending at bit 7 (right)."""
    n = len(per_bit)
    runs: List[List[RuleCandidate]] = []
    if direction == "left":
        if not per_bit[0]:
            return []
        for start in per_bit[0]:
            chain = [start]
            cp, cs = start.primary, start.secondary
            for b in range(1, n):
                ep = (cp + 1) % N_BITS if cp is not None else None
                es = (cs + 1) % N_BITS if cs is not None else None
                f = _find(per_bit[b], start.family, ep, es)
                if f is None:
                    break
                chain.append(f)
                cp, cs = ep, es
            runs.append(chain)
    else:
        if not per_bit[-1]:
            return []
        for end in per_bit[-1]:
            chain = [end]
            cp, cs = end.primary, end.secondary
            for k in range(1, n):
                pp = (cp - 1) % N_BITS if cp is not None else None
                ps = (cs - 1) % N_BITS if cs is not None else None
                f = _find(per_bit[n - 1 - k], end.family, pp, ps)
                if f is None:
                    break
                chain.insert(0, f)
                cp, cs = pp, ps
            runs.append(chain)
    return runs


def reasoning_bit_manipulation(problem) -> Optional[str]:
    examples = problem.examples
    if not examples:
        return None
    outputs = [_normalize(ex.output_value) for ex in examples]
    inputs = [_normalize(ex.input_value) for ex in examples]
    qbits = _normalize(problem.question)
    if not qbits or any(not b for b in outputs + inputs):
        return None
    if len(outputs) != len(inputs):
        return None
    n_ex = len(outputs)

    out_cols = [_col(outputs, i) for i in range(N_BITS)]
    in_cols = [_col(inputs, i) for i in range(N_BITS)]
    in_inv = [_invert(c) for c in in_cols]

    # Build per-bit candidate lists for each section.
    per_bit: Dict[str, List[List[RuleCandidate]]] = {
        name: [[] for _ in range(N_BITS)] for name in SECTION_ORDER
    }

    for o, oc in enumerate(out_cols):
        for i, ic in enumerate(in_cols):
            if ic == oc:
                per_bit["Identity"][o].append(RuleCandidate("I", i, None, f"I{i}"))
            if in_inv[i] == oc:
                per_bit["NOT"][o].append(RuleCandidate("NOT", i, None, f"NOT{i}"))
        if oc.count("1") == 0:
            per_bit["Constant"][o].append(RuleCandidate("0", None, None, "C0"))
        if oc.count("1") == n_ex:
            per_bit["Constant"][o].append(RuleCandidate("1", None, None, "C1"))

    for fam in SYM_FAMILIES:
        for a in range(N_BITS):
            for b in range(N_BITS):
                if a == b:
                    continue
                col = _apply_family(in_cols[min(a, b)], in_cols[max(a, b)], fam)
                for o in range(N_BITS):
                    if col == out_cols[o]:
                        per_bit[fam][o].append(
                            RuleCandidate(fam, a, b, f"{fam}{a}{b}")
                        )

    for fam in ASYM_FAMILIES:
        for a in range(N_BITS):
            for b in range(N_BITS):
                if a == b:
                    continue
                col = _apply_family(in_cols[a], in_cols[b], fam, invert_b=True)
                for o in range(N_BITS):
                    if col == out_cols[o]:
                        per_bit[fam][o].append(
                            RuleCandidate(fam, a, b, f"{fam}{a}{b}")
                        )

    # Pick best left/right runs across all sections.
    best_left: List[RuleCandidate] = []
    best_left_name: Optional[str] = None
    best_right: List[RuleCandidate] = []
    best_right_name: Optional[str] = None
    for name in SECTION_ORDER:
        for r in _stride_runs(per_bit[name], "left"):
            if len(r) > len(best_left):
                best_left = r
                best_left_name = name
        for r in _stride_runs(per_bit[name], "right"):
            if len(r) > len(best_right):
                best_right = r
                best_right_name = name

    left_len = len(best_left)
    right_len = len(best_right)
    if left_len + right_len > N_BITS:
        if right_len > left_len:
            left_len = N_BITS - right_len
            best_left = best_left[:left_len]
        else:
            right_len = N_BITS - left_len
            best_right = best_right[-right_len:] if right_len else []
    right_start = N_BITS - right_len

    default = RuleCandidate("DEFAULT", None, None, "default 1")
    best: List[RuleCandidate] = [default] * N_BITS
    for i, rc in enumerate(best_left):
        best[i] = rc
    for i, rc in enumerate(best_right):
        best[right_start + i] = rc

    # Pending slots: between left and right.
    pending = [i for i in range(N_BITS) if i >= left_len and i < right_start]

    # Find perfect-match category covering all pending bits.
    chosen_cat: Optional[str] = None
    if pending:
        for cat in SECTION_ORDER:
            if all(per_bit[cat][i] for i in pending):
                chosen_cat = cat
                break
        if chosen_cat:
            for i in pending:
                best[i] = per_bit[chosen_cat][i][0]
        else:
            # Fallback: any candidate from any section.
            for i in pending:
                for name in SECTION_ORDER:
                    if per_bit[name][i]:
                        best[i] = per_bit[name][i][0]
                        break

    if all(r.is_default for r in best):
        return None

    # ---- Emit compact trace ----
    lines: List[str] = []
    lines.append("Deduce each output bit from the input bits.")
    lines.append("")
    lines.append(f"Examples ({n_ex}):")
    for i in range(n_ex):
        lines.append(f"  {inputs[i]} -> {outputs[i]}")
    lines.append("")
    lines.append("Output columns (across examples):")
    for i in range(N_BITS):
        lines.append(f"  o{i}={out_cols[i]}")
    lines.append("Input columns:")
    for i in range(N_BITS):
        lines.append(f"  i{i}={in_cols[i]}")
    lines.append("")

    # Show left/right runs as compact summaries.
    def _run_str(run: List[RuleCandidate]) -> str:
        return " ".join(c.expr for c in run) if run else "none"

    if best_left:
        lines.append(
            f"Left run ({best_left_name}, len={left_len}): {_run_str(best_left)}"
        )
    else:
        lines.append("Left run: none")
    if best_right:
        lines.append(
            f"Right run ({best_right_name}, len={right_len}): {_run_str(best_right)}"
        )
    else:
        lines.append("Right run: none")

    if pending:
        if chosen_cat:
            lines.append(
                f"Pending bits {pending} filled by {chosen_cat}: "
                + " ".join(f"{i}->{best[i].expr}" for i in pending)
            )
        else:
            lines.append(
                "Pending bits filled per-bit: "
                + " ".join(f"{i}->{best[i].expr}" for i in pending)
            )

    lines.append("")
    lines.append("Rule per output bit:")
    for i, rule in enumerate(best):
        lines.append(f"  {i}: {rule.expr}")
    lines.append("")

    # Apply to question.
    lines.append(f"Apply to {qbits}:")
    ans: List[str] = []
    for i, rule in enumerate(best):
        if rule.family == "DEFAULT":
            ans.append("1")
            lines.append(f"  {i} default -> 1")
            continue
        if rule.family in CONSTANT_FAMILIES:
            v = rule.family
            ans.append(v)
            lines.append(f"  {i} {rule.expr} -> {v}")
            continue
        if rule.family == "I":
            v = qbits[rule.primary]  # type: ignore[index]
            ans.append(v)
            lines.append(f"  {i} {rule.expr} = bit{rule.primary} = {v}")
            continue
        if rule.family == "NOT":
            v = _not_bit(qbits[rule.primary])  # type: ignore[index]
            ans.append(v)
            lines.append(f"  {i} {rule.expr} = NOT(bit{rule.primary}) = {v}")
            continue
        a = qbits[rule.primary]  # type: ignore[index]
        b = qbits[rule.secondary]  # type: ignore[index]
        v = _eval_rule(qbits, rule)
        ans.append(v)
        if rule.family in SYM_FAMILIES:
            lines.append(
                f"  {i} {rule.expr} = {rule.family}({a},{b}) = {v}"
            )
        else:
            base = rule.family.split("-")[0]
            lines.append(
                f"  {i} {rule.expr} = {base}({a},NOT({b})) = {v}"
            )

    answer = "".join(ans)
    lines.append("")
    lines.append(f"The answer in \\boxed{{-}} is \\boxed{{{answer}}}")
    return "\n".join(lines)
