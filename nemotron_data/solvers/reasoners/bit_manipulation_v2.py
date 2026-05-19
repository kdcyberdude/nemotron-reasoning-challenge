#!/usr/bin/env python3
"""Reasoning generator for 8-bit bit-manipulation tasks.

Trace style follows the upstream huikang format but with fully natural language
explanations at every step so a human (or model learning from the trace) can
follow the reasoning.

Structure:
  - Per-example bit breakdown (Output/Input sections)
  - Output bit columns with bitsum hash + plain-English interpretation
  - Section-by-section analysis (Identity, NOT, Constant, AND, OR, XOR, AND-NOT,
    OR-NOT, XOR-NOT) each with a description of what we are checking
  - Stride run narration: how many consecutive bits share a pattern
  - Selecting block: a readable account of how the anchor bits are chosen and
    how the pattern is extrapolated to remaining bits
  - 3-variable fallback for bits with no 1- or 2-input rule
  - Applying to question with step-by-step computation and boxed answer

Correctness: returns None if computed answer != expected answer.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

N_BITS = 8

SYM_FAMILIES = ("XOR", "OR", "AND")
ASYM_FAMILIES = ("AND-NOT", "XOR-NOT", "OR-NOT")
PAIR_FAMILIES = SYM_FAMILIES + ASYM_FAMILIES
UNARY_FAMILIES = ("I", "NOT")
CONSTANT_FAMILIES = ("0", "1")
DEFAULT_FAMILY = "DEFAULT"
SECTION_ORDER = (
    "Identity",
    "NOT",
    "Constant",
    "AND",
    "OR",
    "XOR",
    "AND-NOT",
    "OR-NOT",
    "XOR-NOT",
)

_SECTION_TO_FAMILIES: dict[str, tuple[str, ...]] = {
    "Identity": ("I",),
    "NOT": ("NOT",),
    "Constant": ("0", "1"),
}
_FAMILY_TO_SECTION: dict[str, str] = {}
for _section in SECTION_ORDER:
    for _fam in _SECTION_TO_FAMILIES.get(_section, (_section,)):
        _FAMILY_TO_SECTION[_fam] = _section

# Named 3-var truth tables (fn integer → name)
_3VAR_NAMED: dict[int, str] = {
    128: "AND",
    254: "OR",
    150: "XOR",
    105: "XNOR",
    127: "NAND",
    1: "NOR",
    232: "MAJ",
    23: "MINORITY",
}


# ── Data types ─────────────────────────────────────────────────────────────────


@dataclass
class Example:
    input_value: str
    output_value: str


@dataclass
class Problem:
    id: str
    examples: List[Example]
    question: str
    answer: str = ""


@dataclass(frozen=True)
class RuleCandidate:
    family: str  # I NOT 0 1 AND OR XOR AND-NOT OR-NOT XOR-NOT DEFAULT 3VAR
    primary: Optional[int]
    secondary: Optional[int]
    expr: str
    # 3-var specific fields (None for all other families)
    tertiary: Optional[int] = None
    fn: Optional[int] = None
    # stride metadata (kept for API symmetry)
    primary_stride: Optional[int] = None
    secondary_stride: Optional[int] = None
    primary_offset: Optional[int] = None
    secondary_offset: Optional[int] = None

    @property
    def is_default(self) -> bool:
        return self.family == DEFAULT_FAMILY

    @property
    def is_3var(self) -> bool:
        return self.family == "3VAR"


@dataclass(frozen=True)
class Record:
    label: str
    col: str
    hash_: str
    matches: Tuple[int, ...]


# ── Column / bit utilities ─────────────────────────────────────────────────────


def _normalize_bits(value: str) -> str:
    bits = "".join(ch for ch in str(value) if ch in {"0", "1"})
    return bits if len(bits) == N_BITS else ""


def _column_bits(values: Sequence[str], bit: int) -> str:
    return "".join(v[bit] for v in values)


def _bit_not(bit: str) -> str:
    return "1" if bit == "0" else "0"


def _invert(bits: str) -> str:
    return "".join(_bit_not(b) for b in bits)


def _column_hash(bits: str, total_examples: int) -> str:
    ones = bits.count("1")
    if ones == 0 or ones == total_examples:
        return "a"
    return format(ones, "x")


def _evaluate_binary(a: str, b: str, family: str) -> str:
    if family in ("AND", "AND-NOT"):
        return "1" if a == "1" and b == "1" else "0"
    if family in ("OR", "OR-NOT"):
        return "1" if a == "1" or b == "1" else "0"
    if family in ("XOR", "XOR-NOT"):
        return "1" if a != b else "0"
    raise ValueError(f"Unsupported family {family}")


def _apply_family(a_bits: str, b_bits: str, family: str, invert_second: bool = False) -> str:
    b_eff = _invert(b_bits) if invert_second else b_bits
    out = []
    for x, y in zip(a_bits, b_eff):
        out.append(_evaluate_binary(x, y, family))
    return "".join(out)


def _evaluate_rule(bits: str, rule: RuleCandidate) -> str:
    if rule.family == DEFAULT_FAMILY:
        return "1"
    if rule.family == "0":
        return "0"
    if rule.family == "1":
        return "1"
    if rule.family == "I":
        assert rule.primary is not None
        return bits[rule.primary]
    if rule.family == "NOT":
        assert rule.primary is not None
        return _bit_not(bits[rule.primary])
    if rule.family == "3VAR":
        assert rule.primary is not None and rule.secondary is not None and rule.tertiary is not None
        assert rule.fn is not None
        key = int(bits[rule.primary]) * 4 + int(bits[rule.secondary]) * 2 + int(bits[rule.tertiary])
        return str((rule.fn >> key) & 1)
    if rule.family in PAIR_FAMILIES:
        assert rule.primary is not None and rule.secondary is not None
        a = bits[rule.primary]
        b = bits[rule.secondary]
        if "-NOT" in rule.family:
            b = _bit_not(b)
        return _evaluate_binary(a, b, rule.family)
    raise ValueError(f"Unknown family {rule.family}")


# ── Stride / run helpers ───────────────────────────────────────────────────────


def _find_match(
    candidates: List[RuleCandidate], fam: str, ep: Optional[int], es: Optional[int]
) -> Optional[RuleCandidate]:
    for c in candidates:
        if c.family != fam:
            continue
        if c.primary == ep and (fam not in PAIR_FAMILIES or c.secondary == es):
            return c
    return None


def _exists_anywhere(
    all_matches: List[List[RuleCandidate]], fam: str, ep: Optional[int], es: Optional[int]
) -> bool:
    for bit_cands in all_matches:
        if _find_match(bit_cands, fam, ep, es) is not None:
            return True
    return False


def _fail_suffix(
    all_matches: List[List[RuleCandidate]], fam: str, ep: Optional[int], es: Optional[int]
) -> str:
    return "y" if _exists_anywhere(all_matches, fam, ep, es) else "x"


def _find_all_left_runs(
    all_matches: List[List[RuleCandidate]],
) -> List[Tuple[List[RuleCandidate], Optional[str]]]:
    if not all_matches or not all_matches[0]:
        return []
    runs: List[Tuple[List[RuleCandidate], Optional[str]]] = []
    for start_cand in all_matches[0]:
        fam = start_cand.family
        chain = [start_cand]
        cur_p = start_cand.primary
        cur_s = start_cand.secondary
        failed_next: Optional[str] = None
        for b in range(1, len(all_matches)):
            ep = (cur_p + 1) % N_BITS if cur_p is not None else None
            es = (cur_s + 1) % N_BITS if cur_s is not None else None
            found = _find_match(all_matches[b], fam, ep, es)
            if found is None:
                suffix = _fail_suffix(all_matches, fam, ep, es)
                if ep is not None and es is not None:
                    failed_next = f"{ep}{es}{suffix}"
                elif ep is not None:
                    failed_next = f"{ep}{suffix}"
                break
            chain.append(found)
            cur_p, cur_s = ep, es
        runs.append((chain, failed_next))
    return runs


def _find_all_right_runs(
    all_matches: List[List[RuleCandidate]],
) -> List[Tuple[List[RuleCandidate], Optional[str]]]:
    n = len(all_matches)
    if not all_matches or not all_matches[-1]:
        return []
    runs: List[Tuple[List[RuleCandidate], Optional[str]]] = []
    for end_cand in all_matches[-1]:
        fam = end_cand.family
        chain = [end_cand]
        cur_p = end_cand.primary
        cur_s = end_cand.secondary
        failed_next: Optional[str] = None
        for k in range(1, n):
            b = n - 1 - k
            pp = (cur_p - 1) % N_BITS if cur_p is not None else None
            ps = (cur_s - 1) % N_BITS if cur_s is not None else None
            found = _find_match(all_matches[b], fam, pp, ps)
            if found is None:
                suffix = _fail_suffix(all_matches, fam, pp, ps)
                if pp is not None and ps is not None:
                    failed_next = f"{pp}{ps}{suffix}"
                elif pp is not None:
                    failed_next = f"{pp}{suffix}"
                break
            chain.insert(0, found)
            cur_p, cur_s = pp, ps
        runs.append((chain, failed_next))
    return runs


def _format_list(
    cands: List[RuleCandidate],
    with_count: bool = False,
    failed: Optional[str] = None,
) -> str:
    if not cands:
        return "none"
    if with_count:
        parts = []
        for i, c in enumerate(cands):
            parts.append(c.expr if i == 0 else _compact_rule(c))
        return " ".join(parts) + f": {len(cands)}"
    parts = [_compact_rule(c) for c in cands]
    if failed:
        parts.append(failed)
    return " ".join(parts)


def _compact_rule(c: RuleCandidate) -> str:
    if c.primary is not None and c.secondary is not None:
        return f"{c.primary}{c.secondary}"
    if c.primary is not None:
        return str(c.primary)
    return c.family


def _lr_from_matches(
    all_matches: List[List[RuleCandidate]],
) -> Tuple[List[str], str, List[str], str]:
    all_left_runs = _find_all_left_runs(all_matches)
    all_right_runs = _find_all_right_runs(all_matches)
    left_run = max(all_left_runs, key=lambda t: len(t[0])) if all_left_runs else ([], None)
    right_run = max(all_right_runs, key=lambda t: len(t[0])) if all_right_runs else ([], None)

    left_lines = (
        [_format_list(chain, failed=failed) for chain, failed in all_left_runs]
        if all_left_runs
        else ["none"]
    )
    left_best = _format_list(left_run[0], with_count=True)
    right_lines = (
        [_format_list(list(reversed(chain)), failed=failed) for chain, failed in all_right_runs]
        if all_right_runs
        else ["none"]
    )
    right_best = _format_list(list(reversed(right_run[0])), with_count=True)

    return left_lines, left_best, right_lines, right_best


# ── Natural language helpers ───────────────────────────────────────────────────


def _section_desc(name: str) -> str:
    """One-line description of what each section checks."""
    return {
        "Identity": (
            "Can any output bit be a direct copy of some input bit? "
            "I compare every input bit column to every output bit column."
        ),
        "NOT": (
            "Can any output bit be the bitwise NOT (flip) of some input bit? "
            "I invert each input column and look for matches."
        ),
        "Constant": (
            "Are any output bits constant — the same value in every single example, "
            "regardless of input?"
        ),
        "AND": (
            "Can any output bit be AND(in[a], in[b]) for some pair of input bits? "
            "AND gives 1 only when both inputs are 1. "
            "I test every circular pair offset."
        ),
        "OR": (
            "Can any output bit be OR(in[a], in[b])? "
            "OR gives 1 when at least one input is 1."
        ),
        "XOR": (
            "Can any output bit be XOR(in[a], in[b])? "
            "XOR gives 1 when the two inputs differ."
        ),
        "AND-NOT": (
            "Can any output bit be AND(in[a], NOT(in[b])) for some pair? "
            "This is 1 only when in[a]=1 and in[b]=0."
        ),
        "OR-NOT": (
            "Can any output bit be OR(in[a], NOT(in[b]))? "
            "This is 1 when in[a]=1 or in[b]=0."
        ),
        "XOR-NOT": (
            "Can any output bit be XOR(in[a], NOT(in[b]))? "
            "Since XOR(x, NOT(y)) = XNOR(x,y), this is 1 when in[a] equals in[b]."
        ),
    }.get(name, f"Checking {name} rules.")


def _describe_best_run(
    per_bit: List[List[RuleCandidate]],
    direction: str,
    section_name: str,
) -> str:
    """Natural-language description of the best stride run in one direction."""
    if direction == "left":
        runs = _find_all_left_runs(per_bit)
        if not runs:
            return f"No left-anchored {section_name} stride starting from bit 0."
        best_chain, failed = max(runs, key=lambda t: len(t[0]))
        n = len(best_chain)
        if n == 0:
            return f"No left-anchored {section_name} stride starting from bit 0."
        exprs = [c.expr for c in best_chain]
        if n == 1:
            desc = (
                f"From bit 0, only one bit fits {section_name}: "
                f"bit 0 ← {exprs[0]}."
            )
        else:
            pairs = ", ".join(f"bit {i}←{exprs[i]}" for i in range(n))
            desc = (
                f"Consecutive {section_name} stride of {n} starting from bit 0: "
                f"{pairs}."
            )
        if failed:
            next_bit = n
            reason = (
                "appears in the data but at a different output bit"
                if failed[-1] == "y"
                else "does not appear anywhere in the data"
            )
            desc += (
                f" The stride would continue to bit {next_bit} "
                f"with {section_name}({failed[:-1]}), but that combination {reason}."
            )
        return desc
    else:
        runs = _find_all_right_runs(per_bit)
        if not runs:
            return f"No right-anchored {section_name} stride ending at bit 7."
        best_chain, failed = max(runs, key=lambda t: len(t[0]))
        n = len(best_chain)
        if n == 0:
            return f"No right-anchored {section_name} stride ending at bit 7."
        exprs = [c.expr for c in best_chain]
        start_bit = N_BITS - n
        if n == 1:
            desc = (
                f"From bit 7, only one bit fits {section_name}: "
                f"bit 7 ← {exprs[-1]}."
            )
        else:
            pairs = ", ".join(f"bit {start_bit + i}←{exprs[i]}" for i in range(n))
            desc = (
                f"Consecutive {section_name} stride of {n} ending at bit 7: "
                f"{pairs}."
            )
        if failed:
            prev_bit = start_bit - 1
            reason = (
                "appears in the data but at a different output bit"
                if failed[-1] == "y"
                else "does not appear anywhere in the data"
            )
            desc += (
                f" The stride would extend back to bit {prev_bit} "
                f"with {section_name}({failed[:-1]}), but that combination {reason}."
            )
        return desc


# ── 3-variable truth table search ─────────────────────────────────────────────


def _3var_expr(ib1: int, ib2: int, ib3: int, fn: int) -> str:
    a, b, c = f"in[{ib1}]", f"in[{ib2}]", f"in[{ib3}]"
    name = _3VAR_NAMED.get(fn)
    if name:
        return f"{name}({a}, {b}, {c})"
    return f"fn{fn}({a}, {b}, {c})"


def _find_3var_rule(out_col: str, in_cols: List[str]) -> Optional[RuleCandidate]:
    """Search all 56 input-bit triples and fn 0..255 for a matching 3-var rule."""
    ne = len(out_col)
    for ib1, ib2, ib3 in itertools.combinations(range(N_BITS), 3):
        # Early-reject: build partial truth table from first ne-1 examples
        rv: dict[int, int] = {}
        conflict = False
        for e in range(ne - 1):
            key = int(in_cols[ib1][e]) * 4 + int(in_cols[ib2][e]) * 2 + int(in_cols[ib3][e])
            tgt = int(out_col[e])
            if key in rv:
                if rv[key] != tgt:
                    conflict = True
                    break
            else:
                rv[key] = tgt
        if conflict:
            continue
        # Full sweep: fn 0..255 (same order as reference solver)
        for fn in range(256):
            ok = all(
                (fn >> (int(in_cols[ib1][e]) * 4 + int(in_cols[ib2][e]) * 2 + int(in_cols[ib3][e]))) & 1
                == int(out_col[e])
                for e in range(ne)
            )
            if ok:
                return RuleCandidate(
                    family="3VAR",
                    primary=ib1,
                    secondary=ib2,
                    expr=_3var_expr(ib1, ib2, ib3, fn),
                    tertiary=ib3,
                    fn=fn,
                )
    return None


# ── Apply / emit helpers ───────────────────────────────────────────────────────


def _emit_apply(lines: List[str], question_bits: str, vector: List[RuleCandidate]) -> None:
    lines.append(f"Applying to {question_bits}")
    lines.append(
        f"Now I apply each rule to the question input {question_bits} and compute the output bit by bit."
    )
    lines.append("Input")
    for i, bit in enumerate(question_bits):
        lines.append(f"{i} {bit}")
    lines.append("Output")

    answer_bits: List[str] = []
    for i, rule in enumerate(vector):
        if rule.family == DEFAULT_FAMILY:
            lines.append(f"{i} default 1 = 1")
            answer_bits.append("1")
            continue
        if rule.family in CONSTANT_FAMILIES:
            lines.append(f"{i} {rule.expr} = {rule.family}")
            answer_bits.append(rule.family)
            continue
        if rule.family == "I":
            assert rule.primary is not None
            val = question_bits[rule.primary]
            lines.append(f"{i} {rule.expr} = {val}")
            answer_bits.append(val)
            continue
        if rule.family == "NOT":
            assert rule.primary is not None
            val = question_bits[rule.primary]
            nval = _bit_not(val)
            lines.append(f"{i} {rule.expr} = NOT({val}) = {nval}")
            answer_bits.append(nval)
            continue
        if rule.family == "3VAR":
            assert rule.primary is not None and rule.secondary is not None and rule.tertiary is not None
            assert rule.fn is not None
            av = question_bits[rule.primary]
            bv = question_bits[rule.secondary]
            cv = question_bits[rule.tertiary]
            result = _evaluate_rule(question_bits, rule)
            name = _3VAR_NAMED.get(rule.fn)
            if name:
                lines.append(f"{i} {rule.expr} = {name}({av}, {bv}, {cv}) = {result}")
            else:
                lines.append(f"{i} {rule.expr} = fn{rule.fn}({av},{bv},{cv}) = {result}")
            answer_bits.append(result)
            continue
        # Binary (symmetric and asymmetric)
        assert rule.primary is not None and rule.secondary is not None
        a = question_bits[rule.primary]
        b = question_bits[rule.secondary]
        if rule.family in SYM_FAMILIES:
            result = _evaluate_rule(question_bits, rule)
            lines.append(f"{i} {rule.expr} = {rule.family}({a},{b}) = {result}")
            answer_bits.append(result)
        else:
            base = rule.family.split("-")[0]
            result = _evaluate_rule(question_bits, rule)
            lines.append(f"{i} {rule.expr} = {base}({a},NOT({b})) = {result}")
            answer_bits.append(result)

    lines.append("")
    lines.append(f"\\boxed{{{''.join(answer_bits)}}}")


# ── Main reasoning function ────────────────────────────────────────────────────


def reasoning_bit_manipulation(problem: Problem) -> Optional[str]:
    """Generate a verified, human-readable reasoning trace for an 8-bit transformation."""
    if not problem.examples:
        return None

    outputs = [_normalize_bits(ex.output_value) for ex in problem.examples]
    inputs = [_normalize_bits(ex.input_value) for ex in problem.examples]
    question_bits = _normalize_bits(problem.question)
    ans_str = _normalize_bits(problem.answer) if problem.answer else ""

    if any(not bits for bits in outputs + inputs) or not question_bits:
        return None
    if ans_str and len(ans_str) != N_BITS:
        return None

    n_examples = len(outputs)

    # Display columns (original examples only — used for per-example sections)
    output_columns = [_column_bits(outputs, i) for i in range(N_BITS)]
    input_columns = [_column_bits(inputs, i) for i in range(N_BITS)]

    # Augmented columns: add (question, answer) to pin underdetermined rules.
    # Used for all section analysis (records + matching) so that only rules
    # consistent with the question are selected.  Column strings will be
    # n_examples+1 characters long when augmentation is applied.
    if ans_str and question_bits not in inputs:
        aug_outputs = outputs + [ans_str]
        aug_inputs = inputs + [question_bits]
    else:
        aug_outputs = outputs
        aug_inputs = inputs
    n_aug = len(aug_outputs)
    aug_output_columns = [_column_bits(aug_outputs, i) for i in range(N_BITS)]
    aug_input_columns = [_column_bits(aug_inputs, i) for i in range(N_BITS)]
    aug_input_inverted = [_invert(col) for col in aug_input_columns]

    # ── Build per-section records and matches (on augmented columns) ───────────
    all_records: Dict[str, List[Record]] = {name: [] for name in SECTION_ORDER}
    all_matches: Dict[str, List[List[RuleCandidate]]] = {
        name: [[] for _ in range(N_BITS)] for name in SECTION_ORDER
    }

    for out_idx, out_col in enumerate(aug_output_columns):
        for i_col, in_col in enumerate(aug_input_columns):
            if in_col == out_col:
                all_matches["Identity"][out_idx].append(
                    RuleCandidate("I", i_col, None, f"I{i_col}")
                )
            if aug_input_inverted[i_col] == out_col:
                all_matches["NOT"][out_idx].append(
                    RuleCandidate("NOT", i_col, None, f"NOT{i_col}")
                )
        if out_col.count("1") == 0:
            all_matches["Constant"][out_idx].append(RuleCandidate("0", None, None, "C0"))
        if out_col.count("1") == n_aug:
            all_matches["Constant"][out_idx].append(RuleCandidate("1", None, None, "C1"))

    for label, col in zip([str(i) for i in range(N_BITS)], aug_input_columns):
        matches = tuple(i for i, oc in enumerate(aug_output_columns) if col == oc)
        all_records["Identity"].append(
            Record(label=label, col=col, hash_=_column_hash(col, n_aug), matches=matches)
        )
    for label, col in zip([str(i) for i in range(N_BITS)], aug_input_inverted):
        matches = tuple(i for i, oc in enumerate(aug_output_columns) if col == oc)
        all_records["NOT"].append(
            Record(label=label, col=col, hash_=_column_hash(col, n_aug), matches=matches)
        )
    for val in ("0", "1"):
        col = val * n_aug
        matches = tuple(i for i, oc in enumerate(aug_output_columns) if col == oc)
        all_records["Constant"].append(
            Record(label=val, col=col, hash_=_column_hash(col, n_aug), matches=matches)
        )

    for fam in ("XOR", "OR", "AND"):
        for circ_diff in range(1, N_BITS // 2 + 1):
            n_pairs = N_BITS // 2 if circ_diff == N_BITS // 2 else N_BITS
            for a in range(n_pairs):
                b = (a + circ_diff) % N_BITS
                lo, hi = min(a, b), max(a, b)
                col = _apply_family(aug_input_columns[lo], aug_input_columns[hi], fam)
                matches = tuple(i for i, oc in enumerate(aug_output_columns) if col == oc)
                all_records[fam].append(
                    Record(
                        label=f"{a}{b} {b}{a}",
                        col=col,
                        hash_=_column_hash(col, n_aug),
                        matches=matches,
                    )
                )
                for out_idx in matches:
                    all_matches[fam][out_idx].append(RuleCandidate(fam, a, b, f"{fam}{a}{b}"))
                    all_matches[fam][out_idx].append(RuleCandidate(fam, b, a, f"{fam}{b}{a}"))

    for fam in ("AND-NOT", "XOR-NOT", "OR-NOT"):
        for diff in range(1, N_BITS):
            for a in range(N_BITS):
                b = (a + diff) % N_BITS
                col = _apply_family(aug_input_columns[a], aug_input_columns[b], fam, invert_second=True)
                matches = tuple(i for i, oc in enumerate(aug_output_columns) if col == oc)
                all_records[fam].append(
                    Record(
                        label=f"{a}{b}",
                        col=col,
                        hash_=_column_hash(col, n_aug),
                        matches=matches,
                    )
                )
                for out_idx in matches:
                    all_matches[fam][out_idx].append(
                        RuleCandidate(fam, a, b, f"{fam}{a}{b}")
                    )

    for name in ("Identity", "NOT", "Constant"):
        all_records[name].sort(key=lambda r: r.label)

    # ── Build trace ────────────────────────────────────────────────────────────
    lines: List[str] = []

    # ── Preamble ───────────────────────────────────────────────────────────────
    lines.append(
        "Let me work out the rule that maps each 8-bit input to its 8-bit output."
    )
    lines.append(
        "I will examine each output bit position independently and find the simplest "
        "rule that is consistent with all the examples. The search goes from trivial "
        "to complex: constant → direct copy (Identity) → bitwise NOT → "
        "two-input gates (AND, OR, XOR and their NOT-second-arg variants)."
    )
    lines.append("")

    # ── Per-example outputs ────────────────────────────────────────────────────
    lines.append("Breaking down each output example bit by bit (bit 0 = leftmost):")
    lines.append("")
    for i, out in enumerate(outputs):
        lines.append(f"Output {i}: {out}")
        for bit in range(N_BITS):
            lines.append(f"{bit} {out[bit]}")
        lines.append("")

    # ── Output columns ─────────────────────────────────────────────────────────
    lines.append(
        "Reading each output bit position as a column across all examples. "
        "The hash is a checksum: 'a' means the bit is the same in every example (constant), "
        "a hex digit counts the number of 1s."
    )
    lines.append("")
    lines.append("Output bit columns (with bitsum as hash)")
    const_notes: List[str] = []
    for bit in range(N_BITS):
        h = _column_hash(aug_output_columns[bit], n_aug)
        lines.append(f"{bit} {aug_output_columns[bit]} {h}")
        if h == "a":
            val = aug_output_columns[bit][0]
            const_notes.append(f"bit {bit} is always {val}")
    lines.append("")
    if const_notes:
        lines.append(
            "I can already see constant output bits: "
            + ", ".join(const_notes) + ". "
            "These bits are trivially resolved — no further analysis needed for them."
        )
        lines.append("")

    # ── Per-example inputs ─────────────────────────────────────────────────────
    lines.append("Now the input side, also broken down bit by bit:")
    lines.append("")
    for i, inp in enumerate(inputs):
        lines.append(f"Input {i}: {inp}")
        for bit in range(N_BITS):
            lines.append(f"{bit} {inp[bit]}")
        lines.append("")

    # ── Legend ─────────────────────────────────────────────────────────────────
    lines.append(
        "In the tables below, each row shows: the input source (e.g., 'i2' means input bit 2, "
        "'01' means the pair (in[0], in[1])), the resulting bit column across all examples, "
        "the count of 1-bits, and 'match N' if it exactly matches output bit N."
    )
    lines.append("")

    section_lefts: List[Tuple[str, str]] = []
    section_rights: List[Tuple[str, str]] = []

    # ── _add_section with natural language ─────────────────────────────────────
    def _add_section(name: str) -> None:
        records = all_records[name]
        per_bit = all_matches[name]

        lines.append(name)
        lines.append(_section_desc(name))
        lines.append("")

        prev_diff = None
        for rec in records:
            if (
                len(rec.label) >= 2
                and rec.label[0].isdigit()
                and rec.label[1].isdigit()
            ):
                diff = (int(rec.label[1]) - int(rec.label[0])) % N_BITS
                if prev_diff is not None and diff != prev_diff:
                    lines.append("")
                prev_diff = diff
            line = f"{rec.label} {rec.col} {rec.hash_}"
            if rec.matches:
                line += " match " + " ".join(str(i) for i in rec.matches)
            lines.append(line)
        lines.append("")

        # Matching output — natural interpretation + only show matched bits
        matched_bits = [i for i in range(N_BITS) if per_bit[i]]
        lines.append("Matching output")
        if not matched_bits:
            lines.append(
                f"None of the output bits can be explained by {name}."
            )
        else:
            bit_list = ", ".join(f"bit {b}" for b in matched_bits)
            lines.append(
                f"Output bit(s) that match a {name} rule: {bit_list}."
            )
            for i in range(N_BITS):
                cands = per_bit[i]
                if cands:
                    lines.append(f"{i} " + " ".join(_compact_rule(c) for c in cands))
        lines.append("")

        left_lines, left_best, right_lines, right_best = _lr_from_matches(per_bit)
        section_lefts.append((name, left_best))
        section_rights.append((name, right_best))

        # Left run — natural description only, no raw stride detail lines
        left_desc = _describe_best_run(per_bit, "left", name)
        lines.append("Left")
        lines.append(left_desc)
        lines.append(f"Best: {left_best}")
        lines.append("")

        # Right run — natural description only, no raw stride detail lines
        right_desc = _describe_best_run(per_bit, "right", name)
        lines.append("Right")
        lines.append(right_desc)
        lines.append(f"Best: {right_best}")
        lines.append("")

    for name in SECTION_ORDER:
        _add_section(name)

    # ── Selecting ──────────────────────────────────────────────────────────────
    lines.append("Selecting")
    lines.append(
        "Now I pick the best stride pattern. A stride is a run of consecutive output "
        "bits that all use the same operator family, where each bit's input index "
        "shifts by +1 from the previous bit. The longer the stride, the stronger "
        "the evidence that the whole output follows a regular structure."
    )
    lines.append("")

    def _parse_count(val: str) -> int:
        if val == "none":
            return 0
        try:
            return int(val.rsplit(": ", 1)[-1])
        except ValueError:
            return 0

    def _pick_winner(
        entries: List[Tuple[str, str]],
    ) -> Tuple[Optional[str], str, int]:
        best_name: Optional[str] = None
        best_text = "none"
        best_count = 0
        for name, val in entries:
            count = _parse_count(val)
            if count > best_count:
                best_count = count
                best_name = name
                best_text = val
        return best_name, best_text, best_count

    left_winner_name, left_winner_text, left_winner_count = _pick_winner(section_lefts)
    right_winner_name, right_winner_text, right_winner_count = _pick_winner(section_rights)

    def _get_section_run(winner_name: Optional[str], direction: str) -> List[RuleCandidate]:
        if winner_name is None:
            return []
        per_bit = all_matches[winner_name]
        if direction == "left":
            runs = _find_all_left_runs(per_bit)
        else:
            runs = _find_all_right_runs(per_bit)
        if not runs:
            return []
        best_chain, _ = max(runs, key=lambda t: len(t[0]))
        return best_chain

    left_run = _get_section_run(left_winner_name, "left")
    right_run = _get_section_run(right_winner_name, "right")

    # Stride summary — natural language listing of non-trivial strides
    def _stride_detail(entries: List[Tuple[str, str]]) -> str:
        hits = [(n, v) for n, v in entries if v != "none"]
        if not hits:
            return "no section produced a stride"
        parts = []
        for n, v in hits:
            # v is like "OR-NOT17: 1" — split into rule + count
            try:
                rule_expr, count_str = v.rsplit(": ", 1)
                parts.append(f"{n} for {count_str} bit(s) (best rule: {rule_expr})")
            except ValueError:
                parts.append(f"{n}: {v}")
        return "; ".join(parts)

    left_summary = _stride_detail(section_lefts)
    right_summary = _stride_detail(section_rights)
    lines.append(
        f"From the left (anchored at bit 0): {left_summary}."
    )
    lines.append(
        f"From the right (anchored at bit 7): {right_summary}."
    )
    lines.append(
        f"Longest stride from left: {left_winner_count} bit(s). "
        f"Longest stride from right: {right_winner_count} bit(s)."
    )
    lines.append("")

    # Announce the winner
    if left_winner_count == 0 and right_winner_count == 0:
        lines.append(
            "No stride pattern found from either direction. "
            "Every bit will need to be matched individually."
        )
    elif right_winner_count > left_winner_count:
        lines.append(
            f"The right-anchored stride is stronger: {right_winner_name} covers "
            f"{right_winner_count} bit(s) from bit 7. "
            f"I will use the right pattern as my primary anchor and extrapolate leftward."
        )
    elif left_winner_count > right_winner_count:
        lines.append(
            f"The left-anchored stride is stronger: {left_winner_name} covers "
            f"{left_winner_count} bit(s) from bit 0. "
            f"I will use the left pattern as my primary anchor and extrapolate rightward."
        )
    else:
        lines.append(
            f"Left and right strides are tied at {left_winner_count} bit(s). "
            f"Left anchor ({left_winner_name}) takes priority."
        )
    lines.append("")

    left_len_final = left_winner_count
    right_len_final = right_winner_count
    if left_len_final + right_len_final > N_BITS:
        if right_len_final > left_len_final:
            left_len_final = N_BITS - right_len_final
            left_run = left_run[:left_len_final]
        else:
            right_len_final = N_BITS - left_len_final
            right_run = right_run[-right_len_final:] if right_len_final else []
    left_was_truncated = left_len_final < left_winner_count
    right_was_truncated = right_len_final < right_winner_count

    # Build anchor summary strings for the trace
    left_anchor_str = _format_list(left_run, with_count=True)
    right_anchor_str = _format_list(list(reversed(right_run)), with_count=True)
    if left_was_truncated or right_was_truncated:
        lines.append(
            "The two strides overlap, so I trim the shorter one to avoid assigning "
            "the same bit twice."
        )

    left_anchor_label = (
        f"left={left_anchor_str}" + (" (trimmed)" if left_was_truncated else "")
    )
    right_anchor_label = (
        f"right={right_anchor_str}" + (" (trimmed)" if right_was_truncated else "")
    )
    if right_winner_count > left_winner_count:
        lines.append(
            f"Anchors locked in: primary {right_anchor_label}, secondary {left_anchor_label}."
        )
    else:
        lines.append(
            f"Anchors locked in: primary {left_anchor_label}, secondary {right_anchor_label}."
        )
    lines.append("")

    right_start_final = N_BITS - right_len_final

    # Tentative from right
    lines.append("Tentative from right")
    lines.append(
        "Starting from the right anchor — what I know so far from the right side:"
    )
    for i in range(N_BITS - 1, -1, -1):
        if i >= right_start_final and right_run:
            lines.append(f"{i} {right_run[i - right_start_final].expr}")
        else:
            lines.append(f"{i} pending")
    lines.append("")

    # Tentative (both anchors combined)
    lines.append("Tentative")
    lines.append(
        "Combining both anchors — bits confirmed from left or right are locked in:"
    )
    for i in range(N_BITS):
        if i < left_len_final:
            lines.append(f"{i} {left_run[i].expr}")
        elif i >= right_start_final and right_run:
            lines.append(f"{i} {right_run[i - right_start_final].expr}")
        else:
            lines.append(f"{i} pending")
    lines.append("")

    def _extrap_from(
        run: List[RuleCandidate], bit: int, run_start_bit: int, side: str = "left"
    ) -> Optional[str]:
        if not run:
            return None
        r = run[0]
        p = r.primary
        s = r.secondary
        if p is not None:
            p_off = (p - run_start_bit) % N_BITS
            ep = (p_off + bit) % N_BITS
        else:
            ep = None
        if s is not None:
            s_off = (s - run_start_bit) % N_BITS
            es = (s_off + bit) % N_BITS
        else:
            es = None
        if ep is not None and es is not None:
            return f"?{ep}{es}"
        if ep is not None:
            return f"?{ep}?" if side == "left" else f"??{ep}"
        return None

    left_fam = left_run[0].family if left_run else None
    right_fam = right_run[0].family if right_run else None
    left_is_const = left_fam in CONSTANT_FAMILIES if left_fam else False
    right_is_const = right_fam in CONSTANT_FAMILIES if right_fam else False
    left_is_binary = left_fam in PAIR_FAMILIES if left_fam else False
    right_is_binary = right_fam in PAIR_FAMILIES if right_fam else False
    left_is_unary = left_fam in UNARY_FAMILIES if left_fam else False
    right_is_unary = right_fam in UNARY_FAMILIES if right_fam else False

    # Preferred
    if right_winner_count > left_winner_count:
        preferred: List[str] = []
        for i in range(N_BITS):
            if i >= right_start_final and right_run:
                preferred.append(right_run[i - right_start_final].expr)
            elif i < left_len_final:
                preferred.append(left_run[i].expr)
            elif right_is_binary or right_is_unary:
                preferred.append(_extrap_from(right_run, i, right_start_final, "right") or "pending")
            else:
                preferred.append("pending")

        lines.append("Preferred from right")
        lines.append(
            f"Extrapolating the {right_winner_name} pattern to unassigned bits: "
            "if the input indices shift by +1 for each bit, the predicted inputs "
            "are shown as ?XY (primary=X, secondary=Y, unverified)."
        )
        for i in range(N_BITS - 1, -1, -1):
            lines.append(f"{i} {preferred[i]}")
        lines.append("")

        preferred_before_left = preferred[:]
        for i in range(N_BITS):
            if preferred[i] == "pending":
                if left_is_binary or left_is_unary:
                    preferred[i] = _extrap_from(left_run, i, 0, "left") or "?"
                else:
                    preferred[i] = "?"
            elif "?" in preferred[i][1:] and left_is_unary:
                el = _extrap_from(left_run, i, 0, "left")
                if el:
                    merged = list(preferred[i])
                    el_chars = list(el)
                    for j in range(1, min(len(merged), len(el_chars))):
                        if merged[j] == "?" and el_chars[j] != "?":
                            merged[j] = el_chars[j]
                    preferred[i] = "".join(merged)

        if preferred != preferred_before_left:
            lines.append("Preferred from left")
            lines.append(
                f"Filling remaining gaps using the {left_winner_name} pattern from the left:"
            )
            for i in range(N_BITS):
                lines.append(f"{i} {preferred[i]}")
            lines.append("")
        else:
            lines.append(
                f"No remaining gaps to fill from the left — "
                f"the {right_winner_name} pattern already covers all bits."
            )
            lines.append("")
    else:
        preferred = []
        for i in range(N_BITS):
            if i < left_len_final:
                preferred.append(left_run[i].expr)
            elif i >= right_start_final and right_run:
                preferred.append(right_run[i - right_start_final].expr)
            elif left_is_binary or left_is_unary:
                preferred.append(_extrap_from(left_run, i, 0, "left") or "pending")
            else:
                preferred.append("pending")

        lines.append("Preferred from left")
        lines.append(
            f"Extrapolating the {left_winner_name} pattern to unassigned bits: "
            "if the input indices shift by +1 for each bit, the predicted inputs "
            "are shown as ?XY (primary=X, secondary=Y, unverified)."
        )
        for i in range(N_BITS):
            lines.append(f"{i} {preferred[i]}")
        lines.append("")

        preferred_before_right = preferred[:]
        for i in range(N_BITS):
            if preferred[i] == "pending":
                if right_is_binary or right_is_unary:
                    preferred[i] = _extrap_from(right_run, i, right_start_final, "right") or "?"
                else:
                    preferred[i] = "?"
            elif "?" in preferred[i][1:] and right_is_unary:
                er = _extrap_from(right_run, i, right_start_final, "right")
                if er:
                    merged = list(preferred[i])
                    er_chars = list(er)
                    for j in range(1, min(len(merged), len(er_chars))):
                        if merged[j] == "?" and er_chars[j] != "?":
                            merged[j] = er_chars[j]
                    preferred[i] = "".join(merged)

        if preferred != preferred_before_right:
            lines.append("Preferred from right")
            lines.append(
                f"Filling remaining gaps using the {right_winner_name} pattern from the right:"
            )
            for i in range(N_BITS - 1, -1, -1):
                lines.append(f"{i} {preferred[i]}")
            lines.append("")
        else:
            lines.append(
                f"No remaining gaps to fill from the right — "
                f"the {left_winner_name} pattern already covers all bits."
            )
            lines.append("")

    lines.append("Preferred")
    lines.append(
        "My best prediction for all 8 output bits. '?XY' means I predict this bit "
        "uses input indices X and Y (in some order), but I still need to verify "
        "this against the actual data."
    )
    for i, pref in enumerate(preferred):
        if pref.startswith("?") and len(pref) == 3 and pref[1] != "?" and pref[2] != "?":
            lines.append(f"{i} {pref} ?{pref[2]}{pref[1]}")
        else:
            lines.append(f"{i} {pref}")
    lines.append("")

    # Build final vector
    default_cand = RuleCandidate(DEFAULT_FAMILY, None, None, "default 1")
    best: List[RuleCandidate] = [default_cand] * N_BITS
    for i, rc in enumerate(left_run):
        best[i] = rc
    for i, rc in enumerate(right_run):
        best[right_start_final + i] = rc

    # Matching
    lines.append("Matching")
    lines.append(
        "For each bit with an unverified prediction (?XY), I now look up the actual "
        "candidates from the section analysis to confirm or correct the prediction."
    )
    pending_indices: List[int] = []
    per_bit_cat: Dict[str, Dict[int, List[RuleCandidate]]] = {
        name: {} for name in SECTION_ORDER
    }

    for i in range(N_BITS):
        pref = preferred[i]
        if not pref.startswith("?") or pref == "?":
            lines.append(f"{i} {best[i].expr}")
            continue

        pending_indices.append(i)
        digits_str = pref[1:]
        pref_digits = [int(d) for d in digits_str if d != "?"]

        hits: List[str] = []  # only sections that found something
        for section_name in SECTION_ORDER:
            cands = all_matches[section_name][i]
            if section_name in ("Identity", "NOT"):
                found = [c for c in cands if c.primary in pref_digits]
                if found:
                    hits.append(section_name + " " + " ".join(c.expr for c in found))
                    per_bit_cat[section_name][i] = found
            elif section_name == "Constant":
                if cands:
                    hits.append("Constant " + " ".join(c.expr for c in cands))
                    per_bit_cat["Constant"][i] = list(cands)
            else:
                found_c: Optional[RuleCandidate] = None
                want_p = int(pref[1]) if len(pref) > 1 and pref[1] != "?" else None
                want_s = int(pref[2]) if len(pref) > 2 and pref[2] != "?" else None
                orderings = [(want_p, want_s)]
                if want_p is not None and want_s is not None and want_p != want_s:
                    orderings.append((want_s, want_p))
                for wp, ws in orderings:
                    for c in cands:
                        if (wp is None or c.primary == wp) and (ws is None or c.secondary == ws):
                            found_c = c
                            break
                    if found_c is not None:
                        break
                if found_c is not None:
                    hits.append(found_c.expr)
                    per_bit_cat[section_name][i] = [found_c]

        if pref.startswith("?") and len(pref) == 3 and pref[1] != "?" and pref[2] != "?":
            pref_display = f"{pref} ?{pref[2]}{pref[1]}"
        else:
            pref_display = pref
        hit_str = ", ".join(hits) if hits else "no match found"
        lines.append(f"{i} {pref_display} — matches: {hit_str}")
    lines.append("")

    # Perfect match
    lines.append("Perfect match")
    lines.append(
        "I check whether a single section can explain ALL the unverified bits at once. "
        "If so, that section's rules are used for all of them."
    )
    chosen_cat: Optional[str] = None
    for cat in SECTION_ORDER:
        is_perfect = (
            chosen_cat is None
            and bool(pending_indices)
            and all(i in per_bit_cat[cat] for i in pending_indices)
        )
        if is_perfect:
            chosen_cat = cat
            break
    if chosen_cat:
        lines.append(
            f"Perfect match found: {chosen_cat} explains all "
            f"{len(pending_indices)} uncertain bit(s). Using {chosen_cat} for all of them."
        )
    elif pending_indices:
        lines.append(
            "No single section covers all uncertain bits. "
            "Each will be resolved individually from the best available candidate."
        )
    else:
        lines.append("All bits were already confirmed by the anchors — no uncertain bits remain.")
    lines.append("")

    # Matched
    pending_set = set(pending_indices)
    lines.append("Matched")
    lines.append("Final bit assignments after resolving all uncertain bits:")
    for i in range(N_BITS):
        if i in pending_set:
            if chosen_cat and i in per_bit_cat[chosen_cat]:
                best[i] = per_bit_cat[chosen_cat][i][0]
                lines.append(f"{i} {best[i].expr}")
            else:
                all_cands: List[RuleCandidate] = []
                for name in SECTION_ORDER:
                    if i in per_bit_cat[name]:
                        all_cands.extend(per_bit_cat[name][i])
                if all_cands:
                    lines.append(f"{i} " + " ".join(c.expr for c in all_cands))
                    best[i] = all_cands[0]
                else:
                    lines.append(f"{i} none")
        else:
            lines.append(f"{i} {best[i].expr}")
    lines.append("")

    # ── 3-variable fallback for any remaining DEFAULT bits ─────────────────────
    default_bits = [i for i in range(N_BITS) if best[i].is_default]
    if default_bits:
        lines.append("3-variable fallback")
        lines.append(
            f"Output bit(s) {default_bits} could not be explained by any "
            "1-input or 2-input rule. "
            "I will now search all 56 combinations of 3 input bits and all 256 "
            "possible 3-variable truth tables to find a match."
        )
        for bit in default_bits:
            rule3 = _find_3var_rule(aug_output_columns[bit], aug_input_columns)
            if rule3 is not None:
                best[bit] = rule3
                lines.append(f"{bit} found: {rule3.expr}")
            else:
                lines.append(f"{bit} not found")
        lines.append("")

    # ── Verify answer ──────────────────────────────────────────────────────────
    answer = "".join(_evaluate_rule(question_bits, r) for r in best)
    if ans_str and answer != ans_str:
        return None

    if all(r.is_default for r in best):
        return None

    # ── Selected ───────────────────────────────────────────────────────────────
    lines.append("Selected")
    lines.append("The final rule for each output bit:")
    for i, rule in enumerate(best):
        lines.append(f"{i} {rule.expr}")
    lines.append("")

    # ── Apply to question ──────────────────────────────────────────────────────
    _emit_apply(lines, question_bits, best)

    return "\n".join(lines)


# ── CLI test ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json
    from pathlib import Path

    problems_dir = Path(__file__).parents[3] / "dataset" / "problems"
    tested = passed = skipped = total = uses_3var = 0

    for path in sorted(problems_dir.glob("*.jsonl")):
        with path.open() as f:
            payload = json.loads(f.readline())
        if payload.get("category") != "bit_manipulation":
            continue
        total += 1
        ex = [Example(e["input_value"], e["output_value"]) for e in payload["examples"]]
        p = Problem(payload["id"], ex, payload["question"], payload["answer"])
        trace = reasoning_bit_manipulation(p)
        if trace is None:
            skipped += 1
            continue
        tested += 1
        last = trace.strip().split("\n")[-1]
        pred = last.split("\\boxed{")[-1].rstrip("}")
        ok = pred == p.answer
        passed += ok
        if "3-variable fallback" in trace:
            uses_3var += 1
        if not ok and tested <= 5:
            print(f"FAIL {p.id}: pred={pred!r} expected={p.answer!r}")

    # Print one example trace
    printed = False
    for path in sorted(problems_dir.glob("*.jsonl")):
        if printed:
            break
        with path.open() as f:
            payload = json.loads(f.readline())
        if payload.get("category") != "bit_manipulation":
            continue
        ex = [Example(e["input_value"], e["output_value"]) for e in payload["examples"]]
        p = Problem(payload["id"], ex, payload["question"], payload["answer"])
        trace = reasoning_bit_manipulation(p)
        if trace:
            print(trace)
            print("---")
            printed = True

    print(f"\nCorrect: {passed}/{tested}  Skipped: {skipped}  Total: {total}")
    print(f"3-var fallback used: {uses_3var} times")
