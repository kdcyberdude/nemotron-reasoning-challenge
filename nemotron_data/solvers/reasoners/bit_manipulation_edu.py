"""Pedagogical reasoning generator for 8-bit bit-manipulation problems.

Standalone (no external imports beyond stdlib + dataclasses).  Accepts any
object with `.examples` (each having `.input_value`, `.output_value`) and
`.question`.  Returns a human-readable trace that *teaches* the discovery
process, or None if no rule set can be found.

The strategy:
  1. Stack the 8-bit example outputs into 8 "output columns" (one per bit
     position).  Identical columns mean identical transformations, so column
     comparison is the right primitive.
  2. For each output column, search for an input column (or transformed pair
     of input columns) that matches exactly.  Candidate ops: Identity, NOT,
     Constant, AND, OR, XOR, and their *-NOT variants.
  3. Look for a stride-1 "run": a sequence of consecutive output bits whose
     rules are the same family with operand indices shifted by +1 each step
     (a rotation/shift pattern).
  4. Fill any leftover bits by per-position matching.
  5. Apply the discovered rules to the question bits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

N = 8
PAIR = ("AND", "OR", "XOR", "AND-NOT", "OR-NOT", "XOR-NOT")
UNARY = ("I", "NOT")
CONST = ("0", "1")


@dataclass(frozen=True)
class Rule:
    family: str
    p: Optional[int]  # primary input index
    s: Optional[int]  # secondary input index (for binary ops)

    @property
    def expr(self) -> str:
        if self.family in CONST:
            return f"C{self.family}"
        if self.family == "I":
            return f"I{self.p}"
        if self.family == "NOT":
            return f"NOT{self.p}"
        return f"{self.family}{self.p}{self.s}"


def _bits(s: str) -> str:
    b = "".join(c for c in str(s) if c in "01")
    return b if len(b) == N else ""


def _col(rows: Sequence[str], i: int) -> str:
    return "".join(r[i] for r in rows)


def _inv(c: str) -> str:
    return "".join("1" if x == "0" else "0" for x in c)


def _combine(a: str, b: str, fam: str) -> str:
    if "-NOT" in fam:
        b = _inv(b)
        fam = fam.split("-")[0]
    out = []
    for x, y in zip(a, b):
        if fam == "AND":
            out.append("1" if x == "1" and y == "1" else "0")
        elif fam == "OR":
            out.append("1" if x == "1" or y == "1" else "0")
        else:  # XOR
            out.append("1" if x != y else "0")
    return "".join(out)


def _apply(rule: Rule, bits: str) -> str:
    if rule.family == "0":
        return "0"
    if rule.family == "1":
        return "1"
    if rule.family == "I":
        return bits[rule.p]  # type: ignore[index]
    if rule.family == "NOT":
        return "0" if bits[rule.p] == "1" else "1"  # type: ignore[index]
    a, b = bits[rule.p], bits[rule.s]  # type: ignore[index]
    return _combine(a, b, rule.family)


def _candidates_for(out_col: str, in_cols: List[str], n_ex: int) -> List[Rule]:
    """All rules whose synthesized column equals `out_col`."""
    cands: List[Rule] = []
    # Constants
    if out_col == "0" * n_ex:
        cands.append(Rule("0", None, None))
    if out_col == "1" * n_ex:
        cands.append(Rule("1", None, None))
    # Unary
    for i, c in enumerate(in_cols):
        if c == out_col:
            cands.append(Rule("I", i, None))
        if _inv(c) == out_col:
            cands.append(Rule("NOT", i, None))
    # Binary
    for fam in PAIR:
        for a in range(N):
            for b in range(N):
                if a == b:
                    continue
                if _combine(in_cols[a], in_cols[b], fam) == out_col:
                    cands.append(Rule(fam, a, b))
    return cands


def _longest_run(per_bit: List[List[Rule]], from_left: bool) -> List[Rule]:
    """Greedy stride-1 run starting at bit 0 (or ending at bit 7).

    A "run" is a sequence of consecutive output bits all using the same
    family, with primary (and secondary) operand indices incrementing by 1
    mod N at each step.  This captures rotation/shift patterns.
    """
    best: List[Rule] = []
    bits_order = range(N) if from_left else range(N - 1, -1, -1)
    start_idx = next(iter(bits_order))
    for starter in per_bit[start_idx]:
        chain = [starter]
        cur_p, cur_s = starter.p, starter.s
        for k in range(1, N):
            i = k if from_left else N - 1 - k
            ep = ((cur_p + (1 if from_left else -1)) % N) if cur_p is not None else None
            es = ((cur_s + (1 if from_left else -1)) % N) if cur_s is not None else None
            nxt = next(
                (
                    r
                    for r in per_bit[i]
                    if r.family == starter.family
                    and r.p == ep
                    and (r.family not in PAIR or r.s == es)
                ),
                None,
            )
            if nxt is None:
                break
            if from_left:
                chain.append(nxt)
            else:
                chain.insert(0, nxt)
            cur_p, cur_s = ep, es
        if len(chain) > len(best):
            best = chain
    return best


def reasoning_bit_manipulation(problem) -> Optional[str]:
    if not problem.examples:
        return None
    outputs = [_bits(ex.output_value) for ex in problem.examples]
    inputs = [_bits(ex.input_value) for ex in problem.examples]
    q = _bits(problem.question)
    if not q or any(not o for o in outputs) or any(not i for i in inputs):
        return None
    if len(outputs) != len(inputs):
        return None

    n_ex = len(outputs)
    out_cols = [_col(outputs, i) for i in range(N)]
    in_cols = [_col(inputs, i) for i in range(N)]

    L: List[str] = []
    L.append("We are given input/output pairs of 8-bit strings.  Our task is to")
    L.append("deduce a rule for each output bit (each rule depends on 1-3 input bits)")
    L.append("and apply it to the question.  Final answer goes in \\boxed{}.")
    L.append("")
    L.append("Strategy: stack the example outputs vertically.  Column i of the stack")
    L.append("(the i-th bit across all examples) is the 'output signature' for bit i.")
    L.append("Two bits with the same column are produced by the same rule, so the")
    L.append("hunt becomes: match each output column against columns we can build")
    L.append("from the input columns (copy, NOT, AND/OR/XOR of pairs, ...).")
    L.append("")

    # Show examples briefly
    for i, (inp, out) in enumerate(zip(inputs, outputs)):
        L.append(f"Example {i}: in={inp}  out={out}")
    L.append("")

    L.append("Input columns (one per bit position, stacked across examples):")
    for i, c in enumerate(in_cols):
        L.append(f"  in_col[{i}] = {c}")
    L.append("")
    L.append("Output columns (the targets we must reproduce):")
    for i, c in enumerate(out_cols):
        L.append(f"  out_col[{i}] = {c}")
    L.append("")

    # Per-bit candidate discovery
    L.append("For each output column, we search for matching rules.  Why this works:")
    L.append("if rule R applied to the input yields column == out_col[i], then R is a")
    L.append("valid rule for output bit i across all examples we have seen.")
    L.append("")
    per_bit: List[List[Rule]] = []
    for i in range(N):
        cands = _candidates_for(out_cols[i], in_cols, n_ex)
        per_bit.append(cands)
        if cands:
            shown = ", ".join(r.expr for r in cands[:6])
            extra = "" if len(cands) <= 6 else f"  (+{len(cands) - 6} more)"
            L.append(f"  bit {i}: {len(cands)} candidate(s) -> {shown}{extra}")
        else:
            L.append(f"  bit {i}: no single-rule match found")
    L.append("")

    # Stride runs
    L.append("Now look for a stride-1 RUN: consecutive bits whose rules share a family")
    L.append("and whose operand indices shift by +1 mod 8 at each step.  Such a run is")
    L.append("a rotation/shift pattern - a strong structural hint that lets us fill in")
    L.append("bits where multiple candidates compete (the run forces a unique choice).")
    L.append("")
    left_run = _longest_run(per_bit, from_left=True)
    right_run = _longest_run(per_bit, from_left=False)
    L.append(
        f"Longest left-anchored run (starts at bit 0):  length {len(left_run)} "
        f"-> {[r.expr for r in left_run]}"
    )
    L.append(
        f"Longest right-anchored run (ends at bit 7):   length {len(right_run)} "
        f"-> {[r.expr for r in right_run]}"
    )
    L.append("")

    # Truncate if they overlap.
    left_n, right_n = len(left_run), len(right_run)
    if left_n + right_n > N:
        if right_n >= left_n:
            left_n = N - right_n
            left_run = left_run[:left_n]
            L.append(f"Runs overlap; right is longer, so trim left to length {left_n}.")
        else:
            right_n = N - left_n
            right_run = right_run[-right_n:] if right_n else []
            L.append(f"Runs overlap; left is longer, so trim right to length {right_n}.")
        L.append("")
    right_start = N - right_n

    # Build best vector: place runs, then fill middle.
    best: List[Optional[Rule]] = [None] * N
    for i, r in enumerate(left_run):
        best[i] = r
    for i, r in enumerate(right_run):
        best[right_start + i] = r

    pending = [i for i in range(N) if best[i] is None]
    if pending:
        L.append("Bits not covered by either run: " + ", ".join(str(i) for i in pending))
        L.append("PERFECT MATCH search: we look for a single family that has a valid")
        L.append("candidate at EVERY pending bit.  Why: it is far more likely the whole")
        L.append("rule set comes from one family than a mishmash.  Priority order:")
        L.append("Identity > NOT > Constant > AND > OR > XOR > AND-NOT > OR-NOT > XOR-NOT.")
        priority = ("I", "NOT", "0", "1", "AND", "OR", "XOR", "AND-NOT", "OR-NOT", "XOR-NOT")

        # Group candidates by family per pending bit
        by_fam: dict = {f: {} for f in priority}
        for i in pending:
            for c in per_bit[i]:
                # For Constant, group together
                key = c.family
                by_fam.setdefault(key, {}).setdefault(i, []).append(c)
        # Constant pseudo-family: "0" or "1" both qualify
        const_cover = {}
        for i in pending:
            cs = [c for c in per_bit[i] if c.family in CONST]
            if cs:
                const_cover[i] = cs

        chosen_fam = None
        for fam in priority:
            cov = by_fam.get(fam, {})
            if all(i in cov for i in pending):
                chosen_fam = fam
                L.append(f"  perfect match found: family {fam}")
                break
        if chosen_fam is None and all(i in const_cover for i in pending):
            chosen_fam = "CONST"
            L.append("  perfect match found: family Constant (mix of 0/1)")
        if chosen_fam is None:
            L.append("  no perfect match - falling back to per-bit best choice")

        def _extrap(run: List[Rule], start_bit: int, target: int) -> Optional[Rule]:
            if not run:
                return None
            r0 = run[0]
            p_off = (r0.p - start_bit) % N if r0.p is not None else None
            s_off = (r0.s - start_bit) % N if r0.s is not None else None
            ep = (p_off + target) % N if p_off is not None else None
            es = (s_off + target) % N if s_off is not None else None
            for c in per_bit[target]:
                if c.family != r0.family:
                    continue
                if c.p == ep and (c.family not in PAIR or c.s == es):
                    return c
            return None

        for i in pending:
            cands = per_bit[i]
            if not cands:
                L.append(f"  bit {i}: NO candidate, defaulting to constant 1")
                best[i] = Rule("1", None, None)
                continue
            choice: Optional[Rule] = None
            why = ""
            if chosen_fam == "CONST":
                pick = const_cover[i][0]
                choice, why = pick, "perfect-match Constant"
            elif chosen_fam is not None:
                cs = by_fam[chosen_fam][i]
                # Prefer extrapolation match if available
                r = _extrap(right_run, right_start, i)
                if r is not None and r.family == chosen_fam and r in cs:
                    choice, why = r, f"perfect-match {chosen_fam} (right-extrapolated)"
                else:
                    r = _extrap(left_run, 0, i)
                    if r is not None and r.family == chosen_fam and r in cs:
                        choice, why = r, f"perfect-match {chosen_fam} (left-extrapolated)"
                if choice is None:
                    choice, why = cs[0], f"perfect-match family {chosen_fam}"
            else:
                # Fallback: extrapolate then simplest
                r = _extrap(right_run, right_start, i) or _extrap(left_run, 0, i)
                if r is not None:
                    choice, why = r, f"extrapolated ({r.family})"
                else:
                    cands_sorted = sorted(cands, key=lambda r: priority.index(r.family))
                    choice, why = cands_sorted[0], "simplest available candidate"
            best[i] = choice
            L.append(f"  bit {i}: choose {choice.expr}  ({why})")
        L.append("")

    # Discovery summary
    L.append("Discovered rule set (one rule per output bit):")
    for i, r in enumerate(best):
        assert r is not None
        L.append(f"  out[{i}] = {r.expr}")
    L.append("")

    # Apply
    L.append(f"Applying these rules to the question: {q}")
    L.append("Indexed question bits:")
    for i, b in enumerate(q):
        L.append(f"  q[{i}] = {b}")
    L.append("")
    L.append("Computing each output bit:")
    ans = []
    for i, r in enumerate(best):
        assert r is not None
        v = _apply(r, q)
        ans.append(v)
        if r.family in CONST:
            L.append(f"  out[{i}] = {r.expr} = {v}")
        elif r.family == "I":
            L.append(f"  out[{i}] = q[{r.p}] = {v}")
        elif r.family == "NOT":
            L.append(f"  out[{i}] = NOT q[{r.p}] = NOT {q[r.p]} = {v}")  # type: ignore[index]
        else:
            base = r.family.split("-")[0]
            a = q[r.p]  # type: ignore[index]
            b = q[r.s]  # type: ignore[index]
            if "-NOT" in r.family:
                L.append(f"  out[{i}] = {base}(q[{r.p}], NOT q[{r.s}]) = {base}({a}, NOT {b}) = {v}")
            else:
                L.append(f"  out[{i}] = {base}(q[{r.p}], q[{r.s}]) = {base}({a}, {b}) = {v}")
    L.append("")
    answer = "".join(ans)
    L.append("I will now return the answer in \\boxed{}")
    L.append(f"The answer in \\boxed{{-}} is \\boxed{{{answer}}}")
    return "\n".join(L)


__all__ = ["reasoning_bit_manipulation"]
