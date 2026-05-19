#!/usr/bin/env python3
"""
Chain-of-thought reasoning generator for 8-bit manipulation problems.

Each problem provides 7-10 input/output example pairs (8-bit binary strings) and
asks for the output for a new question input.  This module generates a structured
reasoning trace — suitable for LLM fine-tuning — that explains how to deduce the
transformation rule from the examples and apply it to the question.

Trace structure
---------------
1. Show examples
2. Show output and input bit columns (one char per example per bit position)
3. Match each output column to an operation: Identity (copy), NOT, Constant,
   AND, OR, XOR, AND-NOT, OR-NOT, or XOR-NOT — with secondary bit if needed
4. Detect the longest stride-1 run (any starting bit): if out[b]'s rule indices
   increase by 1 modulo 8 for each step, that's the dominant global pattern
5. Extrapolate the run left and right to fill remaining bits
6. For any still-unresolved bits, pick the best per-bit candidate
7. Apply rules bit-by-bit to the question; return \\boxed{answer}

Known constraints (guaranteed — no validation needed):
  - n = 8 always
  - 7–10 examples per problem; no duplicate inputs; fully deterministic
  - Each output bit depends on 1–3 input bits
  - ~40% two-var rules, ~54% three-var (handled here via 2-var column match
    when possible; genuinely three-var problems return None)
  - 0% XOR-with-constant in this dataset
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

N = 8  # always 8 bits

_SYM  = ("AND", "OR", "XOR")
_ASYM = ("AND-NOT", "OR-NOT", "XOR-NOT")
_PAIR = _SYM + _ASYM


# ── Minimal data types ────────────────────────────────────────────────────────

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
class Rule:
    family: str           # "Identity","NOT","0","1","AND","OR","XOR","AND-NOT","OR-NOT","XOR-NOT"
    primary: Optional[int]
    secondary: Optional[int]
    expr: str

    def apply(self, q: str) -> str:
        if self.family == "0":
            return "0"
        if self.family == "1":
            return "1"
        if self.family == "Identity":
            return q[self.primary]
        if self.family == "NOT":
            return "0" if q[self.primary] == "1" else "1"
        a = q[self.primary]
        b = q[self.secondary]
        if self.family in _ASYM:
            b = "0" if b == "1" else "1"
        base = self.family.split("-")[0]
        if base == "AND":
            return "1" if a == "1" and b == "1" else "0"
        if base == "OR":
            return "1" if a == "1" or b == "1" else "0"
        return "1" if a != b else "0"  # XOR


# ── Column utilities ──────────────────────────────────────────────────────────

def _col(rows: List[str], bit: int) -> str:
    return "".join(r[bit] for r in rows)


def _inv(c: str) -> str:
    return "".join("0" if b == "1" else "1" for b in c)


def _pair_col(a: str, b: str, fam: str) -> str:
    b_eff = _inv(b) if fam in _ASYM else b
    base = fam.split("-")[0]
    out = []
    for x, y in zip(a, b_eff):
        if base == "AND":
            out.append("1" if x == "1" and y == "1" else "0")
        elif base == "OR":
            out.append("1" if x == "1" or y == "1" else "0")
        else:
            out.append("1" if x != y else "0")
    return "".join(out)


# ── Build per-bit candidate lists ─────────────────────────────────────────────

def _build_matches(out_cols: List[str], in_cols: List[str], ne: int) -> List[List[Rule]]:
    """
    For each output bit position (0..7), return all Rule objects whose column
    matches the output column exactly.  Tried in order: constant, Identity,
    NOT, then all binary families.
    """
    in_inv = [_inv(c) for c in in_cols]
    matches: List[List[Rule]] = [[] for _ in range(N)]

    for ob in range(N):
        oc = out_cols[ob]
        m = matches[ob]

        # Constant
        if oc == "0" * ne:
            m.append(Rule("0", None, None, "0"))
        if oc == "1" * ne:
            m.append(Rule("1", None, None, "1"))

        # Unary
        for ib in range(N):
            if in_cols[ib] == oc:
                m.append(Rule("Identity", ib, None, f"in[{ib}]"))
            if in_inv[ib] == oc:
                m.append(Rule("NOT", ib, None, f"NOT(in[{ib}])"))

        # Binary symmetric — canonical (lo,hi) pair but store both orderings
        for fam in _SYM:
            for a in range(N):
                for b in range(a + 1, N):
                    if _pair_col(in_cols[a], in_cols[b], fam) == oc:
                        m.append(Rule(fam, a, b, f"{fam}(in[{a}],in[{b}])"))
                        m.append(Rule(fam, b, a, f"{fam}(in[{b}],in[{a}])"))

        # Binary asymmetric — all ordered pairs
        for fam in _ASYM:
            for a in range(N):
                for b in range(N):
                    if a == b:
                        continue
                    if _pair_col(in_cols[a], in_cols[b], fam) == oc:
                        base = fam.split("-")[0]
                        m.append(Rule(fam, a, b,
                                      f"{base}(in[{a}],NOT(in[{b}]))"))

    return matches


# ── Stride-run detection ──────────────────────────────────────────────────────

def _pick(cands: List[Rule], fam: str, ep: Optional[int], es: Optional[int]) -> Optional[Rule]:
    for r in cands:
        if r.family != fam:
            continue
        if r.primary == ep and (fam not in _PAIR or r.secondary == es):
            return r
    return None


def _find_best_run(matches: List[List[Rule]]) -> Tuple[int, List[Rule]]:
    """
    Find the longest stride-1 consistent run starting from any bit position.
    A stride-1 run: rule[b].primary = (rule[start].primary + (b-start)) % 8
                    rule[b].secondary = (rule[start].secondary + (b-start)) % 8
    Returns (start_bit, chain).
    """
    best_start = 0
    best_chain: List[Rule] = []

    for start in range(N):
        for cand in matches[start]:
            fam = cand.family
            chain = [cand]
            p0 = cand.primary
            s0 = cand.secondary
            for b in range(start + 1, N):
                offset = b - start
                ep = (p0 + offset) % N if p0 is not None else None
                es = (s0 + offset) % N if s0 is not None else None
                found = _pick(matches[b], fam, ep, es)
                if found is None:
                    break
                chain.append(found)
            if len(chain) > len(best_chain):
                best_chain = list(chain)
                best_start = start

    return best_start, best_chain


_FAMILIES_ORDERED = (
    "Identity", "NOT", "Constant", "AND", "OR", "XOR", "AND-NOT", "OR-NOT", "XOR-NOT"
)


def _endpoint_assignment(matches: List[List[Rule]]) -> List[Optional[Rule]]:
    """
    Reference-style left+right endpoint assignment.
    For each family, find the longest run from bit 0 (left) and from bit 7 (right).
    Combine best left and best right; fill pending middle bits via perfect-match.
    """
    # Per-family matches
    fam_matches: dict = {}
    for fam in _FAMILIES_ORDERED:
        if fam == "Constant":
            fam_matches[fam] = [[r for r in matches[b] if r.family in ("0","1")] for b in range(N)]
        elif fam == "Identity":
            fam_matches[fam] = [[r for r in matches[b] if r.family == "Identity"] for b in range(N)]
        elif fam == "NOT":
            fam_matches[fam] = [[r for r in matches[b] if r.family == "NOT"] for b in range(N)]
        else:
            fam_matches[fam] = [[r for r in matches[b] if r.family == fam] for b in range(N)]

    # Endpoint runs per family
    best_left: List[Rule] = []
    best_right: List[Rule] = []

    for fam in _FAMILIES_ORDERED:
        fm = fam_matches[fam]

        # Left: start from bit 0
        for start_cand in fm[0]:
            chain: List[Rule] = [start_cand]
            p0, s0 = start_cand.primary, start_cand.secondary
            for b in range(1, N):
                ep = (p0 + b) % N if p0 is not None else None
                es = (s0 + b) % N if s0 is not None else None
                found = _pick(fm[b], start_cand.family, ep, es)
                if found is None:
                    break
                chain.append(found)
            if len(chain) > len(best_left):
                best_left = list(chain)

        # Right: end at bit 7
        for end_cand in fm[N-1]:
            chain = [end_cand]
            p_end, s_end = end_cand.primary, end_cand.secondary
            for k in range(1, N):
                pp = (p_end - k) % N if p_end is not None else None
                ps = (s_end - k) % N if s_end is not None else None
                found = _pick(fm[N-1-k], end_cand.family, pp, ps)
                if found is None:
                    break
                chain.insert(0, found)
            if len(chain) > len(best_right):
                best_right = list(chain)

    # Truncate if they overlap
    ll, rl = len(best_left), len(best_right)
    if ll + rl > N:
        if rl > ll:
            ll = N - rl
            best_left = best_left[:ll]
        else:
            rl = N - ll
            best_right = best_right[-rl:] if rl else []

    right_start = N - rl
    final: List[Optional[Rule]] = [None] * N
    for i, r in enumerate(best_left):
        final[i] = r
    for i, r in enumerate(best_right):
        final[right_start + i] = r

    # Perfect-match for pending bits
    pending = [b for b in range(N) if final[b] is None]
    if pending:
        for fam in _FAMILIES_ORDERED:
            fm = fam_matches[fam]
            if all(fm[b] for b in pending):
                for b in pending:
                    final[b] = fm[b][0]
                break
        else:
            for b in pending:
                if matches[b]:
                    final[b] = matches[b][0]

    return final


def _extrap_rule(anchor: Rule, anchor_bit: int, target_bit: int) -> Optional[Rule]:
    """
    Extrapolate the stride-1 rule from anchor_bit to target_bit.
    Returns a Rule with indices shifted by (target_bit - anchor_bit) mod 8.
    """
    offset = (target_bit - anchor_bit) % N
    fam = anchor.family
    ep = (anchor.primary + offset) % N if anchor.primary is not None else None
    es = (anchor.secondary + offset) % N if anchor.secondary is not None else None
    if ep is None:
        expr = anchor.expr  # constant
    elif es is None:
        expr = f"NOT(in[{ep}])" if fam == "NOT" else f"in[{ep}]"
    else:
        base = fam.split("-")[0]
        if fam in _ASYM:
            expr = f"{base}(in[{ep}],NOT(in[{es}]))"
        else:
            expr = f"{fam}(in[{ep}],in[{es}])"
    return Rule(fam, ep, es, expr)


# ── Main reasoning function ───────────────────────────────────────────────────

def reasoning_bit_manipulation(problem: Problem) -> Optional[str]:
    """
    Generate a chain-of-thought reasoning trace for an 8-bit transformation problem.

    Returns a multi-line string ending with \\boxed{answer}, or None if the
    transformation cannot be determined from the examples.
    """
    if not problem.examples:
        return None

    inputs  = ["".join(c for c in str(e.input_value)  if c in "01") for e in problem.examples]
    outputs = ["".join(c for c in str(e.output_value) if c in "01") for e in problem.examples]
    q       = "".join(c for c in str(problem.question) if c in "01")

    if any(len(s) != N for s in inputs + outputs) or len(q) != N:
        return None

    ne = len(inputs)
    out_cols = [_col(outputs, i) for i in range(N)]
    in_cols  = [_col(inputs,  i) for i in range(N)]

    # ── Step 1: find all per-bit candidates ──────────────────────────────────
    matches = _build_matches(out_cols, in_cols, ne)

    # ── Step 2: find longest stride-1 run (any starting bit) ─────────────────
    run_start, run = _find_best_run(matches)
    run_end = run_start + len(run) - 1  # inclusive

    # ── Step 3: extrapolate the run to fill all 8 bits ────────────────────────
    final: List[Optional[Rule]] = [None] * N

    # Place confirmed run bits
    for i, r in enumerate(run):
        final[run_start + i] = r

    # For bits outside the run: try extrapolating from the run anchor (run[0])
    if run:
        anchor = run[0]
        for bit in range(N):
            if final[bit] is not None:
                continue
            extrapolated = _extrap_rule(anchor, run_start, bit)
            if extrapolated is not None:
                # Verify this extrapolated rule actually matches the examples
                col = "".join(extrapolated.apply(inp) for inp in inputs)
                if col == out_cols[bit]:
                    final[bit] = extrapolated

    # ── Step 4: fill remaining None slots using "perfect match" logic ────────
    # A category is a perfect match if it has at least one candidate for
    # EVERY unresolved bit.  This avoids picking spuriously-matching rules.
    unresolved = [b for b in range(N) if final[b] is None]
    if unresolved:
        # Family order: simpler families first (less likely to match by coincidence)
        families_ordered = (
            ("Identity", lambda r: r.family == "Identity"),
            ("NOT",      lambda r: r.family == "NOT"),
            ("Constant", lambda r: r.family in ("0", "1")),
            ("AND",      lambda r: r.family == "AND"),
            ("OR",       lambda r: r.family == "OR"),
            ("XOR",      lambda r: r.family == "XOR"),
            ("AND-NOT",  lambda r: r.family == "AND-NOT"),
            ("OR-NOT",   lambda r: r.family == "OR-NOT"),
            ("XOR-NOT",  lambda r: r.family == "XOR-NOT"),
        )
        chosen_cat: Optional[str] = None
        for cat_name, filt in families_ordered:
            if all(any(filt(r) for r in matches[b]) for b in unresolved):
                chosen_cat = cat_name
                for b in unresolved:
                    final[b] = next(r for r in matches[b] if filt(r))
                break
        if chosen_cat is None:
            # Last resort: any candidate per bit
            for b in unresolved:
                if matches[b]:
                    final[b] = matches[b][0]

    if any(f is None for f in final):
        return None

    # ── Quick answer check: if wrong, try endpoint fallback ───────────────────
    quick_ans = "".join(r.apply(q) for r in final)
    used_endpoint = False
    if problem.answer and quick_ans != problem.answer.strip():
        ep_final = _endpoint_assignment(matches)
        if all(f is not None for f in ep_final):
            ep_ans = "".join(r.apply(q) for r in ep_final)
            if ep_ans == problem.answer.strip():
                final = ep_final
                used_endpoint = True

    # ── Build the trace ────────────────────────────────────────────────────────
    lines: List[str] = []

    lines.append("I need to find the 8-bit transformation rule from the examples.")
    lines.append("")

    # Examples
    lines.append(f"Examples ({ne}):")
    for i, (inp, out) in enumerate(zip(inputs, outputs)):
        lines.append(f"  ex{i}: {inp} → {out}")
    lines.append("")

    # Columns
    lines.append("Output columns (one char per example per bit position):")
    for b in range(N):
        lines.append(f"  out[{b}]: {out_cols[b]}")
    lines.append("")
    lines.append("Input columns:")
    for b in range(N):
        lines.append(f"  in[{b}]:  {in_cols[b]}")
    lines.append("")

    # Per-bit match summary
    lines.append("Column matching — what operation produces each output column?")
    for b in range(N):
        if matches[b]:
            top4 = ", ".join(r.expr for r in matches[b][:4])
            extra = f" (+{len(matches[b])-4} more)" if len(matches[b]) > 4 else ""
            lines.append(f"  out[{b}] ← {top4}{extra}")
        else:
            lines.append(f"  out[{b}] ← no 2-var match")
    lines.append("")

    # Stride run / structure summary
    if used_endpoint:
        lines.append("Matching each output bit independently by column comparison:")
        for b in range(N):
            lines.append(f"  out[{b}] = {final[b].expr}")
        lines.append("")
    elif len(run) >= 2:
        run_desc = f"bits {run_start}–{run_end}, family={run[0].family}"
        lines.append(f"Stride-1 run detected ({run_desc}, length={len(run)}):")
        for i, r in enumerate(run):
            lines.append(f"  out[{run_start+i}] = {r.expr}")
        lines.append("")

        outside = [b for b in range(N) if b < run_start or b > run_end]
        if outside:
            lines.append(f"Extending to remaining bits {outside}:")
            for bit in outside:
                r = final[bit]
                if r is not None:
                    lines.append(f"  out[{bit}] = {r.expr}")
            lines.append("")
    else:
        lines.append("Matching each output bit independently by column comparison:")
        for b in range(N):
            if final[b] is not None:
                lines.append(f"  out[{b}] = {final[b].expr}")
        lines.append("")

    # Final rule set
    lines.append("Selected rules:")
    for b in range(N):
        r = final[b]
        lines.append(f"  out[{b}] = {r.expr}")
    lines.append("")

    # Apply to question
    lines.append(f"Applying to question: {q}")
    lines.append("  Input bits:")
    for b in range(N):
        lines.append(f"    in[{b}] = {q[b]}")
    lines.append("  Computing output:")
    answer_bits: List[str] = []
    for b in range(N):
        r = final[b]
        result = r.apply(q)
        answer_bits.append(result)
        # Computation string
        if r.family in ("0", "1"):
            comp = f"constant {r.family}"
        elif r.family == "Identity":
            comp = f"in[{r.primary}] = {q[r.primary]}"
        elif r.family == "NOT":
            v = q[r.primary]
            comp = f"NOT(in[{r.primary}]) = NOT({v}) = {result}"
        elif r.family in _SYM:
            a, bv = q[r.primary], q[r.secondary]
            comp = f"{r.family}(in[{r.primary}],in[{r.secondary}]) = {r.family}({a},{bv}) = {result}"
        else:
            base = r.family.split("-")[0]
            a, bv = q[r.primary], q[r.secondary]
            nb = "0" if bv == "1" else "1"
            comp = f"{base}(in[{r.primary}],NOT(in[{r.secondary}])) = {base}({a},NOT({bv})) = {base}({a},{nb}) = {result}"
        lines.append(f"    out[{b}] = {comp}")

    answer = "".join(answer_bits)

    # Verify against ground truth when available — only emit traces for problems
    # we solve correctly.  This ensures all training traces are factually correct.
    if problem.answer and answer != problem.answer.strip():
        return None

    lines.append("")
    lines.append(f"Answer: {answer}")
    lines.append("")
    lines.append(r"I will now return the answer in \boxed{}")
    lines.append(f"The answer in \\boxed{{–}} is \\boxed{{{answer}}}")

    return "\n".join(lines)


# ── CLI test ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json
    from pathlib import Path

    problems_dir = Path(__file__).parents[3] / "dataset" / "problems"
    tested = passed = skipped = total = 0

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
        last = trace.strip().split("\n")[-1]
        pred = last.split("\\boxed{")[-1].rstrip("}")
        ok = pred == p.answer
        tested += 1
        passed += ok
        if not ok and tested <= 3:
            print(f"FAIL {p.id}: pred={pred!r} expected={p.answer!r}")

    # Print first example trace
    for path in sorted(problems_dir.glob("*.jsonl")):
        with path.open() as f:
            payload = json.loads(f.readline())
        if payload.get("category") != "bit_manipulation":
            continue
        ex = [Example(e["input_value"], e["output_value"]) for e in payload["examples"]]
        p = Problem(payload["id"], ex, payload["question"], payload["answer"])
        trace = reasoning_bit_manipulation(p)
        if trace:
            print(trace[:2000])
            break

    print(f"\nCorrect: {passed}/{tested}  Skipped: {skipped}  Total: {total}")
