#!/usr/bin/env python3
"""
Unified bit_manipulation solver — single search loop, no separate phases.

Architecture:

  Step 0: XOR difference table (O(ne²)) — CERTAIN answers for
          rotation / right-shift / left-shift / XOR-const.

  Step 1: Build op table for question evaluation only.

  Step 2: Per-bit truth-table search ordered smartly:
          - solve output bit 0 first → get (ib1_0, ib2_0, fn_0)
          - IMMEDIATELY test the relative-offset hypothesis
                ob → ib1 = (ob + k1) % n, ib2 = (ob + k2) % n, same fn
            across ALL remaining output bits. If it holds → return.
          - Otherwise fall through to independent per-bit search.

  Step 3: 3-input fallback for bits with no 2-input solution.

Why this subsumes phases 1/2/3:
  - rotation by k          ↔ ib1=(ob+k)%n, ib2=anything, fn=12 (copy-a)
  - shift / NOT / XOR-const all reduce to specific (k1,k2,fn) tuples
  - two ops XOR'ed         ↔ k1≠k2, fn=6
  The "first-bit then global check" trick collapses phases 1+2 into one pass.
"""
from __future__ import annotations
import json, time
from pathlib import Path


def solve(question: str, examples: list) -> str:
    from itertools import combinations as _comb

    q    = question.strip()
    n    = len(q)
    mask = (1 << n) - 1
    xi   = int(q, 2)
    pairs = [(int(e["input_value"], 2), int(e["output_value"], 2)) for e in examples]
    ne    = len(pairs)

    def _fmt(v): return format(int(v) & mask, f"0{n}b")

    # Trivial: constant output
    y_set = {y for _, y in pairs}
    if len(y_set) == 1:
        return _fmt(next(iter(y_set)))

    # ── Step 0: XOR difference table — CERTAIN linear structures ─────────
    dx_to_dy: dict[int, int | None] = {}
    xor_linear = True
    for i in range(ne):
        for j in range(i + 1, ne):
            dx = pairs[i][0] ^ pairs[j][0]
            dy = pairs[i][1] ^ pairs[j][1]
            if dx in dx_to_dy:
                if dx_to_dy[dx] != dy:
                    xor_linear = False
                    dx_to_dy[dx] = None
            else:
                dx_to_dy[dx] = dy
    consistent = {dx: dy for dx, dy in dx_to_dy.items() if dy is not None}

    if xor_linear and consistent:
        # rotation left by k
        for k in range(1, n):
            if all(dy == ((dx << k) | (dx >> (n - k))) & mask
                   for dx, dy in consistent.items()):
                return _fmt(((xi << k) | (xi >> (n - k))) & mask)
        # right shift
        for k in range(1, n):
            if all(dy == dx >> k for dx, dy in consistent.items()):
                return _fmt(xi >> k)
        # left shift
        for k in range(1, n):
            if all(dy == (dx << k) & mask for dx, dy in consistent.items()):
                return _fmt((xi << k) & mask)
        # XOR-const
        if all(dy == dx for dx, dy in consistent.items()):
            c = pairs[0][0] ^ pairs[0][1]
            if all((x ^ c) == y for x, y in pairs):
                return _fmt(xi ^ c)

    # ── Step 1: op table — used to evaluate question once rule is known ──
    _ops = [lambda x: x, lambda x: (~x) & mask,
            lambda x: 0, lambda x, m=mask: m]
    for _k in range(1, n):
        _ops.append(eval(f"lambda x,k={_k},m={mask}: (x<<k)&m"))
        _ops.append(eval(f"lambda x,k={_k}: x>>k"))
        _ops.append(eval(f"lambda x,k={_k},n={n},m={mask}: ((x<<k)|(x>>(n-k)))&m"))
        _ops.append(eval(f"lambda x,k={_k},n={n},m={mask}: ((x>>k)|(x<<(n-k)))&m"))

    # Cheap AND/OR/XOR-const-mask still useful (not expressible as per-bit
    # rule when n>16 search blows up — but here n is small so we skip and
    # let the per-bit search find them naturally via fn∈{8,14,6}).

    # ── Step 2: per-bit search ───────────────────────────────────────────
    # Bits-as-arrays representation: inp[e][i], out[e][ob], q_b[i].
    inp = [[(x >> (n - 1 - i)) & 1 for i in range(n)] for x, _ in pairs]
    out = [[(y >> (n - 1 - i)) & 1 for i in range(n)] for _, y in pairs]
    q_b = [(xi >> (n - 1 - i)) & 1 for i in range(n)]

    # fn ordering: copy/NOT structural first; then XOR-group or AND/OR-group
    # depending on linearity flag from Step 0. fn=0,15 (constants) dropped.
    if xor_linear:
        FN_PRIORITY = [12, 10, 5, 3, 6, 9, 8, 14, 7, 1, 4, 2, 11, 13]
    else:
        FN_PRIORITY = [12, 10, 5, 3, 8, 14, 7, 1, 6, 9, 4, 2, 11, 13]

    def _try_rule(ib1: int, ib2: int, fn: int, targets) -> bool:
        """Check if (ib1, ib2, fn) reproduces targets across all examples."""
        return all(
            ((fn >> (inp[e][ib1] * 2 + inp[e][ib2])) & 1) == targets[e]
            for e in range(ne)
        )

    def _all_rules_for(ob: int):
        """Yield every (ib1, ib2, fn) tuple that explains examples for bit ob,
        in FN_PRIORITY order (structural first)."""
        targets = [out[e][ob] for e in range(ne)]
        varying = [i for i in range(n)
                   if len({inp[e][i] for e in range(ne)}) > 1]
        order = varying + [i for i in range(n) if i not in varying] \
                if varying else list(range(n))
        for fn in FN_PRIORITY:
            for ib1 in order:
                for ib2 in order:
                    if _try_rule(ib1, ib2, fn, targets):
                        yield (ib1, ib2, fn)

    # ── Global-structure check: try each candidate rule for bit 0 as a
    # "rotational template" (ib1, ib2, fn) → ob uses ((ob+k1)%n,(ob+k2)%n,fn).
    # First template that fits ALL bits wins. This collapses old Phase 1/2
    # (and rotational Phase 4) into a single pass; spurious bit-0 matches are
    # filtered because they fail to extrapolate across all bits.
    for cand in _all_rules_for(0):
        k1, k2, fn0 = cand
        cand_rules = []
        ok = True
        for ob in range(n):
            ib1 = (ob + k1) % n
            ib2 = (ob + k2) % n
            targets = [out[e][ob] for e in range(ne)]
            if not _try_rule(ib1, ib2, fn0, targets):
                ok = False
                break
            cand_rules.append((ib1, ib2, fn0))
        if ok:
            return "".join(
                str((fn0 >> (q_b[ib1] * 2 + q_b[ib2])) & 1)
                for ib1, ib2, _ in cand_rules
            )

    # ── Independent per-bit search ──────────────────────────────────────
    rules: list[tuple] = [None] * n  # type: ignore
    for ob in range(n):
        r = next(iter(_all_rules_for(ob)), None)
        if r is not None:
            rules[ob] = r
            continue

        # 3-input fallback for this bit.
        targets = [out[e][ob] for e in range(ne)]
        found3 = None
        for ib1, ib2, ib3 in _comb(range(n), 3):
            # Quick consistency check first
            seen: dict[int, int] = {}
            conflict = False
            for e in range(ne):
                key = inp[e][ib1] * 4 + inp[e][ib2] * 2 + inp[e][ib3]
                if key in seen:
                    if seen[key] != targets[e]:
                        conflict = True
                        break
                else:
                    seen[key] = targets[e]
            if conflict:
                continue
            for fn3 in range(256):
                if all(((fn3 >> (inp[e][ib1] * 4 + inp[e][ib2] * 2 + inp[e][ib3])) & 1)
                       == targets[e] for e in range(ne)):
                    found3 = (ib1, ib2, ib3, fn3)
                    break
            if found3:
                break
        if found3 is None:
            return ""
        rules[ob] = found3

    # Compose answer bits.
    out_bits = []
    for ob, rule in enumerate(rules):
        if len(rule) == 3:
            ib1, ib2, fn = rule
            out_bits.append(str((fn >> (q_b[ib1] * 2 + q_b[ib2])) & 1))
        else:
            ib1, ib2, ib3, fn = rule
            out_bits.append(str((fn >> (q_b[ib1] * 4 + q_b[ib2] * 2 + q_b[ib3])) & 1))
    return "".join(out_bits)


# ─── Test harness ─────────────────────────────────────────────────────────
REPO     = Path(__file__).resolve().parent.parent.parent
OUT      = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"


def main():
    records  = [json.loads(l) for l in OUT.open()]
    bit_recs = [r for r in records if r.get("category") == "bit_manipulation"]

    wrong, correct = [], 0
    t0 = time.monotonic()
    for rec in bit_recs:
        pid = rec["id"]
        try:
            prob = json.loads((PROB_DIR / (pid + ".jsonl")).read_text())
        except FileNotFoundError:
            continue
        result = solve(str(prob["question"]), prob["examples"])
        if result == str(prob["answer"]):
            correct += 1
        else:
            wrong.append((pid, prob["answer"], result))
    elapsed = time.monotonic() - t0
    total = len(bit_recs)
    print(f"Unified-v2 solver: {correct}/{total} correct ({100*correct/total:.1f}%)  in {elapsed:.1f}s")
    for pid, exp, got in wrong[:20]:
        print(f"  {pid}: expected={exp}  got={got!r}")
    if len(wrong) > 20:
        print(f"  ... and {len(wrong)-20} more")


if __name__ == "__main__":
    main()
