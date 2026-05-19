#!/usr/bin/env python3
"""
Smart bit_manipulation solver using XOR difference table as initial assessment.

The XOR difference table (dx=xi^xj, dy=yi^yj for all example pairs)
gives LOGICALLY CERTAIN routing before running any search phase:

  1. dy = rotate(dx, k) for all pairs  →  CERTAIN: it's a rotation by k
  2. dy = dx >> k / (dx<<k)&mask       →  CERTAIN: it's a right/left shift
  3. All same-dx entries have same dy  →  XOR-linear: try XOR combos first
  4. Any same-dx collision (diff dy)   →  Non-linear: try AND/OR combos first

This restructures the existing 4 phases into a logically reasoned tree
where the initial assessment eliminates entire branches before searching.

Test this solver on all 1602 bit_manipulation problems and compare with v4.
"""
from __future__ import annotations
import json, math, time
from pathlib import Path
from collections import defaultdict
from itertools import combinations as _comb

REPO     = Path(__file__).resolve().parent.parent.parent
OUT      = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"


# ─── XOR difference table analysis ───────────────────────────────────────────

def xor_diff_analysis(pairs: list[tuple], n: int, mask: int) -> dict:
    """
    Build and classify the XOR difference table.

    For each pair of examples (xi,yi) and (xj,yj):
      dx = xi XOR xj
      dy = yi XOR yj

    Returns classification with LOGICALLY CERTAIN implications.
    """
    dx_to_dy: dict[int, set] = defaultdict(set)
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            dx = pairs[i][0] ^ pairs[j][0]
            dy = pairs[i][1] ^ pairs[j][1]
            dx_to_dy[dx].add(dy)

    # Is every dx mapped to exactly one dy?  (XOR-linear)
    xor_linear = all(len(v) == 1 for v in dx_to_dy.values())
    consistent = {dx: next(iter(v)) for dx, v in dx_to_dy.items()} if xor_linear else {}

    # For XOR-linear cases: what is the mapping dx → dy?
    if xor_linear and consistent:
        # Check rotation: dy = rotate_left(dx, k)?
        for k in range(1, n):
            if all(dy == ((dx << k) | (dx >> (n - k))) & mask
                   for dx, dy in consistent.items()):
                return {"type": "rotation", "k": k, "xor_linear": True}
        # Check rotate_right (same as rotate_left by n-k, but check anyway)
        for k in range(1, n):
            if all(dy == ((dx >> k) | (dx << (n - k))) & mask
                   for dx, dy in consistent.items()):
                return {"type": "rotation", "k": n - k, "xor_linear": True}
        # Check right shift: dy = dx >> k
        for k in range(1, n):
            if all(dy == dx >> k for dx, dy in consistent.items()):
                return {"type": "rshift", "k": k, "xor_linear": True}
        # Check left shift: dy = (dx << k) & mask
        for k in range(1, n):
            if all(dy == (dx << k) & mask for dx, dy in consistent.items()):
                return {"type": "lshift", "k": k, "xor_linear": True}
        # Check dy == dx (identity/NOT/XOR-const)
        if all(dy == dx for dx, dy in consistent.items()):
            return {"type": "xor_self", "xor_linear": True}
        # XOR-linear but not a simple single op → two-op XOR combination
        return {"type": "other_linear", "xor_linear": True}

    if not xor_linear:
        return {"type": "non_linear", "xor_linear": False}

    # Empty table (only 1 example?) → no info
    return {"type": "unknown", "xor_linear": True}


# ─── Smart solver ─────────────────────────────────────────────────────────────

def solve_smart(question: str, examples: list) -> str:
    q    = question.strip()
    n    = len(q)
    mask = (1 << n) - 1
    xi   = int(q, 2)
    pairs = [(int(e["input_value"], 2), int(e["output_value"], 2)) for e in examples]
    ne    = len(pairs)

    def _fmt(v):
        return format(int(v) & mask, f"0{n}b")

    # ── Step 0: Constant function check (trivial, O(ne)) ─────────────────
    y_vals = [y for _, y in pairs]
    if len(set(y_vals)) == 1:
        return _fmt(y_vals[0])

    # ── Step 1: XOR difference table (O(ne²) ≈ 45 ops) ──────────────────
    diff = xor_diff_analysis(pairs, n, mask)
    diff_type = diff["type"]
    xor_linear = diff.get("xor_linear", True)

    # ── Step 2: CERTAIN Phase 1 — rotation/shift detected directly ───────
    if diff_type == "rotation":
        k = diff["k"]
        return _fmt(((xi << k) | (xi >> (n - k))) & mask)

    if diff_type == "rshift":
        return _fmt(xi >> diff["k"])

    if diff_type == "lshift":
        return _fmt((xi << diff["k"]) & mask)

    if diff_type == "xor_self":
        # dy == dx means f(x) = x XOR c.  Derive c from first example.
        c = pairs[0][0] ^ pairs[0][1]
        if all((x ^ c) == y for x, y in pairs):
            return _fmt(xi ^ c)
        # Could be identity or NOT — fall through to full Phase 1

    # ── Build op table (shared by Phases 1/2/3) ───────────────────────────
    _ops = [lambda x: x, lambda x: (~x) & mask, lambda x: 0, lambda x, m=mask: m]
    for _k in range(1, n):
        _ops.append(eval(f"lambda x,k={_k},m={mask}: (x<<k)&m"))
        _ops.append(eval(f"lambda x,k={_k}: x>>k"))
        _ops.append(eval(f"lambda x,k={_k},n={n},m={mask}: ((x<<k)|(x>>(n-k)))&m"))
        _ops.append(eval(f"lambda x,k={_k},n={n},m={mask}: ((x>>k)|(x<<(n-k)))&m"))

    _eq  = [[op(x) for op in _ops] for x, _ in pairs]
    _qv  = [op(xi) for op in _ops]
    _ey  = [y for _, y in pairs]
    no   = len(_ops)

    # ── Phase 1: full single-op scan ──────────────────────────────────────
    def _p1():
        for i in range(no):
            if all(_eq[e][i] == _ey[e] for e in range(ne)):
                return _fmt(_qv[i])
        xm = pairs[0][0] ^ pairs[0][1]
        if all((x ^ xm) == y for x, y in pairs):
            return _fmt(xi ^ xm)
        for m in range(mask + 1):
            if all((x & m) == y for x, y in pairs):
                return _fmt(xi & m)
            if all((x | m) == y for x, y in pairs):
                return _fmt(xi | m)
        return None

    # ── Phase 2: two ops combined ─────────────────────────────────────────
    # XOR-linear problems → try XOR combos FIRST (more likely to succeed)
    # Non-linear problems → try AND/OR combos FIRST (XOR-linear combos can't produce them)
    def _p2_xor():
        for i in range(no):
            for j in range(no):
                ai = [_eq[e][i] for e in range(ne)]
                bi = [_eq[e][j] for e in range(ne)]
                if all(ai[e] ^ bi[e] == _ey[e] for e in range(ne)):
                    return _fmt(_qv[i] ^ _qv[j])
        return None

    def _p2_and_or():
        for i in range(no):
            for j in range(no):
                ai = [_eq[e][i] for e in range(ne)]
                bi = [_eq[e][j] for e in range(ne)]
                if all(ai[e] & bi[e] == _ey[e] for e in range(ne)):
                    return _fmt(_qv[i] & _qv[j])
                if all(ai[e] | bi[e] == _ey[e] for e in range(ne)):
                    return _fmt(_qv[i] | _qv[j])
        return None

    # ── Phase 3: three ops (mux, majority, chained) ───────────────────────
    def _p3():
        for i in range(no):
            ai = [_eq[e][i] for e in range(ne)]; nai = [(~a) & mask for a in ai]
            aiq = _qv[i]; naiq = (~aiq) & mask
            for j in range(no):
                bi = [_eq[e][j] for e in range(ne)]; biq = _qv[j]
                ab_and = [ai[e] & bi[e] for e in range(ne)]
                ab_or  = [ai[e] | bi[e] for e in range(ne)]
                ab_xor = [ai[e] ^ bi[e] for e in range(ne)]
                abq_and = aiq & biq; abq_or = aiq | biq; abq_xor = aiq ^ biq
                for k in range(no):
                    ci  = [_eq[e][k] for e in range(ne)]; ciq = _qv[k]
                    if all((ai[e] & bi[e]) | (nai[e] & ci[e]) == _ey[e] for e in range(ne)):
                        return _fmt((aiq & biq) | (naiq & ciq))
                    bc = [bi[e] & ci[e] for e in range(ne)]; ac = [ai[e] & ci[e] for e in range(ne)]
                    if all((ai[e] & bi[e]) | bc[e] | ac[e] == _ey[e] for e in range(ne)):
                        return _fmt((aiq & biq) | (biq & ciq) | (aiq & ciq))
                    for ab, abq in [(ab_and, abq_and), (ab_or, abq_or), (ab_xor, abq_xor)]:
                        if all(ab[e] ^ ci[e] == _ey[e] for e in range(ne)): return _fmt(abq ^ ciq)
                        if all(ab[e] & ci[e] == _ey[e] for e in range(ne)): return _fmt(abq & ciq)
                        if all(ab[e] | ci[e] == _ey[e] for e in range(ne)): return _fmt(abq | ciq)
                c_bits = [None] * n; ok = True
                for e in range(ne):
                    a_e = ai[e]; b_e = bi[e]; y_e = _ey[e]
                    for bit in range(n):
                        ab = (a_e >> bit) & 1; bb = (b_e >> bit) & 1; yb = (y_e >> bit) & 1
                        if ab == 1:
                            if bb != yb: ok = False; break
                        else:
                            if c_bits[bit] is None: c_bits[bit] = yb
                            elif c_bits[bit] != yb: ok = False; break
                    if not ok: break
                if ok:
                    c_const = sum((cb if cb is not None else 0) << bit for bit, cb in enumerate(c_bits))
                    if all((ai[e] & bi[e]) | (nai[e] & c_const) == _ey[e] for e in range(ne)):
                        return _fmt((aiq & biq) | (naiq & c_const))
        return None

    # ── Phase 4: per-bit truth table ──────────────────────────────────────
    def _p4():
        pairs_b = [([int(c) for c in e["input_value"]], [int(c) for c in e["output_value"]])
                   for e in examples]
        rules = []
        for ob in range(n):
            targets = [out[ob] for _, out in pairs_b]
            inputs  = [inp for inp, _ in pairs_b]
            found   = None
            varying = [i for i in range(n) if len(set(inp[i] for inp in inputs)) > 1]
            for fn in (12, 10, 5, 3):
                for i in range(n):
                    for j in range(n):
                        if all(((fn >> (b[i] * 2 + b[j])) & 1) == t for b, t in zip(inputs, targets)):
                            found = ((i, j), fn); break
                    if found: break
                if found: break
            if not found:
                for i in (varying or range(n)):
                    for j in (varying or range(n)):
                        for fn in range(16):
                            if fn not in (0, 15) and all(((fn >> (b[i] * 2 + b[j])) & 1) == t
                                                         for b, t in zip(inputs, targets)):
                                found = ((i, j), fn); break
                        if found: break
                    if found: break
            if not found:
                for i in range(n):
                    for j in range(n):
                        for fn in range(16):
                            if all(((fn >> (b[i] * 2 + b[j])) & 1) == t for b, t in zip(inputs, targets)):
                                found = ((i, j), fn); break
                        if found: break
                    if found: break
            if not found:
                for i, j, k in _comb(range(n), 3):
                    rv = {}; conflict = False
                    for b, t in zip(inputs[:-1], targets[:-1]):
                        r = b[i] * 4 + b[j] * 2 + b[k]
                        if r in rv:
                            if rv[r] != t: conflict = True; break
                        else: rv[r] = t
                    if conflict: continue
                    for fn in range(256):
                        if all(((fn >> (b[i] * 4 + b[j] * 2 + b[k])) & 1) == t
                               for b, t in zip(inputs, targets)):
                            found = ((i, j, k), fn); break
                    if found: break
            if found:
                rules.append(found)
            else:
                return ""
        b = [int(c) for c in q]; out_bits = []
        for pos, fn in rules:
            if len(pos) == 2:
                i, j = pos; out_bits.append(str((fn >> (b[i] * 2 + b[j])) & 1))
            else:
                i, j, k = pos; out_bits.append(str((fn >> (b[i] * 4 + b[j] * 2 + b[k])) & 1))
        return "".join(out_bits)

    # ── LOGICAL ROUTING based on diff table ───────────────────────────────
    #
    # diff_type == "other_linear":
    #   XOR-linear but not a single shift/rotate → MUST be a combination of
    #   linear ops. Try Phase 1 (catches any edge case), then Phase 2 XOR first.
    #
    # diff_type == "non_linear":
    #   Has AND/OR structure. Try Phase 1 (catches OR-const, AND-const), then
    #   Phase 2 AND/OR combos FIRST (XOR combos won't produce a non-linear result).
    #
    # diff_type == "unknown":
    #   Too few examples. Try all phases.

    r = _p1()
    if r is not None: return r

    if xor_linear:
        # XOR-linear: try XOR combos before AND/OR
        r = _p2_xor()
        if r is not None: return r
        r = _p2_and_or()
        if r is not None: return r
    else:
        # Non-linear: try AND/OR combos before XOR
        r = _p2_and_or()
        if r is not None: return r
        r = _p2_xor()
        if r is not None: return r

    r = _p3()
    if r is not None: return r
    return _p4()


# ─── Test against all 1602 problems ──────────────────────────────────────────

def main():
    records  = [json.loads(l) for l in OUT.open()]
    bit_recs = [r for r in records if r.get("category") == "bit_manipulation"]

    correct = 0; total = 0; t0 = time.monotonic()
    phase_used = defaultdict(int)  # track which phase won

    for rec in bit_recs:
        pid = rec["id"]
        prob_path = PROB_DIR / (pid + ".jsonl")
        try:
            prob = json.loads(prob_path.read_text())
        except FileNotFoundError:
            continue

        examples = prob["examples"]
        question = str(prob["question"])
        answer   = str(prob["answer"])
        n        = len(question.strip())

        result = solve_smart(question, examples)
        ok     = result == answer
        if ok:
            correct += 1
        total += 1

    elapsed = time.monotonic() - t0
    print(f"Smart solver: {correct}/{total} correct  ({100*correct/total:.1f}%)")
    print(f"Elapsed: {elapsed:.1f}s")

    # Compare timing with v4 by running both
    print("\nRunning v4 baseline for timing comparison...")
    t1 = time.monotonic()
    code_v4 = rec["python_solver"]  # last rec's solver (all same)
    # Use the common v4 code
    v4_correct = 0
    for rec in bit_recs:
        pid = rec["id"]
        prob_path = PROB_DIR / (pid + ".jsonl")
        try:
            prob = json.loads(prob_path.read_text())
        except FileNotFoundError:
            continue
        examples = prob["examples"]; question = str(prob["question"]); answer = str(prob["answer"])
        ns = {}
        exec(compile(rec["python_solver"], "<v4>", "exec"), ns)
        result = ns["solve"](question, examples)
        if result == answer:
            v4_correct += 1
    elapsed_v4 = time.monotonic() - t1
    print(f"V4 solver:    {v4_correct}/{total} correct  ({100*v4_correct/total:.1f}%)")
    print(f"Elapsed: {elapsed_v4:.1f}s")
    print(f"\nSpeed ratio: {elapsed_v4/elapsed:.1f}x  (smart / v4)")


if __name__ == "__main__":
    main()
