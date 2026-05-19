#!/usr/bin/env python3
"""
Unified bit_manipulation solver — one logical tree, no separate phases.

Architecture (logical if-else tree):

  Step 0: XOR difference table (O(ne²))
    → dy = rotate(dx,k)  → CERTAIN rotation   → return immediately
    → dy = dx>>k         → CERTAIN rshift      → return immediately
    → dy = (dx<<k)&mask  → CERTAIN lshift      → return immediately
    → dy == dx           → XOR-const structure → fall through P1
    → xor_linear=True    → P2 tries XOR first, then XNOR/NAND/NOR, then AND/OR
    → xor_linear=False   → P2 tries AND/OR/NOR first, then XOR/XNOR/NAND

  Step 1 (Phase 1): single global op from op table + XOR-const + AND/OR-mask-const

  Step 2 (Phase 2): two global ops combined — extended to all useful 2-input
    boolean functions:
      XOR    (fn=6)   — both ops XOR-ed
      XNOR   (fn=9)   — ~(a^b)
      AND    (fn=8)   — both ops ANDed
      NAND   (fn=7)   — ~(a&b)
      OR     (fn=14)  — both ops ORed
      NOR    (fn=1)   — ~(a|b)
      a&~b   (fn=4)   — already reachable via NOT op in table, but explicit for speed
      ~a&b   (fn=2)   — same
    (fn=2,4 already reachable through NOT in _ops, but XNOR/NAND/NOR are NOT.)

  Step 3 (Phase 3): three-op mux / majority / chained

  Step 4 (Phase 4): per-bit 2-input truth table (pure search, NO state machine commit)
    For each output bit: try 2-input (16 fn values × n² pairs), then 3-input fallback.
    The XOR-linearity flag orders fn priority (structural fns first).

Key insight on why NO early commit in Phase 4:
  Phases 1/2/3 already exhaust ALL true global structures. By the time Phase 4
  runs, any consistent (k1,k2,fn) offsets across output bits are COINCIDENTAL
  (spurious matches from limited examples). Committing to them forces the wrong
  formula onto remaining bits → regression.
"""
from __future__ import annotations
import json, time
from pathlib import Path
from itertools import combinations as _comb

REPO     = Path(__file__).resolve().parent.parent.parent
OUT      = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"


def solve(question: str, examples: list) -> str:
    q    = question.strip()
    n    = len(q)
    mask = (1 << n) - 1
    xi   = int(q, 2)
    pairs = [(int(e["input_value"], 2), int(e["output_value"], 2)) for e in examples]
    ne    = len(pairs)

    def _fmt(v): return format(int(v) & mask, f"0{n}b")

    # ── Trivial: constant output ─────────────────────────────────────────
    y_set = set(y for _, y in pairs)
    if len(y_set) == 1:
        return _fmt(next(iter(y_set)))

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 0: XOR difference table (O(ne²))
    #
    # dx=xi^xj, dy=yi^yj for all example pairs.
    # Logically CERTAIN for rotation/shift/XOR-const.
    # Sets xor_linear flag for Phase 2 ordering.
    # ═══════════════════════════════════════════════════════════════════════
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
        # Certain: rotation
        for k in range(1, n):
            if all(dy == ((dx << k) | (dx >> (n - k))) & mask
                   for dx, dy in consistent.items()):
                return _fmt(((xi << k) | (xi >> (n - k))) & mask)
        # Certain: right shift
        for k in range(1, n):
            if all(dy == dx >> k for dx, dy in consistent.items()):
                return _fmt(xi >> k)
        # Certain: left shift
        for k in range(1, n):
            if all(dy == (dx << k) & mask for dx, dy in consistent.items()):
                return _fmt((xi << k) & mask)
        # Certain: dy == dx → f(x) = x XOR c
        if all(dy == dx for dx, dy in consistent.items()):
            c = pairs[0][0] ^ pairs[0][1]
            if all((x ^ c) == y for x, y in pairs):
                return _fmt(xi ^ c)

    # ═══════════════════════════════════════════════════════════════════════
    # Build op table (shared by Phases 1 / 2 / 3)
    # ═══════════════════════════════════════════════════════════════════════
    _ops = [lambda x: x, lambda x: (~x) & mask, lambda x: 0, lambda x, m=mask: m]
    for _k in range(1, n):
        _ops.append(eval(f"lambda x,k={_k},m={mask}: (x<<k)&m"))
        _ops.append(eval(f"lambda x,k={_k}: x>>k"))
        _ops.append(eval(f"lambda x,k={_k},n={n},m={mask}: ((x<<k)|(x>>(n-k)))&m"))
        _ops.append(eval(f"lambda x,k={_k},n={n},m={mask}: ((x>>k)|(x<<(n-k)))&m"))

    eq   = [[op(x) for op in _ops] for x, _ in pairs]   # eq[e][i] = op_i(x_e)
    qv   = [op(xi) for op in _ops]                       # qv[i] = op_i(question)
    ey   = [y for _, y in pairs]
    no   = len(_ops)

    # ═══════════════════════════════════════════════════════════════════════
    # Phase 1: single global op
    # ═══════════════════════════════════════════════════════════════════════
    for i in range(no):
        if all(eq[e][i] == ey[e] for e in range(ne)):
            return _fmt(qv[i])
    xm = pairs[0][0] ^ pairs[0][1]
    if all((x ^ xm) == y for x, y in pairs):
        return _fmt(xi ^ xm)
    for m in range(mask + 1):
        if all((x & m) == y for x, y in pairs):
            return _fmt(xi & m)
        if all((x | m) == y for x, y in pairs):
            return _fmt(xi | m)

    # ═══════════════════════════════════════════════════════════════════════
    # Phase 2: two global ops combined — ALL useful 2-input boolean functions
    #
    # Currently v4/smart only check XOR, AND, OR.
    # Extended here to also check XNOR, NAND, NOR (NOT reachable via op table).
    # XOR-linear ordering: XOR/XNOR first; non-linear: AND/OR/NAND/NOR first.
    # ═══════════════════════════════════════════════════════════════════════
    def _p2_xor_group():
        """XOR (fn=6) and XNOR (fn=9) = ~(a^b)"""
        for i in range(no):
            for j in range(no):
                # XOR
                if all(eq[e][i] ^ eq[e][j] == ey[e] for e in range(ne)):
                    return _fmt(qv[i] ^ qv[j])
                # XNOR = ~(a^b)
                if all((~(eq[e][i] ^ eq[e][j])) & mask == ey[e] for e in range(ne)):
                    return _fmt((~(qv[i] ^ qv[j])) & mask)
        return None

    def _p2_and_or_group():
        """AND (fn=8), OR (fn=14), NAND (fn=7)=~(a&b), NOR (fn=1)=~(a|b)"""
        for i in range(no):
            for j in range(no):
                # AND
                if all(eq[e][i] & eq[e][j] == ey[e] for e in range(ne)):
                    return _fmt(qv[i] & qv[j])
                # OR
                if all(eq[e][i] | eq[e][j] == ey[e] for e in range(ne)):
                    return _fmt(qv[i] | qv[j])
                # NAND = ~(a&b)
                if all((~(eq[e][i] & eq[e][j])) & mask == ey[e] for e in range(ne)):
                    return _fmt((~(qv[i] & qv[j])) & mask)
                # NOR = ~(a|b)
                if all((~(eq[e][i] | eq[e][j])) & mask == ey[e] for e in range(ne)):
                    return _fmt((~(qv[i] | qv[j])) & mask)
        return None

    # XOR-linear → XOR/XNOR combos first; non-linear → AND/OR/NAND/NOR first
    r = (_p2_xor_group() or _p2_and_or_group()) if xor_linear \
        else (_p2_and_or_group() or _p2_xor_group())
    if r is not None:
        return r

    # ═══════════════════════════════════════════════════════════════════════
    # Phase 3: three-op mux / majority / chained
    # ═══════════════════════════════════════════════════════════════════════
    def _p3():
        for i in range(no):
            ai  = [eq[e][i] for e in range(ne)];  nai = [(~a) & mask for a in ai]
            aiq = qv[i];  naiq = (~aiq) & mask
            for j in range(no):
                bi  = [eq[e][j] for e in range(ne)];  biq = qv[j]
                ab_and = [ai[e] & bi[e] for e in range(ne)]
                ab_or  = [ai[e] | bi[e] for e in range(ne)]
                ab_xor = [ai[e] ^ bi[e] for e in range(ne)]
                abq_and = aiq & biq;  abq_or = aiq | biq;  abq_xor = aiq ^ biq
                for k in range(no):
                    ci  = [eq[e][k] for e in range(ne)];  ciq = qv[k]
                    if all((ai[e]&bi[e])|(nai[e]&ci[e]) == ey[e] for e in range(ne)):
                        return _fmt((aiq&biq)|(naiq&ciq))
                    bc = [bi[e]&ci[e] for e in range(ne)];  ac = [ai[e]&ci[e] for e in range(ne)]
                    if all((ai[e]&bi[e])|bc[e]|ac[e] == ey[e] for e in range(ne)):
                        return _fmt((aiq&biq)|(biq&ciq)|(aiq&ciq))
                    for ab, abq in [(ab_and,abq_and),(ab_or,abq_or),(ab_xor,abq_xor)]:
                        if all(ab[e]^ci[e] == ey[e] for e in range(ne)): return _fmt(abq^ciq)
                        if all(ab[e]&ci[e] == ey[e] for e in range(ne)): return _fmt(abq&ciq)
                        if all(ab[e]|ci[e] == ey[e] for e in range(ne)): return _fmt(abq|ciq)
                c_bits = [None]*n;  ok = True
                for e in range(ne):
                    a_e,b_e,y_e = ai[e],bi[e],ey[e]
                    for bit in range(n):
                        ab=(a_e>>bit)&1; bb=(b_e>>bit)&1; yb=(y_e>>bit)&1
                        if ab==1:
                            if bb!=yb: ok=False; break
                        else:
                            if c_bits[bit] is None: c_bits[bit]=yb
                            elif c_bits[bit]!=yb: ok=False; break
                    if not ok: break
                if ok:
                    c_const=sum((cb if cb is not None else 0)<<bit for bit,cb in enumerate(c_bits))
                    if all((ai[e]&bi[e])|(nai[e]&c_const)==ey[e] for e in range(ne)):
                        return _fmt((aiq&biq)|(naiq&c_const))
        return None

    r = _p3()
    if r is not None:
        return r

    # ═══════════════════════════════════════════════════════════════════════
    # Phase 4: per-bit 2-input truth table — PURE SEARCH, no state machine
    #
    # WHY no early commit:
    #   Phases 1/2/3 already handle ALL true global structures.
    #   Any consistent (k1,k2,fn) pattern found in Phase 4 is a COINCIDENTAL
    #   spurious match from limited examples. Committing to it forces the wrong
    #   formula onto remaining bits → regression (confirmed: 1499→1488).
    #   Phase 4 must remain a pure per-bit search, bit by bit independently.
    #
    # 2-input fn priority: structural first (copy, NOT), then XOR/XNOR,
    # then AND/NAND/OR/NOR. XOR-linearity determines group ordering.
    # ═══════════════════════════════════════════════════════════════════════
    pairs_b = [([int(c) for c in e["input_value"]],
                [int(c) for c in e["output_value"]]) for e in examples]
    inp = [p[0] for p in pairs_b]   # inp[e] = list of n input bits
    out = [p[1] for p in pairs_b]   # out[e] = list of n output bits
    q_b = [int(c) for c in q]       # question bits

    # fn priority: copy-a(12), copy-b(10), not-a(5), not-b(3) always first.
    # Then xor-like (6,9) vs and-or-like (8,7,14,1) depending on linearity.
    # Remaining: (4,2,11,13) — asymmetric fns.
    if xor_linear:
        FN_PRIORITY = [12, 10, 5, 3, 6, 9, 8, 7, 14, 1, 4, 2, 11, 13, 0, 15]
    else:
        FN_PRIORITY = [12, 10, 5, 3, 8, 7, 14, 1, 6, 9, 4, 2, 11, 13, 0, 15]

    rules = []
    for ob in range(n):
        targets = [out[e][ob] for e in range(ne)]
        inputs  = inp

        # Identify varying input bits (prioritise them in search)
        varying = [i for i in range(n)
                   if len(set(inputs[e][i] for e in range(ne))) > 1]

        found = None

        # Try structural fns first on all pairs (fast)
        for gfn in (12, 10, 5, 3):
            for ib1 in range(n):
                for ib2 in range(n):
                    if all(((gfn >> (inputs[e][ib1] * 2 + inputs[e][ib2])) & 1) == targets[e]
                           for e in range(ne)):
                        found = (ib1, ib2, gfn); break
                if found: break
            if found: break

        # Full fn search over varying bits first
        if not found:
            search_bits = varying if varying else range(n)
            for ib1 in search_bits:
                for ib2 in search_bits:
                    for gfn in FN_PRIORITY:
                        if gfn in (0, 15): continue   # constants — skip
                        if all(((gfn >> (inputs[e][ib1] * 2 + inputs[e][ib2])) & 1) == targets[e]
                               for e in range(ne)):
                            found = (ib1, ib2, gfn); break
                    if found: break
                if found: break

        # Full fn search over all bits
        if not found:
            for ib1 in range(n):
                for ib2 in range(n):
                    for gfn in FN_PRIORITY:
                        if all(((gfn >> (inputs[e][ib1] * 2 + inputs[e][ib2])) & 1) == targets[e]
                               for e in range(ne)):
                            found = (ib1, ib2, gfn); break
                    if found: break
                if found: break

        if not found:
            # 3-input fallback
            found3 = None
            for ib1, ib2, ib3 in _comb(range(n), 3):
                rv = {}; conflict = False
                for e in range(ne - 1):
                    key = inputs[e][ib1]*4 + inputs[e][ib2]*2 + inputs[e][ib3]
                    if key in rv:
                        if rv[key] != targets[e]: conflict = True; break
                    else: rv[key] = targets[e]
                if conflict: continue
                for fn3 in range(256):
                    if all(((fn3 >> (inputs[e][ib1]*4 + inputs[e][ib2]*2 + inputs[e][ib3])) & 1)
                           == targets[e] for e in range(ne)):
                        found3 = (ib1, ib2, ib3, fn3); break
                if found3: break
            if found3:
                rules.append(found3)
            else:
                return ""
            continue

        rules.append(found)

    # Compute answer
    out_bits = []
    for ob, rule in enumerate(rules):
        if len(rule) == 3:
            ib1, ib2, fn = rule
            out_bits.append(str((fn >> (q_b[ib1] * 2 + q_b[ib2])) & 1))
        else:
            ib1, ib2, ib3, fn = rule
            out_bits.append(str((fn >> (q_b[ib1]*4 + q_b[ib2]*2 + q_b[ib3])) & 1))
    return "".join(out_bits)


# ─── Test ─────────────────────────────────────────────────────────────────────

def main():
    records  = [json.loads(l) for l in OUT.open()]
    bit_recs = [r for r in records if r.get("category") == "bit_manipulation"]

    wrong   = []
    correct = 0
    t0      = time.monotonic()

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

        result = solve(question, examples)
        ok     = result == answer
        if ok:
            correct += 1
        else:
            wrong.append((pid, answer, result))

    elapsed = time.monotonic() - t0
    total   = len(bit_recs)

    print(f"Unified solver (fixed): {correct}/{total} correct  ({100*correct/total:.1f}%)")
    print(f"Elapsed: {elapsed:.1f}s")

    if wrong:
        print(f"\nFailed ({len(wrong)} cases):")
        for pid, expected, got in wrong[:20]:
            print(f"  {pid}: expected={expected}  got={got!r}")
        if len(wrong) > 20:
            print(f"  ... and {len(wrong)-20} more")

    # Also run v4 for comparison
    print("\nRunning v4 for comparison...")
    t1 = time.monotonic()
    v4_correct = 0
    for rec in bit_recs:
        pid = rec["id"]
        prob_path = PROB_DIR / (pid + ".jsonl")
        try:
            prob = json.loads(prob_path.read_text())
        except FileNotFoundError:
            continue
        ns = {}
        exec(compile(rec["python_solver"], "<v4>", "exec"), ns)
        result = ns["solve"](str(prob["question"]), prob["examples"])
        if result == str(prob["answer"]):
            v4_correct += 1
    elapsed_v4 = time.monotonic() - t1
    print(f"V4 solver:              {v4_correct}/{total} correct  ({100*v4_correct/total:.1f}%)")
    print(f"Elapsed v4: {elapsed_v4:.1f}s")
    print(f"Speed ratio: {elapsed_v4/elapsed:.2f}x (v4 / unified)")
    print(f"Delta: {correct - v4_correct:+d}")


if __name__ == "__main__":
    main()
