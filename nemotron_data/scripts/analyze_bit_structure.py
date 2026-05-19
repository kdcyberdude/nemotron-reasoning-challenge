#!/usr/bin/env python3
"""
Logical structural analysis of bit_manipulation problems.

The key idea:
  For each output bit ob, find the MINIMUM set of input bits that determines it,
  and check whether that set follows a UNIFORM OFFSET PATTERN across all output bits.

This gives a CERTAIN, LOGICAL classification:

  All output bits determined by 1 input bit each:
    → "bit permutation" — single global op (shift, rotate, NOT, AND/OR/XOR with const)
    → Answer: apply found per-bit rules directly

  All output bits determined by 2 input bits, SAME RELATIVE OFFSETS for every ob:
    → "uniform 2-bit" — two global ops combined (Phase 2 territory)
    → Answer: apply per-bit rules directly

  All output bits determined by 2 input bits, DIFFERENT offsets per ob:
    → "independent per-bit" — per-bit truth table (Phase 4)
    → Answer: apply per-bit rules directly

  Some output bits need 3 input bits, SAME RELATIVE OFFSETS:
    → "uniform 3-bit" — mux/majority/chained (Phase 3)
    → Answer: apply per-bit rules directly

  Mixed 3-bit, non-uniform:
    → "independent per-bit with 3-input" — Phase 4 extended
    → Answer: apply per-bit rules directly

In ALL cases we can compute the answer directly from the found per-bit rules.
The routing is LOGICAL, not statistical.
"""
from __future__ import annotations
import json, math
from pathlib import Path
from collections import defaultdict

REPO     = Path(__file__).resolve().parent.parent.parent
OUT      = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"


# ─── Same instrumented solver (to get ground-truth phase labels) ──────────────

def ground_truth_phase(question: str, examples: list) -> str:
    """Run the existing v4 solver and report which phase won."""
    from itertools import combinations as _comb
    q = question.strip(); n = len(q); mask = (1 << n) - 1
    pairs = [(int(e["input_value"], 2), int(e["output_value"], 2)) for e in examples]
    def _fmt(v): return format(int(v) & mask, f"0{n}b")
    xi = int(q, 2)
    _ops = [lambda x: x, lambda x: (~x) & mask, lambda x: 0, lambda x, m=mask: m]
    for _k in range(1, n):
        _ops.append(eval(f"lambda x,k={_k},m={mask}: (x<<k)&m"))
        _ops.append(eval(f"lambda x,k={_k}: x>>k"))
        _ops.append(eval(f"lambda x,k={_k},n={n},m={mask}: ((x<<k)|(x>>(n-k)))&m"))
        _ops.append(eval(f"lambda x,k={_k},n={n},m={mask}: ((x>>k)|(x<<(n-k)))&m"))
    _eq=[[op(x) for op in _ops] for x,_ in pairs]; _qv=[op(xi) for op in _ops]
    _ey=[y for _,y in pairs]; ne=len(pairs); no=len(_ops)
    def _p1():
        for i in range(no):
            if all(_eq[e][i]==_ey[e] for e in range(ne)): return _fmt(_qv[i])
        xm=pairs[0][0]^pairs[0][1]
        if all((x^xm)==y for x,y in pairs): return _fmt(xi^xm)
        for m in range(mask+1):
            if all((x&m)==y for x,y in pairs): return _fmt(xi&m)
            if all((x|m)==y for x,y in pairs): return _fmt(xi|m)
        return None
    def _p2():
        for i in range(no):
            for j in range(no):
                ai=[_eq[e][i] for e in range(ne)]; bi=[_eq[e][j] for e in range(ne)]
                if all(ai[e]^bi[e]==_ey[e] for e in range(ne)): return _fmt(_qv[i]^_qv[j])
                if all(ai[e]&bi[e]==_ey[e] for e in range(ne)): return _fmt(_qv[i]&_qv[j])
                if all(ai[e]|bi[e]==_ey[e] for e in range(ne)): return _fmt(_qv[i]|_qv[j])
        return None
    def _p3():
        for i in range(no):
            ai=[_eq[e][i] for e in range(ne)]; nai=[(~a)&mask for a in ai]
            aiq=_qv[i]; naiq=(~aiq)&mask
            for j in range(no):
                bi=[_eq[e][j] for e in range(ne)]; biq=_qv[j]
                ab_and=[ai[e]&bi[e] for e in range(ne)]; ab_or=[ai[e]|bi[e] for e in range(ne)]; ab_xor=[ai[e]^bi[e] for e in range(ne)]
                abq_and=aiq&biq; abq_or=aiq|biq; abq_xor=aiq^biq
                for k in range(no):
                    ci=[_eq[e][k] for e in range(ne)]; ciq=_qv[k]
                    if all((ai[e]&bi[e])|(nai[e]&ci[e])==_ey[e] for e in range(ne)): return _fmt((aiq&biq)|(naiq&ciq))
                    bc=[bi[e]&ci[e] for e in range(ne)]; ac=[ai[e]&ci[e] for e in range(ne)]
                    if all((ai[e]&bi[e])|bc[e]|ac[e]==_ey[e] for e in range(ne)): return _fmt((aiq&biq)|(biq&ciq)|(aiq&ciq))
                    for ab,abq in [(ab_and,abq_and),(ab_or,abq_or),(ab_xor,abq_xor)]:
                        if all(ab[e]^ci[e]==_ey[e] for e in range(ne)): return _fmt(abq^ciq)
                        if all(ab[e]&ci[e]==_ey[e] for e in range(ne)): return _fmt(abq&ciq)
                        if all(ab[e]|ci[e]==_ey[e] for e in range(ne)): return _fmt(abq|ciq)
                c_bits=[None]*n; ok=True
                for e in range(ne):
                    a_e=ai[e]; b_e=bi[e]; y_e=_ey[e]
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
                    if all((ai[e]&bi[e])|(nai[e]&c_const)==_ey[e] for e in range(ne)): return _fmt((aiq&biq)|(naiq&c_const))
        return None
    r=_p1();
    if r is not None: return "p1"
    r=_p2();
    if r is not None: return "p2"
    r=_p3();
    if r is not None: return "p3"
    return "p4"


# ─── Structural analysis ──────────────────────────────────────────────────────

def analyze_structure(examples: list, n: int) -> dict:
    """
    For each output bit ob, find the MINIMUM set of input bits that determines it,
    verified across ALL examples.

    Returns:
      {
        'single_pred': list[tuple|None],  # (ib, fn) if single-bit sufficient
        'two_pred':    list[tuple|None],  # (ib1, ib2, fn) if 2-bit sufficient
        'three_pred':  list[tuple|None],  # (ib1, ib2, ib3, fn) if 3-bit needed
        'all_single':  bool,
        'all_two':     bool,
        'two_uniform': bool,              # all 2-bit preds have same offsets
        'three_uniform': bool,
        'structure':   str,               # classification
      }
    """
    pairs_b = [
        ([int(c) for c in e["input_value"]], [int(c) for c in e["output_value"]])
        for e in examples
    ]
    inputs  = [p[0] for p in pairs_b]
    outputs = [p[1] for p in pairs_b]

    single_pred = [None] * n   # ob → (ib, fn) or None
    two_pred    = [None] * n   # ob → (ib1, ib2, fn) or None  (set even if single works)
    three_pred  = [None] * n   # ob → (ib1, ib2, ib3, fn) or None

    # ── Single-bit predictors ────────────────────────────────────────────
    for ob in range(n):
        targets = [out[ob] for out in outputs]
        for ib in range(n):
            for fn in range(4):  # fn over {const0, copy, NOT, const1}
                if all(((fn >> inp[ib]) & 1) == t for inp, t in zip(inputs, targets)):
                    single_pred[ob] = (ib, fn)
                    break
            if single_pred[ob]:
                break

    all_single = all(p is not None for p in single_pred)

    # ── Two-bit predictors (for bits that need them) ─────────────────────
    for ob in range(n):
        if single_pred[ob]:
            ib, fn = single_pred[ob]
            two_pred[ob] = (ib, ib, fn)  # degenerate: same bit twice
            continue
        targets = [out[ob] for out in outputs]
        found = None
        for ib1 in range(n):
            for ib2 in range(n):
                for fn in range(16):
                    if all(((fn >> (inp[ib1] * 2 + inp[ib2])) & 1) == t
                           for inp, t in zip(inputs, targets)):
                        found = (ib1, ib2, fn)
                        break
                if found:
                    break
            if found:
                break
        two_pred[ob] = found

    all_two = all(p is not None for p in two_pred)

    # ── Three-bit predictors (for bits that still need them) ─────────────
    from itertools import combinations
    for ob in range(n):
        if two_pred[ob]:
            ib1, ib2, fn = two_pred[ob]
            three_pred[ob] = (ib1, ib2, ib1, fn)  # degenerate
            continue
        targets = [out[ob] for out in outputs]
        found = None
        for ib1, ib2, ib3 in combinations(range(n), 3):
            rv = {}; conflict = False
            for inp, t in zip(inputs[:-1], targets[:-1]):
                key = inp[ib1] * 4 + inp[ib2] * 2 + inp[ib3]
                if key in rv:
                    if rv[key] != t: conflict = True; break
                else:
                    rv[key] = t
            if conflict:
                continue
            for fn in range(256):
                if all(((fn >> (inp[ib1]*4 + inp[ib2]*2 + inp[ib3])) & 1) == t
                       for inp, t in zip(inputs, targets)):
                    found = (ib1, ib2, ib3, fn)
                    break
            if found:
                break
        three_pred[ob] = found

    all_three = all(p is not None for p in three_pred)

    # ── Check offset UNIFORMITY for 2-bit preds ──────────────────────────
    two_uniform = False
    if all_two:
        offsets = [
            ((ib1 - ob) % n, (ib2 - ob) % n)
            for ob, (ib1, ib2, fn) in enumerate(two_pred)
        ]
        two_uniform = len(set(offsets)) == 1

    # ── Check offset UNIFORMITY for 3-bit preds ──────────────────────────
    three_uniform = False
    if all_three:
        offsets3 = [
            ((ib1 - ob) % n, (ib2 - ob) % n, (ib3 - ob) % n)
            for ob, (ib1, ib2, ib3, fn) in enumerate(three_pred)
        ]
        three_uniform = len(set(offsets3)) == 1

    # ── Classify structure ────────────────────────────────────────────────
    if all_single:
        # Check if the single predictors follow a uniform offset (→ rotation/shift)
        offsets_1 = [(ib - ob) % n for ob, (ib, fn) in enumerate(single_pred)]
        fns_1     = [fn for ib, fn in single_pred]
        if len(set(offsets_1)) == 1 and len(set(fns_1)) == 1:
            structure = "uniform-1bit-homogeneous"   # pure rotation/shift + same fn
        elif len(set(offsets_1)) == 1:
            structure = "uniform-1bit-offset"         # rotation + per-bit fn (XOR const)
        else:
            structure = "nonuniform-1bit"             # arbitrary bit permutation
    elif all_two:
        structure = "uniform-2bit" if two_uniform else "nonuniform-2bit"
    elif all_three:
        structure = "uniform-3bit" if three_uniform else "nonuniform-3bit"
    else:
        structure = "needs-4bit"

    return {
        "single_pred":   single_pred,
        "two_pred":      two_pred,
        "three_pred":    three_pred,
        "all_single":    all_single,
        "all_two":       all_two,
        "all_three":     all_three,
        "two_uniform":   two_uniform,
        "three_uniform": three_uniform,
        "structure":     structure,
    }


def compute_answer(q: str, analysis: dict) -> str:
    """Compute the answer directly from per-bit dependency rules."""
    n  = len(q)
    b  = [int(c) for c in q]

    if analysis["all_single"]:
        bits = []
        for ob in range(n):
            ib, fn = analysis["single_pred"][ob]
            bits.append(str((fn >> b[ib]) & 1))
        return "".join(bits)

    if analysis["all_two"]:
        bits = []
        for ob in range(n):
            ib1, ib2, fn = analysis["two_pred"][ob]
            bits.append(str((fn >> (b[ib1] * 2 + b[ib2])) & 1))
        return "".join(bits)

    if analysis["all_three"]:
        bits = []
        for ob in range(n):
            ib1, ib2, ib3, fn = analysis["three_pred"][ob]
            bits.append(str((fn >> (b[ib1] * 4 + b[ib2] * 2 + b[ib3])) & 1))
        return "".join(bits)

    return ""


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    records  = [json.loads(l) for l in OUT.open()]
    bit_recs = [r for r in records if r.get("category") == "bit_manipulation"]
    print(f"Analyzing {len(bit_recs)} problems...\n")

    struct_counts   = defaultdict(int)
    gt_phase_by_struct = defaultdict(lambda: defaultdict(int))
    correct_total   = 0
    total           = 0
    wrong_examples  = []

    for rec in bit_recs:
        pid       = rec["id"]
        prob_path = PROB_DIR / (pid + ".jsonl")
        try:
            prob = json.loads(prob_path.read_text())
        except FileNotFoundError:
            continue

        examples = prob["examples"]
        question = str(prob["question"])
        answer   = str(prob["answer"])
        n        = len(question.strip())

        # Ground-truth phase from v4 solver
        gt = ground_truth_phase(question, examples)

        # Structural analysis
        analysis  = analyze_structure(examples, n)
        structure = analysis["structure"]
        struct_counts[structure] += 1
        gt_phase_by_struct[structure][gt] += 1

        # Compute answer directly from structure
        predicted = compute_answer(question.strip(), analysis)
        correct   = (predicted == answer)
        if correct:
            correct_total += 1
        else:
            wrong_examples.append((pid, structure, gt, answer, predicted))
        total += 1

    # ── Results ──────────────────────────────────────────────────────────────
    print("=" * 70)
    print("STRUCTURE CLASSIFICATION  →  GROUND-TRUTH PHASE DISTRIBUTION")
    print("=" * 70)
    print(f"\n{'Structure':<30} {'Count':>6}  {'p1':>5} {'p2':>5} {'p3':>5} {'p4':>5}")
    print(f"  {'-'*28}  {'-'*5}  {'-'*4} {'-'*4} {'-'*4} {'-'*4}")
    for struct, cnt in sorted(struct_counts.items(), key=lambda x: -x[1]):
        phases = gt_phase_by_struct[struct]
        print(f"  {struct:<28}  {cnt:>5}"
              f"  {phases.get('p1',0):>4} {phases.get('p2',0):>4}"
              f"  {phases.get('p3',0):>4} {phases.get('p4',0):>4}")
    print()

    print("=" * 70)
    print(f"DIRECT ANSWER ACCURACY: {correct_total}/{total} = {100*correct_total/total:.1f}%")
    print("=" * 70)

    if wrong_examples:
        print(f"\nWrong answers ({len(wrong_examples)} cases):")
        for pid, structure, gt, answer, predicted in wrong_examples[:20]:
            print(f"  {pid}  structure={structure}  gt_phase={gt}  "
                  f"expected={answer}  got={predicted!r}")
        if len(wrong_examples) > 20:
            print(f"  ... and {len(wrong_examples)-20} more")

    # ── Logical routing explanation ───────────────────────────────────────────
    print("\n" + "=" * 70)
    print("LOGICAL ROUTING RULES (derived from structure analysis)")
    print("=" * 70)
    for struct, cnt in sorted(struct_counts.items(), key=lambda x: -x[1]):
        phases = gt_phase_by_struct[struct]
        dominant = max(phases, key=phases.get)
        pct = 100 * phases[dominant] / cnt
        print(f"\n  Structure: {struct!r}  ({cnt} problems)")
        print(f"    → Dominant old phase: {dominant} ({pct:.0f}% of this group)")
        if struct.startswith("uniform-1bit"):
            print(f"    → Logic: every output bit is determined by exactly one input bit,")
            print(f"             with the same rotation/shift offset for all bits.")
            print(f"             This is a global single-op (rotate, shift, NOT, XOR-const).")
        elif struct == "nonuniform-1bit":
            print(f"    → Logic: every output bit is determined by exactly one input bit,")
            print(f"             but different bits use different offsets (arbitrary bit permutation).")
        elif struct == "uniform-2bit":
            print(f"    → Logic: each output bit needs TWO input bits, and all bits use")
            print(f"             the SAME pair of relative offsets → global two-op combination.")
        elif struct == "nonuniform-2bit":
            print(f"    → Logic: each output bit needs two input bits, but each with")
            print(f"             DIFFERENT absolute positions → independent per-bit rules (Phase 4).")
        elif struct == "uniform-3bit":
            print(f"    → Logic: each output bit needs THREE input bits, same relative offsets")
            print(f"             → mux / majority / chained global ops (Phase 3).")
        elif struct == "nonuniform-3bit":
            print(f"    → Logic: each output bit needs three input bits with varying positions")
            print(f"             → extended per-bit truth table.")


if __name__ == "__main__":
    main()
