#!/usr/bin/env python3
"""
Instrument the bit_manipulation solver to record which phase wins per problem.
Then extract features from examples and build a decision tree classifier.
"""
from __future__ import annotations
import json, math
from pathlib import Path
from itertools import combinations

REPO     = Path(__file__).resolve().parent.parent.parent
OUT      = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"


# ─── Instrumented solver ──────────────────────────────────────────────────────

def solve_instrumented(question: str, examples: list) -> tuple[str, str]:
    """Returns (answer, phase_that_won). Phase: 'p1','p2','p3','p4','none'."""
    from itertools import combinations as _comb
    q = question.strip()
    n = len(q)
    mask = (1 << n) - 1
    pairs = [(int(e["input_value"], 2), int(e["output_value"], 2)) for e in examples]
    def _fmt(v): return format(int(v) & mask, f"0{n}b")
    xi = int(q, 2)

    _ops = [lambda x: x, lambda x: (~x) & mask, lambda x: 0, lambda x, m=mask: m]
    for _k in range(1, n):
        _ops.append(eval(f"lambda x,k={_k},m={mask}: (x<<k)&m"))
        _ops.append(eval(f"lambda x,k={_k}: x>>k"))
        _ops.append(eval(f"lambda x,k={_k},n={n},m={mask}: ((x<<k)|(x>>(n-k)))&m"))
        _ops.append(eval(f"lambda x,k={_k},n={n},m={mask}: ((x>>k)|(x<<(n-k)))&m"))

    _eq  = [[op(x) for op in _ops] for x, _ in pairs]
    _qv  = [op(xi) for op in _ops]
    _ey  = [y for _, y in pairs]
    ne = len(pairs); no = len(_ops)

    def _p1():
        for i in range(no):
            if all(_eq[e][i] == _ey[e] for e in range(ne)): return _fmt(_qv[i])
        xm = pairs[0][0] ^ pairs[0][1]
        if all((x ^ xm) == y for x, y in pairs): return _fmt(xi ^ xm)
        for m in range(mask + 1):
            if all((x & m) == y for x, y in pairs): return _fmt(xi & m)
            if all((x | m) == y for x, y in pairs): return _fmt(xi | m)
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
                ab_and=[ai[e]&bi[e] for e in range(ne)]
                ab_or =[ai[e]|bi[e] for e in range(ne)]
                ab_xor=[ai[e]^bi[e] for e in range(ne)]
                abq_and=aiq&biq; abq_or=aiq|biq; abq_xor=aiq^biq
                for k in range(no):
                    ci=[_eq[e][k] for e in range(ne)]; ciq=_qv[k]
                    if all((ai[e]&bi[e])|(nai[e]&ci[e])==_ey[e] for e in range(ne)):
                        return _fmt((aiq&biq)|(naiq&ciq))
                    bc=[bi[e]&ci[e] for e in range(ne)]; ac=[ai[e]&ci[e] for e in range(ne)]
                    if all((ai[e]&bi[e])|bc[e]|ac[e]==_ey[e] for e in range(ne)):
                        return _fmt((aiq&biq)|(biq&ciq)|(aiq&ciq))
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
                    if all((ai[e]&bi[e])|(nai[e]&c_const)==_ey[e] for e in range(ne)):
                        return _fmt((aiq&biq)|(naiq&c_const))
        return None

    def _p4():
        pairs_b=[([int(c) for c in e["input_value"]],[int(c) for c in e["output_value"]]) for e in examples]
        rules=[]
        for ob in range(n):
            targets=[out[ob] for _,out in pairs_b]; inputs=[inp for inp,_ in pairs_b]
            found=None
            varying=[i for i in range(n) if len(set(inp[i] for inp in inputs))>1]
            for fn in (12,10,5,3):
                for i in range(n):
                    for j in range(n):
                        if all(((fn>>(b[i]*2+b[j]))&1)==t for b,t in zip(inputs,targets)):
                            found=((i,j),fn); break
                    if found: break
                if found: break
            if not found:
                for i in (varying or range(n)):
                    for j in (varying or range(n)):
                        for fn in range(16):
                            if fn not in (0,15) and all(((fn>>(b[i]*2+b[j]))&1)==t for b,t in zip(inputs,targets)):
                                found=((i,j),fn); break
                        if found: break
                    if found: break
            if not found:
                for i in range(n):
                    for j in range(n):
                        for fn in range(16):
                            if all(((fn>>(b[i]*2+b[j]))&1)==t for b,t in zip(inputs,targets)):
                                found=((i,j),fn); break
                        if found: break
                    if found: break
            if not found:
                for i,j,k in _comb(range(n),3):
                    rv={}; conflict=False
                    for b,t in zip(inputs[:-1],targets[:-1]):
                        r=b[i]*4+b[j]*2+b[k]
                        if r in rv:
                            if rv[r]!=t: conflict=True; break
                        else: rv[r]=t
                    if conflict: continue
                    for fn in range(256):
                        if all(((fn>>(b[i]*4+b[j]*2+b[k]))&1)==t for b,t in zip(inputs,targets)):
                            found=((i,j,k),fn); break
                    if found: break
            if found: rules.append(found)
            else: return ""
        b=[int(c) for c in q]; out_bits=[]
        for pos,fn in rules:
            if len(pos)==2:
                i,j=pos; out_bits.append(str((fn>>(b[i]*2+b[j]))&1))
            else:
                i,j,k=pos; out_bits.append(str((fn>>(b[i]*4+b[j]*2+b[k]))&1))
        return "".join(out_bits)

    r=_p1()
    if r is not None: return r, "p1"
    r=_p2()
    if r is not None: return r, "p2"
    r=_p3()
    if r is not None: return r, "p3"
    return _p4(), "p4"


# ─── Feature extraction ───────────────────────────────────────────────────────

def extract_features(examples: list, n: int) -> dict:
    """Extract numerical features from examples that might predict which phase wins."""
    mask = (1 << n) - 1
    pairs = [(int(e["input_value"], 2), int(e["output_value"], 2)) for e in examples]
    ne = len(pairs)

    xors = [x ^ y for x, y in pairs]
    ands = [x & y for x, y in pairs]
    ors  = [x | y for x, y in pairs]

    # Is XOR constant across all examples?
    xor_constant = len(set(xors)) == 1
    xor_val = xors[0] if xor_constant else -1
    xor_popcount = bin(xor_val).count('1') if xor_constant else -1

    # Is y == NOT(x) for all?
    all_not = all(y == (~x & mask) for x, y in pairs)

    # Is y == x for all? (identity)
    all_identity = all(y == x for x, y in pairs)

    # Is y == 0 for all? constant zero
    all_zero = all(y == 0 for x, y in pairs)

    # Is y == mask for all? constant ones
    all_ones = all(y == mask for x, y in pairs)

    # Mean hamming distance between input and output
    hamming_dists = [bin(x ^ y).count('1') for x, y in pairs]
    mean_hamming = sum(hamming_dists) / ne
    const_hamming = len(set(hamming_dists)) == 1

    # Does y = x << k (left shift) for some constant k?
    is_lshift = False
    lshift_k = -1
    for k in range(1, n):
        if all(y == (x << k) & mask for x, y in pairs):
            is_lshift = True; lshift_k = k; break

    # Does y = x >> k for some k?
    is_rshift = False
    rshift_k = -1
    for k in range(1, n):
        if all(y == x >> k for x, y in pairs):
            is_rshift = True; rshift_k = k; break

    # Does y = rotate_left(x, k)?
    is_rotl = False
    rotl_k = -1
    for k in range(1, n):
        if all(y == ((x << k) | (x >> (n - k))) & mask for x, y in pairs):
            is_rotl = True; rotl_k = k; break

    # Does y = rotate_right(x, k)?
    is_rotr = False
    rotr_k = -1
    for k in range(1, n):
        if all(y == ((x >> k) | (x << (n - k))) & mask for x, y in pairs):
            is_rotr = True; rotr_k = k; break

    # Fraction of bits that are "stable" (same output bit for same position regardless of input)
    # For each output bit position ob, check if it's constant across all examples
    const_out_bits = 0
    for ob in range(n):
        vals = set((y >> ob) & 1 for _, y in pairs)
        if len(vals) == 1:
            const_out_bits += 1
    frac_const_out_bits = const_out_bits / n

    # For each output bit, check if it equals the same input bit position
    # (i.e. each output bit is a copy of some input bit — structural permutation)
    per_bit_copy = True
    per_bit_not  = True
    for ob in range(n):
        found_copy = False
        found_not  = False
        for ib in range(n):
            if all(((y >> ob) & 1) == ((x >> ib) & 1) for x, y in pairs):
                found_copy = True; break
        for ib in range(n):
            if all(((y >> ob) & 1) == (1 - ((x >> ib) & 1)) for x, y in pairs):
                found_not = True; break
        if not found_copy: per_bit_copy = False
        if not found_not:  per_bit_not  = False

    # Fraction of input bits that "vary" across examples (non-degenerate)
    varying_in_bits = sum(
        1 for ib in range(n)
        if len(set((x >> ib) & 1 for x, _ in pairs)) > 1
    ) / n

    varying_out_bits = sum(
        1 for ob in range(n)
        if len(set((y >> ob) & 1 for _, y in pairs)) > 1
    ) / n

    return {
        "n": n,
        "ne": ne,
        "xor_constant": int(xor_constant),
        "xor_popcount": xor_popcount if xor_constant else n // 2,
        "all_not": int(all_not),
        "all_identity": int(all_identity),
        "all_zero": int(all_zero),
        "all_ones": int(all_ones),
        "mean_hamming": mean_hamming,
        "const_hamming": int(const_hamming),
        "is_lshift": int(is_lshift),
        "is_rshift": int(is_rshift),
        "is_rotl": int(is_rotl),
        "is_rotr": int(is_rotr),
        "frac_const_out_bits": frac_const_out_bits,
        "per_bit_copy": int(per_bit_copy),
        "per_bit_not": int(per_bit_not),
        "varying_in_bits": varying_in_bits,
        "varying_out_bits": varying_out_bits,
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    records = [json.loads(l) for l in OUT.open()]
    bit_recs = [r for r in records if r.get("category") == "bit_manipulation"]

    print(f"Analyzing {len(bit_recs)} bit_manipulation problems...")

    rows = []
    phase_counts = {"p1": 0, "p2": 0, "p3": 0, "p4": 0, "none": 0}

    for rec in bit_recs:
        pid  = rec["id"]
        code = rec.get("python_solver", "")
        prob_path = PROB_DIR / (pid + ".jsonl")
        try:
            prob = json.loads(prob_path.read_text())
        except FileNotFoundError:
            continue

        examples = prob["examples"]
        question = str(prob["question"])
        n = len(question.strip())

        # Run instrumented solver
        try:
            result, phase = solve_instrumented(question, examples)
        except Exception as e:
            phase = "none"

        phase_counts[phase] = phase_counts.get(phase, 0) + 1

        feats = extract_features(examples, n)
        feats["phase"] = phase
        feats["id"] = pid
        rows.append(feats)

    # ── Phase distribution ───────────────────────────────────────────────────
    print("\nPhase distribution:")
    total = len(rows)
    for p in ["p1", "p2", "p3", "p4", "none"]:
        cnt = phase_counts.get(p, 0)
        print(f"  {p}: {cnt:>5}  ({100*cnt/total:.1f}%)")

    # ── Feature averages per phase ───────────────────────────────────────────
    feat_names = [k for k in rows[0] if k not in ("phase", "id")]
    print("\nFeature means by phase:")
    print(f"  {'Feature':<25}", end="")
    for p in ["p1", "p2", "p3", "p4"]:
        print(f"  {p:>8}", end="")
    print()
    print(f"  {'-'*25}", end="")
    for _ in ["p1","p2","p3","p4"]: print(f"  {'--------':>8}", end="")
    print()

    for feat in feat_names:
        print(f"  {feat:<25}", end="")
        for p in ["p1", "p2", "p3", "p4"]:
            phase_rows = [r[feat] for r in rows if r["phase"] == p]
            if phase_rows:
                mean = sum(phase_rows) / len(phase_rows)
                print(f"  {mean:>8.3f}", end="")
            else:
                print(f"  {'N/A':>8}", end="")
        print()

    # ── Decision tree ────────────────────────────────────────────────────────
    print("\nBuilding decision tree classifier...")
    try:
        from sklearn.tree import DecisionTreeClassifier, export_text
        import numpy as np

        X = np.array([[r[f] for f in feat_names] for r in rows])
        y = np.array([r["phase"] for r in rows])

        clf = DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=42)
        clf.fit(X, y)

        preds = clf.predict(X)
        acc = (preds == y).mean()
        print(f"  Training accuracy: {acc*100:.1f}%")

        print("\nDecision tree rules:")
        print(export_text(clf, feature_names=feat_names))

        # Feature importances
        print("Feature importances (top 10):")
        imps = sorted(zip(feat_names, clf.feature_importances_), key=lambda x: -x[1])
        for name, imp in imps[:10]:
            if imp > 0.001:
                print(f"  {name:<30} {imp:.4f}")

    except ImportError:
        print("  sklearn not available — skipping decision tree")
        print("  (pip install scikit-learn)")

    # ── Simple handcrafted rules ──────────────────────────────────────────────
    print("\nHandcrafted rule accuracy:")
    correct = 0
    phase_correct = {"p1": 0, "p2": 0, "p3": 0, "p4": 0}
    phase_total   = {"p1": 0, "p2": 0, "p3": 0, "p4": 0}

    for r in rows:
        true_phase = r["phase"]
        if true_phase == "none":
            continue

        # Simple decision rules based on feature means
        if (r["xor_constant"] or r["all_not"] or r["all_identity"] or
                r["all_zero"] or r["all_ones"] or r["is_lshift"] or
                r["is_rshift"] or r["is_rotl"] or r["is_rotr"]):
            pred = "p1"
        elif r["per_bit_copy"] or r["per_bit_not"]:
            pred = "p2"
        elif r["frac_const_out_bits"] > 0.3:
            pred = "p3"
        else:
            pred = "p4"

        phase_total[true_phase] = phase_total.get(true_phase, 0) + 1
        if pred == true_phase:
            correct += 1
            phase_correct[true_phase] = phase_correct.get(true_phase, 0) + 1

    valid = sum(phase_total.values())
    print(f"  Overall: {correct}/{valid} = {100*correct/valid:.1f}%")
    for p in ["p1","p2","p3","p4"]:
        t = phase_total[p]; c = phase_correct[p]
        print(f"    {p}: {c}/{t} = {100*c/t:.1f}%" if t else f"    {p}: 0/0")


if __name__ == "__main__":
    main()
