#!/usr/bin/env python3
"""
Round 2: richer structural features to distinguish p2 / p3 / p4.
Adds XOR-linearity, bit-to-bit correlation structure, shift pattern score, etc.
"""
from __future__ import annotations
import json, math, itertools
from pathlib import Path
from collections import defaultdict

REPO     = Path(__file__).resolve().parent.parent.parent
OUT      = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"


# ─── Same instrumented solver from analyze_bit_phases.py ─────────────────────
def solve_instrumented(question: str, examples: list) -> tuple[str, str]:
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
                        if all(((fn>>(b[i]*2+b[j]))&1)==t for b,t in zip(inputs,targets)): found=((i,j),fn); break
                    if found: break
                if found: break
            if not found:
                for i in (varying or range(n)):
                    for j in (varying or range(n)):
                        for fn in range(16):
                            if fn not in (0,15) and all(((fn>>(b[i]*2+b[j]))&1)==t for b,t in zip(inputs,targets)): found=((i,j),fn); break
                        if found: break
                    if found: break
            if not found:
                for i in range(n):
                    for j in range(n):
                        for fn in range(16):
                            if all(((fn>>(b[i]*2+b[j]))&1)==t for b,t in zip(inputs,targets)): found=((i,j),fn); break
                        if found: break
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
    if r is not None: return r,"p1"
    r=_p2()
    if r is not None: return r,"p2"
    r=_p3()
    if r is not None: return r,"p3"
    return _p4(),"p4"


# ─── Rich feature extraction ──────────────────────────────────────────────────

def extract_features(examples: list, n: int) -> dict:
    mask  = (1 << n) - 1
    pairs = [(int(e["input_value"], 2), int(e["output_value"], 2)) for e in examples]
    ne    = len(pairs)

    # ── Basic ──────────────────────────────────────────────────────────────
    xors = [x ^ y for x, y in pairs]
    xor_constant = int(len(set(xors)) == 1)

    # ── XOR-linearity ──────────────────────────────────────────────────────
    # For a linear map: f(x1 XOR x2) = f(x1) XOR f(x2)
    # Build dict: dx -> dy for all pairs of examples
    dx_to_dy: dict[int, set] = defaultdict(set)
    for i in range(ne):
        for j in range(i + 1, ne):
            dx = pairs[i][0] ^ pairs[j][0]
            dy = pairs[i][1] ^ pairs[j][1]
            dx_to_dy[dx].add(dy)
    # Consistent if every dx maps to exactly one dy
    xor_linear = int(all(len(v) == 1 for v in dx_to_dy.values()))

    # ── Bit correlation matrix: for each (ib, ob) correlation ─────────────
    # How well does input bit ib predict output bit ob?
    # Use point-biserial style: fraction of examples where they match (or complement)
    bit_corr = []
    for ob in range(n):
        out_bits = [(y >> ob) & 1 for _, y in pairs]
        best_corr = 0.0
        for ib in range(n):
            in_bits = [(x >> ib) & 1 for x, _ in pairs]
            same    = sum(a == b for a, b in zip(in_bits, out_bits)) / ne
            corr    = max(same, 1 - same)   # 1.0 = perfect copy or perfect NOT
            if corr > best_corr:
                best_corr = corr
        bit_corr.append(best_corr)

    # Mean and min best-correlation per output bit
    mean_best_corr = sum(bit_corr) / n
    min_best_corr  = min(bit_corr)
    # Fraction of output bits with near-perfect single-bit predictor
    frac_perfect_corr = sum(1 for c in bit_corr if c >= 1.0) / n

    # ── Shift-pattern score ────────────────────────────────────────────────
    # For each rotation amount k, what fraction of (ob, examples) is consistent
    # with output_bit[ob] = input_bit[(ob+k) % n]?
    best_shift_score = 0.0
    for k in range(n):
        total = n * ne
        match = sum(
            1
            for ob in range(n)
            for (x, y) in pairs
            if ((y >> ob) & 1) == ((x >> ((ob + k) % n)) & 1)
        )
        score = match / total
        best_shift_score = max(best_shift_score, score, 1 - score)

    # ── Output-bit uniformity ──────────────────────────────────────────────
    # In a global op (p1/p2), adjacent output bits follow the same rule → high
    # In p4 each bit has own independent rule → low uniformity
    # Measure: for each pair of output bits (ob1, ob2), do they have the same
    # single-bit predictor index (ib)?
    best_ib_per_ob = []
    for ob in range(n):
        out_bits = [(y >> ob) & 1 for _, y in pairs]
        best_ib = -1; best_c = 0
        for ib in range(n):
            in_bits = [(x >> ib) & 1 for x, _ in pairs]
            same = sum(a == b for a, b in zip(in_bits, out_bits)) / ne
            c = max(same, 1 - same)
            if c > best_c:
                best_c = c; best_ib = ib
        best_ib_per_ob.append(best_ib)

    # Fraction of output-bit pairs sharing the same best input-bit predictor
    if n > 1:
        total_pairs = n * (n - 1) / 2
        same_pred_pairs = sum(
            1 for i in range(n) for j in range(i + 1, n)
            if best_ib_per_ob[i] == best_ib_per_ob[j]
        )
        frac_same_predictor = same_pred_pairs / total_pairs
    else:
        frac_same_predictor = 1.0

    # Check if best_ib follows a consistent offset pattern: best_ib[ob] = (ob + k) % n
    shift_predictor_scores = []
    for k in range(n):
        matches = sum(1 for ob in range(n) if best_ib_per_ob[ob] == (ob + k) % n)
        shift_predictor_scores.append(matches / n)
    max_shift_predictor = max(shift_predictor_scores)

    # ── Entropy of output XOR patterns ────────────────────────────────────
    # In linear functions the XOR difference table has a very regular structure
    dx_vals = list(dx_to_dy.keys())
    dy_vals = [next(iter(v)) for v in dx_to_dy.values() if len(v) == 1]
    # Popcount distribution of dy values
    if dy_vals:
        dy_popcounts = [bin(d).count('1') for d in dy_vals]
        mean_dy_pop  = sum(dy_popcounts) / len(dy_popcounts)
        # How concentrated? Entropy-like: 1.0 = all same popcount, 0 = spread
        from collections import Counter
        counts = Counter(dy_popcounts)
        total  = len(dy_popcounts)
        dy_pop_entropy = -sum((c/total)*math.log2(c/total) for c in counts.values())
    else:
        mean_dy_pop = n / 2; dy_pop_entropy = math.log2(n + 1)

    # ── Constant bits in output ────────────────────────────────────────────
    const_out_bits = sum(
        1 for ob in range(n)
        if len(set((y >> ob) & 1 for _, y in pairs)) == 1
    )
    frac_const_out = const_out_bits / n

    return {
        "n": n,
        "ne": ne,
        # XOR structure
        "xor_constant":         xor_constant,
        "xor_linear":           xor_linear,
        # Bit correlation
        "mean_best_corr":       mean_best_corr,
        "min_best_corr":        min_best_corr,
        "frac_perfect_corr":    frac_perfect_corr,
        # Shift structure
        "best_shift_score":     best_shift_score,
        "max_shift_predictor":  max_shift_predictor,
        # Output uniformity
        "frac_same_predictor":  frac_same_predictor,
        # Entropy
        "mean_dy_pop":          mean_dy_pop,
        "dy_pop_entropy":       dy_pop_entropy,
        # Misc
        "frac_const_out":       frac_const_out,
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    records  = [json.loads(l) for l in OUT.open()]
    bit_recs = [r for r in records if r.get("category") == "bit_manipulation"]
    print(f"Analyzing {len(bit_recs)} problems with rich features...")

    rows = []
    for rec in bit_recs:
        pid      = rec["id"]
        prob_path = PROB_DIR / (pid + ".jsonl")
        try: prob = json.loads(prob_path.read_text())
        except FileNotFoundError: continue
        examples = prob["examples"]; question = str(prob["question"]); n = len(question.strip())
        try: _, phase = solve_instrumented(question, examples)
        except: phase = "none"
        feats = extract_features(examples, n)
        feats["phase"] = phase; feats["id"] = pid
        rows.append(feats)

    feat_names = [k for k in rows[0] if k not in ("phase", "id")]

    # ── Feature means per phase ───────────────────────────────────────────
    phases = ["p1", "p2", "p3", "p4"]
    print(f"\n{'Feature':<26}", end="")
    for p in phases: print(f"  {p:>9}", end="")
    print()
    print(f"  {'-'*24}", end="")
    for _ in phases: print(f"  {'---------':>9}", end="")
    print()
    for feat in feat_names:
        print(f"  {feat:<24}", end="")
        for p in phases:
            vals = [r[feat] for r in rows if r["phase"] == p]
            print(f"  {sum(vals)/len(vals):>9.3f}" if vals else f"  {'N/A':>9}", end="")
        print()

    # ── Decision tree ─────────────────────────────────────────────────────
    try:
        from sklearn.tree import DecisionTreeClassifier, export_text
        import numpy as np

        X = np.array([[r[f] for f in feat_names] for r in rows])
        y = np.array([r["phase"] for r in rows])

        clf = DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, random_state=42)
        clf.fit(X, y)
        preds = clf.predict(X)
        acc   = (preds == y).mean()
        print(f"\nDecision tree training accuracy: {acc*100:.1f}%")

        # Per-class accuracy
        for p in phases:
            mask_p = y == p
            if mask_p.sum():
                pa = (preds[mask_p] == p).mean()
                print(f"  {p} recall: {pa*100:.1f}%  ({mask_p.sum()} samples)")

        print("\nDecision tree rules:")
        print(export_text(clf, feature_names=feat_names))

        print("Feature importances:")
        imps = sorted(zip(feat_names, clf.feature_importances_), key=lambda x: -x[1])
        for name, imp in imps:
            if imp > 0.005:
                bar = "█" * int(imp * 60)
                print(f"  {name:<30} {imp:.4f}  {bar}")

    except ImportError:
        print("\nsklearn not available")

    # ── Handcrafted rules based on findings ───────────────────────────────
    print("\nHandcrafted rule-based classifier:")
    correct = 0; total = 0
    pred_dist = defaultdict(int)
    true_dist = defaultdict(int)
    confusion  = defaultdict(lambda: defaultdict(int))

    for r in rows:
        true_phase = r["phase"]
        if true_phase == "none": continue

        # Rule: p1 = shift/rotate/XOR-constant structure
        if r["best_shift_score"] >= 0.95 or r["xor_constant"]:
            pred = "p1"
        # p4 = low correlation, low uniformity, NOT XOR-linear
        elif r["mean_best_corr"] < 0.82 and r["frac_same_predictor"] < 0.3:
            pred = "p4"
        # p2 = XOR-linear, high correlation, uniform predictor
        elif r["xor_linear"] and r["mean_best_corr"] >= 0.88:
            pred = "p2"
        # p3 = everything else (mux/majority breaks XOR-linearity but has structure)
        else:
            pred = "p3"

        confusion[true_phase][pred] += 1
        true_dist[true_phase]  += 1
        pred_dist[pred]        += 1
        if pred == true_phase:
            correct += 1
        total += 1

    print(f"  Overall accuracy: {correct}/{total} = {100*correct/total:.1f}%")
    print(f"\n  Confusion matrix (rows=true, cols=predicted):")
    print(f"  {'':6}", end="")
    for p in phases: print(f"  {p:>6}", end="")
    print()
    for tp in phases:
        print(f"  {tp:6}", end="")
        for pp in phases:
            print(f"  {confusion[tp][pp]:>6}", end="")
        recall = confusion[tp][tp] / true_dist[tp] if true_dist[tp] else 0
        print(f"  ({recall*100:.0f}% recall)")

    print(f"\n  True distribution:      ", {p: true_dist[p] for p in phases})
    print(f"  Predicted distribution: ", {p: pred_dist[p] for p in phases})


if __name__ == "__main__":
    main()
