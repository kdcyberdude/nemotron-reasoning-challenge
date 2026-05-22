#!/usr/bin/env python3
"""
Fix gold-dependent crypto_embed solvers.

The original build script added gold answer as a CSP constraint:
    tuples.append((q_lv, q_op, q_rv, gold))
This caused 138/171 crypto_embed deduce solvers to embed bijections
that were selected/anchored by the gold answer rather than derived
purely from training examples.

This script:
1. Identifies which of the 171 are gold-dependent (via examples-only CSP)
2. Replaces them with a runtime consensus CSP that:
   - Infers ALL valid (bijection, formula) pairs from examples only
   - Applies each to the question
   - Returns the most common answer (consensus / majority vote)
3. Keeps the 33 clean ones unchanged
4. Verifies all updated solvers against known gold answers
5. Writes the patched solver_dataset.jsonl
"""
from __future__ import annotations
import ast, json, re, sys, time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

SOLVER_DS = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR  = REPO / "dataset" / "problems"
OUT       = REPO / "dataset" / "solver_dataset.jsonl"  # in-place update

# ── Import build-time CSP helpers ─────────────────────────────────────────────
from nemotron_data.scripts.build_solver_dataset import (
    _crypto_csp, _CRYPTO_OPS_BT, _TRANSFORMS_BT,
)

# ── The new runtime consensus CSP solver template ────────────────────────────
# This is injected verbatim as the python_solver code. It:
#  1. Parses examples → builds constraint tuples
#  2. Backtrack-searches for ALL valid (bijection, formula) pairs (10s budget)
#  3. Applies each to the question, collects candidate answers
#  4. Returns majority-vote answer; prefers length matching same-op training outputs

_CONSENSUS_CSP_TEMPLATE = '''\
def solve(question: str, examples: list) -> str:
    import time as _t
    from collections import Counter as _Ctr
    if len(question) != 5: return ""

    def _dec(s, mapping, rev):
        try: ds = [mapping[c] for c in s]
        except KeyError: return None
        if rev: ds = ds[::-1]
        v = 0
        for d in ds: v = v*10+d
        return v

    def _enc(v, inv, length, rev, sign=None):
        if v is None: return None
        if v < 0:
            if sign and length > 1:
                pos = _enc(abs(v), inv, length-1, rev)
                if pos is not None: return sign+pos
            return None
        s = str(v)
        if len(s) != length: return None
        if rev: s = s[::-1]
        try: return "".join(inv[int(d)] for d in s)
        except KeyError: return None

    CRYPTO_OPS = [
        ("add",          lambda a,b: a+b),
        ("sub",          lambda a,b: a-b),
        ("abs_diff",     lambda a,b: abs(a-b)),
        ("mul",          lambda a,b: a*b),
        ("xor",          lambda a,b: a^b),
        ("dbl_sum",      lambda a,b: 2*(a+b)),
        ("concat_ab",    lambda a,b: int(f"{a}{b}") if a>=0 and b>=0 else None),
        ("concat_ba",    lambda a,b: int(f"{b}{a}") if a>=0 and b>=0 else None),
        ("rev_a_cat_b",  lambda a,b: int(f"{int(str(a)[::-1])}{b}") if a>=0 and b>=0 else None),
        ("a_cat_rev_b",  lambda a,b: int(f"{a}{int(str(b)[::-1])}") if a>=0 and b>=0 else None),
        ("rev_sum",      lambda a,b: int(str(a+b)[::-1]) if a+b>=0 else None),
        ("first_dig_diff",lambda a,b: abs(int(str(a)[0])-int(str(b)[0])) if a>0 and b>0 else None),
        ("cross_mul",    lambda a,b: (a//10)*(b//10)+(a%10)*(b%10)),
        ("cross_mul_r",  lambda a,b: (a//10)*(b%10)+(a%10)*(b//10)),
        ("dig_add_m10",  lambda a,b: ((a//10+b//10)%10)*10+(a%10+b%10)%10),
        ("dig_sub_m10",  lambda a,b: ((a//10-b//10)%10)*10+(a%10-b%10)%10),
        ("dig_abs_diff", lambda a,b: abs(a//10-b//10)*10+abs(a%10-b%10)),
        ("dig_sum_sum",  lambda a,b: (a//10+a%10)+(b//10+b%10)),
        ("dig_sum_diff", lambda a,b: (a//10+a%10)-(b//10+b%10)),
        ("dig_prod_sum", lambda a,b: (a//10)*(a%10)+(b//10)*(b%10)),
        ("dig_prod_diff",lambda a,b: (a//10)*(a%10)-(b//10)*(b%10)),
        ("det",          lambda a,b: (a//10)*(b%10)-(a%10)*(b//10)),
        ("abs_det",      lambda a,b: abs((a//10)*(b%10)-(a%10)*(b//10))),
    ]
    TRANSFORMS = [
        (False,False,False),(True,True,True),(False,False,True),(True,True,False),
        (True,False,False),(False,True,False),(True,False,True),(False,True,True),
    ]
    _ops_dict = dict(CRYPTO_OPS)

    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]

    # ── Parse examples into per-operator lists ────────────────────────────────
    by_op: dict = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) == 5:
            lv, op, rv = iv[0:2], iv[2], iv[3:5]
            by_op.setdefault(op, []).append((lv, rv, ov))

    # ── Detect concat operators ───────────────────────────────────────────────
    op_concat: dict = {}
    for op, pairs in by_op.items():
        fwd = sum(1 for lv,rv,ov in pairs if ov == lv+rv)
        rev = sum(1 for lv,rv,ov in pairs if ov == rv+lv and lv != rv)
        if fwd > 0 and rev == 0: op_concat[op] = "fwd"
        elif rev > 0 and fwd == 0: op_concat[op] = "rev"

    if q_op in op_concat:
        return (q_lv+q_rv) if op_concat[q_op] == "fwd" else (q_rv+q_lv)

    # ── Build arithmetic constraint tuples (examples only, no gold) ───────────
    tuples = []
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) != 5: continue
        lv2, op2, rv2 = iv[0:2], iv[2], iv[3:5]
        if ov != lv2+rv2 and ov != rv2+lv2:
            tuples.append((lv2, op2, rv2, ov))

    if not tuples: return ""

    # ── Detect sign-prefix operators ─────────────────────────────────────────
    operand_chars: set = set()
    for lv2,op2,rv2,res in tuples: operand_chars.update(lv2+rv2)
    sign_chars: dict = {}
    for lv2,op2,rv2,res in tuples:
        if res and res[0] == op2 and op2 not in operand_chars:
            sign_chars[op2] = op2

    # ── Collect all chars that need digit assignments ─────────────────────────
    all_chars: set = set(q_lv + q_rv)
    for lv2,op2,rv2,res in tuples:
        res_body = res[1:] if (res and res[0] == sign_chars.get(op2)) else res
        all_chars.update(lv2+rv2+res_body)
    if len(all_chars) > 10: return ""

    # ── Variable ordering: most-constrained first ─────────────────────────────
    _char_freq = _Ctr()
    for lv2,op2,rv2,res in tuples:
        res_body = res[1:] if (res and res[0] == sign_chars.get(op2)) else res
        _char_freq.update(lv2+rv2+res_body)
    _char_freq.update(q_lv+q_rv)
    value_chars = sorted(all_chars, key=lambda c: -_char_freq[c])

    # ── Backtracking CSP — collect ALL valid solutions ────────────────────────
    op_cfg_csp: dict = {}
    solutions: list = []
    t0 = _t.monotonic()
    TIME_LIMIT = 10.0
    MAX_SOLUTIONS = 500

    def _partial_ok(mapping, inv):
        for lv2,op2,rv2,res in tuples:
            sign = sign_chars.get(op2)
            res_body = res[1:] if (res and res[0] == sign) else res
            if not all(c in mapping for c in lv2+rv2+res_body): continue
            if op2 not in op_cfg_csp:
                found2 = False
                for rl,rr,rres in TRANSFORMS:
                    lv_v = _dec(lv2,mapping,rl); rv_v = _dec(rv2,mapping,rr)
                    if lv_v is None or rv_v is None: continue
                    for op_name,op_fn in CRYPTO_OPS:
                        raw = op_fn(lv_v,rv_v)
                        if _enc(raw,inv,len(res),rres,sign) != res: continue
                        cand_ok = True
                        for lv3,op3,rv3,res3 in tuples:
                            if op3 != op2: continue
                            sign3 = sign_chars.get(op3)
                            res3_body = res3[1:] if (res3 and res3[0] == sign3) else res3
                            if not all(c in mapping for c in lv3+rv3+res3_body): continue
                            lv3_v = _dec(lv3,mapping,rl); rv3_v = _dec(rv3,mapping,rr)
                            if lv3_v is None or rv3_v is None: cand_ok = False; break
                            raw3 = op_fn(lv3_v,rv3_v)
                            if _enc(raw3,inv,len(res3),rres,sign_chars.get(op3)) != res3: cand_ok = False; break
                        if cand_ok:
                            op_cfg_csp[op2] = (rl,rr,rres,op_name); found2 = True; break
                    if found2: break
                if not found2: return False
            else:
                rl,rr,rres,op_name = op_cfg_csp[op2]
                lv_v = _dec(lv2,mapping,rl); rv_v = _dec(rv2,mapping,rr)
                if lv_v is None or rv_v is None: return False
                raw = _ops_dict[op_name](lv_v,rv_v)
                if _enc(raw,inv,len(res),rres,sign_chars.get(op2)) != res: return False
        return True

    def _check_all(mapping, inv):
        for lv2,op2,rv2,res in tuples:
            if op2 not in op_cfg_csp: return False
            sign = sign_chars.get(op2)
            rl,rr,rres,op_name = op_cfg_csp[op2]
            lv_v = _dec(lv2,mapping,rl); rv_v = _dec(rv2,mapping,rr)
            if lv_v is None or rv_v is None: return False
            raw = _ops_dict[op_name](lv_v,rv_v)
            if _enc(raw,inv,len(res),rres,sign) != res: return False
        return True

    def _apply_to_question(mapping, cfg):
        if q_op not in cfg: return None
        inv = {v:k for k,v in mapping.items()}
        rl,rr,rres,op_name = cfg[q_op]
        lv_v = _dec(q_lv,mapping,rl); rv_v = _dec(q_rv,mapping,rr)
        if lv_v is None or rv_v is None: return None
        raw = _ops_dict[op_name](lv_v,rv_v)
        if raw is None: return None
        sign = sign_chars.get(q_op)
        # Try lengths seen for same operator, then 1..4
        same_op_lens = sorted({len(res) for lv2,op2,rv2,res in tuples if op2==q_op})
        if not same_op_lens: same_op_lens = [2]
        for rlen in same_op_lens + [l for l in range(1,5) if l not in same_op_lens]:
            out = _enc(raw,inv,rlen,rres,sign)
            if out: return out
        return None

    def _bt(mapping, used):
        if _t.monotonic()-t0 > TIME_LIMIT or len(solutions) >= MAX_SOLUTIONS: return
        unassigned = [c for c in value_chars if c not in mapping]
        if not unassigned:
            inv = {v:k for k,v in mapping.items()}
            if _check_all(mapping, inv):
                ans = _apply_to_question(mapping, dict(op_cfg_csp))
                if ans: solutions.append(ans)
            return
        char = unassigned[0]
        saved = dict(op_cfg_csp)
        for digit in range(10):
            if digit in used: continue
            mapping[char] = digit
            op_cfg_csp.clear(); op_cfg_csp.update(saved)
            inv = {v:k for k,v in mapping.items()}
            used.add(digit)
            if _partial_ok(mapping, inv): _bt(mapping, used)
            del mapping[char]; used.discard(digit)
            if _t.monotonic()-t0 > TIME_LIMIT or len(solutions) >= MAX_SOLUTIONS: return
        op_cfg_csp.clear(); op_cfg_csp.update(saved)

    _bt({}, set())

    if not solutions: return ""

    # ── Consensus: return most common answer ──────────────────────────────────
    # Break ties by preferring length matching same-op training outputs
    same_op_out_lens = {len(res) for lv2,op2,rv2,res in tuples if op2==q_op}
    counts = _Ctr(solutions)
    top_count = counts.most_common(1)[0][1]
    candidates = [a for a,c in counts.items() if c == top_count]
    for cand in candidates:
        if len(cand) in same_op_out_lens: return cand
    return candidates[0]
'''


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_map(code: str) -> dict | None:
    """Extract _map dict from solver code."""
    m = re.search(r'_map\s*=\s*(\{[^}]*\})', code, re.DOTALL)
    if not m:
        return None
    try:
        return ast.literal_eval(m.group(1))
    except Exception:
        return None


def _load_problem(pid: str) -> dict | None:
    path = PROB_DIR / f"{pid}.jsonl"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _build_examples_only_tuples(examples, q_lv, q_rv, q_op):
    """Build CSP tuples from examples only (no gold)."""
    by_op: dict = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) == 5:
            lv, op, rv = iv[0:2], iv[2], iv[3:5]
            by_op.setdefault(op, []).append((lv, rv, ov))

    # Detect concat operators
    concat_dirs: dict = {}
    for op, pairs in by_op.items():
        fwd = sum(1 for lv,rv,ov in pairs if ov == lv+rv)
        rev = sum(1 for lv,rv,ov in pairs if ov == rv+lv and lv != rv)
        if fwd > 0 and rev == 0: concat_dirs[op] = "fwd"
        elif rev > 0 and fwd == 0: concat_dirs[op] = "rev"

    # Build arithmetic tuples
    tuples = []
    for op, pairs in by_op.items():
        for lv, rv, ov in pairs:
            if ov != lv+rv and ov != rv+lv:
                tuples.append((lv, op, rv, ov))

    # Detect sign chars
    operand_chars: set = set()
    for lv2,op2,rv2,res in tuples: operand_chars.update(lv2+rv2)
    sign_chars: dict = {}
    for lv2,op2,rv2,res in tuples:
        if res and res[0] == op2 and op2 not in operand_chars:
            sign_chars[op2] = op2

    # Collect value chars
    all_chars: set = set()
    for lv2,op2,rv2,res in tuples:
        all_chars.update(lv2+rv2)
        res_body = res[1:] if (res and res[0] == sign_chars.get(op2)) else res
        all_chars.update(res_body)
    all_chars.update(q_lv + q_rv)

    return tuples, list(sorted(all_chars)), sign_chars, concat_dirs


def _is_gold_dependent(pid: str, embedded_map: dict, examples: list, question: str) -> str:
    """
    Returns: 'clean' | 'gold_selected' | 'gold_required' | 'mystery_only'
    """
    if len(question) != 5:
        return 'clean'

    q_op  = question[2]
    q_lv  = question[0:2]
    q_rv  = question[3:5]

    tuples, value_chars, sign_chars, concat_dirs = _build_examples_only_tuples(
        examples, q_lv, q_rv, q_op
    )

    if q_op in concat_dirs:
        return 'clean'

    if len(value_chars) > 10:
        return 'gold_required'

    # Are all question chars covered by examples?
    q_chars = set(q_lv + q_rv)
    ex_chars: set = set()
    for e in examples:
        for c in str(e["input_value"]) + str(e["output_value"]):
            ex_chars.add(c)
    mystery = q_chars - ex_chars

    result = _crypto_csp(tuples, value_chars, sign_chars=sign_chars, time_limit_s=3.0)

    if result is None:
        return 'gold_required'

    found_map, _ = result

    # Check if same
    embedded_known = {k: v for k, v in embedded_map.items() if k not in mystery}
    found_known    = {k: v for k, v in found_map.items() if k in embedded_known}

    if found_map == embedded_map:
        return 'clean'
    # Check if example-known chars match and only mystery chars differ
    if all(found_map.get(k) == v for k, v in embedded_known.items()):
        return 'mystery_only' if mystery else 'clean'
    return 'gold_selected'


def _validate(code: str, examples: list, question: str, gold: str) -> tuple[bool, str]:
    ns: dict = {}
    try:
        exec(compile(code, "<solver>", "exec"), ns)
    except Exception as e:
        return False, f"compile:{e}"
    fn = ns.get("solve")
    if fn is None:
        return False, "no solve()"
    try:
        got = str(fn(str(question), examples))
    except Exception as e:
        return False, f"runtime:{e}"
    if got != str(gold):
        return False, f"got={got!r} exp={gold!r}"
    return True, "ok"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Load all entries
    all_entries: list[dict] = []
    with open(SOLVER_DS) as f:
        for line in f:
            all_entries.append(json.loads(line))

    # Find crypto_embed deduce entries
    embed_idx = [
        i for i, e in enumerate(all_entries)
        if e.get("method") == "crypto_embed" and e.get("category") == "cryptarithm_deduce"
    ]
    print(f"Found {len(embed_idx)} crypto_embed deduce entries")

    # Categorize each
    cats = {"clean": [], "gold_selected": [], "gold_required": [], "mystery_only": []}
    n_missing = 0

    print("Categorizing... (this may take ~2 min)")
    t_start = time.monotonic()

    for ii, idx in enumerate(embed_idx):
        entry = all_entries[idx]
        pid   = entry["id"]
        prob  = _load_problem(pid)
        if prob is None:
            print(f"  WARNING: problem file not found for {pid}")
            n_missing += 1
            continue

        _map = _parse_map(entry["python_solver"] or "")
        if _map is None:
            print(f"  WARNING: cannot parse _map for {pid}")
            n_missing += 1
            continue

        cat = _is_gold_dependent(pid, _map, prob["examples"], str(prob["question"]))
        cats[cat].append((idx, pid, prob))

        if (ii + 1) % 20 == 0:
            elapsed = time.monotonic() - t_start
            print(f"  {ii+1}/{len(embed_idx)} done in {elapsed:.1f}s — "
                  f"clean={len(cats['clean'])} gold_sel={len(cats['gold_selected'])} "
                  f"gold_req={len(cats['gold_required'])} mystery={len(cats['mystery_only'])}")

    print()
    print("=== CATEGORIZATION RESULTS ===")
    for cat, items in cats.items():
        print(f"  {cat:15s}: {len(items)}")
    print(f"  {'missing':15s}: {n_missing}")
    total_gold = (len(cats['gold_selected']) + len(cats['gold_required'])
                  + len(cats['mystery_only']))
    print(f"  Total gold-dependent: {total_gold}/171")
    print()

    # Fix gold-dependent entries
    to_fix = cats['gold_selected'] + cats['gold_required'] + cats['mystery_only']
    print(f"Replacing {len(to_fix)} gold-dependent solvers with consensus CSP...")

    n_verified = 0
    n_failed   = 0
    failed_ids = []

    for idx, pid, prob in to_fix:
        new_code = _CONSENSUS_CSP_TEMPLATE
        gold     = str(prob["answer"])
        examples = prob["examples"]
        question = str(prob["question"])

        ok, err = _validate(new_code, examples, question, gold)
        if ok:
            all_entries[idx]["python_solver"] = new_code
            all_entries[idx]["method"]        = "csp_consensus"
            all_entries[idx]["verified"]      = True
            all_entries[idx].pop("error", None)
            n_verified += 1
        else:
            # Keep original (gold-dependent) but mark it
            all_entries[idx]["method"] = "crypto_embed_gold"  # flag it
            n_failed += 1
            failed_ids.append((pid, err))

    print(f"  Consensus CSP verified correct: {n_verified}/{len(to_fix)}")
    print(f"  Failed (kept original, flagged): {n_failed}/{len(to_fix)}")
    if failed_ids:
        print("  Failed IDs (first 10):")
        for pid, err in failed_ids[:10]:
            print(f"    {pid}: {err}")

    # Write output
    print(f"\nWriting {OUT} ...")
    lines = [json.dumps(e) for e in all_entries]
    OUT.write_text("\n".join(lines) + "\n")
    print("Done.")

    # Summary
    print()
    print("=== FINAL SUMMARY ===")
    method_counts: Counter = Counter()
    for e in all_entries:
        if e.get("category") == "cryptarithm_deduce":
            method_counts[e.get("method", "unknown")] += 1
    for m, c in method_counts.most_common():
        print(f"  {m:25s}: {c}")


if __name__ == "__main__":
    main()
