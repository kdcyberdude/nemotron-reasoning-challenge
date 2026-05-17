"""
V15 — digit-pair rules + fixed CSP + per-op decomposition.

Key improvements over v14:
1. New rule family: "digit-pair" rules where each output digit is computed
   independently from (L0, L1, R0, R1) — e.g., ((L0+R0)%10, L0+L1, |L1-R1|)
2. Fixed CSP bug: properly handles repeated symbols (s0==s3 or s1==s4 in input)
3. Per-op CSP decomposition: run per-op CSP independently, then do joint verification
   This avoids the combinatorial explosion of joint search over multiple ops

Architecture:
- Phase 1: Per-op CSP (each op independently, finds valid rules+partial bijections)
- Phase 2: Joint compatibility verification (can per-op solutions be merged?)
- Phase 3: Fallback joint CSP using per-op solution candidates
"""
from __future__ import annotations
import argparse, itertools, json, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from solver_v14 import RULES as V14_RULES


# ---- Fixed CSP implementation (handles repeated input symbols) -------------

def csp_check_fixed(examples, op_rules, deadline):
    """
    Fixed version of csp_check that correctly handles repeated symbols.
    e.g., if s0 == s3 in an example (same input digit for both operands at pos 0),
    the original csp_check would skip that branch incorrectly.
    """
    mapping = {}
    used = set()
    found = [None]

    def get_vals(sym):
        if sym in mapping:
            return [mapping[sym]]
        return [d for d in range(10) if d not in used]

    def try_assign(sym, d):
        """Returns 'new', 'existing', or None (conflict)."""
        if sym in mapping:
            return 'existing' if mapping[sym] == d else None
        if d in used:
            return None
        mapping[sym] = d
        used.add(d)
        return 'new'

    def undo_assign(sym, status):
        if status == 'new':
            used.discard(mapping[sym])
            del mapping[sym]

    def process(idx):
        if found[0] is not None: return
        if time.time() > deadline: return
        if idx == len(examples):
            found[0] = dict(mapping); return

        s0, s1, op, s3, s4, rsyms = examples[idx]
        rule_name, rfn = op_rules[op]

        for d0 in get_vals(s0):
            st0 = try_assign(s0, d0)
            if st0 is None: continue

            for d1 in get_vals(s1):
                st1 = try_assign(s1, d1)
                if st1 is None: continue

                for d3 in get_vals(s3):
                    st3 = try_assign(s3, d3)
                    if st3 is None: continue

                    for d4 in get_vals(s4):
                        st4 = try_assign(s4, d4)
                        if st4 is None: continue

                        try:
                            r = rfn(d0, d1, d3, d4, op)
                        except Exception:
                            r = None

                        if r is not None and len(r) > 0:
                            r_pos = 0
                            if isinstance(r[0], str):
                                if r[0] != rsyms[0]:
                                    undo_assign(s4, st4); continue
                                r_pos = 1

                            if len(r) == len(rsyms):
                                ok = True
                                out_assigns = []
                                for k in range(r_pos, len(r)):
                                    rd = r[k]; rs = rsyms[k]
                                    sto = try_assign(rs, rd)
                                    if sto is None: ok = False; break
                                    out_assigns.append((rs, sto))

                                if ok:
                                    process(idx + 1)

                                for rs, sto in reversed(out_assigns):
                                    undo_assign(rs, sto)

                        undo_assign(s4, st4)
                        if found[0] is not None: break

                    undo_assign(s3, st3)
                    if found[0] is not None: break

                undo_assign(s1, st1)
                if found[0] is not None: break

            undo_assign(s0, st0)
            if found[0] is not None: break

    process(0)
    return found[0]


def per_op_csp_single(op_exs, rfn, op_sym, deadline):
    """
    Fixed CSP for a SINGLE operator's examples.
    Returns the first valid mapping found, or None.
    """
    mapping = {}
    used = set()
    found = [None]

    def get_vals(sym):
        if sym in mapping:
            return [mapping[sym]]
        return [d for d in range(10) if d not in used]

    def try_assign(sym, d):
        if sym in mapping:
            return 'existing' if mapping[sym] == d else None
        if d in used:
            return None
        mapping[sym] = d; used.add(d)
        return 'new'

    def undo_assign(sym, status):
        if status == 'new':
            used.discard(mapping[sym]); del mapping[sym]

    def process(idx):
        if found[0] is not None: return
        if time.time() > deadline: return
        if idx == len(op_exs):
            found[0] = dict(mapping); return

        s0, s1, s3, s4, rsyms = op_exs[idx]

        for d0 in get_vals(s0):
            if time.time() > deadline: break
            st0 = try_assign(s0, d0)
            if st0 is None: continue

            for d1 in get_vals(s1):
                if time.time() > deadline: break
                st1 = try_assign(s1, d1)
                if st1 is None: continue

                for d3 in get_vals(s3):
                    if time.time() > deadline: break
                    st3 = try_assign(s3, d3)
                    if st3 is None: continue

                    for d4 in get_vals(s4):
                        if time.time() > deadline: break
                        st4 = try_assign(s4, d4)
                        if st4 is None: continue

                        try:
                            r = rfn(d0, d1, d3, d4, op_sym)
                        except Exception:
                            r = None

                        if r is not None and len(r) > 0:
                            r_pos = 0
                            if isinstance(r[0], str):
                                if r[0] != rsyms[0]:
                                    undo_assign(s4, st4); continue
                                r_pos = 1

                            if len(r) == len(rsyms):
                                ok = True
                                out_assigns = []
                                for k in range(r_pos, len(r)):
                                    rd = r[k]; rs = rsyms[k]
                                    sto = try_assign(rs, rd)
                                    if sto is None: ok = False; break
                                    out_assigns.append((rs, sto))

                                if ok:
                                    process(idx + 1)

                                for rs, sto in reversed(out_assigns):
                                    undo_assign(rs, sto)

                        undo_assign(s4, st4)
                        if found[0] is not None: break

                    undo_assign(s3, st3)
                    if found[0] is not None: break

                undo_assign(s1, st1)
                if found[0] is not None: break

            undo_assign(s0, st0)
            if found[0] is not None: break

    process(0)
    return found[0]


# ---- Digit atom definitions ------------------------------------------------

def _make_atoms():
    """Returns list of (name, fn) where fn(L0, L1, R0, R1) -> int (0-9) or None."""
    atoms = []
    atoms += [
        ('L0', lambda a, b, c, d: a),
        ('L1', lambda a, b, c, d: b),
        ('R0', lambda a, b, c, d: c),
        ('R1', lambda a, b, c, d: d),
    ]
    atoms += [
        ('L0pR0m', lambda a, b, c, d: (a + c) % 10),
        ('L1pR1m', lambda a, b, c, d: (b + d) % 10),
        ('L0pR1m', lambda a, b, c, d: (a + d) % 10),
        ('L1pR0m', lambda a, b, c, d: (b + c) % 10),
    ]
    atoms += [
        ('L0pR0c', lambda a, b, c, d: (a + c) // 10),
        ('L1pR1c', lambda a, b, c, d: (b + d) // 10),
    ]
    atoms += [
        ('aL0R0', lambda a, b, c, d: abs(a - c)),
        ('aL1R1', lambda a, b, c, d: abs(b - d)),
        ('aL0R1', lambda a, b, c, d: abs(a - d)),
        ('aL1R0', lambda a, b, c, d: abs(b - c)),
    ]
    atoms += [
        ('L0pL1m', lambda a, b, c, d: (a + b) % 10),
        ('R0pR1m', lambda a, b, c, d: (c + d) % 10),
        ('L0pL1r', lambda a, b, c, d: a + b if a + b <= 9 else None),
        ('R0pR1r', lambda a, b, c, d: c + d if c + d <= 9 else None),
    ]
    atoms += [
        ('mxL0R0', lambda a, b, c, d: max(a, c)),
        ('mnL0R0', lambda a, b, c, d: min(a, c)),
        ('mxL1R1', lambda a, b, c, d: max(b, d)),
        ('mnL1R1', lambda a, b, c, d: min(b, d)),
    ]
    atoms += [
        ('L0xR0m', lambda a, b, c, d: (a * c) % 10),
        ('L1xR1m', lambda a, b, c, d: (b * d) % 10),
        ('L0xR1m', lambda a, b, c, d: (a * d) % 10),
        ('L1xR0m', lambda a, b, c, d: (b * c) % 10),
    ]
    atoms += [
        ('L0xrR0', lambda a, b, c, d: a ^ c if (a ^ c) <= 9 else None),
        ('L1xrR1', lambda a, b, c, d: b ^ d if (b ^ d) <= 9 else None),
    ]
    return atoms


ATOMS = _make_atoms()
N_ATOMS = len(ATOMS)
_ATOM_NAMES = [n for n, _ in ATOMS]
_ATOM_FNS = [f for _, f in ATOMS]


# ---- Build digit-pair rules ------------------------------------------------

def _build_digit_pair_rules():
    rules = []
    names = _ATOM_NAMES
    fns = _ATOM_FNS
    n = N_ATOMS

    for i0 in range(n):
        for i1 in range(n):
            f0, f1 = fns[i0], fns[i1]
            nm = f'dp2_{names[i0]}_{names[i1]}'
            def make2(f0=f0, f1=f1):
                def rule(d0, d1, d3, d4, op):
                    v0 = f0(d0, d1, d3, d4); v1 = f1(d0, d1, d3, d4)
                    if v0 is None or v1 is None: return None
                    if not (0 <= v0 <= 9 and 0 <= v1 <= 9): return None
                    return (v0, v1)
                return rule
            rules.append((nm, make2()))

    for i0 in range(n):
        for i1 in range(n):
            for i2 in range(n):
                f0, f1, f2 = fns[i0], fns[i1], fns[i2]
                nm = f'dp3_{names[i0]}_{names[i1]}_{names[i2]}'
                def make3(f0=f0, f1=f1, f2=f2):
                    def rule(d0, d1, d3, d4, op):
                        v0 = f0(d0, d1, d3, d4); v1 = f1(d0, d1, d3, d4); v2 = f2(d0, d1, d3, d4)
                        if v0 is None or v1 is None or v2 is None: return None
                        if not (0 <= v0 <= 9 and 0 <= v1 <= 9 and 0 <= v2 <= 9): return None
                        return (v0, v1, v2)
                    return rule
                rules.append((nm, make3()))

    n_lim = min(n, 16)
    for i0 in range(n_lim):
        for i1 in range(n_lim):
            for i2 in range(n_lim):
                for i3 in range(n_lim):
                    f0, f1, f2, f3 = fns[i0], fns[i1], fns[i2], fns[i3]
                    nm = f'dp4_{names[i0]}_{names[i1]}_{names[i2]}_{names[i3]}'
                    def make4(f0=f0, f1=f1, f2=f2, f3=f3):
                        def rule(d0, d1, d3, d4, op):
                            v0 = f0(d0, d1, d3, d4); v1 = f1(d0, d1, d3, d4)
                            v2 = f2(d0, d1, d3, d4); v3 = f3(d0, d1, d3, d4)
                            if v0 is None or v1 is None or v2 is None or v3 is None: return None
                            if not (0 <= v0 <= 9 and 0 <= v1 <= 9 and
                                    0 <= v2 <= 9 and 0 <= v3 <= 9): return None
                            return (v0, v1, v2, v3)
                        return rule
                    rules.append((nm, make4()))

    return rules


print(f"[v15] Building digit-pair rules...", flush=True)
DP_RULES = _build_digit_pair_rules()
print(f"[v15] digit-pair rules: {len(DP_RULES)}", flush=True)

# Combined: digit-pair rules FIRST (prioritized in per-op search)
RULES = DP_RULES + V14_RULES
print(f"[v15] Total rules: {len(RULES)}", flush=True)


# ---- Per-op solution finder ------------------------------------------------

def _rule_output_len(rname):
    """Infer expected output length from rule name prefix for dp rules."""
    if rname.startswith('dp2_'): return 2
    if rname.startswith('dp3_'): return 3
    if rname.startswith('dp4_'): return 4
    return None  # Unknown — don't filter


def find_per_op_solutions(examples_by_op, all_rules, deadline, max_solutions=50):
    """
    For each op, find (rule_name, rule_fn, mapping) triples satisfying all examples
    of that op in isolation (ignoring cross-op bijection constraints).

    Returns: dict op_sym -> list of (rule_name, rule_fn, mapping)
    """
    n_ops = len(examples_by_op)
    per_op = {}

    for op_sym, exs in examples_by_op.items():
        remaining = deadline - time.time()
        if remaining <= 0:
            per_op[op_sym] = []
            continue

        op_budget = remaining / max(1, n_ops)  # Split budget evenly
        op_deadline = time.time() + op_budget

        # Determine expected output length from first example
        # rsyms is the 5th element (index 4) of each example tuple
        expected_out_len = len(exs[0][4]) if exs else None

        op_solutions = []

        for rname, rfn in all_rules:
            if time.time() > op_deadline:
                break
            if len(op_solutions) >= max_solutions:
                break

            # Length pre-filter: skip rules that can't produce right output length
            if expected_out_len is not None:
                rule_len = _rule_output_len(rname)
                if rule_len is not None and rule_len != expected_out_len:
                    continue

            m = per_op_csp_single(exs, rfn, op_sym, op_deadline)
            if m is not None:
                op_solutions.append((rname, rfn, m))

        per_op[op_sym] = op_solutions
        print(f"  [{op_sym}] {len(op_solutions)} per-op solutions", flush=True)

    return per_op


# ---- Joint compatibility check ---------------------------------------------

def mappings_compatible(maps):
    """Check if multiple partial mappings can be merged (no conflicts)."""
    combined = {}
    used_digits = set()
    for m in maps:
        for sym, d in m.items():
            if sym in combined:
                if combined[sym] != d:
                    return None
            else:
                if d in used_digits:
                    return None
                combined[sym] = d
                used_digits.add(d)
    return combined


def joint_verify(examples, combined_mapping, op_rules):
    """Verify that combined_mapping satisfies all examples under given op_rules."""
    for ex in examples:
        s0, s1, op, s3, s4, rsyms = ex
        syms_needed = [s0, s1, s3, s4] + list(rsyms)
        for s in syms_needed:
            if isinstance(s, str) and s not in combined_mapping:
                return False

        d0 = combined_mapping[s0]; d1 = combined_mapping[s1]
        d3 = combined_mapping[s3]; d4 = combined_mapping[s4]

        rname, rfn = op_rules[op]
        try:
            r = rfn(d0, d1, d3, d4, op)
        except Exception:
            return False

        if r is None or len(r) != len(rsyms):
            return False

        r_pos = 0
        if isinstance(r[0], str):
            if r[0] != rsyms[0]: return False
            r_pos = 1

        for k in range(r_pos, len(r)):
            rs = rsyms[k]
            if rs not in combined_mapping: return False
            if combined_mapping[rs] != r[k]: return False

    return True


def solve_one(problem, budget=300):
    t0 = time.time()
    deadline = t0 + budget

    examples = []
    by_op = defaultdict(list)

    for e in problem["examples"]:
        inp = e["input_value"]
        out = e["output_value"]
        ex = (inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out))
        examples.append(ex)
        by_op[inp[2]].append((ex[0], ex[1], ex[3], ex[4], ex[5]))

    op_list = list(by_op.keys())
    n_ops = len(op_list)

    # Phase 1: Per-op CSP (40% of budget)
    phase1_deadline = t0 + budget * 0.40
    MAX_SOLUTIONS_PER_OP = 100

    per_op_solutions = find_per_op_solutions(
        by_op, RULES, phase1_deadline, max_solutions=MAX_SOLUTIONS_PER_OP
    )

    if any(len(per_op_solutions.get(op, [])) == 0 for op in op_list):
        return {
            "id": problem["id"],
            "fit_count": 0,
            "strategy": "no-per-op-solution",
            "elapsed": time.time() - t0,
        }

    print(
        f"  [{problem['id']}] per-op counts: "
        f"{dict((op, len(per_op_solutions[op])) for op in op_list)}",
        flush=True,
    )

    # Phase 2: Joint compatibility check
    op_sol_lists = [per_op_solutions[op] for op in op_list]

    for combo in itertools.product(*op_sol_lists):
        if time.time() > deadline:
            break

        maps = [c[2] for c in combo]
        combined = mappings_compatible(maps)
        if combined is None:
            continue

        op_rules = {op_list[i]: (combo[i][0], combo[i][1]) for i in range(n_ops)}
        if joint_verify(examples, combined, op_rules):
            rule_names = {op_list[i]: combo[i][0] for i in range(n_ops)}
            return {
                "id": problem["id"],
                "fit_count": 1,
                "mapping": combined,
                "op_map": rule_names,
                "strategy": "v15-per-op-joint",
                "elapsed": time.time() - t0,
            }

    # Phase 3: Fallback full joint CSP using per-op candidates
    remaining = deadline - time.time()
    if remaining > 5:
        pools = []
        for op in op_list:
            pool = [(rname, rfn) for rname, rfn, _ in per_op_solutions[op]]
            pools.append(pool)

        for combo in itertools.product(*pools):
            if time.time() > deadline:
                break
            op_rules2 = {op_list[i]: combo[i] for i in range(n_ops)}
            m = csp_check_fixed(examples, op_rules2, min(deadline, time.time() + 5.0))
            if m is not None:
                rule_names = {op: combo[i][0] for i, op in enumerate(op_list)}
                return {
                    "id": problem["id"],
                    "fit_count": 1,
                    "mapping": m,
                    "op_map": rule_names,
                    "strategy": "v15-joint-csp",
                    "elapsed": time.time() - t0,
                }

    return {
        "id": problem["id"],
        "fit_count": 0,
        "strategy": "v15-no-fit",
        "elapsed": time.time() - t0,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--stuck_ids", default=None,
                    help="JSONL file with 'id' field for each stuck problem")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget", type=int, default=300)
    args = ap.parse_args()

    all_problems = [json.loads(l) for l in open(args.input)]

    if args.stuck_ids:
        stuck_ids = set()
        with open(args.stuck_ids) as f:
            for l in f:
                l = l.strip()
                if not l: continue
                try:
                    obj = json.loads(l)
                    stuck_ids.add(obj["id"])
                except Exception:
                    stuck_ids.add(l)
        problems = [p for p in all_problems if p["id"] in stuck_ids]
        print(f"Filtered to {len(problems)} stuck problems", flush=True)
    else:
        problems = all_problems

    print(
        f"V15: {len(RULES)} rules ({len(DP_RULES)} digit-pair + {len(V14_RULES)} v14), "
        f"{len(problems)} problems, {args.workers} workers, budget {args.budget}s",
        flush=True,
    )

    results = []
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        futs = {exe.submit(solve_one, p, args.budget): p["id"] for p in problems}
        done = 0
        for fut in as_completed(futs):
            pid = futs[fut]
            try:
                r = fut.result()
            except Exception as e:
                r = {"id": pid, "error": str(e), "fit_count": 0}
            results.append(r)
            done += 1
            if done % 5 == 0 or done == len(problems):
                results.sort(key=lambda x: x["id"])
                with open(args.output, "w") as f:
                    for r2 in results:
                        f.write(json.dumps(r2) + "\n")
                fits = sum(1 for r2 in results if r2.get("fit_count", 0) > 0)
                print(
                    f"  [{done}/{len(problems)}] fits={fits} elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )

    print(f"\nDone in {time.time()-t0:.0f}s")
    fits = sum(1 for r in results if r.get("fit_count", 0) > 0)
    print(f"Fits: {fits}/{len(results)} ({100*fits/len(results):.1f}%)")
