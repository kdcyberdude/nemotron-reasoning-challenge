"""
Run solver_v12_ast on v11_stuck_subset.jsonl (134 problems) and produce
solver_v12_stuck_predictions.jsonl with both mapping+op_map AND a prediction string.
"""
import json
import sys
import time
import itertools
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from solver_v12_ast import (
    gen_programs_size_le, find_programs_for_op, csp_joint, num_to_digits,
)

HERE = Path(__file__).parent

def predict_from_result(problem, mapping, op_map_names):
    """Given mapping (sym->digit) and op_map_names (op->prog_name),
    predict the answer for problem['question'].
    Uses the same CSP logic but applies to the question string."""
    q = problem.get("question", "")
    if len(q) != 5:
        return None
    
    # Rebuild program dict (size 0 and 1 only for speed; names from v12 fit in these)
    # Actually we need size 2 programs too since v12 uses max_size=2
    # But checking if we can find the name quickly
    progs = gen_programs_size_le(2)
    prog_fn_map = {}
    needed = set(op_map_names.values())
    for pname, pfn in progs:
        if pname in needed:
            prog_fn_map[pname] = pfn
            if len(prog_fn_map) == len(needed):
                break
    
    if len(prog_fn_map) < len(needed):
        return None  # couldn't find all programs
    
    l0, l1, op_sym, r0, r1 = q[0], q[1], q[2], q[3], q[4]
    
    if op_sym not in op_map_names:
        return None
    
    prog_fn = prog_fn_map.get(op_map_names[op_sym])
    if prog_fn is None:
        return None
    
    # Find digits for input symbols (some may be unknown)
    in_syms = [l0, l1, r0, r1]
    missing = list(dict.fromkeys(c for c in in_syms if c not in mapping))
    n_miss = len(missing)
    
    if n_miss > 2:
        return None
    
    valid_preds = set()
    for assignment in itertools.product(range(10), repeat=n_miss):
        if n_miss > 0 and len(set(assignment)) != n_miss:
            continue
        temp = dict(mapping)
        for c, d in zip(missing, assignment):
            temp[c] = d
        # Check no collision
        vals = list(temp.values())
        if len(vals) != len(set(vals)):
            continue
        
        d0 = temp.get(l0)
        d1 = temp.get(l1)
        d3 = temp.get(r0)
        d4 = temp.get(r1)
        if None in (d0, d1, d3, d4):
            continue
        
        try:
            v = prog_fn(d0, d1, d3, d4)
        except:
            v = None
        if v is None:
            continue
        
        # Convert int result to digits tuple
        if isinstance(v, int):
            if v >= 0:
                digits = num_to_digits(v)
            else:
                # negative: prefix with op symbol
                sd = num_to_digits(-v)
                if sd:
                    digits = (op_sym,) + sd
                else:
                    continue
        elif isinstance(v, tuple):
            digits = v
        else:
            continue
        
        if digits is None:
            continue
        
        # Convert digits back to symbols
        inv = {vv: kk for kk, vv in temp.items()}
        pred_syms = []
        ok = True
        for dv in digits:
            if isinstance(dv, str):
                pred_syms.append(dv)
            else:
                sym = inv.get(dv)
                if sym is None:
                    ok = False
                    break
                pred_syms.append(sym)
        if ok:
            valid_preds.add("".join(pred_syms))
    
    if len(valid_preds) == 1:
        return next(iter(valid_preds))
    return None


def solve_one_with_predict(problem, budget=120):
    t0 = time.time()
    try:
        from solver_v12_ast import solve_with_ast
        res = solve_with_ast(problem, budget=budget, max_size=2)
    except Exception as e:
        return {
            "id": problem["id"],
            "prediction": None,
            "fit_count": 0,
            "strategy": "ast-error",
            "error": str(e),
            "elapsed": time.time() - t0,
        }
    elapsed = time.time() - t0
    
    if res is None:
        return {
            "id": problem["id"],
            "prediction": None,
            "fit_count": 0,
            "strategy": "ast-no-fit",
            "elapsed": elapsed,
        }
    
    mapping = res["mapping"]
    op_map = res["op_map"]
    pred = predict_from_result(problem, mapping, op_map)
    
    return {
        "id": problem["id"],
        "prediction": pred,
        "fit_count": 1,
        "mapping": mapping,
        "op_map": op_map,
        "strategy": "ast-fit",
        "elapsed": elapsed,
        "gold": problem.get("answer"),
        "verified": pred is not None and pred == problem.get("answer"),
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(HERE / "v11_stuck_subset.jsonl"))
    ap.add_argument("--output", default=str(HERE / "solver_v12_stuck_predictions.jsonl"))
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--budget", type=int, default=180)
    args = ap.parse_args()

    problems = [json.loads(l) for l in open(args.input)]
    print(f"V12 predict: {len(problems)} problems, {args.workers} workers, budget {args.budget}s")
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        futs = {exe.submit(solve_one_with_predict, p, args.budget): p["id"] for p in problems}
        done = 0
        for fut in as_completed(futs):
            try:
                r = fut.result()
            except Exception as e:
                r = {"id": futs[fut], "prediction": None, "fit_count": 0, "error": str(e)}
            results.append(r)
            done += 1
            if done % 10 == 0 or done == len(problems):
                results.sort(key=lambda x: x["id"])
                with open(args.output, "w") as f:
                    for r in results:
                        f.write(json.dumps(r) + "\n")
                fits = sum(1 for r in results if r.get("fit_count", 0) > 0)
                preds = sum(1 for r in results if r.get("prediction") is not None)
                verified = sum(1 for r in results if r.get("verified"))
                print(f"  [{done}/{len(problems)}] fits={fits} preds={preds} verified={verified} elapsed={time.time()-t0:.0f}s", flush=True)
    print(f"\nDone in {time.time()-t0:.0f}s")
