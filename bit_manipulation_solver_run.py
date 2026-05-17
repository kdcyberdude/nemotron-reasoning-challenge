"""Run the BFS solver over the 196 failed-prediction bit_manipulation problems.

Strategy:
- Parse failed_predictions.jsonl, filter to category == "bit_manipulation".
- For each problem, run solver_fast.solve_fast with progressive depth caps:
  pass 1: max_depth=2 (very fast, ~1s)
  pass 2: max_depth=3 for the unsolved subset (~20-30s each)
  pass 3: max_depth=4 for the still-unsolved subset (~60s each)
- Parallelize via ProcessPoolExecutor (46 workers).
- Record per-problem: id, depth_solved (n_nodes), predicted_answer, gold_answer,
  verified (matches gold).
- Write JSONL to /home/kd/Desktop/proj/kaggle/nemotron_data/bit_manipulation_results.jsonl

Each pass produces a partial results file so we can checkpoint/resume.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from bit_manipulation_plan.bitman.prompt import parse_demos_and_query
from bit_manipulation_plan.bitman.solver_fast import solve_fast
from bit_manipulation_plan.bitman.dag import execute
from bit_manipulation_plan.bitman.verifier import format_binary


def solve_one(payload):
    """Worker: solve a single problem at the given max_depth, with multi-fit voting."""
    problem_id, prompt, gold_answer, max_depth, time_budget_s, vote_mode = payload
    try:
        demos, query = parse_demos_and_query(prompt)
    except Exception as exc:
        return {
            "id": problem_id,
            "depth_solved": None,
            "predicted_answer": None,
            "gold_answer": gold_answer,
            "verified": False,
            "error": f"parse_error: {exc}",
            "max_depth_tried": max_depth,
            "elapsed_s": 0.0,
        }
    t = time.time()
    if vote_mode:
        fits = solve_fast(
            demos, max_depth=max_depth, time_budget_s=time_budget_s,
            query_input=query, return_all_fits=True, max_fits=500,
        )
        elapsed = time.time() - t
        if not fits:
            return {
                "id": problem_id,
                "depth_solved": None,
                "predicted_answer": None,
                "gold_answer": gold_answer,
                "verified": False,
                "error": None,
                "max_depth_tried": max_depth,
                "elapsed_s": elapsed,
            }
        # Two voting strategies:
        # (a) byte-level majority — pick the most common query byte
        # (b) bit-level majority — for each of 8 bits, take majority vote across fits
        from collections import Counter
        votes = Counter(q for q, _ in fits)
        most_common_byte, vote_count = votes.most_common(1)[0]
        # bit-level majority
        bit_pred = 0
        for bit in range(8):
            ones = sum(1 for q, _ in fits if (q >> bit) & 1)
            zeros = len(fits) - ones
            if ones > zeros:
                bit_pred |= (1 << bit)
            elif ones == zeros:
                # tie-break: prefer byte-level majority's bit value
                if (most_common_byte >> bit) & 1:
                    bit_pred |= (1 << bit)
        # Use byte-level vote when one byte clearly dominates; else bit-level
        # Heuristic: byte-level if vote_count / total >= 0.55, else bit-level
        if vote_count / len(fits) >= 0.55:
            chosen_pred_byte = most_common_byte
        else:
            chosen_pred_byte = bit_pred
        # Pick any DAG (prefer one matching the chosen byte if exists, else any)
        chosen_dag = None
        for q, d in fits:
            if q == chosen_pred_byte:
                chosen_dag = d
                break
        if chosen_dag is None:
            chosen_dag = fits[0][1]
        pred_str = format(chosen_pred_byte & 0xFF, "08b")
        verified = (pred_str == gold_answer)
        return {
            "id": problem_id,
            "depth_solved": len(chosen_dag.nodes),
            "predicted_answer": pred_str,
            "gold_answer": gold_answer,
            "verified": verified,
            "dag_nodes": [
                {"op": nd.op, "args": list(nd.args), "n": nd.n}
                for nd in chosen_dag.nodes
            ],
            "n_fits": len(fits),
            "vote_count": vote_count,
            "vote_distribution": dict(votes.most_common(5)),
            "byte_vote_pred": format(most_common_byte & 0xFF, "08b"),
            "bit_vote_pred": format(bit_pred & 0xFF, "08b"),
            "error": None,
            "max_depth_tried": max_depth,
            "elapsed_s": elapsed,
        }
    # else: single-fit mode
    dag = solve_fast(demos, max_depth=max_depth, time_budget_s=time_budget_s, query_input=query)
    elapsed = time.time() - t
    if dag is None:
        return {
            "id": problem_id,
            "depth_solved": None,
            "predicted_answer": None,
            "gold_answer": gold_answer,
            "verified": False,
            "error": None,
            "max_depth_tried": max_depth,
            "elapsed_s": elapsed,
        }
    pred = execute(dag, query)
    pred_str = format_binary(pred)
    verified = (pred_str == gold_answer)
    return {
        "id": problem_id,
        "depth_solved": len(dag.nodes),
        "predicted_answer": pred_str,
        "gold_answer": gold_answer,
        "verified": verified,
        "dag_nodes": [
            {"op": nd.op, "args": list(nd.args), "n": nd.n}
            for nd in dag.nodes
        ],
        "error": None,
        "max_depth_tried": max_depth,
        "elapsed_s": elapsed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--failed-jsonl", default="/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl")
    ap.add_argument("--out", default="/home/kd/Desktop/proj/kaggle/nemotron_data/bit_manipulation_results.jsonl")
    ap.add_argument("--workers", type=int, default=46)
    ap.add_argument("--pass-budgets", default="2:10,3:30,4:60",
                    help="Comma-separated depth:budget_s[:vote] tuples. Each pass only solves the unsolved subset. Append ':vote' to use multi-fit voting.")
    args = ap.parse_args()

    # Parse pass schedule
    passes = []
    for piece in args.pass_budgets.split(","):
        parts = piece.split(":")
        d = int(parts[0])
        b = float(parts[1])
        vote = (len(parts) >= 3 and parts[2] == "vote")
        passes.append((d, b, vote))

    # Load problems
    problems = []
    with open(args.failed_jsonl) as f:
        for line in f:
            r = json.loads(line)
            if r.get("category") == "bit_manipulation":
                problems.append({
                    "id": r["id"],
                    "prompt": r["prompt"],
                    "gold_answer": r["answer"],
                })
    print(f"Loaded {len(problems)} bit_manipulation problems", flush=True)

    # results map: id -> record
    results: dict[str, dict] = {}
    # solved set: ids that we've already verified — skip in later passes
    solved_ids: set[str] = set()

    for pass_idx, (max_depth, budget_s, vote_mode) in enumerate(passes, start=1):
        # subset to attempt
        todo = [p for p in problems if p["id"] not in solved_ids]
        print(f"\n=== Pass {pass_idx}: max_depth={max_depth}, budget={budget_s}s/problem, vote={vote_mode}, todo={len(todo)} ===", flush=True)
        if not todo:
            break

        payloads = [(p["id"], p["prompt"], p["gold_answer"], max_depth, budget_s, vote_mode) for p in todo]
        t0 = time.time()
        n_done = 0
        n_pass_solved = 0
        n_pass_verified = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(solve_one, pld): pld[0] for pld in payloads}
            for fut in as_completed(futures):
                rec = fut.result()
                n_done += 1
                # Always overwrite — last pass might give a verified result where prior didn't
                # But don't overwrite a VERIFIED result with a non-verified one
                prev = results.get(rec["id"])
                if prev is not None and prev.get("verified") and not rec.get("verified"):
                    pass
                else:
                    results[rec["id"]] = rec
                if rec["depth_solved"] is not None:
                    n_pass_solved += 1
                if rec["verified"]:
                    n_pass_verified += 1
                    solved_ids.add(rec["id"])
                if n_done % 20 == 0:
                    print(f"  [pass {pass_idx}] {n_done}/{len(todo)} solved={n_pass_solved} verified={n_pass_verified} elapsed={time.time()-t0:.0f}s", flush=True)
        print(f"Pass {pass_idx} done: {n_pass_solved}/{len(todo)} solved, {n_pass_verified}/{len(todo)} verified, {time.time()-t0:.0f}s", flush=True)
        # Write checkpoint after each pass
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as fo:
            for pid in (p["id"] for p in problems):
                rec = results.get(pid)
                if rec is None:
                    rec = {
                        "id": pid,
                        "depth_solved": None,
                        "predicted_answer": None,
                        "gold_answer": next(p["gold_answer"] for p in problems if p["id"] == pid),
                        "verified": False,
                        "error": None,
                    }
                fo.write(json.dumps(rec) + "\n")
        # Cumulative counts
        cum_solved = sum(1 for r in results.values() if r.get("depth_solved") is not None)
        cum_verified = sum(1 for r in results.values() if r.get("verified"))
        print(f"  cumulative: solved={cum_solved}/{len(problems)} verified={cum_verified}/{len(problems)}", flush=True)

    # Final summary
    cum_solved = sum(1 for r in results.values() if r.get("depth_solved") is not None)
    cum_verified = sum(1 for r in results.values() if r.get("verified"))
    print(f"\n=== Final ===")
    print(f"Total problems: {len(problems)}")
    print(f"Got a fit (any depth): {cum_solved} ({100*cum_solved/len(problems):.1f}%)")
    print(f"Verified (matched gold): {cum_verified} ({100*cum_verified/len(problems):.1f}%)")
    print(f"Output: {args.out}")


if __name__ == "__main__":
    main()
