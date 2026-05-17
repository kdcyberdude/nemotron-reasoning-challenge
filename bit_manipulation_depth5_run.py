"""Run the BFS solver at depth=5 over the 50 stuck bit_manipulation problems.

Only processes problems that are still unverified in the existing results file.
Writes output to bit_manipulation_depth5_results.jsonl.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from bit_manipulation_plan.bitman.prompt import parse_demos_and_query
from bit_manipulation_plan.bitman.solver_fast import solve_fast
from bit_manipulation_plan.bitman.dag import execute
from bit_manipulation_plan.bitman.verifier import format_binary

RESULTS_FILE = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/bit_manipulation_results.jsonl")
FAILED_JSONL = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl")
OUT_FILE = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/bit_manipulation_depth5_results.jsonl")

MAX_DEPTH = 5
TIME_BUDGET_S = 300.0
FANOUT_CAP = 50000
N_WORKERS = 46


def solve_one(payload):
    """Worker: solve a single problem at depth=5 with voting."""
    problem_id, prompt, gold_answer = payload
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
            "max_depth_tried": MAX_DEPTH,
            "elapsed_s": 0.0,
        }

    t = time.time()
    fits = solve_fast(
        demos,
        max_depth=MAX_DEPTH,
        time_budget_s=TIME_BUDGET_S,
        query_input=query,
        fanout_cap=FANOUT_CAP,
        return_all_fits=True,
        max_fits=500,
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
            "max_depth_tried": MAX_DEPTH,
            "elapsed_s": elapsed,
        }

    votes = Counter(q for q, _ in fits)
    most_common_byte, vote_count = votes.most_common(1)[0]

    # bit-level majority vote
    bit_pred = 0
    for bit in range(8):
        ones = sum(1 for q, _ in fits if (q >> bit) & 1)
        zeros = len(fits) - ones
        if ones > zeros:
            bit_pred |= (1 << bit)
        elif ones == zeros:
            if (most_common_byte >> bit) & 1:
                bit_pred |= (1 << bit)

    # Use byte-level vote when dominant, else bit-level
    if vote_count / len(fits) >= 0.55:
        chosen_pred_byte = most_common_byte
    else:
        chosen_pred_byte = bit_pred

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
        "max_depth_tried": MAX_DEPTH,
        "elapsed_s": elapsed,
    }


def main():
    # Load stuck IDs from existing results
    results = [json.loads(l) for l in RESULTS_FILE.open()]
    stuck_ids = {r["id"] for r in results if not r.get("verified", False)}
    print(f"Stuck problems (unverified in existing results): {len(stuck_ids)}", flush=True)

    # Load full problem data for stuck problems
    problems = []
    with FAILED_JSONL.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("category") == "bit_manipulation" and r["id"] in stuck_ids:
                problems.append({
                    "id": r["id"],
                    "prompt": r["prompt"],
                    "gold_answer": r["answer"],
                })
    print(f"Problems loaded for depth-5 pass: {len(problems)}", flush=True)

    if not problems:
        print("No problems to solve. Exiting.")
        return

    payloads = [(p["id"], p["prompt"], p["gold_answer"]) for p in problems]
    results_map: dict[str, dict] = {}

    t0 = time.time()
    n_done = 0
    n_solved = 0
    n_verified = 0

    print(f"\n=== Depth-5 pass: budget={TIME_BUDGET_S}s/problem, fanout_cap={FANOUT_CAP}, workers={N_WORKERS} ===", flush=True)

    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(solve_one, pld): pld[0] for pld in payloads}
        for fut in as_completed(futures):
            rec = fut.result()
            results_map[rec["id"]] = rec
            n_done += 1
            if rec["depth_solved"] is not None:
                n_solved += 1
            if rec["verified"]:
                n_verified += 1
            elapsed = time.time() - t0
            print(
                f"  [{n_done}/{len(problems)}] id={rec['id']} "
                f"solved={'YES' if rec['depth_solved'] else 'NO'} "
                f"verified={'YES' if rec['verified'] else 'NO'} "
                f"depth={rec.get('depth_solved')} "
                f"elapsed={rec['elapsed_s']:.1f}s "
                f"total_elapsed={elapsed:.0f}s "
                f"[running: solved={n_solved} verified={n_verified}]",
                flush=True,
            )

    # Write output
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w") as fo:
        for p in problems:
            rec = results_map.get(p["id"])
            if rec is None:
                rec = {
                    "id": p["id"],
                    "depth_solved": None,
                    "predicted_answer": None,
                    "gold_answer": p["gold_answer"],
                    "verified": False,
                    "error": "missing",
                    "max_depth_tried": MAX_DEPTH,
                    "elapsed_s": 0.0,
                }
            fo.write(json.dumps(rec) + "\n")

    total_elapsed = time.time() - t0
    print(f"\n=== Depth-5 Final ===")
    print(f"Total problems: {len(problems)}")
    print(f"Got a fit: {n_solved} / {len(problems)} ({100*n_solved/len(problems):.1f}%)")
    print(f"Verified (matched gold): {n_verified} / {len(problems)} ({100*n_verified/len(problems):.1f}%)")
    print(f"Still stuck: {len(problems) - n_verified} / {len(problems)}")
    print(f"Total elapsed: {total_elapsed:.0f}s")
    print(f"Output: {OUT_FILE}")

    # Show improvement
    prev_verified = sum(1 for r in [json.loads(l) for l in RESULTS_FILE.open()] if r.get("verified"))
    new_total_verified = prev_verified + n_verified
    print(f"\nOverall: {prev_verified}/196 -> {new_total_verified}/196 verified")


if __name__ == "__main__":
    main()
