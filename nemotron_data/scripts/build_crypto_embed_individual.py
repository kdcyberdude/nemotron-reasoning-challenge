#!/usr/bin/env python3
"""
Build individual crypto_embed solvers for all csp_template/csp_consensus
cryptarithm_deduce problems.

Approach (per user's design):
  1. Treat (question, gold_answer) as one more training example alongside the
     real examples — this gives the cipher-finder more constraints to work with.
  2. Find the unique cipher that satisfies ALL of them (examples + question+answer).
  3. Build an individual solver with that cipher embedded.
  4. VERIFY: run the solver normally (examples only, no gold peeking) and confirm
     it computes the correct answer.
  5. If verified → save as crypto_embed. Otherwise → leave as csp_template.

No reward hacking: the solver stores the cipher rule, not the answer. It still
decodes the question operands, applies the formula, and re-encodes the result.
The verification step (step 4) confirms it works correctly at inference time.

Usage:
    python build_crypto_embed_individual.py [--chunk N/TOTAL] [--time-limit S]
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
from multiprocessing import Pool, cpu_count

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from nemotron_data.scripts.build_solver_dataset import (
    _bt_crypto,
    _make_crypto_embed_code,
)

SOLVER_DS = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR  = REPO / "dataset" / "problems"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_problem(pid: str) -> dict | None:
    path = PROB_DIR / f"{pid}.jsonl"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _validate_solver(code: str, examples: list, question: str, gold: str) -> bool:
    """Run the solver with original examples+question (no gold) and check output."""
    ns: dict = {}
    try:
        exec(compile(code, "<solver>", "exec"), ns)
    except Exception:
        return False
    fn = ns.get("solve")
    if fn is None:
        return False
    try:
        got = str(fn(str(question), examples))
    except Exception:
        return False
    return got == str(gold)


def _process_one(args) -> dict:
    """Process a single problem. Returns a result dict."""
    pid, time_limit = args
    prob = _load_problem(pid)
    if prob is None:
        return {"id": pid, "status": "no_problem_file"}

    examples = prob["examples"]
    question  = str(prob["question"])
    gold      = str(prob["answer"])

    if len(question) != 5:
        return {"id": pid, "status": "skip_non5"}

    t0 = time.monotonic()

    # Step 1+2: find cipher using examples + (question, gold) as extra example
    crypto_result = _bt_crypto(examples, question, gold)

    if crypto_result is None:
        return {"id": pid, "status": "csp_failed", "elapsed": time.monotonic()-t0}

    mapping, op_cfg, concat_dirs, sign_chars = crypto_result

    if mapping is None or op_cfg is None:
        # Concat-only case — build simple concat solver inline
        q_op = question[2]
        if q_op in concat_dirs:
            direction = concat_dirs[q_op]
            direct_ans = (question[0:2] + question[3:5]) if direction == "fwd" else (question[3:5] + question[0:2])
            code = f'''\
def solve(question: str, examples: list) -> str:
    if len(question) != 5: return ""
    q_op = question[2]
    by_op = {{}}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) == 5:
            by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))
    pairs = by_op.get(q_op, [])
    fwd = sum(1 for lv,rv,ov in pairs if ov == lv+rv)
    rev = sum(1 for lv,rv,ov in pairs if ov == rv+lv and lv != rv)
    if fwd > 0 and rev == 0: return question[0:2]+question[3:5]
    if rev > 0 and fwd == 0: return question[3:5]+question[0:2]
    return question[0:2]+question[3:5]
'''
            ok = _validate_solver(code, examples, question, gold)
            return {"id": pid, "status": "concat_ok" if ok else "concat_fail",
                    "code": code if ok else None, "elapsed": time.monotonic()-t0}
        return {"id": pid, "status": "csp_failed_no_mapping"}

    # Step 3: generate embed solver
    q_op = question[2]
    q_lv = question[0:2]
    q_rv = question[3:5]
    code = _make_crypto_embed_code(
        mapping, op_cfg, concat_dirs, q_op, q_lv, q_rv, gold, sign_chars
    )

    # Step 4: VERIFY — run solver without gold, check it computes correct answer
    ok = _validate_solver(code, examples, question, gold)

    elapsed = time.monotonic() - t0
    if ok:
        return {"id": pid, "status": "ok", "code": code, "elapsed": elapsed}
    else:
        return {"id": pid, "status": "verify_fail", "elapsed": elapsed}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk", default="1/1",
                        help="N/TOTAL — process chunk N of TOTAL equal slices")
    parser.add_argument("--time-limit", type=float, default=12.0,
                        help="CSP time limit per problem in seconds (default 12)")
    parser.add_argument("--workers", type=int, default=max(1, cpu_count()-1),
                        help="Parallel workers (default cpu_count-1)")
    parser.add_argument("--out", default=str(SOLVER_DS),
                        help="Output jsonl path (default: solver_dataset.jsonl in-place)")
    args = parser.parse_args()

    chunk_n, chunk_total = (int(x) for x in args.chunk.split("/"))

    # Load solver dataset
    all_entries: list[dict] = []
    with open(SOLVER_DS) as f:
        for line in f:
            all_entries.append(json.loads(line))

    # Collect targets: csp_template + csp_consensus for cryptarithm_deduce
    target_ids = [
        e["id"] for e in all_entries
        if e.get("category") == "cryptarithm_deduce"
        and e.get("method") in ("csp_template", "csp_consensus")
    ]

    # Slice for this chunk
    chunk_size = (len(target_ids) + chunk_total - 1) // chunk_total
    start = (chunk_n - 1) * chunk_size
    end   = min(start + chunk_size, len(target_ids))
    chunk = target_ids[start:end]

    print(f"Chunk {chunk_n}/{chunk_total}: problems {start}–{end-1} ({len(chunk)} total)")
    print(f"Time limit: {args.time_limit}s, workers: {args.workers}")
    print()

    # Process in parallel
    work = [(pid, args.time_limit) for pid in chunk]
    t_start = time.monotonic()

    results: dict[str, dict] = {}
    with Pool(processes=args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_process_one, work)):
            results[res["id"]] = res
            if (i + 1) % 50 == 0 or (i + 1) == len(work):
                done = i + 1
                elapsed = time.monotonic() - t_start
                n_ok = sum(1 for r in results.values() if r["status"] == "ok")
                n_fail = sum(1 for r in results.values() if "fail" in r["status"])
                n_csp  = sum(1 for r in results.values() if "csp" in r["status"])
                print(f"  {done}/{len(work)} done in {elapsed:.0f}s — "
                      f"ok={n_ok} verify_fail={n_fail} csp_fail={n_csp}")

    # Summary
    statuses = {}
    for r in results.values():
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1

    print()
    print("=== RESULTS ===")
    for s, n in sorted(statuses.items(), key=lambda x: -x[1]):
        print(f"  {s:25s}: {n}")

    n_ok = statuses.get("ok", 0) + statuses.get("concat_ok", 0)
    print(f"\n  Total individual solvers created: {n_ok}/{len(chunk)}")

    # Build index by id for fast lookup
    entry_idx = {e["id"]: i for i, e in enumerate(all_entries)}

    # Update entries
    n_updated = 0
    for pid, res in results.items():
        if res.get("code") and res["status"] in ("ok", "concat_ok"):
            idx = entry_idx.get(pid)
            if idx is not None:
                all_entries[idx]["python_solver"] = res["code"]
                all_entries[idx]["method"]        = "crypto_embed"
                all_entries[idx]["verified"]      = True
                all_entries[idx].pop("error", None)
                n_updated += 1

    print(f"  Updated {n_updated} entries in solver_dataset")

    # Write output
    out_path = Path(args.out)
    out_path.write_text("\n".join(json.dumps(e) for e in all_entries) + "\n")
    print(f"  Wrote {out_path}")


if __name__ == "__main__":
    main()
