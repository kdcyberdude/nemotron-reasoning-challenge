"""Benchmark the new cryptarithm_guess_generic.solve over all 164 puzzles."""
import json
import signal
import sys
import time
from pathlib import Path

REPO = Path("/home/kd/Desktop/proj/kaggle/nemotron")
sys.path.insert(0, str(REPO))

from nemotron_data.solvers.cryptarithm_guess_generic import solve  # noqa: E402


class _Timeout(Exception):
    pass


def _handler(signum, frame):
    raise _Timeout()


def load_ids():
    ids = []
    with (REPO / "dataset/solver_dataset.jsonl").open() as f:
        for line in f:
            d = json.loads(line)
            if d.get("category") == "cryptarithm_guess":
                ids.append(d["id"])
    return ids


def load_problem(pid):
    path = REPO / f"dataset/problems/{pid}.jsonl"
    if not path.exists():
        return None
    with path.open() as f:
        return json.loads(f.readline())


def main():
    ids = load_ids()
    print(f"Loaded {len(ids)} cryptarithm_guess IDs")

    results = []
    n_pass = 0
    n_fail = 0
    n_err = 0
    times = []

    for i, pid in enumerate(ids):
        prob = load_problem(pid)
        if prob is None:
            results.append({"id": pid, "status": "no_problem"})
            n_err += 1
            continue
        question = prob["question"]
        examples = prob["examples"]
        gold = prob["answer"]

        old = signal.signal(signal.SIGALRM, _handler)
        signal.alarm(10)
        t0 = time.time()
        try:
            got = solve(question, examples)
            err = None
        except _Timeout:
            got = ""
            err = "TIMEOUT"
        except Exception as e:
            got = ""
            err = repr(e)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
        dt = time.time() - t0
        times.append(dt)

        ok = (got == gold)
        if ok:
            n_pass += 1
        else:
            n_fail += 1
        results.append({
            "id": pid,
            "question": question,
            "gold": gold,
            "got": got,
            "ok": ok,
            "error": err,
            "time_s": round(dt, 3),
        })
        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(ids)}] pass={n_pass} fail={n_fail}")

    times_sorted = sorted(times)
    median = times_sorted[len(times_sorted) // 2] if times_sorted else 0.0
    mx = max(times_sorted) if times_sorted else 0.0
    print()
    print(f"FINAL: pass={n_pass} fail={n_fail} err={n_err} / {len(ids)}")
    print(f"  median time: {median:.3f}s   max: {mx:.3f}s")

    out = {
        "n_total": len(ids),
        "n_pass": n_pass,
        "n_fail": n_fail,
        "n_err": n_err,
        "median_time_s": median,
        "max_time_s": mx,
        "results": results,
    }
    with open("/tmp/bench_new_generic.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Wrote /tmp/bench_new_generic.json")


if __name__ == "__main__":
    main()
