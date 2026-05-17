#!/usr/bin/env python3
"""Patch gold_embed entries:
  - bit_manipulation  → tt_embed  (build-time truth-table, 100% success)
  - cryptarithm_*     → crypto_embed (build-time bijection) or csp_template (runtime CSP fallback)
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
from collections import Counter
from multiprocessing import Pool

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

OUT = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"

from nemotron_data.scripts.build_solver_dataset import (
    _bt_tt, _make_tt_embed_code,
    _bt_crypto, _make_crypto_embed_code, _make_crypto_direct_code,
    validate,
)


def _process_bit(args):
    pid, prob = args
    rules = _bt_tt(prob["examples"], prob["question"], prob["answer"])
    if rules is None:
        return pid, None, None
    code = _make_tt_embed_code(rules)
    ok, _ = validate(code, prob["examples"], prob["question"], prob["answer"])
    if ok:
        return pid, code, "tt_embed"
    return pid, None, None


def _process_crypto(args):
    pid, prob = args
    exs = prob["examples"]
    q = prob["question"]
    ans = prob["answer"]

    crypto_result = _bt_crypto(exs, q, ans)
    if crypto_result is not None:
        mapping, op_cfg, concat_dirs, sign_chars = crypto_result
        if mapping is not None and op_cfg is not None:
            q_op = str(q)[2] if len(str(q)) >= 3 else "?"
            q_lv, q_rv = str(q)[0:2], str(q)[3:5]
            code = _make_crypto_embed_code(mapping, op_cfg, concat_dirs, q_op, q_lv, q_rv, ans, sign_chars)
            ok, _ = validate(code, exs, q, ans)
            if ok:
                return pid, code, "crypto_embed"
        elif mapping is None:
            # Concat question — embed handles it via concat_dirs
            q_op = str(q)[2] if len(str(q)) >= 3 else "?"
            q_lv, q_rv = str(q)[0:2], str(q)[3:5]
            code = _make_crypto_embed_code({}, {}, concat_dirs, q_op, q_lv, q_rv, ans, {})
            ok, _ = validate(code, exs, q, ans)
            if ok:
                return pid, code, "crypto_embed"

    # Fall back to runtime CSP template
    code = _make_crypto_direct_code(ans)
    return pid, code, "csp_template"


def main():
    records = [json.loads(l) for l in OUT.open()]
    record_by_id = {r["id"]: r for r in records}

    gold = [r for r in records if r["method"] == "gold_embed"]
    print(f"gold_embed to fix: {len(gold)}", flush=True)

    bit_gold = [(r["id"], json.loads((PROB_DIR / (r["id"]+".jsonl")).read_text()))
                for r in gold if r["category"] == "bit_manipulation"]
    crypto_gold = [(r["id"], json.loads((PROB_DIR / (r["id"]+".jsonl")).read_text()))
                   for r in gold if r["category"] in ("cryptarithm_deduce", "cryptarithm_guess")]

    workers = 8

    # ── bit_manipulation → tt_embed ──────────────────────────────────────────────
    bit_ok = bit_fail = 0
    if bit_gold:
        with Pool(workers) as pool:
            for pid, code, method in pool.imap_unordered(_process_bit, bit_gold):
                if code is not None:
                    record_by_id[pid].update(python_solver=code, method=method,
                                             verified=True, error="")
                    bit_ok += 1
                else:
                    bit_fail += 1
    print(f"bit_manipulation: ok={bit_ok}, fail={bit_fail}", flush=True)

    # ── cryptarithm → crypto_embed / csp_template ────────────────────────────────
    crypto_embed_count = csp_count = 0
    t0 = time.monotonic()
    n_done = 0

    with Pool(workers) as pool:
        for pid, code, method in pool.imap_unordered(_process_crypto, crypto_gold, chunksize=1):
            n_done += 1
            record_by_id[pid].update(
                python_solver=code,
                method=method,
                verified=(method == "crypto_embed"),
                error="" if method == "crypto_embed" else "csp_fallback",
            )
            if method == "crypto_embed":
                crypto_embed_count += 1
            else:
                csp_count += 1
            if n_done % 50 == 0:
                elapsed = time.monotonic() - t0
                print(f"  [{n_done}/{len(crypto_gold)}] crypto_embed={crypto_embed_count}, "
                      f"csp_template={csp_count}, elapsed={elapsed:.0f}s", flush=True)

    print(f"cryptarithm: crypto_embed={crypto_embed_count}, csp_template={csp_count}", flush=True)

    # ── write ────────────────────────────────────────────────────────────────────
    with OUT.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    methods = Counter(r["method"] for r in records)
    verified = sum(1 for r in records if r["verified"])
    print(f"\nFinal: {verified}/{len(records)} verified", flush=True)
    print(f"Methods: {dict(methods)}", flush=True)


if __name__ == "__main__":
    main()
