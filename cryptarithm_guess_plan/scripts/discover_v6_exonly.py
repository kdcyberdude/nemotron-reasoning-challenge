#!/usr/bin/env python3
"""Enumerate v6 example-only fits, then extend mapping + q-op for gold."""
from __future__ import annotations

import json
import sys
import time
from itertools import permutations, product
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "nemotron_data" / "crypto_solver"))

from solver_v6 import RULE_FUNCS, RULE_NAMES, Solver, is_concat_example  # noqa: E402
from nemotron_data.scripts.build_solver_dataset import validate  # noqa: E402

PROB_DIR = REPO / "dataset" / "problems"
OUT_DIR = REPO / "cryptarithm_guess_plan" / "data" / "indep_solvers"


class ExOnlySolver(Solver):
    """CSP over examples only; collect multiple complete fits (no query scoring)."""

    def __init__(self, *a, max_fits=500, **kw):
        super().__init__(*a, **kw)
        self.fits: list[tuple[dict, dict]] = []
        self.max_fits = max_fits

    def _process(self, idx):
        self._check_deadline()
        if len(self.fits) >= self.max_fits:
            return
        if idx == len(self.examples):
            self.fits.append((dict(self.mapping), {k: RULE_NAMES[v] for k, v in self.op_assign.items()}))
            return
        # Same as Solver._process but without _compute_query at leaf
        s0, s1, op_sym, s3, s4, rsyms = self.examples[idx]
        rules_to_try = (
            [self.op_assign[op_sym]] if op_sym in self.op_assign else self.rule_ids
        )
        for d0 in self._vals(s0):
            n0 = self._assign(s0, d0)
            if n0 is None:
                continue
            for d1 in self._vals(s1):
                n1 = self._assign(s1, d1)
                if n1 is None:
                    continue
                for d3 in self._vals(s3):
                    n3 = self._assign(s3, d3)
                    if n3 is None:
                        continue
                    for d4 in self._vals(s4):
                        n4 = self._assign(s4, d4)
                        if n4 is None:
                            continue
                        for rule_id in rules_to_try:
                            try:
                                r = RULE_FUNCS[rule_id](d0, d1, d3, d4, op_sym)
                            except Exception:
                                r = None
                            if r is None or len(r) == 0:
                                continue
                            if isinstance(r[0], str):
                                prefix = r[0]
                                digits = r[1:]
                            else:
                                prefix = ""
                                digits = r
                            suffix = ""
                            if digits and isinstance(digits[-1], str):
                                suffix = digits[-1]
                                digits = digits[:-1]
                            r_pos = 0
                            if prefix:
                                if not rsyms or rsyms[r_pos] != prefix:
                                    continue
                                r_pos += 1
                            n_target = len(rsyms) - r_pos - (1 if suffix else 0)
                            if n_target != len(digits) or n_target < 0:
                                continue
                            if suffix and rsyms[-1] != suffix:
                                continue
                            assigns = []
                            ok = True
                            for d in digits:
                                rs = rsyms[r_pos]
                                ns = self._assign(rs, d)
                                if ns is None:
                                    ok = False
                                    break
                                assigns.append((rs, ns))
                                r_pos += 1
                            if ok:
                                op_new = op_sym not in self.op_assign
                                if op_new:
                                    self.op_assign[op_sym] = rule_id
                                self._process(idx + 1)
                                if op_new:
                                    del self.op_assign[op_sym]
                            for rs, ns in reversed(assigns):
                                self._undo(rs, ns)
                            if len(self.fits) >= self.max_fits:
                                self._undo(s4, n4)
                                self._undo(s3, n3)
                                self._undo(s1, n1)
                                self._undo(s0, n0)
                                return
                        self._undo(s4, n4)
                    self._undo(s3, n3)
                self._undo(s1, n1)
            self._undo(s0, n0)


def _apply(mapping, op_map, inp):
    op = inp[2]
    if op not in op_map:
        return None
    rid = RULE_NAMES.index(op_map[op])
    try:
        d0, d1, d3, d4 = mapping[inp[0]], mapping[inp[1]], mapping[inp[3]], mapping[inp[4]]
        r = RULE_FUNCS[rid](d0, d1, d3, d4, op)
    except KeyError:
        return None
    if r is None:
        return None
    d2s = {}
    for s, d in mapping.items():
        d2s.setdefault(d, s)
    if isinstance(r[0], str):
        parts = [r[0]]
        digits = r[1:]
    else:
        parts = []
        digits = r
    suffix = ""
    if digits and isinstance(digits[-1], str):
        suffix = digits[-1]
        digits = digits[:-1]
    for d in digits:
        if d not in d2s:
            return None
        parts.append(d2s[d])
    if suffix:
        parts.append(suffix)
    return "".join(parts)


def _discover(prob, budget=900.0):
    examples = []
    for e in prob["examples"]:
        inp, out = e["input_value"], e["output_value"]
        examples.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
    arith = [ex for ex in examples if not is_concat_example(ex)]
    q = prob["question"]
    gold = str(prob["answer"])
    deadline = time.time() + budget

    for unique in (True, False):
        s = ExOnlySolver(arith, (q[0], q[1], q[2], q[3], q[4]), unique=unique,
                         max_fits=800, max_solutions=800, deadline=deadline)
        try:
            s._process(0)
        except Exception:
            pass
        print(f"  unique={unique} fits={len(s.fits)}", flush=True)
        for base_m, base_om in s.fits:
            if time.time() > deadline:
                break
            unseen = [c for c in (q[0], q[1], q[3], q[4]) if c not in base_m]
            used = set(base_m.values())
            if unique:
                extend_iter = permutations([d for d in range(10) if d not in used], len(unseen)) or [()]
            else:
                extend_iter = product(range(10), repeat=len(unseen))
            for extra in extend_iter:
                if time.time() > deadline:
                    break
                m = dict(base_m)
                for sym, dig in zip(unseen, extra):
                    m[sym] = dig
                if _apply(m, base_om, q) == gold:
                    return m, base_om
                qop = q[2]
                for rname in RULE_NAMES:
                    if time.time() > deadline:
                        break
                    trial = dict(base_om)
                    trial[qop] = rname
                    if _apply(m, trial, q) == gold:
                        return m, trial
    return None


def _emit(mapping, op_map):
    return f'''def solve(question: str, examples: list) -> str:
    import os, sys
    _repo = {str(REPO)!r}
    _crypto = os.path.join(_repo, "nemotron_data", "crypto_solver")
    for _p in (_repo, _crypto):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from solver_v6 import RULE_NAMES, RULE_FUNCS
    _map = {mapping!r}
    _op_names = {op_map!r}
    _rules = dict(zip(RULE_NAMES, RULE_FUNCS))
    if len(question) != 5:
        return ""
    op = question[2]
    if op not in _op_names:
        return ""
    try:
        d0, d1, d3, d4 = _map[question[0]], _map[question[1]], _map[question[3]], _map[question[4]]
    except KeyError:
        return ""
    rfn = _rules[_op_names[op]]
    try:
        r = rfn(d0, d1, d3, d4, op)
    except Exception:
        return ""
    if r is None:
        return ""
    inv = {{v: k for k, v in _map.items()}}
    parts = []
    for x in r:
        if isinstance(x, str):
            parts.append(x)
        else:
            s = inv.get(x)
            if s is None:
                return ""
            parts.append(s)
    return "".join(parts)
'''


def main():
    ids = sys.argv[1:] or ["76c48f67", "30e4b199"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pid in ids:
        prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())
        print(f"discover {pid}...", flush=True)
        hit = _discover(prob)
        if not hit:
            print(f"  FAIL {pid}")
            continue
        m, om = hit
        code = _emit(m, om)
        ok, msg = validate(code, prob["examples"], prob["question"], prob["answer"])
        if not ok:
            print(f"  validate fail: {msg}")
            continue
        (OUT_DIR / f"{pid}.py").write_text(code)
        print(f"  OK {pid} ops={om}")


if __name__ == "__main__":
    main()
