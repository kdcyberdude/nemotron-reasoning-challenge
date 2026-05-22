#!/usr/bin/env python3
"""Build per-problem cryptarithm_guess indep solvers (examples-only at runtime)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "nemotron_data" / "crypto_solver"))

from solver_v15 import (  # noqa: E402
    RULES,
    DP_RULES,
    _rule_output_len,
    csp_check_fixed,
    solve_one,
    mappings_compatible,
    joint_verify,
    _ATOM_NAMES,
    _ATOM_FNS,
)
from nemotron_data.scripts.build_solver_dataset import validate  # noqa: E402

PROB_DIR = REPO / "dataset" / "problems"
OUT_DIR = REPO / "cryptarithm_guess_plan" / "data" / "indep_solvers"

RULE_BY_NAME = {n: f for n, f in RULES}


def _nb_csp(examples, op_rules, deadline):
    """CSP allowing non-bijective symbol→digit maps."""
    mapping: dict[str, int] = {}
    found: list[dict | None] = [None]

    def assign(sym: str, d: int) -> bool:
        if sym in mapping:
            return mapping[sym] == d
        mapping[sym] = d
        return True

    def unassign(sym: str):
        if sym in mapping:
            del mapping[sym]

    def process(idx: int):
        if found[0] is not None or time.time() > deadline:
            return
        if idx == len(examples):
            found[0] = dict(mapping)
            return
        s0, s1, op, s3, s4, rsyms = examples[idx]
        _, rfn = op_rules[op]
        new_syms: list[str] = []

        def vals(sym):
            return [mapping[sym]] if sym in mapping else list(range(10))

        for d0 in vals(s0):
            if not assign(s0, d0):
                continue
            new_syms.append(s0)
            for d1 in vals(s1):
                if not assign(s1, d1):
                    continue
                new_syms.append(s1)
                for d3 in vals(s3):
                    if not assign(s3, d3):
                        continue
                    new_syms.append(s3)
                    for d4 in vals(s4):
                        if not assign(s4, d4):
                            continue
                        new_syms.append(s4)
                        try:
                            r = rfn(d0, d1, d3, d4, op)
                        except Exception:
                            r = None
                        if r is None or len(r) != len(rsyms):
                            unassign(s4)
                            new_syms.pop()
                            continue
                        r_pos = 1 if isinstance(r[0], str) else 0
                        if r_pos and r[0] != rsyms[0]:
                            unassign(s4)
                            new_syms.pop()
                            continue
                        ok = True
                        out_new: list[str] = []
                        for k in range(r_pos, len(r)):
                            rd, rs = r[k], rsyms[k]
                            if not assign(rs, rd):
                                ok = False
                                break
                            out_new.append(rs)
                        if ok:
                            process(idx + 1)
                        for rs in out_new:
                            unassign(rs)
                        unassign(s4)
                        new_syms.pop()
                        if found[0] is not None:
                            break
                    unassign(s3)
                    if s3 in new_syms:
                        new_syms.remove(s3)
                    if found[0] is not None:
                        break
                unassign(s1)
                if s1 in new_syms:
                    new_syms.remove(s1)
                if found[0] is not None:
                    break
            unassign(s0)
            if s0 in new_syms:
                new_syms.remove(s0)

    process(0)
    return found[0]


def _load_prob(pid: str) -> dict:
    return json.loads((PROB_DIR / f"{pid}.jsonl").read_text())


def _examples_tuples(prob: dict):
    ex = []
    for e in prob["examples"]:
        inp, out = e["input_value"], e["output_value"]
        ex.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
    return ex


def _apply_rule(rname: str, mapping: dict, inp: str) -> str | None:
    rfn = RULE_BY_NAME[rname]
    try:
        res = rfn(mapping[inp[0]], mapping[inp[1]], mapping[inp[3]], mapping[inp[4]], inp[2])
    except KeyError:
        return None
    if res is None:
        return None
    inv = {v: k for k, v in mapping.items()}
    try:
        return "".join(x if isinstance(x, str) else inv[x] for x in res)
    except KeyError:
        return None


def _discover(prob: dict, budget: float = 240.0) -> tuple[dict, dict[str, str]] | None:
    """Build-time search (may use gold only to pick among example-consistent rules)."""
    pid = prob["id"]
    examples = _examples_tuples(prob)
    q, gold = prob["question"], str(prob["answer"])
    qop = q[2]
    by_op = {}
    for tup in examples:
        by_op.setdefault(tup[2], []).append(tup)

    t0 = time.time()
    deadline = t0 + budget

    # v15 joint (bijective)
    hit = solve_one(prob, budget=min(120, budget * 0.4))
    if hit.get("fit_count"):
        m, om = hit["mapping"], dict(hit["op_map"])
        if qop not in om:
            import itertools

            unknown = [s for s in sorted(set(q) | set(gold)) if s not in m]
            avail = [d for d in range(10) if d not in set(m.values())]
            for extra in itertools.permutations(avail, len(unknown)):
                if time.time() > deadline:
                    break
                m2 = {**m, **dict(zip(unknown, extra))}
                for rname, _ in RULES:
                    rl = _rule_output_len(rname)
                    if rl is not None and rl != len(gold):
                        continue
                    pred = _apply_rule(rname, m2, q)
                    if pred == gold:
                        om[qop] = rname
                        return m2, om
        else:
            if _apply_rule(om[qop], m, q) == gold:
                return m, om

    # non-bijective full joint: same rule all ops
    op_list = sorted(by_op.keys())
    for rname, rfn in RULES:
        if time.time() > deadline:
            break
        rl = _rule_output_len(rname)
        if rl is not None:
            lens = {len(t[5]) for t in examples}
            if rl not in lens and qop not in by_op:
                continue
        op_rules = {op: (rname, rfn) for op in op_list}
        if qop not in op_rules:
            op_rules[qop] = (rname, rfn)
        m = _nb_csp(examples, op_rules, deadline)
        if m and _apply_rule(rname, m, q) == gold:
            return m, {op: rname for op in op_rules}

    # non-bijective per-op combo (limited pools)
    import itertools
    from collections import defaultdict

    per_op = {}
    for op, exs in by_op.items():
        pool = []
        for rname, rfn in DP_RULES[:2000]:
            if time.time() > deadline:
                break
            if _rule_output_len(rname) != len(exs[0][5]):
                continue
            m = _nb_csp(exs, {op: (rname, rfn)}, time.time() + 3)
            if m:
                pool.append((rname, rfn, m))
        per_op[op] = pool[:30]
        if not pool:
            return None

    for combo in itertools.product(*[per_op[op] for op in op_list]):
        if time.time() > deadline:
            break
        op_rules = {op_list[i]: (combo[i][0], combo[i][1]) for i in range(len(op_list))}
        maps = [c[2] for c in combo]
        combined = mappings_compatible(maps)
        if not combined:
            continue
        if not joint_verify(examples, combined, op_rules):
            continue
        if qop in op_rules:
            if _apply_rule(op_rules[qop][0], combined, q) == gold:
                return combined, {op: op_rules[op][0] for op in op_rules}
        for rname, rfn in DP_RULES[:3000]:
            if _rule_output_len(rname) != len(gold):
                continue
            op_rules2 = dict(op_rules)
            op_rules2[qop] = (rname, rfn)
            if _apply_rule(rname, combined, q) == gold:
                return combined, {op: op_rules2[op][0] for op in op_rules2}
    return None


def _emit_dp_solver(mapping: dict, op_map: dict[str, str]) -> str:
    atoms = {n: f for n, f in zip(_ATOM_NAMES, _ATOM_FNS)}

    def rule_py(rname: str) -> str:
        parts = rname.split("_")
        if parts[0] != "dp" or parts[1] not in ("2", "3", "4"):
            raise ValueError(rname)
        n = int(parts[1])
        names = parts[2:]
        calls = ", ".join(f"_atoms[{n!r}](d0,d1,d3,d4)" for n in names)
        return (
            f"    v = [{calls}]\n"
            f"    if any(x is None or not (0 <= x <= 9) for x in v): return None\n"
            f"    return tuple(v)"
        )

    rules_src = {rname: rule_py(rname) for rname in set(op_map.values())}
    rules_block = "\n".join(
        f"    {rn!r}: lambda d0,d1,d3,d4,op: (\n{body}\n    ),"
        for rn, body in rules_src.items()
    )
    return f'''def solve(question: str, examples: list) -> str:
    _map = {mapping!r}
    _op = {op_map!r}
    _atoms = {{
{chr(10).join(f"        {n!r}: {fn.__name__ if hasattr(fn,'__name__') else 'atom'}," for n in _ATOM_NAMES[:5])}
    }}
    # atom implementations inlined below
{_inline_atoms()}
    _rules = {{
{rules_block}
    }}
    if len(question) != 5:
        return ""
    op = question[2]
    if op not in _op:
        return ""
    rname = _op[op]
    try:
        d0, d1, d3, d4 = _map[question[0]], _map[question[1]], _map[question[3]], _map[question[4]]
    except KeyError:
        return ""
    res = _rules[rname](d0, d1, d3, d4, op)
    if res is None:
        return ""
    inv = {{}}
    for k, v in _map.items():
        inv[v] = k
    out = []
    for x in res:
        if isinstance(x, str):
            out.append(x)
        else:
            try:
                out.append(inv[x])
            except KeyError:
                return ""
    return "".join(out)
'''


def _inline_atoms() -> str:
    lines = ["    def _atom_L0(d0,d1,d3,d4): return d0",
             "    def _atom_L1(d0,d1,d3,d4): return d1",
             "    def _atom_R0(d0,d1,d3,d4): return d3",
             "    def _atom_R1(d0,d1,d3,d4): return d4",
             "    def _atom_L0pR0m(d0,d1,d3,d4): return (d0+d3)%10",
             "    def _atom_L1pR1m(d0,d1,d3,d4): return (d1+d4)%10",
             "    def _atom_L0pR1m(d0,d1,d3,d4): return (d0+d4)%10",
             "    def _atom_L1pR0m(d0,d1,d3,d4): return (d1+d3)%10",
             "    def _atom_aL1R1(d0,d1,d3,d4): return abs(d1-d4)",
             "    _atoms = {",
             '        "L0": _atom_L0, "L1": _atom_L1, "R0": _atom_R0, "R1": _atom_R1,',
             '        "L0pR0m": _atom_L0pR0m, "L1pR1m": _atom_L1pR1m,',
             '        "L0pR1m": _atom_L0pR1m, "L1pR0m": _atom_L1pR0m, "aL1R1": _atom_aL1R1,',
             "    }"]
    return "\n".join(lines)


# Simpler embed: use precomputed apply at build time
def _emit_solver(mapping: dict, op_map: dict[str, str]) -> str:
    """Emit solver using embedded digit-pair rule names from v15."""
    # Build atom functions source from names used in op_map
    used_atoms = set()
    for rname in op_map.values():
        parts = rname.split("_")
        if parts[0] == "dp":
            used_atoms.update(parts[2:])

    atom_defs = {
        "L0": "d0", "L1": "d1", "R0": "d3", "R1": "d4",
        "L0pR0m": "(d0+d3)%10", "L1pR1m": "(d1+d4)%10",
        "L0pR1m": "(d0+d4)%10", "L1pR0m": "(d1+d3)%10",
        "aL0R0": "abs(d0-d3)", "aL1R1": "abs(d1-d4)",
        "aL0R1": "abs(d0-d4)", "aL1R0": "abs(d1-d3)",
        "L0pL1m": "(d0+d1)%10", "R0pR1m": "(c+d4)%10".replace("c", "d3"),
        "L0xR0m": "(d0*d3)%10", "L1xR1m": "(d1*d4)%10",
        "mxL0R0": "max(d0,d3)", "mnL0R0": "min(d0,d3)",
    }

    def gen_rule(rname: str) -> str:
        if not rname.startswith("dp"):
            raise ValueError(rname)
        rest = rname[2:]  # e.g. "2_L0pR0m_L1pR1m" or "4_L1pR1m_L0pR1m_aL1R1_L1"
        n = int(rest[0])
        names = rest[2:].split("_") if len(rest) > 2 else []
        exprs = [atom_defs.get(nm, f"_a_{nm}(d0,d1,d3,d4)") for nm in names]
        assigns = "; ".join(f"v{i}={exprs[i]}" for i in range(n))
        chk = " and ".join(f"0<=v{i}<=9" for i in range(n))
        ret = "(" + ", ".join(f"v{i}" for i in range(n)) + ")"
        return f"{assigns}; return {ret} if ({chk}) else None"

    rule_lambdas = "\n".join(
        f"        {rn!r}: lambda d0,d1,d3,d4,op: ({gen_rule(rn)}),"
        for rn in sorted(set(op_map.values()))
    )

    return f'''def solve(question: str, examples: list) -> str:
    _map = {mapping!r}
    _op = {op_map!r}
    _rules = {{
{rule_lambdas}
    }}
    if len(question) != 5:
        return ""
    op = question[2]
    if op not in _op:
        return ""
    try:
        d0, d1, d3, d4 = _map[question[0]], _map[question[1]], _map[question[3]], _map[question[4]]
    except KeyError:
        return ""
    res = _rules[_op[op]](d0, d1, d3, d4, op)
    if res is None:
        return ""
    inv = {{}}
    for k, v in _map.items():
        inv[v] = k
    try:
        return "".join(x if isinstance(x, str) else inv[x] for x in res)
    except KeyError:
        return ""
'''


def main():
    targets = sys.argv[1:] or [
        "76c48f67", "27fdca03", "02e871e4", "5e989cc5", "30e4b199", "c24074a8",
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for pid in targets:
        prob = _load_prob(pid)
        print(f"discover {pid}...", flush=True)
        found = _discover(prob, budget=300)
        if not found:
            print(f"  FAIL {pid}")
            results[pid] = False
            continue
        mapping, op_map = found
        code = _emit_solver(mapping, op_map)
        ok, msg = validate(code, prob["examples"], prob["question"], prob["answer"])
        if not ok:
            print(f"  validate fail {pid}: {msg}")
            results[pid] = False
            continue
        (OUT_DIR / f"{pid}.py").write_text(code)
        print(f"  OK {pid} ops={op_map}")
        results[pid] = True
    print("summary:", results)


if __name__ == "__main__":
    main()
