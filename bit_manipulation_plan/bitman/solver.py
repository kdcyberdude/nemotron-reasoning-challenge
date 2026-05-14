"""Brute-force operator-DAG solver up to depth K (training-time oracle, axis 7).

Strategy:
- Iterative deepening over depth d ∈ {1..max_depth}.
- At depth d, BFS over all (op, args, n) combinations layer-by-layer.
- Dedup intermediate wires by truth-table signature.
- Match against demo partial truth-table; first DAG whose truth-table satisfies
  every demo wins.

Bounded by:
- time_budget_s (wall clock).
- 5,000-state cap per BFS layer (keeps memory finite for d > 3).

This is *not* an exhaustive theoretical solver. It's a "good enough" oracle
that recovers most L1/L2 puzzles in seconds and a substantial fraction of L3
within ~1 minute.
"""
from __future__ import annotations

import time
from itertools import product
from typing import Optional, Sequence, Tuple

from bit_manipulation_plan.bitman import operators as op
from bit_manipulation_plan.bitman.dag import DAG, OperatorNode


_SOLVE_CONSTS = [0x00, 0x01, 0x0F, 0x10, 0x33, 0x3C, 0x55, 0x5A, 0x80, 0xA5, 0xAA, 0xC3, 0xCC, 0xF0, 0xFF]
_FANOUT_CAP = 5000


def _demos_to_partial_tt(demos: Sequence[Tuple[int, int]]) -> dict[int, int]:
    return {inp: (out & 0xFF) for inp, out in demos}


def _input_tt() -> tuple[int, ...]:
    return tuple(range(256))


def _const_tt(c: int) -> tuple[int, ...]:
    return (c,) * 256


def _matches_demos(candidate_tt: tuple[int, ...], partial: dict[int, int]) -> bool:
    return all(candidate_tt[inp] == out for inp, out in partial.items())


def _arg_pool_refs(n_wires: int) -> list[str]:
    """All wire/input refs we can use as args (excluding constants)."""
    return ["input"] + [f"w{i}" for i in range(n_wires)]


def _enumerate_candidates(op_name: str, n_wires: int):
    """Yield (args_tuple, n) combinations for this op at the current BFS depth."""
    meta = op.OP_TABLE[op_name]
    if op_name == "mask":
        # mask is (src, const)
        for src in _arg_pool_refs(n_wires):
            for c in _SOLVE_CONSTS:
                yield (src, f"const:0x{c:02X}"), 0
        return
    arity = meta["arity"]
    if arity == 1:
        if meta.get("has_n"):
            for src in _arg_pool_refs(n_wires):
                for n in meta["n_range"]:
                    yield (src,), n
        else:
            for src in _arg_pool_refs(n_wires):
                yield (src,), 0
        return
    # arity 2 or 3 — pool is wire refs + constants
    pool = _arg_pool_refs(n_wires) + [f"const:0x{c:02X}" for c in _SOLVE_CONSTS]
    if arity == 2:
        for a, b in product(pool, pool):
            yield (a, b), 0
    else:  # arity 3
        for a, b, c in product(pool, pool, pool):
            yield (a, b, c), 0


def _compute_wire_tt(op_name: str, n: int, arg_tts: list[tuple[int, ...]]) -> tuple[int, ...]:
    meta = op.OP_TABLE[op_name]
    fn = meta["fn"]
    if meta.get("has_n"):
        return tuple(fn(arg_tts[0][x], n) for x in range(256))
    return tuple(fn(*[r[x] for r in arg_tts]) for x in range(256))


def solve(
    demos: Sequence[Tuple[int, int]],
    max_depth: int = 4,
    time_budget_s: float = 60.0,
) -> Optional[DAG]:
    partial = _demos_to_partial_tt(demos)
    if not partial:
        return None
    start = time.time()

    # Quick check: identity
    id_tt = _input_tt()
    if _matches_demos(id_tt, partial):
        return DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x00"))])

    for depth in range(1, max_depth + 1):
        if time.time() - start > time_budget_s:
            return None
        # BFS state: (env mapping wire-ref → 256-tuple TT, dag-built-so-far)
        envs: list[dict[str, tuple[int, ...]]] = [{"input": id_tt}]
        dags: list[DAG] = [DAG(nodes=[])]
        for step in range(depth):
            new_envs: list[dict[str, tuple[int, ...]]] = []
            new_dags: list[DAG] = []
            for env, dag in zip(envs, dags):
                if time.time() - start > time_budget_s:
                    return None
                for op_name in op.OP_TABLE:
                    for args, n in _enumerate_candidates(op_name, n_wires=step):
                        if time.time() - start > time_budget_s:
                            return None
                        # Resolve args to TTs
                        arg_tts: list[tuple[int, ...]] = []
                        bad = False
                        for a in args:
                            if a.startswith("const:"):
                                arg_tts.append(_const_tt(int(a.split(":")[1], 16)))
                            else:
                                t = env.get(a)
                                if t is None:
                                    bad = True
                                    break
                                arg_tts.append(t)
                        if bad:
                            continue
                        tt = _compute_wire_tt(op_name, n, arg_tts)
                        node = OperatorNode(op=op_name, args=args, n=n)
                        # If this is the final step, check match
                        if step == depth - 1 and _matches_demos(tt, partial):
                            return DAG(nodes=dag.nodes + [node])
                        # Otherwise, keep state
                        new_env = dict(env)
                        new_env[f"w{step}"] = tt
                        new_envs.append(new_env)
                        new_dags.append(DAG(nodes=dag.nodes + [node]))
            # Aggressive prune: dedup new wires by TT signature, cap fan-out
            if len(new_envs) > _FANOUT_CAP:
                seen: set[tuple[int, ...]] = set()
                kept_envs: list[dict[str, tuple[int, ...]]] = []
                kept_dags: list[DAG] = []
                for e, d in zip(new_envs, new_dags):
                    sig = e[f"w{step}"]
                    if sig in seen:
                        continue
                    seen.add(sig)
                    kept_envs.append(e)
                    kept_dags.append(d)
                    if len(kept_envs) >= _FANOUT_CAP:
                        break
                envs, dags = kept_envs, kept_dags
            else:
                envs, dags = new_envs, new_dags
            if not envs:
                break  # no states left to expand
    return None
