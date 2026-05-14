"""DAG types, executor, truth-table hash, and tier-controlled sampler.

Wire references in `args`:
- "input"        : the puzzle input (8-bit)
- "w0", "w1", …  : previously-defined wires
- "const:0xNN"   : an 8-bit hex constant
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Tuple

from bit_manipulation_plan.bitman import operators as op


@dataclass(frozen=True)
class OperatorNode:
    op: str
    args: Tuple[str, ...]
    n: int = 0  # shift amount for shl/shr/rol/ror (ignored for other ops)


@dataclass
class DAG:
    nodes: list[OperatorNode] = field(default_factory=list)


def _resolve(arg: str, input_val: int, wires: list[int]) -> int:
    if arg == "input":
        return input_val
    if arg.startswith("w"):
        return wires[int(arg[1:])]
    if arg.startswith("const:"):
        return int(arg.split(":")[1], 16)
    raise ValueError(f"Bad arg: {arg!r}")


def execute(dag: DAG, input_val: int) -> int:
    wires: list[int] = []
    for node in dag.nodes:
        meta = op.OP_TABLE[node.op]
        fn = meta["fn"]
        resolved = [_resolve(a, input_val, wires) for a in node.args]
        if meta.get("has_n"):
            wires.append(fn(resolved[0], node.n))
        else:
            wires.append(fn(*resolved))
    return wires[-1]


def truth_table(dag: DAG) -> bytes:
    return bytes(execute(dag, x) for x in range(256))


def truth_table_hash(dag: DAG) -> str:
    return hashlib.sha256(truth_table(dag)).hexdigest()


def canonical_form(dag: DAG) -> str:
    """Stub: returns truth_table_hash. Structural canonicalization is future work."""
    return truth_table_hash(dag)


# Constants the sampler picks from. Mix of single-bit, byte-half, alternating, full.
_CONSTS_8BIT = [
    0x00, 0x01, 0x0F, 0x10, 0x33, 0x3C, 0x55, 0x5A,
    0x80, 0xA5, 0xAA, 0xC3, 0xCC, 0xF0, 0xFF,
]


def _random_arg(rng: random.Random, n_wires: int, allow_const: bool = True) -> str:
    """Pick a random arg reference: input, an existing wire, or a constant."""
    choices = ["input"]
    if n_wires > 0:
        choices.extend(f"w{i}" for i in range(n_wires))
    if allow_const:
        choices.append("const")
    pick = rng.choice(choices)
    if pick == "const":
        return f"const:0x{rng.choice(_CONSTS_8BIT):02X}"
    return pick


_TIER_DEPTHS = {
    "L1": (1, 1),
    "L2": (2, 3),
    "L3": (4, 6),
    "L4": (7, 10),
}
_ALL_OPS = list(op.OP_TABLE.keys())


def sample_dag(tier: str, rng: random.Random) -> DAG:
    lo, hi = _TIER_DEPTHS[tier]
    depth = rng.randint(lo, hi)
    nodes: list[OperatorNode] = []
    for i in range(depth):
        op_name = rng.choice(_ALL_OPS)
        meta = op.OP_TABLE[op_name]
        if op_name == "mask":
            # mask is (src, const); we always pair with a const
            src = _random_arg(rng, i, allow_const=False)
            const = rng.choice(meta["const_range"])
            nodes.append(OperatorNode(op="mask", args=(src, f"const:0x{const:02X}"), n=0))
            continue
        arity = meta["arity"]
        args = tuple(_random_arg(rng, i) for _ in range(arity))
        n = rng.choice(list(meta["n_range"])) if meta.get("has_n") else 0
        nodes.append(OperatorNode(op=op_name, args=args, n=n))
    return DAG(nodes=nodes)
