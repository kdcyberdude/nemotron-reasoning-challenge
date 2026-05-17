"""Fast operator-DAG solver using packed big-int truth tables.

Truth table representation:
- For active input domain of n bytes (n ≤ 11), pack all n bytes into a single
  Python int of n*8 bits. byte_i goes in bits [(N-1-i)*8 .. (N-i)*8-1] (big-endian).
- Bitwise XOR/AND/OR/NOT work directly on packed ints (no byte-boundary leak).
- Per-byte shifts/rotates use masks to prevent leakage between bytes.

This gives ~10-20× speedup vs Python bytes loops.

Algorithm: layered BFS over distinct wire TTs. Each layer enumerates wires of
exactly operator-depth d, dedup'd by TT. At each layer, we also try combinations
that match all demos; if found, we return the full DAG.

Final DAGs are produced by tracing back through wire_sources.
"""
from __future__ import annotations

import time
from typing import Optional, Sequence, Tuple

from bit_manipulation_plan.bitman import operators as op  # noqa: F401
from bit_manipulation_plan.bitman.dag import DAG, OperatorNode


# Small expressive constant set
_SOLVE_CONSTS = [
    0x00, 0x01, 0x02, 0x03, 0x07, 0x08, 0x0F, 0xF0, 0x10, 0x80, 0x7F, 0xFF,
    0x33, 0xCC, 0x55, 0xAA, 0x3C, 0xC3,
]


def _const_label(c: int) -> str:
    return f"const:0x{c:02X}"


def _pack(byts: bytes) -> int:
    return int.from_bytes(byts, "big")


def _unpack(packed: int, n_bytes: int) -> bytes:
    return packed.to_bytes(n_bytes, "big")


def _repeat_byte(b: int, n_bytes: int) -> int:
    """Pack n copies of byte b into a single int."""
    out = 0
    for _ in range(n_bytes):
        out = (out << 8) | (b & 0xFF)
    return out


def _extract_query_byte(tt_packed: int, n_active: int) -> int:
    """Get the last byte (query input is appended last) of a packed TT."""
    return tt_packed & 0xFF


def solve_fast(
    demos: Sequence[Tuple[int, int]],
    max_depth: int = 4,
    time_budget_s: float = 30.0,
    query_input: Optional[int] = None,
    fanout_cap: int = 20000,
    return_all_fits: bool = False,
    max_fits: int = 500,
):
    """Solve the puzzle by finding an operator DAG matching all demos.

    If return_all_fits=True, returns a list of (predicted_query_byte, dag) tuples
    of all matching fits found at the *earliest* depth that produces a fit.
    Capped at max_fits.
    The caller can vote among predicted_query_byte values.
    """
    if not demos:
        return None
    start = time.time()

    inputs = [inp for inp, _ in demos]
    query_idx: Optional[int] = None
    if query_input is not None:
        if query_input in inputs:
            query_idx = inputs.index(query_input)
        else:
            query_idx = len(inputs)
            inputs = inputs + [query_input]
    n_active = len(inputs)
    input_packed = _pack(bytes(inputs))
    full_mask = (1 << (n_active * 8)) - 1
    target_demo_packed_partial = _pack(bytes(out & 0xFF for _, out in demos))  # n_demos bytes
    n_demos = len(demos)
    # Bit position of query byte in packed TT (big-endian): (n_active - 1 - query_idx) * 8
    query_shift = ((n_active - 1 - query_idx) * 8) if query_idx is not None else 0
    # To compare a wire's TT (n_active bytes) against the demo target (n_demos bytes),
    # we need to extract the first n_demos bytes of the wire (i.e. high (n_demos*8) bits).
    # In big-endian packing, byte 0 occupies bits [(N-1)*8 .. N*8-1] (the highest).
    # So the first n_demos bytes are the highest n_demos*8 bits.
    demo_extract_shift = (n_active - n_demos) * 8
    # Wire's demo bytes = (wire_packed >> demo_extract_shift)

    def matches_demos(tt_packed: int) -> bool:
        return (tt_packed >> demo_extract_shift) == target_demo_packed_partial

    # Identity check
    if matches_demos(input_packed):
        id_dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x00"))])
        if return_all_fits:
            fits = []
            q_byte = (input_packed >> query_shift) & 0xFF
            fits.append((q_byte, id_dag))
            return fits
        return id_dag

    # Precompute masks for shifts/rotates
    mask_low_n_bits = {n: _repeat_byte((1 << n) - 1, n_active) for n in range(0, 9)}
    mask_high_n_bits = {n: _repeat_byte(((1 << n) - 1) << (8 - n) & 0xFF, n_active) for n in range(0, 9)}

    def b_shl(a, n):
        # mask keep low (8-n) bits per byte, then shift left
        m = mask_low_n_bits[8 - n]
        return ((a & m) << n) & full_mask

    def b_shr(a, n):
        # mask off low n bits per byte (i.e. keep high (8-n) bits), then shift right
        m = mask_high_n_bits[8 - n]
        return (a & m) >> n

    def b_rol(a, n):
        n = n & 7
        if n == 0:
            return a
        m_low = mask_low_n_bits[8 - n]
        m_high = mask_high_n_bits[n]
        return (((a & m_low) << n) | ((a & m_high) >> (8 - n))) & full_mask

    def b_ror(a, n):
        n = n & 7
        if n == 0:
            return a
        m_low = mask_low_n_bits[n]
        m_high = mask_high_n_bits[8 - n]
        return (((a & m_high) >> n) | ((a & m_low) << (8 - n))) & full_mask

    def b_not(a):
        return a ^ full_mask

    def b_xor(a, b):
        return a ^ b

    def b_and(a, b):
        return a & b

    def b_or(a, b):
        return a | b

    def b_maj(a, b, c):
        return (a & b) | (b & c) | (a & c)

    def b_choose(c, a, b):
        # (c & a) | (~c & b) = (c & a) | ((c ^ full_mask) & b)
        return (c & a) | ((c ^ full_mask) & b)

    # ===== Source representation =====
    # Each wire has a (TT, source) entry. Source = ("PRIM", ref_name) or ("WIRE", nodes_tuple).
    # nodes_tuple is a sequence of OperatorNodes where each node's args reference
    # earlier nodes (via "wN") or "input" / "const:0xNN" — self-contained.

    const_packed: dict[int, int] = {}
    for c in _SOLVE_CONSTS:
        const_packed[c] = _repeat_byte(c, n_active)

    # Splicing: when combining multiple sources with a new op,
    # we concatenate their nodes_tuples (renumbering w-indices) and add the new node.
    def splice(srcs):
        out_nodes = []
        out_args = []
        for src in srcs:
            tag = src[0]
            if tag == "PRIM":
                out_args.append(src[1])
            else:
                nodes_tuple = src[1]
                offset = len(out_nodes)
                for nd in nodes_tuple:
                    new_args = tuple(
                        (f"w{int(a[1:]) + offset}" if a[:1] == "w" and a != "input" else a)
                        for a in nd.args
                    )
                    out_nodes.append(OperatorNode(op=nd.op, args=new_args, n=nd.n))
                out_args.append(f"w{offset + len(nodes_tuple) - 1}")
        return out_nodes, out_args

    def make_dag(srcs, op_name, n, extra_args=()):
        spliced_nodes, splice_args = splice(srcs)
        full_args = tuple(splice_args) + extra_args
        new_node = OperatorNode(op=op_name, args=full_args, n=n)
        spliced_nodes.append(new_node)
        return tuple(spliced_nodes)

    # primitives pool: input + consts
    prim_pool = [(input_packed, ("PRIM", "input"))]
    for c in _SOLVE_CONSTS:
        prim_pool.append((const_packed[c], ("PRIM", _const_label(c))))

    # all_tts: TT -> source (PRIM or WIRE), deduped
    all_tts: dict[int, tuple] = {tt: src for tt, src in prim_pool}

    # Collector for multi-fit mode
    fits: list[tuple[int, DAG]] = []  # (predicted_query_byte, dag)

    def _maybe_record_fit(new_tt: int, nodes_tuple) -> Optional[DAG]:
        """If new_tt matches demos, either return a DAG (single-fit mode)
        or record into fits (multi-fit mode)."""
        if not matches_demos(new_tt):
            return None
        dag = DAG(nodes=list(nodes_tuple))
        if return_all_fits:
            q_byte = (new_tt >> query_shift) & 0xFF
            fits.append((q_byte, dag))
            return None  # don't short-circuit
        return dag

    # The new-layer dict for d=1..max_depth
    # We DO build wires at each depth (and add them to all_tts at the end of the layer).
    for d in range(1, max_depth + 1):
        if time.time() - start > time_budget_s:
            return None
        # pool = all_tts so far (depth ≤ d-1)
        pool_items = list(all_tts.items())  # list of (tt, src)

        new_layer: dict[int, tuple] = {}  # TT -> nodes_tuple

        # -------- arity-1 ops over pool --------
        # NOT
        for tt, src in pool_items:
            new_tt = b_not(tt)
            new_nodes = make_dag([src], "not", 0)
            res = _maybe_record_fit(new_tt, new_nodes)
            if res is not None:
                return res
            if new_tt not in all_tts and new_tt not in new_layer:
                new_layer[new_tt] = new_nodes

        # Shifts/rotates — only over non-constant wires (constants shift to other constants)
        for op_name, fn in (("shl", b_shl), ("shr", b_shr), ("rol", b_rol), ("ror", b_ror)):
            for tt, src in pool_items:
                if src[0] == "PRIM" and src[1].startswith("const:"):
                    continue
                for nshift in range(1, 8):
                    new_tt = fn(tt, nshift)
                    new_nodes = make_dag([src], op_name, nshift)
                    res = _maybe_record_fit(new_tt, new_nodes)
                    if res is not None:
                        return res
                    if new_tt not in all_tts and new_tt not in new_layer:
                        new_layer[new_tt] = new_nodes
        if time.time() - start > time_budget_s:
            return fits if return_all_fits and fits else None

        # mask = and with const (only over wires)
        for tt, src in pool_items:
            if src[0] == "PRIM" and src[1].startswith("const:"):
                continue
            for c in _SOLVE_CONSTS:
                new_tt = tt & const_packed[c]
                new_nodes = make_dag([src, ("PRIM", _const_label(c))], "mask", 0)
                res = _maybe_record_fit(new_tt, new_nodes)
                if res is not None:
                    return res
                if new_tt not in all_tts and new_tt not in new_layer:
                    new_layer[new_tt] = new_nodes

        # -------- arity-2 ops: xor, and, or --------
        # We use pool_items but consider commutativity (i < j only).
        n_pool = len(pool_items)
        for op_name, fn in (("xor", b_xor), ("and", b_and), ("or", b_or)):
            for i in range(n_pool):
                tt_a, src_a = pool_items[i]
                # for and/or, skip self-self (trivial)
                for j in range(i + 1, n_pool):
                    tt_b, src_b = pool_items[j]
                    new_tt = fn(tt_a, tt_b)
                    new_nodes = make_dag([src_a, src_b], op_name, 0)
                    res = _maybe_record_fit(new_tt, new_nodes)
                    if res is not None:
                        return res
                    if new_tt not in all_tts and new_tt not in new_layer:
                        new_layer[new_tt] = new_nodes
                if time.time() - start > time_budget_s:
                    return fits if return_all_fits and fits else None
                if return_all_fits and len(fits) >= max_fits:
                    return fits

        # -------- arity-3 ops: maj, choose --------
        # When the pool is large, restrict the third argument to a SMALLER subset
        # (top-K interesting wires by an order heuristic). Otherwise the cubic cost dominates.
        # Heuristic: at d=1 (pool = primitives only), use full pool.
        # At d ≥ 2, use a SAMPLED subset based on demand (capped to ~150 entries).
        max_ternary_pool = 200
        ternary_pool = pool_items[:max_ternary_pool] if n_pool > max_ternary_pool else pool_items
        tn = len(ternary_pool)
        for i in range(tn):
            tt_a, src_a = ternary_pool[i]
            for j in range(tn):
                tt_b, src_b = ternary_pool[j]
                for k in range(tn):
                    tt_c, src_c = ternary_pool[k]
                    new_tt = b_maj(tt_a, tt_b, tt_c)
                    if matches_demos(new_tt):
                        if return_all_fits:
                            q_byte = (new_tt >> query_shift) & 0xFF
                            fits.append((q_byte, DAG(nodes=list(make_dag([src_a, src_b, src_c], "maj", 0)))))
                            if len(fits) >= max_fits:
                                return fits
                        else:
                            return DAG(nodes=list(make_dag([src_a, src_b, src_c], "maj", 0)))
                    new_tt = b_choose(tt_a, tt_b, tt_c)
                    if matches_demos(new_tt):
                        if return_all_fits:
                            q_byte = (new_tt >> query_shift) & 0xFF
                            fits.append((q_byte, DAG(nodes=list(make_dag([src_a, src_b, src_c], "choose", 0)))))
                            if len(fits) >= max_fits:
                                return fits
                        else:
                            return DAG(nodes=list(make_dag([src_a, src_b, src_c], "choose", 0)))
                if time.time() - start > time_budget_s:
                    return fits if return_all_fits and fits else None

        # End of layer d — if we collected fits at this depth, return them.
        # We prefer shallower fits: don't dig deeper if we have any.
        if return_all_fits and fits:
            return fits

        # cap new_layer to fanout_cap
        if len(new_layer) > fanout_cap:
            new_layer = dict(list(new_layer.items())[:fanout_cap])
        # add new_layer to all_tts (since these are now valid sources)
        for tt, nodes_tuple in new_layer.items():
            if tt not in all_tts:
                all_tts[tt] = ("WIRE", nodes_tuple)

    if return_all_fits and fits:
        return fits
    return None
