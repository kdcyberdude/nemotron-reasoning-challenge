"""Per-bit-recipe puzzle generator matching huikang's natural distribution.

Each output bit k is computed from input bits via a `family` operation
applied to a `primary` and `secondary` source bit position.

Families (from huikang's reasoners/bit_manipulation.py):
- I        : identity     out[k] = in[primary[k]]
- NOT      : inverse      out[k] = 1 - in[primary[k]]
- 0, 1     : constants    out[k] = 0 or 1
- XOR      : in[p] XOR in[s]
- AND      : in[p] AND in[s]
- OR       : in[p] OR in[s]
- AND-NOT  : in[p] AND (NOT in[s])
- OR-NOT   : in[p] OR  (NOT in[s])
- XOR-NOT  : in[p] XOR (NOT in[s])

Bit-indexing convention (matches huikang): bit 0 is the leftmost (MSB) when
the byte is written as an 8-character binary string. So 0b01010001 ↔
"01010001" with positions [0..7] left-to-right, position 0 = bit value 0.

Puzzles are generated in three modes:
- "strided": ONE family, primary[k] = (p0 + k) % 8, secondary[k] = (s0 + k) % 8.
- "mixed":   each bit position has its own (family, primary, secondary).
- "partial": strided run covering k ∈ {a..b}, defaults (constant 1) elsewhere.

A `PerBitRule` stores 8 (family, primary, secondary) tuples; the executor
runs the rule on any 8-bit input.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple


# Families in the order huikang uses (SECTION_ORDER).
UNARY_FAMILIES = ("I", "NOT")
CONSTANT_FAMILIES = ("0", "1")
SYM_FAMILIES = ("XOR", "OR", "AND")
ASYM_FAMILIES = ("AND-NOT", "XOR-NOT", "OR-NOT")
PAIR_FAMILIES = SYM_FAMILIES + ASYM_FAMILIES
ALL_FAMILIES = UNARY_FAMILIES + CONSTANT_FAMILIES + PAIR_FAMILIES

N_BITS = 8


@dataclass(frozen=True)
class BitRule:
    """Per-bit recipe: how output bit k is computed."""
    family: str
    primary: Optional[int]      # source bit index for primary operand (None for constants)
    secondary: Optional[int]    # source bit index for secondary operand (only for PAIR_FAMILIES)


@dataclass(frozen=True)
class PerBitRule:
    """A complete 8-bit recipe: one BitRule per output position."""
    bits: Tuple[BitRule, ...]  # length 8

    def __post_init__(self):
        assert len(self.bits) == N_BITS


def _eval_binary(a: int, b: int, family: str) -> int:
    """Return the bit produced by `family` applied to bits a and b."""
    if family in ("AND", "AND-NOT"):
        return 1 if a == 1 and b == 1 else 0
    if family in ("OR", "OR-NOT"):
        return 1 if a == 1 or b == 1 else 0
    if family in ("XOR", "XOR-NOT"):
        return 1 if a != b else 0
    raise ValueError(f"Unsupported pair family: {family}")


def _eval_bit_rule(rule: BitRule, input_byte: int) -> int:
    """Apply a single-bit rule to an 8-bit input. Returns 0 or 1."""
    f = rule.family
    if f == "I":
        return _bit_at(input_byte, rule.primary)  # type: ignore[arg-type]
    if f == "NOT":
        return 1 - _bit_at(input_byte, rule.primary)  # type: ignore[arg-type]
    if f == "0":
        return 0
    if f == "1":
        return 1
    a = _bit_at(input_byte, rule.primary)  # type: ignore[arg-type]
    b = _bit_at(input_byte, rule.secondary)  # type: ignore[arg-type]
    if f.endswith("-NOT"):
        b = 1 - b
    base_family = f.replace("-NOT", "") if f.endswith("-NOT") else f
    return _eval_binary(a, b, base_family if f not in ("AND-NOT", "OR-NOT", "XOR-NOT") else f)


def _bit_at(byte_val: int, position: int) -> int:
    """Return bit at position (0=MSB, 7=LSB) of an 8-bit value."""
    # bit 0 = MSB → shift right by (7 - position)
    return (byte_val >> (7 - position)) & 1


def execute(rule: PerBitRule, input_byte: int) -> int:
    """Run a PerBitRule on an 8-bit input. Returns the 8-bit output."""
    out = 0
    for k, br in enumerate(rule.bits):
        bit_val = _eval_bit_rule(br, input_byte)
        # output bit at position k: shift left by (7 - k)
        out |= (bit_val & 1) << (7 - k)
    return out


def truth_table(rule: PerBitRule) -> bytes:
    return bytes(execute(rule, x) for x in range(256))


def truth_table_hash(rule: PerBitRule) -> str:
    return hashlib.sha256(truth_table(rule)).hexdigest()


def _sample_pair_family_rule(rng: random.Random, primary: int, secondary: int) -> BitRule:
    return BitRule(family=rng.choice(PAIR_FAMILIES), primary=primary, secondary=secondary)


def sample_strided_rule(rng: random.Random) -> PerBitRule:
    """Same family + stride-+1 source indices across all 8 bits.

    primary[k] = (p0 + k) % 8;  secondary[k] = (s0 + k) % 8
    """
    family = rng.choice(PAIR_FAMILIES)
    p0 = rng.randint(0, N_BITS - 1)
    s0 = rng.randint(0, N_BITS - 1)
    bits = tuple(
        BitRule(family=family, primary=(p0 + k) % N_BITS, secondary=(s0 + k) % N_BITS)
        for k in range(N_BITS)
    )
    return PerBitRule(bits=bits)


def sample_mixed_rule(rng: random.Random) -> PerBitRule:
    """Each bit has its own (family, primary, secondary). No stride enforced."""
    bits: list[BitRule] = []
    for _ in range(N_BITS):
        f = rng.choice(PAIR_FAMILIES)
        bits.append(BitRule(
            family=f,
            primary=rng.randint(0, N_BITS - 1),
            secondary=rng.randint(0, N_BITS - 1),
        ))
    return PerBitRule(bits=tuple(bits))


def sample_partial_strided_rule(rng: random.Random) -> PerBitRule:
    """Strided run on a sub-range; other positions get a constant '1'."""
    family = rng.choice(PAIR_FAMILIES)
    p0 = rng.randint(0, N_BITS - 1)
    s0 = rng.randint(0, N_BITS - 1)
    # Run covers bits [a..b] inclusive
    a = rng.randint(0, N_BITS - 3)
    b = rng.randint(a + 2, N_BITS - 1)
    bits: list[BitRule] = []
    for k in range(N_BITS):
        if a <= k <= b:
            offset = k - a
            bits.append(BitRule(
                family=family,
                primary=(p0 + offset) % N_BITS,
                secondary=(s0 + offset) % N_BITS,
            ))
        else:
            bits.append(BitRule(family="1", primary=None, secondary=None))
    return PerBitRule(bits=tuple(bits))


def sample_unary_or_constant_rule(rng: random.Random) -> PerBitRule:
    """Identity / NOT / Constant pattern (uncommon in the corpus but legal)."""
    mode = rng.choice(["I", "NOT", "0", "1"])
    if mode in ("0", "1"):
        bits = tuple(BitRule(family=mode, primary=None, secondary=None) for _ in range(N_BITS))
    else:
        # Strided unary
        p0 = rng.randint(0, N_BITS - 1)
        bits = tuple(
            BitRule(family=mode, primary=(p0 + k) % N_BITS, secondary=None)
            for k in range(N_BITS)
        )
    return PerBitRule(bits=bits)


MODE_WEIGHTS = (
    ("strided", 60),
    ("mixed", 20),
    ("partial", 15),
    ("unary_or_const", 5),
)


def _pick_mode(rng: random.Random) -> str:
    """Weighted choice of generation mode."""
    total = sum(w for _, w in MODE_WEIGHTS)
    r = rng.randint(0, total - 1)
    cumulative = 0
    for m, w in MODE_WEIGHTS:
        cumulative += w
        if r < cumulative:
            return m
    return MODE_WEIGHTS[-1][0]


def sample_rule(rng: random.Random, mode: Optional[str] = None) -> Tuple[PerBitRule, str]:
    """Return (rule, mode_used) — caller knows exactly which mode produced this rule."""
    if mode is None:
        mode = _pick_mode(rng)
    if mode == "strided":
        return sample_strided_rule(rng), mode
    if mode == "mixed":
        return sample_mixed_rule(rng), mode
    if mode == "partial":
        return sample_partial_strided_rule(rng), mode
    if mode == "unary_or_const":
        return sample_unary_or_constant_rule(rng), mode
    raise ValueError(f"Unknown mode: {mode}")


@dataclass(frozen=True)
class PerBitPuzzle:
    rule: PerBitRule
    demos: List[Tuple[int, int]]
    query_input: int
    query_output: int
    mode: str


def _is_constant_output(rule: PerBitRule) -> bool:
    tt = truth_table(rule)
    return len(set(tt)) == 1


def _is_identity_or_complement(rule: PerBitRule) -> bool:
    """Cheap heuristic: identity or its bitwise complement is uninteresting."""
    tt = truth_table(rule)
    return all(tt[x] == x for x in range(256)) or all(tt[x] == (~x) & 0xFF for x in range(256))


def generate_puzzle(
    rng: random.Random,
    n_demos: int = 8,
    mode: Optional[str] = None,
) -> PerBitPuzzle:
    while True:
        rule, actual_mode = sample_rule(rng, mode=mode)
        if _is_constant_output(rule):
            continue
        if _is_identity_or_complement(rule):
            continue
        tt = [execute(rule, x) for x in range(256)]
        # Sample distinct demo inputs + 1 query
        inputs = rng.sample(range(256), n_demos + 1)
        demos = [(x, tt[x]) for x in inputs[:n_demos]]
        q_in = inputs[n_demos]
        return PerBitPuzzle(
            rule=rule,
            demos=demos,
            query_input=q_in,
            query_output=tt[q_in],
            mode=actual_mode,
        )


def generate_corpus(
    rng: random.Random,
    target_n: int,
    n_demos: int = 8,
    max_attempts: int = 10000,
    mode: Optional[str] = None,
) -> List[PerBitPuzzle]:
    seen: set[str] = set()
    out: List[PerBitPuzzle] = []
    for _ in range(max_attempts):
        p = generate_puzzle(rng, n_demos=n_demos, mode=mode)
        h = truth_table_hash(p.rule)
        if h in seen:
            continue
        seen.add(h)
        out.append(p)
        if len(out) >= target_n:
            break
    return out
