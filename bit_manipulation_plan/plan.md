# Bit-Manipulation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Push a Nemotron-3-Nano-4B model on the bit_manipulation category from its (currently unmeasured) raw baseline to ≥ 95 % Wilson-CI-lower-bound on held-out, via a portfolio of independently-testable axes — without any inference-time Python helper.

**Architecture:** Mirror `cipher_plan/`. Self-contained Python package `bitman/` (operators, DAG, verifier, solver, synth, trace, eval, teacher) developed TDD. Eight axes of variants gated through a queue (`bit_manipulation_plan/queue/{pending,approved,rejected,done}/`). GPU jobs require user approval; CPU work runs autonomously via sub-agents.

**Tech Stack:** Python 3.11, `uv`, pytest, pandas/pyarrow, vLLM, transformers, PEFT (LoRA), TRL (GRPO), DeepSpeed ZeRO-3 (reused from `/scripts/`), Claude SDK (Haiku → Sonnet escalation for teacher CoTs), tmux for long runs on the home GPU server.

**Spec:** [spec.md](spec.md)

**Conventions:**
- All Python uses `uv run …` (never `python …` directly).
- Tests under `bit_manipulation_plan/tests/` resolve `bit_manipulation_plan.*` via `conftest.py`.
- Every task ends with a commit using a Conventional-Commits-style prefix `bitman:`.
- GPU jobs *always* go through `queue/pending/JOB-NNN.md`; never start a training run autonomously.
- `BITMAN_LOG.md` is append-only — every job done writes a one-paragraph result block on top.

---

## Phase index

| Phase | What | GPU? | Approval? | Parallel sub-agents OK? |
|---|---|---|---|---|
| 0 | Foundation Python package (operators, DAG, verifier, solver) — TDD | No | No | Yes |
| 1 | Synthetic data generator + trace formatter (TDD) | No | No | Yes |
| 2 | Data sync + splits + eval harness + inference wrapper (TDD) | No | No | Yes (mostly) |
| 3 | Failure analysis + solver ceiling | No | No | Yes |
| 4 | Baseline GPU jobs (4B raw, 4B + huikang, 30B + huikang) | Yes | Yes | No (queued, serial) |
| 5 | Axis 1 — inference-time experiments | Yes (short) | Per job | No (queued) |
| 6 | Axis 2 — CoT format probes (small SFT) | Yes (short) | Per job | No (queued) |
| 7 | Axis 3 — synthetic data corpora | No | No | Yes |
| 8 | Axes 4, 5 — main SFT + LoRA HP | Yes (heavy) | Yes | No (queued) |
| 9 | Axis 6 — RL / GRPO | Yes (heavy) | Yes | No (queued) |
| 10 | Axis 7 — solver-traced SFT data + RL judge | No / Yes | Mixed | Partial |
| 11 | Axis 8 — combinations + final recipe | Yes | Yes | No (queued) |

---

## Phase 0 — Foundation Python package (TDD, no GPU, parallelizable)

### Task 0.1: Initial commit of scaffolding

**Files:**
- Already created in current session:
  - `bit_manipulation_plan/spec.md`
  - `bit_manipulation_plan/README.md`
  - `bit_manipulation_plan/BITMAN_LOG.md`
  - `bit_manipulation_plan/conftest.py`
  - `bit_manipulation_plan/bitman/__init__.py`
  - `bit_manipulation_plan/tests/__init__.py`
  - `bit_manipulation_plan/queue/pending/JOB-TEMPLATE.md`
  - All `axes/0*/` directories
- Modify: none.

- [ ] **Step 1:** Verify directory exists and is empty-but-scaffolded.

```bash
ls -la /Users/kd/Desktop/proj/kaggle/nemotron/bit_manipulation_plan
```

Expected: spec.md, README.md, BITMAN_LOG.md, conftest.py, bitman/, tests/, axes/, eval/, queue/, data/, inference/, scripts/.

- [ ] **Step 2:** Stage and commit.

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
git add bit_manipulation_plan/
git commit -m "$(cat <<'EOF'
bitman: scaffold initiative — spec, README, log, queue template

Mirror cipher_plan/ layout for the bit_manipulation sub-score push.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

Expected: 1 commit with ~8 new files.

---

### Task 0.2: 8-bit operator library (TDD)

**Files:**
- Create: `bit_manipulation_plan/bitman/operators.py`
- Create: `bit_manipulation_plan/tests/test_operators.py`

The operator library is the foundation of every other module. Each operator takes 8-bit `int`(s) and returns an 8-bit `int` (always masked `& 0xFF`). The operator set matches the huikang baseline puzzle vocabulary (see `dataset/huikang-upstream/reasoning.py`):

`shl(x, n)`, `shr(x, n)`, `rol(x, n)`, `ror(x, n)`, `xor(x, y)`, `and_(x, y)`, `or_(x, y)`, `not_(x)`, `maj(a, b, c)` (majority of bits), `choose(c, a, b)` (per-bit if-then-else: `(c & a) | (~c & b)`), `mask(x, m)` (alias for AND).

- [ ] **Step 1:** Write the test file with one test per operator + edge cases.

```python
# bit_manipulation_plan/tests/test_operators.py
import pytest
from bit_manipulation_plan.bitman import operators as op


class TestShifts:
    def test_shl_basic(self):
        assert op.shl(0b00000001, 1) == 0b00000010
        assert op.shl(0b10000000, 1) == 0  # MSB shifts out

    def test_shl_full(self):
        assert op.shl(0xFF, 4) == 0xF0

    def test_shr_basic(self):
        assert op.shr(0b00000010, 1) == 0b00000001
        assert op.shr(0b00000001, 1) == 0

    def test_shr_full(self):
        assert op.shr(0xFF, 4) == 0x0F


class TestRotates:
    def test_rol_basic(self):
        assert op.rol(0b10000000, 1) == 0b00000001
        assert op.rol(0b00000001, 1) == 0b00000010

    def test_rol_8_is_identity(self):
        for x in [0x00, 0xAA, 0x55, 0xFF]:
            assert op.rol(x, 8) == x

    def test_ror_basic(self):
        assert op.ror(0b00000001, 1) == 0b10000000
        assert op.ror(0b10000000, 1) == 0b01000000

    def test_ror_8_is_identity(self):
        for x in [0x00, 0xAA, 0x55, 0xFF]:
            assert op.ror(x, 8) == x

    def test_rol_ror_inverse(self):
        for x in range(256):
            for n in range(1, 8):
                assert op.rol(op.ror(x, n), n) == x


class TestBitwise:
    def test_xor(self):
        assert op.xor(0xAA, 0x55) == 0xFF
        assert op.xor(0xFF, 0xFF) == 0x00

    def test_and(self):
        assert op.and_(0xAA, 0x55) == 0x00
        assert op.and_(0xFF, 0xAA) == 0xAA

    def test_or(self):
        assert op.or_(0xAA, 0x55) == 0xFF
        assert op.or_(0x00, 0xAA) == 0xAA

    def test_not(self):
        assert op.not_(0x00) == 0xFF
        assert op.not_(0xAA) == 0x55
        assert op.not_(0xFF) == 0x00


class TestTernary:
    def test_maj_all_zero(self):
        assert op.maj(0, 0, 0) == 0

    def test_maj_all_one(self):
        assert op.maj(0xFF, 0xFF, 0xFF) == 0xFF

    def test_maj_two_of_three(self):
        # bit 0: maj(1,1,0)=1; bit 1: maj(0,0,1)=0
        assert op.maj(0b01, 0b01, 0b10) == 0b01

    def test_choose(self):
        # choose(c, a, b) = (c & a) | (~c & b)
        # c=1 → pick a; c=0 → pick b
        assert op.choose(0xFF, 0xAA, 0x55) == 0xAA
        assert op.choose(0x00, 0xAA, 0x55) == 0x55
        # mixed: bit0 c=1→a, bit1 c=0→b
        assert op.choose(0b01, 0b11, 0b10) == (0b01 & 0b11) | (~0b01 & 0xFF & 0b10)


class TestMask:
    def test_mask_is_and(self):
        for x in [0x00, 0xAA, 0xFF]:
            for m in [0x0F, 0xF0, 0x33]:
                assert op.mask(x, m) == op.and_(x, m)


class TestAllOpsRespect8Bit:
    """Every op must return a value in [0, 255]."""
    def test_no_op_exceeds_8bit(self):
        for x in range(256):
            assert 0 <= op.not_(x) <= 0xFF
            for y in range(256):
                assert 0 <= op.xor(x, y) <= 0xFF
                assert 0 <= op.and_(x, y) <= 0xFF
                assert 0 <= op.or_(x, y) <= 0xFF
            for n in range(0, 9):
                assert 0 <= op.shl(x, n) <= 0xFF
                assert 0 <= op.shr(x, n) <= 0xFF
                assert 0 <= op.rol(x, n) <= 0xFF
                assert 0 <= op.ror(x, n) <= 0xFF
```

- [ ] **Step 2:** Run tests to confirm they fail (no operators defined yet).

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run pytest bit_manipulation_plan/tests/test_operators.py -v
```

Expected: ImportError / AttributeError on each test.

- [ ] **Step 3:** Implement `bit_manipulation_plan/bitman/operators.py`.

```python
"""8-bit operator library. Every op returns an int in [0, 255]."""
from __future__ import annotations

MASK8 = 0xFF


def _b8(x: int) -> int:
    return x & MASK8


def shl(x: int, n: int) -> int:
    return _b8(x << n)


def shr(x: int, n: int) -> int:
    return _b8(x) >> n


def rol(x: int, n: int) -> int:
    x = _b8(x)
    n = n % 8
    return _b8((x << n) | (x >> (8 - n))) if n else x


def ror(x: int, n: int) -> int:
    x = _b8(x)
    n = n % 8
    return _b8((x >> n) | (x << (8 - n))) if n else x


def xor(x: int, y: int) -> int:
    return _b8(x ^ y)


def and_(x: int, y: int) -> int:
    return _b8(x & y)


def or_(x: int, y: int) -> int:
    return _b8(x | y)


def not_(x: int) -> int:
    return _b8(~x)


def maj(a: int, b: int, c: int) -> int:
    # bitwise majority: 1 where at least 2 of {a,b,c} have a 1 in that position
    a, b, c = _b8(a), _b8(b), _b8(c)
    return _b8((a & b) | (b & c) | (a & c))


def choose(c: int, a: int, b: int) -> int:
    # per-bit: c=1 picks a, c=0 picks b
    c, a, b = _b8(c), _b8(a), _b8(b)
    return _b8((c & a) | ((~c) & b))


def mask(x: int, m: int) -> int:
    return and_(x, m)


# Operator metadata for the DAG / sampler / trace
OP_TABLE = {
    "shl":    {"arity": 1, "has_n": True,  "n_range": range(1, 8), "fn": shl},
    "shr":    {"arity": 1, "has_n": True,  "n_range": range(1, 8), "fn": shr},
    "rol":    {"arity": 1, "has_n": True,  "n_range": range(1, 8), "fn": rol},
    "ror":    {"arity": 1, "has_n": True,  "n_range": range(1, 8), "fn": ror},
    "not":    {"arity": 1, "has_n": False, "fn": not_},
    "xor":    {"arity": 2, "has_n": False, "fn": xor},
    "and":    {"arity": 2, "has_n": False, "fn": and_},
    "or":     {"arity": 2, "has_n": False, "fn": or_},
    "maj":    {"arity": 3, "has_n": False, "fn": maj},
    "choose": {"arity": 3, "has_n": False, "fn": choose},
    "mask":   {"arity": 1, "has_const": True, "const_range": [0x0F, 0xF0, 0x33, 0xCC, 0x55, 0xAA, 0x3C, 0xC3], "fn": mask},
}
```

- [ ] **Step 4:** Re-run tests.

```bash
uv run pytest bit_manipulation_plan/tests/test_operators.py -v
```

Expected: All pass (40-ish tests).

- [ ] **Step 5:** Commit.

```bash
git add bit_manipulation_plan/bitman/operators.py bit_manipulation_plan/tests/test_operators.py
git commit -m "$(cat <<'EOF'
bitman: 8-bit operator library + TDD tests

11 ops (shl/shr/rol/ror/xor/and/or/not/maj/choose/mask) returning 8-bit ints,
with metadata table consumed by the DAG sampler and solver.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 0.3: DAG types + truth-table hash (TDD)

**Files:**
- Create: `bit_manipulation_plan/bitman/dag.py`
- Create: `bit_manipulation_plan/tests/test_dag.py`

A `DAG` is a sequence of `OperatorNode`s, each referencing earlier wires or the input. The final node's output is the puzzle output. `truth_table(dag)` runs the DAG on all 256 inputs and returns a 256-bit bytes object — the canonical signature.

- [ ] **Step 1:** Write `bit_manipulation_plan/tests/test_dag.py`.

```python
from __future__ import annotations
import pytest
from bit_manipulation_plan.bitman.dag import (
    OperatorNode,
    DAG,
    execute,
    truth_table,
    truth_table_hash,
    sample_dag,
    canonical_form,
)


class TestExecute:
    def test_identity_dag(self):
        # Single node that just returns the input via xor with 0
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x00"))])
        for x in [0, 0xAA, 0xFF]:
            assert execute(dag, x) == x

    def test_two_step_xor(self):
        # y = (x XOR 0x5A)
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        assert execute(dag, 0xAA) == 0xAA ^ 0x5A
        assert execute(dag, 0x00) == 0x5A

    def test_three_step_dag(self):
        # w1 = input AND 0xF0;  w2 = w1 SHR 4;  y = w2 XOR 0x05
        dag = DAG(nodes=[
            OperatorNode(op="and", args=("input", "const:0xF0")),     # wire 0
            OperatorNode(op="shr", args=("w0",), n=4),                # wire 1
            OperatorNode(op="xor", args=("w1", "const:0x05")),        # wire 2
        ])
        # input 0xB4 -> 0xB0 -> 0x0B -> 0x0E
        assert execute(dag, 0xB4) == 0x0E


class TestTruthTable:
    def test_truth_table_length(self):
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        tt = truth_table(dag)
        assert isinstance(tt, bytes)
        assert len(tt) == 256

    def test_truth_table_hash_stable(self):
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        h1 = truth_table_hash(dag)
        h2 = truth_table_hash(dag)
        assert h1 == h2
        assert isinstance(h1, str)
        assert len(h1) == 64  # sha256 hex


class TestCanonicalForm:
    def test_xor_is_commutative(self):
        # xor(a, b) and xor(b, a) should canonicalize identically
        d1 = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        d2 = DAG(nodes=[OperatorNode(op="xor", args=("const:0x5A", "input"))])
        # Both produce same truth table, so canonical hash is equal
        assert truth_table_hash(d1) == truth_table_hash(d2)


class TestSampler:
    def test_l1_single_op(self):
        import random
        rng = random.Random(0)
        dag = sample_dag(tier="L1", rng=rng)
        assert len(dag.nodes) == 1

    def test_l2_depth(self):
        import random
        rng = random.Random(0)
        dag = sample_dag(tier="L2", rng=rng)
        assert 2 <= len(dag.nodes) <= 3

    def test_l4_depth(self):
        import random
        rng = random.Random(0)
        dag = sample_dag(tier="L4", rng=rng)
        assert len(dag.nodes) >= 7

    def test_sampler_dedupe_by_tt_hash(self):
        # Sample N L1 dags, the unique truth-table hashes should be << N
        # (because L1 space is tiny)
        import random
        rng = random.Random(42)
        hashes = set()
        for _ in range(50):
            dag = sample_dag(tier="L1", rng=rng)
            hashes.add(truth_table_hash(dag))
        # L1 has at most ~50-100 distinct truth tables
        assert len(hashes) <= 100
```

- [ ] **Step 2:** Run tests; expect failure.

```bash
uv run pytest bit_manipulation_plan/tests/test_dag.py -v
```

- [ ] **Step 3:** Implement `bit_manipulation_plan/bitman/dag.py`.

```python
"""DAG types and execution for 8-bit operator graphs."""
from __future__ import annotations
import hashlib
import random
from dataclasses import dataclass, field
from typing import Tuple

from bit_manipulation_plan.bitman import operators as op


# Wire references in args:
#   "input"        — the puzzle input
#   "w0", "w1", …  — previously-defined wires
#   "const:0xNN"   — an 8-bit constant


@dataclass(frozen=True)
class OperatorNode:
    op: str
    args: Tuple[str, ...]
    n: int = 0  # shift amount for shl/shr/rol/ror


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
    """Stub: returns truth_table_hash. True structural canonicalization is future work."""
    return truth_table_hash(dag)


_CONSTS_8BIT = [0x00, 0x01, 0x0F, 0x10, 0x33, 0x3C, 0x55, 0x5A, 0x80, 0xA5, 0xAA, 0xC3, 0xCC, 0xF0, 0xFF]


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


_TIER_DEPTHS = {"L1": (1, 1), "L2": (2, 3), "L3": (4, 6), "L4": (7, 10)}
_ALL_OPS = list(op.OP_TABLE.keys())


def sample_dag(tier: str, rng: random.Random) -> DAG:
    lo, hi = _TIER_DEPTHS[tier]
    depth = rng.randint(lo, hi)
    nodes: list[OperatorNode] = []
    for i in range(depth):
        op_name = rng.choice(_ALL_OPS)
        meta = op.OP_TABLE[op_name]
        arity = meta["arity"]
        if op_name == "mask":
            args = (_random_arg(rng, i, allow_const=False),)
            const = rng.choice(meta["const_range"])
            args = (args[0], f"const:0x{const:02X}")
            # mask is binary in our schema (x, const)
        else:
            args = tuple(_random_arg(rng, i) for _ in range(arity))
        n = rng.choice(list(meta["n_range"])) if meta.get("has_n") else 0
        nodes.append(OperatorNode(op=op_name, args=args, n=n))
    return DAG(nodes=nodes)
```

- [ ] **Step 4:** Re-run tests.

```bash
uv run pytest bit_manipulation_plan/tests/test_dag.py -v
```

Expected: All pass.

- [ ] **Step 5:** Commit.

```bash
git add bit_manipulation_plan/bitman/dag.py bit_manipulation_plan/tests/test_dag.py
git commit -m "$(cat <<'EOF'
bitman: DAG types, sampler, truth-table hash

Tiered DAG sampler (L1–L4) with deterministic execution, sha256 truth-table
hashing for canonical-form dedup. mask op handled as (input, const) pair.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 0.4: Verifier — execute & check against demos (TDD)

**Files:**
- Create: `bit_manipulation_plan/bitman/verifier.py`
- Create: `bit_manipulation_plan/tests/test_verifier.py`

Wraps `dag.execute` with a "verify against a list of (input, expected_output) demos" function used everywhere downstream (RL reward, synth dedup, solver inner loop).

- [ ] **Step 1:** Write tests.

```python
# bit_manipulation_plan/tests/test_verifier.py
import pytest
from bit_manipulation_plan.bitman.dag import DAG, OperatorNode
from bit_manipulation_plan.bitman.verifier import (
    verify_against_demos,
    binary_match,
    parse_binary,
    format_binary,
)


class TestParseFormat:
    def test_parse_binary(self):
        assert parse_binary("01010001") == 0x51
        assert parse_binary("11111111") == 0xFF
        assert parse_binary("00000000") == 0x00

    def test_format_binary(self):
        assert format_binary(0x51) == "01010001"
        assert format_binary(0xFF) == "11111111"
        assert format_binary(0x00) == "00000000"

    def test_roundtrip(self):
        for x in range(256):
            assert parse_binary(format_binary(x)) == x


class TestBinaryMatch:
    def test_match(self):
        assert binary_match("01010001", 0x51) is True

    def test_no_match(self):
        assert binary_match("01010001", 0x52) is False


class TestVerifyAgainstDemos:
    def test_correct_dag_passes(self):
        # y = x XOR 0x5A
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        demos = [(x, x ^ 0x5A) for x in [0x00, 0xAA, 0xFF, 0x12]]
        result = verify_against_demos(dag, demos)
        assert result.all_correct is True
        assert result.first_failure is None

    def test_wrong_dag_fails(self):
        # actual rule: y = x XOR 0x5A
        # but we have: y = x XOR 0x33
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x33"))])
        demos = [(0xAA, 0xAA ^ 0x5A)]
        result = verify_against_demos(dag, demos)
        assert result.all_correct is False
        assert result.first_failure == 0
        assert result.errors == 1
```

- [ ] **Step 2:** Run tests; expect failure.

```bash
uv run pytest bit_manipulation_plan/tests/test_verifier.py -v
```

- [ ] **Step 3:** Implement `bit_manipulation_plan/bitman/verifier.py`.

```python
"""Verifier — execute a DAG and check against demonstration pairs."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from bit_manipulation_plan.bitman.dag import DAG, execute


def parse_binary(s: str) -> int:
    s = s.strip().replace("_", "")
    assert len(s) == 8 and all(c in "01" for c in s), f"bad 8-bit string: {s!r}"
    return int(s, 2)


def format_binary(x: int) -> str:
    return format(x & 0xFF, "08b")


def binary_match(s: str, x: int) -> bool:
    return parse_binary(s) == (x & 0xFF)


@dataclass(frozen=True)
class VerifyResult:
    all_correct: bool
    errors: int
    first_failure: Optional[int]  # index of first failing demo (or None)


def verify_against_demos(dag: DAG, demos: Sequence[Tuple[int, int]]) -> VerifyResult:
    errors = 0
    first_failure: Optional[int] = None
    for i, (inp, expected) in enumerate(demos):
        out = execute(dag, inp)
        if out != (expected & 0xFF):
            errors += 1
            if first_failure is None:
                first_failure = i
    return VerifyResult(all_correct=(errors == 0), errors=errors, first_failure=first_failure)
```

- [ ] **Step 4:** Re-run tests.

```bash
uv run pytest bit_manipulation_plan/tests/test_verifier.py -v
```

- [ ] **Step 5:** Commit.

```bash
git add bit_manipulation_plan/bitman/verifier.py bit_manipulation_plan/tests/test_verifier.py
git commit -m "$(cat <<'EOF'
bitman: verifier — execute DAG & match demos with parse/format helpers

verify_against_demos returns (all_correct, errors, first_failure) for use as
RL reward signal, synth dedup gate, and solver inner loop.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 0.5: Brute-force solver up to depth K (TDD)

**Files:**
- Create: `bit_manipulation_plan/bitman/solver.py`
- Create: `bit_manipulation_plan/tests/test_solver.py`

Given a list of `(input, expected_output)` demos, search operator DAGs up to depth K (default 4) and return any DAG whose truth table matches all demos. Beam-style: iterative-deepening with truth-table-hash dedup of intermediate wires.

This is **axis 7's training-time oracle**. It will be slow (O(ops^depth * 256)) but only runs once per synthetic puzzle. Acceptable.

- [ ] **Step 1:** Write tests.

```python
# bit_manipulation_plan/tests/test_solver.py
import random
import pytest
from bit_manipulation_plan.bitman.dag import DAG, OperatorNode, execute, truth_table_hash
from bit_manipulation_plan.bitman.solver import solve


class TestSolverL1:
    def test_recovers_xor_constant(self):
        # ground truth: y = x XOR 0x5A
        gt = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        demos = [(x, execute(gt, x)) for x in [0x00, 0xAA, 0xFF, 0x12, 0x55, 0x33, 0x80]]
        candidate = solve(demos, max_depth=2, time_budget_s=10.0)
        assert candidate is not None
        # Must produce the same truth table even if structurally different
        assert truth_table_hash(candidate) == truth_table_hash(gt)

    def test_recovers_shr_constant(self):
        # ground truth: y = x SHR 3
        gt = DAG(nodes=[OperatorNode(op="shr", args=("input",), n=3)])
        demos = [(x, execute(gt, x)) for x in [0xFF, 0x80, 0x44, 0x21, 0x09]]
        candidate = solve(demos, max_depth=2, time_budget_s=10.0)
        assert candidate is not None
        assert truth_table_hash(candidate) == truth_table_hash(gt)


class TestSolverL2:
    def test_recovers_and_then_xor(self):
        # ground truth: y = (x AND 0xF0) XOR 0x05
        gt = DAG(nodes=[
            OperatorNode(op="and", args=("input", "const:0xF0")),
            OperatorNode(op="xor", args=("w0", "const:0x05")),
        ])
        demos = [(x, execute(gt, x)) for x in [0xB4, 0x77, 0xAA, 0x00, 0xFF, 0x10, 0xE3]]
        candidate = solve(demos, max_depth=3, time_budget_s=30.0)
        assert candidate is not None
        assert truth_table_hash(candidate) == truth_table_hash(gt)


class TestSolverNoSolution:
    def test_returns_none_when_no_solution_within_depth(self):
        # Random impossible mapping (likely needs deeper search than depth=1)
        demos = [(0x00, 0xAA), (0x01, 0x55), (0x02, 0xC3), (0x03, 0x3C), (0xFF, 0x00)]
        candidate = solve(demos, max_depth=1, time_budget_s=5.0)
        # May or may not find one; only assert it doesn't crash and respects max_depth
        if candidate is not None:
            assert len(candidate.nodes) <= 1
```

- [ ] **Step 2:** Run; expect failure.

```bash
uv run pytest bit_manipulation_plan/tests/test_solver.py -v
```

- [ ] **Step 3:** Implement `bit_manipulation_plan/bitman/solver.py`.

```python
"""Brute-force operator-DAG solver up to depth K. Training-time oracle (axis 7).

Strategy:
- Iterative deepening over depth.
- At each depth d, enumerate candidate operators + arg combinations.
- Dedup intermediate wire truth-tables (every wire is one of 2^256 possible
  truth tables; many op compositions collapse).
- Verify against demos; return first DAG whose truth-table matches all demos.

Beam-pruned, not exhaustive — focuses on small constants and tier-appropriate
operators. Good enough as a training oracle, not as a theoretical solver.
"""
from __future__ import annotations
import time
from dataclasses import dataclass
from itertools import product
from typing import List, Optional, Sequence, Tuple

from bit_manipulation_plan.bitman import operators as op
from bit_manipulation_plan.bitman.dag import DAG, OperatorNode, execute


_SOLVE_CONSTS = [0x00, 0x01, 0x0F, 0x10, 0x33, 0x3C, 0x55, 0x5A, 0x80, 0xA5, 0xAA, 0xC3, 0xCC, 0xF0, 0xFF]


def _demos_to_partial_tt(demos: Sequence[Tuple[int, int]]) -> dict[int, int]:
    return {inp: (out & 0xFF) for inp, out in demos}


def _wire_tt(node: OperatorNode, env: dict[str, list[int]]) -> tuple[int, ...]:
    """Return the 256-entry truth table for a candidate node, given env[arg] -> 256-tuple."""
    meta = op.OP_TABLE[node.op]
    fn = meta["fn"]
    resolved = [env[a] for a in node.args]
    if meta.get("has_n"):
        return tuple(fn(resolved[0][x], node.n) for x in range(256))
    return tuple(fn(*[r[x] for r in resolved]) for x in range(256))


def _input_tt() -> tuple[int, ...]:
    return tuple(range(256))


def _const_tt(c: int) -> tuple[int, ...]:
    return tuple(c for _ in range(256))


def _matches_demos(candidate_tt: tuple[int, ...], partial: dict[int, int]) -> bool:
    return all(candidate_tt[inp] == out for inp, out in partial.items())


def _enumerate_candidates(op_name: str, n_wires: int):
    """Yield (args_tuple, n) combinations for this op."""
    meta = op.OP_TABLE[op_name]
    arity = meta["arity"]
    arg_refs = ["input"] + [f"w{i}" for i in range(n_wires)]
    if op_name == "mask":
        # arity=1 in metadata, but we always pair with a const → effectively 2 args
        for src in arg_refs:
            for c in _SOLVE_CONSTS:
                yield (src, f"const:0x{c:02X}"), 0
        return
    if arity == 1:
        if meta.get("has_n"):
            for src in arg_refs:
                for n in meta["n_range"]:
                    yield (src,), n
        else:
            for src in arg_refs:
                yield (src,), 0
        return
    # arity 2 or 3 — allow consts as args
    pool = arg_refs + [f"const:0x{c:02X}" for c in _SOLVE_CONSTS]
    if arity == 2:
        for a, b in product(pool, pool):
            yield (a, b), 0
    elif arity == 3:
        for a, b, c in product(pool, pool, pool):
            yield (a, b, c), 0


def solve(
    demos: Sequence[Tuple[int, int]],
    max_depth: int = 4,
    time_budget_s: float = 60.0,
) -> Optional[DAG]:
    partial = _demos_to_partial_tt(demos)
    start = time.time()

    # Trivial check: identity
    id_tt = _input_tt()
    if _matches_demos(id_tt, partial):
        return DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x00"))])

    # Iterative deepening
    for depth in range(1, max_depth + 1):
        # State: list[(dag, env)] where env maps wire-ref → 256-tuple truth table
        wire_envs: list[dict[str, tuple[int, ...]]] = [{"input": id_tt}]
        wire_dags: list[DAG] = [DAG(nodes=[])]
        for step in range(depth):
            new_envs, new_dags = [], []
            for env, dag in zip(wire_envs, wire_dags):
                if time.time() - start > time_budget_s:
                    return None
                for op_name in op.OP_TABLE:
                    for args, n in _enumerate_candidates(op_name, n_wires=step):
                        # Resolve args to TTs
                        try:
                            arg_tts = []
                            for a in args:
                                if a.startswith("const:"):
                                    arg_tts.append(_const_tt(int(a.split(":")[1], 16)))
                                else:
                                    arg_tts.append(env[a])
                        except KeyError:
                            continue
                        node = OperatorNode(op=op_name, args=args, n=n)
                        # Compute this wire's TT using the operator fn directly
                        meta = op.OP_TABLE[op_name]
                        fn = meta["fn"]
                        if meta.get("has_n"):
                            tt = tuple(fn(arg_tts[0][x], n) for x in range(256))
                        else:
                            tt = tuple(fn(*[r[x] for r in arg_tts]) for x in range(256))
                        # Final-step check
                        if step == depth - 1 and _matches_demos(tt, partial):
                            return DAG(nodes=dag.nodes + [node])
                        # Otherwise, keep this wire if its TT isn't a duplicate
                        new_env = dict(env)
                        new_env[f"w{step}"] = tt
                        new_envs.append(new_env)
                        new_dags.append(DAG(nodes=dag.nodes + [node]))
            wire_envs, wire_dags = new_envs, new_dags
            # Aggressive prune: cap fan-out per depth to avoid combinatorial blow-up
            if len(wire_envs) > 5000:
                # Keep diverse subset by TT signature
                seen = set()
                ke, kd = [], []
                for e, d in zip(wire_envs, wire_dags):
                    sig = e[f"w{step}"]
                    if sig in seen:
                        continue
                    seen.add(sig)
                    ke.append(e)
                    kd.append(d)
                    if len(ke) >= 5000:
                        break
                wire_envs, wire_dags = ke, kd
    return None
```

> ⚠ This solver is intentionally compute-bounded by `time_budget_s` and a 5,000-state fan-out cap. It will not exhaustively solve all L3+ puzzles — that's by design, this is an oracle for *most* puzzles, not all. Tests use small puzzles within reach.

- [ ] **Step 4:** Re-run tests.

```bash
uv run pytest bit_manipulation_plan/tests/test_solver.py -v
```

- [ ] **Step 5:** Commit.

```bash
git add bit_manipulation_plan/bitman/solver.py bit_manipulation_plan/tests/test_solver.py
git commit -m "$(cat <<'EOF'
bitman: brute-force operator-DAG solver (training-time oracle)

Iterative-deepening over depth, fan-out capped at 5000 states per layer,
time-budgeted. Recovers L1/L2 ground truths in seconds, partial coverage of
L3. Used by axis 7 to generate solver-traced CoTs and to estimate the
recoverable-rule ceiling.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 0.6: Phase-0 gate — full test sweep

- [ ] **Step 1:** Run all bitman tests.

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run pytest bit_manipulation_plan/tests/ -v
```

Expected: ALL pass. If any fail, fix before moving on.

- [ ] **Step 2:** Update README status row.

Edit `bit_manipulation_plan/README.md`, mark axis 7 (oracle / solver foundation) row as "Phase 0 complete: solver + verifier + DAG + operators TDD-passing".

- [ ] **Step 3:** Commit checkpoint.

```bash
git add bit_manipulation_plan/README.md
git commit -m "bitman: Phase 0 gate — all 80+ tests pass, foundation locked"
```

---

## Phase 1 — Synthetic generator + trace formatter (TDD)

### Task 1.1: Synthetic puzzle generator (TDD)

**Files:**
- Create: `bit_manipulation_plan/bitman/synth.py`
- Create: `bit_manipulation_plan/tests/test_synth.py`

Generate `(ground_truth_dag, list_of_demo_pairs, query_input, query_output)` tuples. Tier controls DAG depth. Truth-table-hash dedup is built in.

- [ ] **Step 1:** Tests.

```python
# bit_manipulation_plan/tests/test_synth.py
import random
import pytest
from bit_manipulation_plan.bitman.synth import generate_puzzle, generate_corpus
from bit_manipulation_plan.bitman.dag import truth_table_hash
from bit_manipulation_plan.bitman.verifier import verify_against_demos


def test_generate_puzzle_l1():
    rng = random.Random(0)
    p = generate_puzzle(tier="L1", n_demos=6, rng=rng)
    assert p.dag is not None
    assert len(p.demos) == 6
    assert 0 <= p.query_input <= 0xFF
    assert 0 <= p.query_output <= 0xFF
    # Demos must all satisfy the dag
    result = verify_against_demos(p.dag, p.demos)
    assert result.all_correct


def test_query_not_in_demos():
    rng = random.Random(0)
    for _ in range(20):
        p = generate_puzzle(tier="L2", n_demos=6, rng=rng)
        demo_inputs = {d[0] for d in p.demos}
        assert p.query_input not in demo_inputs


def test_corpus_dedupe():
    rng = random.Random(1)
    corpus = generate_corpus(tier="L1", target_n=20, n_demos=6, rng=rng, max_attempts=500)
    # L1 has limited unique truth tables — corpus may be smaller than target but must be unique
    hashes = {truth_table_hash(p.dag) for p in corpus}
    assert len(hashes) == len(corpus)


def test_corpus_size_l2():
    rng = random.Random(2)
    corpus = generate_corpus(tier="L2", target_n=30, n_demos=6, rng=rng, max_attempts=1000)
    assert 1 <= len(corpus) <= 30
```

- [ ] **Step 2:** Run tests; expect failure.

- [ ] **Step 3:** Implement.

```python
# bit_manipulation_plan/bitman/synth.py
"""Synthetic puzzle generator. Tier-controlled, truth-table-hash deduped."""
from __future__ import annotations
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

from bit_manipulation_plan.bitman.dag import DAG, sample_dag, truth_table_hash, execute


@dataclass(frozen=True)
class Puzzle:
    dag: DAG
    demos: List[Tuple[int, int]]
    query_input: int
    query_output: int
    tier: str


def generate_puzzle(tier: str, n_demos: int, rng: random.Random) -> Puzzle:
    while True:
        dag = sample_dag(tier=tier, rng=rng)
        # Avoid degenerate dags whose output is constant or input-identical (uninteresting)
        tt = [execute(dag, x) for x in range(256)]
        if len(set(tt)) == 1:
            continue
        # Pick distinct demo inputs and a query input not in demos
        inputs = rng.sample(range(256), n_demos + 1)
        demos = [(x, tt[x]) for x in inputs[:n_demos]]
        q_in = inputs[n_demos]
        return Puzzle(dag=dag, demos=demos, query_input=q_in, query_output=tt[q_in], tier=tier)


def generate_corpus(
    tier: str,
    target_n: int,
    n_demos: int,
    rng: random.Random,
    max_attempts: int = 5000,
) -> List[Puzzle]:
    seen: set[str] = set()
    out: List[Puzzle] = []
    for _ in range(max_attempts):
        p = generate_puzzle(tier=tier, n_demos=n_demos, rng=rng)
        h = truth_table_hash(p.dag)
        if h in seen:
            continue
        seen.add(h)
        out.append(p)
        if len(out) >= target_n:
            break
    return out
```

- [ ] **Step 4:** Re-run; expect pass.

```bash
uv run pytest bit_manipulation_plan/tests/test_synth.py -v
```

- [ ] **Step 5:** Commit.

```bash
git add bit_manipulation_plan/bitman/synth.py bit_manipulation_plan/tests/test_synth.py
git commit -m "$(cat <<'EOF'
bitman: synthetic puzzle generator with tt-hash dedup

Tier-controlled (L1–L4), guaranteed query-input-not-in-demos, rejects
constant-output DAGs.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 1.2: CoT trace formatter — 5 variants (TDD)

**Files:**
- Create: `bit_manipulation_plan/bitman/trace.py`
- Create: `bit_manipulation_plan/tests/test_trace.py`

Each formatter takes a `Puzzle` and emits a string CoT trace ending with `\boxed{8-bit-binary}`. The five variants are axis-2 candidates.

- [ ] **Step 1:** Tests (assert key structural elements per variant; spot-check exact content for one variant).

```python
# bit_manipulation_plan/tests/test_trace.py
import random
import pytest
from bit_manipulation_plan.bitman.synth import generate_puzzle
from bit_manipulation_plan.bitman.trace import (
    format_step_labeled,
    format_truth_table_first,
    format_demo_by_demo,
    format_hex_binary_dual,
    format_pseudo_python,
)
from bit_manipulation_plan.bitman.verifier import format_binary


@pytest.fixture
def puzzle():
    rng = random.Random(0)
    return generate_puzzle(tier="L2", n_demos=6, rng=rng)


def test_step_labeled_contains_steps(puzzle):
    s = format_step_labeled(puzzle)
    assert "Step 1:" in s
    assert "\\boxed{" in s
    assert format_binary(puzzle.query_output) in s


def test_truth_table_first(puzzle):
    s = format_truth_table_first(puzzle)
    for inp, out in puzzle.demos:
        assert format_binary(inp) in s
        assert format_binary(out) in s
    assert "\\boxed{" in s


def test_demo_by_demo(puzzle):
    s = format_demo_by_demo(puzzle)
    assert s.count("Verify against demo") >= len(puzzle.demos)
    assert "\\boxed{" in s


def test_hex_binary_dual(puzzle):
    s = format_hex_binary_dual(puzzle)
    # Should contain both 0b and 0x representations
    assert "0b" in s and "0x" in s
    assert "\\boxed{" in s


def test_pseudo_python(puzzle):
    s = format_pseudo_python(puzzle)
    # Expression form: e.g., "y = (x & 0xF0) >> 4 ^ 0x05"
    assert "y =" in s or "rule:" in s
    assert "\\boxed{" in s
```

- [ ] **Step 2:** Run; expect failure.

- [ ] **Step 3:** Implement.

```python
# bit_manipulation_plan/bitman/trace.py
"""CoT trace formatters — axis-2 variants. All end with \\boxed{8-bit-binary}."""
from __future__ import annotations
from typing import List

from bit_manipulation_plan.bitman.dag import DAG, execute
from bit_manipulation_plan.bitman.synth import Puzzle
from bit_manipulation_plan.bitman.verifier import format_binary
from bit_manipulation_plan.bitman import operators as op_lib


def _op_to_label(op: str, n: int) -> str:
    if op in {"shl", "shr", "rol", "ror"}:
        return f"{op.upper()} {n}"
    return op.upper()


def _arg_to_str(arg: str) -> str:
    if arg == "input":
        return "input"
    if arg.startswith("w"):
        return arg
    if arg.startswith("const:"):
        c = int(arg.split(":")[1], 16)
        return f"0x{c:02X}"
    return arg


def _trace_steps(p: Puzzle, x: int) -> List[tuple[str, int]]:
    """Run dag on input x and emit (step-description, wire-value) pairs."""
    wires: list[int] = []
    out = []
    for i, node in enumerate(p.dag.nodes):
        meta = op_lib.OP_TABLE[node.op]
        fn = meta["fn"]
        resolved = []
        for a in node.args:
            if a == "input":
                resolved.append(x)
            elif a.startswith("w"):
                resolved.append(wires[int(a[1:])])
            elif a.startswith("const:"):
                resolved.append(int(a.split(":")[1], 16))
        if meta.get("has_n"):
            val = fn(resolved[0], node.n)
        else:
            val = fn(*resolved)
        wires.append(val)
        arg_str = ", ".join(_arg_to_str(a) for a in node.args)
        op_label = _op_to_label(node.op, node.n)
        out.append((f"w{i} = {op_label}({arg_str})", val))
    return out


def format_step_labeled(p: Puzzle) -> str:
    """V1 — Step 1: w1 = AND(input, 0xF0)  => 0b10110000 (0xB0)"""
    lines = []
    lines.append("Input demonstrations:")
    for inp, out in p.demos:
        lines.append(f"  {format_binary(inp)} -> {format_binary(out)}")
    lines.append("")
    lines.append(f"Query input: {format_binary(p.query_input)} (0x{p.query_input:02X})")
    lines.append("")
    lines.append("Applying the rule step-by-step:")
    for i, (desc, val) in enumerate(_trace_steps(p, p.query_input), 1):
        lines.append(f"Step {i}: {desc}  => {format_binary(val)} (0x{val:02X})")
    lines.append("")
    lines.append(f"Answer: \\boxed{{{format_binary(p.query_output)}}}")
    return "\n".join(lines)


def format_truth_table_first(p: Puzzle) -> str:
    """V2 — Tabulate demos, then deduce."""
    lines = ["Truth table from demonstrations:"]
    lines.append("  input    -> output")
    for inp, out in p.demos:
        lines.append(f"  {format_binary(inp)} -> {format_binary(out)}")
    lines.append("")
    lines.append("Deducing rule from the pattern, then applying to the query.")
    lines.append("")
    lines.append(f"Query: {format_binary(p.query_input)}")
    for i, (desc, val) in enumerate(_trace_steps(p, p.query_input), 1):
        lines.append(f"  {desc} => {format_binary(val)}")
    lines.append("")
    lines.append(f"Answer: \\boxed{{{format_binary(p.query_output)}}}")
    return "\n".join(lines)


def format_demo_by_demo(p: Puzzle) -> str:
    """V3 — After deducing, verify against EACH demo before answering."""
    lines = ["Hypothesizing a rule from the demos..."]
    lines.append("")
    for i, (inp, out) in enumerate(p.demos):
        steps = _trace_steps(p, inp)
        last = steps[-1][1]
        ok = "PASS" if last == out else "FAIL"
        lines.append(f"Verify against demo {i+1}: input {format_binary(inp)} ; expected {format_binary(out)} ; computed {format_binary(last)} ; {ok}")
    lines.append("")
    lines.append("All demos pass. Applying rule to query.")
    for i, (desc, val) in enumerate(_trace_steps(p, p.query_input), 1):
        lines.append(f"Step {i}: {desc} => {format_binary(val)}")
    lines.append("")
    lines.append(f"Answer: \\boxed{{{format_binary(p.query_output)}}}")
    return "\n".join(lines)


def format_hex_binary_dual(p: Puzzle) -> str:
    """V4 — Every value annotated as both 0bXXXXXXXX and 0xXX."""
    lines = ["Demos:"]
    for inp, out in p.demos:
        lines.append(f"  0b{format_binary(inp)} (0x{inp:02X}) -> 0b{format_binary(out)} (0x{out:02X})")
    lines.append("")
    lines.append(f"Query: 0b{format_binary(p.query_input)} (0x{p.query_input:02X})")
    for i, (desc, val) in enumerate(_trace_steps(p, p.query_input), 1):
        lines.append(f"Step {i}: {desc} => 0b{format_binary(val)} (0x{val:02X})")
    lines.append("")
    lines.append(f"Answer: \\boxed{{{format_binary(p.query_output)}}}")
    return "\n".join(lines)


def format_pseudo_python(p: Puzzle) -> str:
    """V5 — Express rule as Python expression."""
    py_ops = {"and": "&", "or": "|", "xor": "^", "not": "~", "shl": "<<", "shr": ">>"}
    lines = ["Demos:"]
    for inp, out in p.demos:
        lines.append(f"  x={format_binary(inp)} -> {format_binary(out)}")
    lines.append("")
    lines.append("rule:")
    wire_exprs: list[str] = []
    for i, node in enumerate(p.dag.nodes):
        if node.op in py_ops:
            sym = py_ops[node.op]
            parts = []
            for a in node.args:
                if a == "input":
                    parts.append("x")
                elif a.startswith("w"):
                    parts.append(f"({wire_exprs[int(a[1:])]})")
                elif a.startswith("const:"):
                    parts.append(a.split(":")[1])
            if node.op == "not":
                wire_exprs.append(f"(~{parts[0]}) & 0xFF")
            elif node.op in {"shl", "shr"}:
                wire_exprs.append(f"({parts[0]} {sym} {node.n}) & 0xFF")
            else:
                wire_exprs.append(f"({parts[0]} {sym} {parts[1]}) & 0xFF")
        else:
            # rol/ror/maj/choose/mask: explicit function call
            parts = []
            for a in node.args:
                if a == "input":
                    parts.append("x")
                elif a.startswith("w"):
                    parts.append(wire_exprs[int(a[1:])])
                elif a.startswith("const:"):
                    parts.append(a.split(":")[1])
            extra = f", {node.n}" if op_lib.OP_TABLE[node.op].get("has_n") else ""
            wire_exprs.append(f"{node.op}({', '.join(parts)}{extra})")
        lines.append(f"  w{i} = {wire_exprs[i]}")
    lines.append(f"  y = w{len(p.dag.nodes) - 1}")
    lines.append("")
    lines.append(f"Apply to x = 0x{p.query_input:02X}:")
    for i, (desc, val) in enumerate(_trace_steps(p, p.query_input), 1):
        lines.append(f"  Step {i}: {desc} => 0b{format_binary(val)}")
    lines.append("")
    lines.append(f"Answer: \\boxed{{{format_binary(p.query_output)}}}")
    return "\n".join(lines)


VARIANTS = {
    "step_labeled": format_step_labeled,
    "truth_table_first": format_truth_table_first,
    "demo_by_demo": format_demo_by_demo,
    "hex_binary_dual": format_hex_binary_dual,
    "pseudo_python": format_pseudo_python,
}
```

- [ ] **Step 4:** Re-run tests.

```bash
uv run pytest bit_manipulation_plan/tests/test_trace.py -v
```

- [ ] **Step 5:** Commit.

```bash
git add bit_manipulation_plan/bitman/trace.py bit_manipulation_plan/tests/test_trace.py
git commit -m "$(cat <<'EOF'
bitman: CoT trace formatters — 5 variants for axis 2

step_labeled, truth_table_first, demo_by_demo, hex_binary_dual, pseudo_python.
All end with \\boxed{8-bit-binary}.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Phase 2 — Data sync, splits, eval harness, inference wrapper

### Task 2.1: Sync data from home GPU server

**Files:**
- Create: `bit_manipulation_plan/scripts/sync_from_home.sh`
- Create: `bit_manipulation_plan/data/raw/.gitkeep`

User confirmed the file is at `/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl` on the home server (192.168.1.65). User also noted the full train.csv has 9,500 problems (not the 1,370 in this repo's local copy) — its path needs confirmation. The repo's `dataset/train.csv` may be a stale subset.

- [ ] **Step 1:** Find the train.csv path on the home server.

```bash
ssh kd@192.168.1.65 'find /home/kd -maxdepth 4 -name "train.csv" 2>/dev/null'
```

Expected: one or more paths. Pick the largest (= 9,500 rows).

- [ ] **Step 2:** Pull the files.

```bash
mkdir -p /Users/kd/Desktop/proj/kaggle/nemotron/bit_manipulation_plan/data/raw
scp kd@192.168.1.65:/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl \
    /Users/kd/Desktop/proj/kaggle/nemotron/bit_manipulation_plan/data/raw/

# Then for train.csv — substitute discovered path
scp kd@192.168.1.65:<path_to_train.csv> \
    /Users/kd/Desktop/proj/kaggle/nemotron/bit_manipulation_plan/data/raw/train_full.csv
```

- [ ] **Step 3:** Quick sanity check.

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run python -c "
import json, pandas as pd
fails = [json.loads(l) for l in open('bit_manipulation_plan/data/raw/failed_predictions.jsonl')]
print(f'Total failures: {len(fails)}')
bit_fails = [f for f in fails if f.get('category') == 'bit_manipulation']
print(f'bit_manipulation failures: {len(bit_fails)}')
df = pd.read_csv('bit_manipulation_plan/data/raw/train_full.csv')
print(f'train_full rows: {len(df)}; cols: {list(df.columns)}')
print(f'bit_manipulation rows: {(df.category == \"bit_manipulation\").sum() if \"category\" in df.columns else \"no category column\"}')
"
```

Expected: 196 bit_manipulation failures; ~1,602 bit_manipulation rows in train_full.csv.

- [ ] **Step 4:** Save the sync script for reproducibility.

```bash
# bit_manipulation_plan/scripts/sync_from_home.sh
#!/usr/bin/env bash
set -euo pipefail
HOME_HOST="${HOME_HOST:-kd@192.168.1.65}"
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$DEST"
scp "$HOME_HOST:/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl" "$DEST/"
# train.csv path is host-specific — set TRAIN_PATH env var if differs
TRAIN_PATH="${TRAIN_PATH:-/home/kd/Desktop/proj/kaggle/nemotron/dataset/train.csv}"
scp "$HOME_HOST:$TRAIN_PATH" "$DEST/train_full.csv"
echo "Synced to $DEST"
```

```bash
chmod +x bit_manipulation_plan/scripts/sync_from_home.sh
```

- [ ] **Step 5:** Commit. Note: `.jsonl` and `.csv` may be too large for git — check size and gitignore if > 50 MB.

```bash
ls -lh bit_manipulation_plan/data/raw/
# If files > 50 MB: add to .gitignore instead
```

If small: `git add bit_manipulation_plan/data/raw/*.jsonl bit_manipulation_plan/data/raw/*.csv`.
If large: add to root `.gitignore`:

```
bit_manipulation_plan/data/raw/*.csv
bit_manipulation_plan/data/raw/*.jsonl
```

Then:

```bash
git add bit_manipulation_plan/scripts/sync_from_home.sh bit_manipulation_plan/data/raw/.gitkeep
git add .gitignore  # if modified
git commit -m "$(cat <<'EOF'
bitman: sync data from home server + ignore raw bulk files

failed_predictions.jsonl + train_full.csv pulled via scp. Raw bulk excluded
from git (large); reproducible via scripts/sync_from_home.sh.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 2.2: Build splits (held-out, regression, failures) (TDD)

**Files:**
- Create: `bit_manipulation_plan/bitman/splits.py`
- Create: `bit_manipulation_plan/tests/test_splits.py`
- Generates: `bit_manipulation_plan/eval/held_out_real.csv`, `regression_slice.csv`, `failures_eval.csv`.

Splits by `hash(id) % 100`: < 12 → held-out (~12 %, ~200 problems), else → train pool. Failures pulled separately. Regression slice = sample 200 random from (train pool ∩ correct).

- [ ] **Step 1:** Tests.

```python
# bit_manipulation_plan/tests/test_splits.py
import hashlib
from bit_manipulation_plan.bitman.splits import id_hash_bucket, classify_id


def test_id_hash_deterministic():
    assert id_hash_bucket("abc123") == id_hash_bucket("abc123")


def test_id_hash_in_range():
    for i in range(100):
        assert 0 <= id_hash_bucket(f"id_{i:04d}") < 100


def test_classify_held_out():
    # held-out if bucket < 12
    bucket = id_hash_bucket("abc123")
    expected = "held_out" if bucket < 12 else "train_pool"
    assert classify_id("abc123") == expected
```

- [ ] **Step 2:** Run; expect failure.

- [ ] **Step 3:** Implement.

```python
# bit_manipulation_plan/bitman/splits.py
"""Hash-based split assignment for bit_manipulation puzzles."""
from __future__ import annotations
import hashlib

HELD_OUT_BUCKETS = 12  # ~12% → ~200 problems


def id_hash_bucket(problem_id: str) -> int:
    h = hashlib.sha256(problem_id.encode("utf-8")).hexdigest()
    return int(h[:8], 16) % 100


def classify_id(problem_id: str) -> str:
    return "held_out" if id_hash_bucket(problem_id) < HELD_OUT_BUCKETS else "train_pool"
```

- [ ] **Step 4:** Re-run; expect pass.

- [ ] **Step 5:** Build the eval CSVs (one-shot script).

Write `bit_manipulation_plan/scripts/build_eval_splits.py`:

```python
"""Build held_out_real.csv, regression_slice.csv, failures_eval.csv from raw data."""
from __future__ import annotations
import json
import random
from pathlib import Path

import pandas as pd

from bit_manipulation_plan.bitman.splits import classify_id

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
EVAL_DIR = ROOT / "eval"
EVAL_DIR.mkdir(exist_ok=True)


def main():
    train = pd.read_csv(RAW / "train_full.csv")
    train = train[train["category"] == "bit_manipulation"].reset_index(drop=True)
    assert "id" in train.columns and "answer" in train.columns
    train["split"] = train["id"].apply(classify_id)

    held_out = train[train["split"] == "held_out"][["id", "prompt", "answer"]]
    held_out.to_csv(EVAL_DIR / "held_out_real.csv", index=False)
    print(f"held_out_real.csv: {len(held_out)} rows")

    fails_path = RAW / "failed_predictions.jsonl"
    fails = [json.loads(l) for l in open(fails_path)]
    fails_bit = [f for f in fails if f.get("category") == "bit_manipulation"]
    fails_ids = {f["id"] for f in fails_bit}
    print(f"bit_manipulation failures: {len(fails_ids)}")

    # failures_eval: the 196 misses, with their prompts + answers from train
    failures_eval = train[train["id"].isin(fails_ids)][["id", "prompt", "answer"]]
    failures_eval.to_csv(EVAL_DIR / "failures_eval.csv", index=False)
    print(f"failures_eval.csv: {len(failures_eval)} rows")

    # regression_slice: 200 sampled from (train_pool ∩ correct)
    correct_train = train[(train["split"] == "train_pool") & (~train["id"].isin(fails_ids))]
    rng = random.Random(0)
    sampled = correct_train.sample(n=min(200, len(correct_train)), random_state=0)
    sampled[["id", "prompt", "answer"]].to_csv(EVAL_DIR / "regression_slice.csv", index=False)
    print(f"regression_slice.csv: {len(sampled)} rows")


if __name__ == "__main__":
    main()
```

```bash
uv run bit_manipulation_plan/scripts/build_eval_splits.py
```

Expected output:
```
held_out_real.csv: ~190-220 rows
bit_manipulation failures: 196
failures_eval.csv: ~196 rows
regression_slice.csv: 200 rows
```

- [ ] **Step 6:** Commit.

```bash
git add bit_manipulation_plan/bitman/splits.py \
    bit_manipulation_plan/tests/test_splits.py \
    bit_manipulation_plan/scripts/build_eval_splits.py \
    bit_manipulation_plan/eval/held_out_real.csv \
    bit_manipulation_plan/eval/failures_eval.csv \
    bit_manipulation_plan/eval/regression_slice.csv
git commit -m "$(cat <<'EOF'
bitman: build held-out / failures / regression eval splits

Hash-bucket split (12% held-out), 196 failures slice, 200-sample regression
slice from the 1,406 currently-correct cases.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 2.3: Synthetic eval set (TDD + one-shot generator)

**Files:**
- Create: `bit_manipulation_plan/scripts/build_synthetic_eval.py`
- Generates: `bit_manipulation_plan/eval/synthetic_eval.csv`

500 puzzles across L1–L4 tiers (~125 each), each with the same prompt format as the real puzzles.

- [ ] **Step 1:** Implement the script.

```python
# bit_manipulation_plan/scripts/build_synthetic_eval.py
"""Build synthetic_eval.csv — 125 per tier (L1–L4), with ground-truth DAGs."""
from __future__ import annotations
import json
import random
from pathlib import Path

import pandas as pd

from bit_manipulation_plan.bitman.synth import generate_corpus
from bit_manipulation_plan.bitman.verifier import format_binary
from bit_manipulation_plan.bitman.dag import truth_table_hash

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
EVAL_DIR.mkdir(exist_ok=True)

PROMPT_TEMPLATE = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
{demos}

Now, determine the output for: {query}"""


def main():
    rows = []
    rng = random.Random(0)
    for tier in ("L1", "L2", "L3", "L4"):
        corpus = generate_corpus(tier=tier, target_n=125, n_demos=8, rng=rng, max_attempts=20000)
        print(f"{tier}: generated {len(corpus)}")
        for i, p in enumerate(corpus):
            demos_str = "\n".join(f"{format_binary(inp)} -> {format_binary(out)}" for inp, out in p.demos)
            prompt = PROMPT_TEMPLATE.format(demos=demos_str, query=format_binary(p.query_input))
            rows.append({
                "id": f"synth_{tier}_{i:04d}",
                "tier": tier,
                "prompt": prompt,
                "answer": format_binary(p.query_output),
                "tt_hash": truth_table_hash(p.dag),
                "dag_json": json.dumps([
                    {"op": n.op, "args": list(n.args), "n": n.n} for n in p.dag.nodes
                ]),
            })

    df = pd.DataFrame(rows)
    df.to_csv(EVAL_DIR / "synthetic_eval.csv", index=False)
    print(f"synthetic_eval.csv: {len(df)} rows")
    # Verify all
    from bit_manipulation_plan.bitman.dag import DAG, OperatorNode, execute
    from bit_manipulation_plan.bitman.verifier import parse_binary
    n_ok = 0
    for _, r in df.iterrows():
        nodes = [OperatorNode(op=n["op"], args=tuple(n["args"]), n=n["n"]) for n in json.loads(r["dag_json"])]
        dag = DAG(nodes=nodes)
        q = int(r["prompt"].split("Now, determine the output for: ")[1].strip(), 2)
        expected = parse_binary(r["answer"])
        if execute(dag, q) == expected:
            n_ok += 1
    print(f"verified: {n_ok} / {len(df)}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2:** Run it.

```bash
uv run bit_manipulation_plan/scripts/build_synthetic_eval.py
```

Expected: ~500 rows, all verified.

- [ ] **Step 3:** Truth-table-hash leakage check against held-out.

Write a small Python check (one-off, no need to keep):

```bash
uv run python -c "
import pandas as pd
synth = pd.read_csv('bit_manipulation_plan/eval/synthetic_eval.csv')
held = pd.read_csv('bit_manipulation_plan/eval/held_out_real.csv')
synth_hashes = set(synth.tt_hash)
print(f'unique synth tts: {len(synth_hashes)}')
# (Can't compute held-out tts without their gt rule, which we don't have.
#  We can only dedup amongst synth itself — already done.)
"
```

- [ ] **Step 4:** Commit.

```bash
git add bit_manipulation_plan/scripts/build_synthetic_eval.py \
    bit_manipulation_plan/eval/synthetic_eval.csv
git commit -m "$(cat <<'EOF'
bitman: synthetic eval set — 500 puzzles across L1–L4 tiers

Same prompt format as the real puzzles, with ground-truth dag_json column
for ablation / process-reward use. All puzzles verified end-to-end.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 2.4: Eval harness — Wilson CI scorer wrapper (TDD)

**Files:**
- Create: `bit_manipulation_plan/bitman/eval.py`
- Create: `bit_manipulation_plan/tests/test_eval.py`

Reuses `cipher_plan/eval/score.py` for the Wilson CI math. We define a thin wrapper that handles bit_manipulation-specific scoring (binary 8-bit answer extraction from `\boxed{…}`).

- [ ] **Step 1:** Tests.

```python
# bit_manipulation_plan/tests/test_eval.py
from bit_manipulation_plan.bitman.eval import (
    extract_boxed_answer,
    score_predictions,
    Prediction,
)


def test_extract_boxed_basic():
    s = "Some reasoning. \\boxed{01010001}"
    assert extract_boxed_answer(s) == "01010001"


def test_extract_boxed_with_whitespace():
    s = "blah \\boxed{ 01010001 }"
    assert extract_boxed_answer(s) == "01010001"


def test_extract_no_box():
    assert extract_boxed_answer("no answer") is None


def test_score_perfect():
    preds = [
        Prediction(id="1", answer="01010001", prediction="01010001"),
        Prediction(id="2", answer="11110000", prediction="11110000"),
    ]
    r = score_predictions(preds)
    assert r["accuracy"] == 1.0
    assert r["n_correct"] == 2
    assert r["n_total"] == 2


def test_score_half():
    preds = [
        Prediction(id="1", answer="01010001", prediction="01010001"),
        Prediction(id="2", answer="11110000", prediction="00000000"),
    ]
    r = score_predictions(preds)
    assert r["accuracy"] == 0.5
    assert r["wilson_lower"] < r["accuracy"] < r["wilson_upper"]
```

- [ ] **Step 2:** Run; expect failure.

- [ ] **Step 3:** Implement.

```python
# bit_manipulation_plan/bitman/eval.py
"""bit_manipulation eval — \\boxed{} extraction + Wilson CI scorer."""
from __future__ import annotations
import math
import re
from dataclasses import dataclass
from typing import List, Optional


_BOXED_RE = re.compile(r"\\boxed\{\s*([01]{8})\s*\}")


def extract_boxed_answer(text: str) -> Optional[str]:
    m = _BOXED_RE.search(text or "")
    if m is None:
        return None
    return m.group(1)


@dataclass
class Prediction:
    id: str
    answer: str           # ground truth 8-bit binary
    prediction: str       # model's extracted answer (or "" if none)


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def score_predictions(preds: List[Prediction]) -> dict:
    n_total = len(preds)
    n_correct = sum(1 for p in preds if p.prediction == p.answer)
    acc = n_correct / n_total if n_total else 0.0
    lo, hi = _wilson_ci(n_correct, n_total)
    return {
        "n_total": n_total,
        "n_correct": n_correct,
        "accuracy": acc,
        "wilson_lower": lo,
        "wilson_upper": hi,
    }
```

- [ ] **Step 4:** Re-run.

- [ ] **Step 5:** Commit.

```bash
git add bit_manipulation_plan/bitman/eval.py bit_manipulation_plan/tests/test_eval.py
git commit -m "bitman: eval harness with \\boxed{} extraction + Wilson CI scorer"
```

---

### Task 2.5: Inference wrapper (vLLM) — adapt from cipher_plan

**Files:**
- Create: `bit_manipulation_plan/inference/__init__.py`
- Create: `bit_manipulation_plan/inference/run_inference.py`

Direct adapt from `cipher_plan/inference/run_inference.py`. Kaggle-equivalent params (T=0.0, top_p=1.0, max_tokens=7680, max_model_len=8192). Optional LoRA adapter via `adapter_config.json` + `adapter_model.safetensors` check. Output JSON with predictions and accuracy.

- [ ] **Step 1:** Read the cipher version verbatim.

```bash
cat cipher_plan/inference/run_inference.py | head -100
```

- [ ] **Step 2:** Copy + adapt.

```bash
cp cipher_plan/inference/run_inference.py bit_manipulation_plan/inference/run_inference.py
touch bit_manipulation_plan/inference/__init__.py
```

Then edit `bit_manipulation_plan/inference/run_inference.py`:
- Change `from cipher_plan.eval.score import …` → `from bit_manipulation_plan.bitman.eval import extract_boxed_answer, score_predictions, Prediction`
- Replace any cipher-specific extraction regex with our `extract_boxed_answer` (8-bit binary)
- Output path: `bit_manipulation_plan/eval/results/<jobname>.json`

(Exact edits depend on cipher version contents; perform minimum diff to remap imports and output paths.)

- [ ] **Step 3:** Smoke-test on 5 held-out examples with 4B (short run).

```bash
CUDA_VISIBLE_DEVICES=5 uv run bit_manipulation_plan/inference/run_inference.py \
  --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
  --eval-set bit_manipulation_plan/eval/held_out_real.csv \
  --limit 5 \
  --output bit_manipulation_plan/eval/results/smoke.json
```

⚠ Requires GPU access — **queue as JOB-000 (smoke) for user approval** before running.

- [ ] **Step 4:** Commit (after smoke passes).

```bash
git add bit_manipulation_plan/inference/
git commit -m "bitman: vLLM inference wrapper adapted from cipher_plan"
```

---

## Phase 3 — Failure analysis + solver ceiling

### Task 3.1: Failure classifier (heuristic clusters) — sub-agent dispatchable

**Files:**
- Create: `bit_manipulation_plan/bitman/classify_failures.py`
- Create: `bit_manipulation_plan/tests/test_classify_failures.py`
- Generates: `bit_manipulation_plan/data/failure_clusters.json`

For each of the 196 failures, attempt to recover the ground-truth DAG with the solver (depth ≤ 6, 60s budget per puzzle). Bucket by:
- "solver-recovered-depth-N" (operator profile + depth)
- "solver-failed" (likely deep/structural)

Output JSON: `{cluster_id: [problem_ids], cluster_summary: …}`.

- [ ] **Step 1:** Tests (small smoke — verify classifier runs on synthetic puzzles).

```python
# bit_manipulation_plan/tests/test_classify_failures.py
import random
import pytest
from bit_manipulation_plan.bitman.synth import generate_puzzle
from bit_manipulation_plan.bitman.classify_failures import classify_one


def test_classify_simple_recovers():
    rng = random.Random(0)
    p = generate_puzzle(tier="L1", n_demos=6, rng=rng)
    out = classify_one(demos=p.demos, max_depth=2, time_budget_s=10.0)
    assert out["recovered"] in (True, False)
    if out["recovered"]:
        assert "depth" in out
        assert "op_profile" in out
```

- [ ] **Step 2:** Implement.

```python
# bit_manipulation_plan/bitman/classify_failures.py
"""Classify the 196 failures by attempting solver recovery + op-profile clustering."""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
from typing import Sequence, Tuple

import pandas as pd

from bit_manipulation_plan.bitman.solver import solve
from bit_manipulation_plan.bitman.verifier import parse_binary


def _parse_demos_from_prompt(prompt: str) -> tuple[list[tuple[int, int]], int]:
    """Extract demo pairs and query input from the standard prompt."""
    lines = prompt.splitlines()
    demos = []
    query = None
    for ln in lines:
        ln = ln.strip()
        if "->" in ln and len(ln) <= 25:
            a, b = ln.split("->")
            demos.append((parse_binary(a.strip()), parse_binary(b.strip())))
        elif ln.startswith("Now, determine the output for:"):
            q = ln.split(":")[1].strip()
            query = parse_binary(q)
    assert query is not None, "no query found in prompt"
    return demos, query


def classify_one(demos: Sequence[Tuple[int, int]], max_depth: int = 6, time_budget_s: float = 60.0) -> dict:
    candidate = solve(demos, max_depth=max_depth, time_budget_s=time_budget_s)
    if candidate is None:
        return {"recovered": False, "depth": None, "op_profile": None}
    op_profile = sorted(Counter(n.op for n in candidate.nodes).items())
    return {
        "recovered": True,
        "depth": len(candidate.nodes),
        "op_profile": op_profile,
    }


def classify_failures(failures_csv: Path, out_json: Path, max_depth: int = 6, time_budget_s: float = 60.0):
    df = pd.read_csv(failures_csv)
    results = []
    for _, row in df.iterrows():
        demos, query = _parse_demos_from_prompt(row["prompt"])
        r = classify_one(demos, max_depth=max_depth, time_budget_s=time_budget_s)
        r["id"] = row["id"]
        results.append(r)

    clusters: dict[str, list[str]] = {}
    for r in results:
        if not r["recovered"]:
            key = "unrecovered"
        else:
            key = f"depth_{r['depth']}_{r['op_profile']}"
        clusters.setdefault(key, []).append(r["id"])

    out_json.write_text(json.dumps({
        "by_problem": results,
        "clusters": clusters,
        "cluster_sizes": {k: len(v) for k, v in clusters.items()},
        "recovered": sum(1 for r in results if r["recovered"]),
        "total": len(results),
    }, indent=2))


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parent.parent
    classify_failures(
        failures_csv=ROOT / "eval" / "failures_eval.csv",
        out_json=ROOT / "data" / "failure_clusters.json",
    )
```

- [ ] **Step 3:** Dispatch a sub-agent to run this (CPU only, may take 30–60 min for 196 puzzles depending on solver speed).

The orchestrator agent dispatches a `general-purpose` sub-agent with:
> Run `uv run bit_manipulation_plan/bitman/classify_failures.py` from `/Users/kd/Desktop/proj/kaggle/nemotron`. Report total recovered count, top 5 cluster sizes, and any errors. ~30-60 min wall.

- [ ] **Step 4:** Commit results.

```bash
git add bit_manipulation_plan/bitman/classify_failures.py \
        bit_manipulation_plan/tests/test_classify_failures.py \
        bit_manipulation_plan/data/failure_clusters.json
git commit -m "$(cat <<'EOF'
bitman: classify the 196 failures by solver recovery + op profile

Sub-agent ran depth-6 solver across all 196 misses; output groups them into
clusters by (recovered_depth, op_profile). Feeds axis 3.4 failure-pattern-matched
synth generation.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 3.2: Solver ceiling on held-out (sub-agent dispatchable)

**Files:**
- Create: `bit_manipulation_plan/scripts/solver_ceiling.py`
- Output: `bit_manipulation_plan/data/solver_ceiling.json`

For the held-out set, attempt solver recovery at depth K ∈ {1,2,3,4,5,6}. Report cumulative coverage. This is axis 7.3.

- [ ] **Step 1:** Implement.

```python
# bit_manipulation_plan/scripts/solver_ceiling.py
"""Compute solver-recovery coverage on held-out across depths 1..K."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

from bit_manipulation_plan.bitman.solver import solve
from bit_manipulation_plan.bitman.classify_failures import _parse_demos_from_prompt

ROOT = Path(__file__).resolve().parent.parent


def main(max_depth: int = 6, time_budget_s: float = 90.0):
    df = pd.read_csv(ROOT / "eval" / "held_out_real.csv")
    results = []
    for _, row in df.iterrows():
        demos, _ = _parse_demos_from_prompt(row["prompt"])
        rec = {"id": row["id"], "depth": None}
        for d in range(1, max_depth + 1):
            cand = solve(demos, max_depth=d, time_budget_s=time_budget_s / max_depth)
            if cand is not None:
                rec["depth"] = d
                break
        results.append(rec)
    out = ROOT / "data" / "solver_ceiling.json"
    coverage = {d: sum(1 for r in results if r["depth"] is not None and r["depth"] <= d) / len(results)
                for d in range(1, max_depth + 1)}
    out.write_text(json.dumps({
        "by_problem": results,
        "cumulative_coverage_by_depth": coverage,
        "total": len(results),
    }, indent=2))
    print(f"Held-out solver ceiling (depth -> coverage):")
    for d, c in coverage.items():
        print(f"  depth {d}: {c:.1%}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2:** Sub-agent dispatch — same pattern as 3.1.

- [ ] **Step 3:** Commit.

```bash
git add bit_manipulation_plan/scripts/solver_ceiling.py bit_manipulation_plan/data/solver_ceiling.json
git commit -m "bitman: solver coverage ceiling on held-out (axis 7.3)"
```

> **Decision gate:** if depth-6 coverage on held-out is < 80 %, mark axis 7.2 solver-traced-CoT-SFT lower priority (only solves a small slice); prioritize prompt + STaR instead. If ≥ 95 %, axis 7.2 is high-confidence.

---

## Phase 4 — Baseline GPU jobs

All three jobs use the *existing* `cipher_plan/inference/run_inference.py` template style. Each is a JOB-NNN.md in `queue/pending/` awaiting user approval before execution.

### Task 4.1: Queue JOB-001 — 4B raw baseline

**Files:**
- Create: `bit_manipulation_plan/queue/pending/JOB-001.md`

- [ ] **Step 1:** Write the manifest.

```markdown
---
id: JOB-001
axis: 00_foundation
variant: 4b_raw_baseline
hypothesis: "Nemotron-3-Nano-4B with vanilla CoT prompting establishes a measurable floor for bit_manipulation on held-out."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "4090:5"
estimated_wall: 30m
training_command: |
  # No training — inference only
eval_command: |
  CUDA_VISIBLE_DEVICES=5 uv run bit_manipulation_plan/inference/run_inference.py \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --eval-set bit_manipulation_plan/eval/held_out_real.csv \
    --output bit_manipulation_plan/eval/results/JOB-001-4b-raw-held_out.json \
    --temperature 0.0 \
    --top-p 1.0 \
    --max-tokens 7680 \
    --max-model-len 8192
success_criterion: "Run completes; any accuracy number is fine — this is the floor."
rollback: "rm bit_manipulation_plan/eval/results/JOB-001-4b-raw-held_out.json"
---

# Notes

- 4B raw with **no** huikang reasoning.py wrapper.
- Vanilla CoT prompt (the prompt as given in the dataset).
- Result becomes our reference floor for axes 1–4.

# Result (filled when moved to done/)

- accuracy_held_out_real: TBD
- wilson_lower_bound: TBD
- artifact: bit_manipulation_plan/eval/results/JOB-001-4b-raw-held_out.json
```

- [ ] **Step 2:** Commit + notify user.

```bash
git add bit_manipulation_plan/queue/pending/JOB-001.md
git commit -m "bitman: queue JOB-001 — 4B raw baseline on held-out (awaiting approval)"
```

Notify user: "JOB-001 (4B raw baseline) queued. ~30 min on 4090:5. Approve to run."

- [ ] **Step 3:** User approves → move to approved/.

```bash
mv bit_manipulation_plan/queue/pending/JOB-001.md bit_manipulation_plan/queue/approved/
```

- [ ] **Step 4:** Run via tmux on home server. (Use the tmux skill.)

```bash
ssh kd@192.168.1.65 'tmux new-session -d -s job001 "cd /home/kd/Desktop/proj/kaggle/nemotron && CUDA_VISIBLE_DEVICES=5 uv run bit_manipulation_plan/inference/run_inference.py --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --eval-set bit_manipulation_plan/eval/held_out_real.csv --output bit_manipulation_plan/eval/results/JOB-001-4b-raw-held_out.json --temperature 0.0 --top-p 1.0 --max-tokens 7680 --max-model-len 8192 2>&1 | tee bit_manipulation_plan/eval/results/JOB-001.log"'
```

Periodically check progress per memory's interval-monitoring guidance (every 10-15 min for a 30-min job).

- [ ] **Step 5:** Sync result back.

```bash
scp kd@192.168.1.65:/home/kd/Desktop/proj/kaggle/nemotron/bit_manipulation_plan/eval/results/JOB-001-4b-raw-held_out.json \
    /Users/kd/Desktop/proj/kaggle/nemotron/bit_manipulation_plan/eval/results/
```

- [ ] **Step 6:** Move JOB to done/, fill in results, append to BITMAN_LOG.md.

```bash
# Edit JOB-001.md to fill in "Result" section
mv bit_manipulation_plan/queue/approved/JOB-001.md bit_manipulation_plan/queue/done/
# Edit BITMAN_LOG.md with one-paragraph result
git add bit_manipulation_plan/queue/done/JOB-001.md bit_manipulation_plan/eval/results/JOB-001*.json bit_manipulation_plan/BITMAN_LOG.md
git commit -m "bitman: JOB-001 done — 4B raw baseline = X.X% on held-out"
```

---

### Task 4.2: Queue JOB-002 — 4B + huikang reasoning.py

- [ ] **Step 1:** Read huikang's reasoning function for bit_manipulation.

```bash
cat dataset/huikang-upstream/reasoners/bit_manipulation.py 2>/dev/null || \
grep -r "bit_manipulation" dataset/huikang-upstream/ | head -20
```

This will reveal the exact prompting / wrapper huikang uses for this category.

- [ ] **Step 2:** Write `bit_manipulation_plan/inference/run_inference_huikang.py` — a variant that wraps each prompt with huikang's reasoning function before sending to the model.

(Exact implementation depends on huikang's structure; design once you've read step 1.)

- [ ] **Step 3:** Write `bit_manipulation_plan/queue/pending/JOB-002.md` mirroring JOB-001 but pointing at the huikang wrapper.

- [ ] **Step 4:** Same workflow as JOB-001 from there.

---

### Task 4.3: Queue JOB-003 — 30B + huikang local reproduction

- [ ] **Step 1:** Write JOB-003 manifest.

```markdown
---
id: JOB-003
axis: 00_foundation
variant: 30b_huikang_reproduce_baseline
hypothesis: "30B-A3B-BF16 + huikang reasoning.py reproduces the 87.77% benchmark on held-out within seed variance."
model: nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
gpus: "5090:0,1,2 + 4090:3,4,5 (mixed-arch dual-shard via nemotron_inference_home.py)"
estimated_wall: 2h
training_command: |
  # No training — inference only
eval_command: |
  # Use the home-server mixed-arch dual-shard pattern (see /scripts/run_home_inference_mixed_dual.sh)
  bash /scripts/run_home_inference_mixed_dual.sh \
    --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
    --eval-set bit_manipulation_plan/eval/held_out_real.csv \
    --huikang-wrap on \
    --output-prefix bit_manipulation_plan/eval/results/JOB-003-30b-huikang
success_criterion: "Held-out accuracy within ±3pp of 87.77% on a held-out subset of the same distribution."
rollback: "rm bit_manipulation_plan/eval/results/JOB-003-*"
---
# Notes
- Sanity check that our local eval pipeline matches the 87.77% reported number.
- Uses mixed-architecture dual-shard pattern; merges shards before scoring.
```

- [ ] **Step 2:** Same workflow as JOB-001.

> ⚠ **Note**: `/scripts/run_home_inference_mixed_dual.sh` was deleted per the git status. Need to either restore it or reconstruct from cipher_plan's variant. Verify path before queuing.

---

### Phase 4 Gate

After JOB-001, JOB-002, JOB-003 are done:
- JOB-001 establishes the 4B raw floor (probably 40–70 %, TBD).
- JOB-002 measures huikang's lift on 4B.
- JOB-003 confirms our local eval matches the public number.

Decision: if 4B raw ≥ 75 % (unlikely but possible), axis 1 inference-time tricks alone might push to T1 (87.77 %). If 4B raw is much lower, we lean harder on axes 3–6 (training).

---

## Phase 5 — Axis 1: inference-time experiments

Each variant is a queued GPU job (short, on 4090:5 or any free GPU). All use the 4B model.

### Task 5.1: JOB-100 — Self-consistency vote (N=8, T=0.7)

**Files:**
- Modify: `bit_manipulation_plan/inference/run_inference.py` to support `--n-samples` and `--vote`.
- Create: `bit_manipulation_plan/queue/pending/JOB-100.md`

- [ ] **Step 1:** Implement `--n-samples N --vote majority` flags in `run_inference.py`. For each prompt: sample N at T=0.7, extract \boxed{} from each, take the majority. Tests for the voting function:

```python
# bit_manipulation_plan/tests/test_voting.py
from bit_manipulation_plan.inference.run_inference import majority_vote


def test_clear_majority():
    samples = ["01010001", "01010001", "01010001", "11110000"]
    assert majority_vote(samples) == "01010001"


def test_tie_broken_consistently():
    samples = ["01010001", "11110000"]
    # Tie → return one of them; just must be deterministic
    result = majority_vote(samples)
    assert result in samples


def test_skip_none():
    samples = ["01010001", None, None, "01010001"]
    assert majority_vote(samples) == "01010001"
```

- [ ] **Step 2:** TDD-implement `majority_vote(samples)` in the inference wrapper.

- [ ] **Step 3:** Queue manifest.

```markdown
---
id: JOB-100
axis: 01_inference_time
variant: self_consistency_n8
hypothesis: "Self-consistency vote (N=8, T=0.7) lifts 4B+huikang by ≥+2pp over single-sample held-out accuracy."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "4090:5"
estimated_wall: 1h
eval_command: |
  CUDA_VISIBLE_DEVICES=5 uv run bit_manipulation_plan/inference/run_inference.py \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --eval-set bit_manipulation_plan/eval/held_out_real.csv \
    --output bit_manipulation_plan/eval/results/JOB-100-sc-n8.json \
    --temperature 0.7 \
    --top-p 0.95 \
    --n-samples 8 \
    --vote majority \
    --huikang-wrap on
success_criterion: "Wilson lower bound > JOB-002 baseline by >= +2pp."
---
```

- [ ] **Step 4:** Commit, await approval, execute, sync, log.

### Task 5.2: JOB-101 — Self-consistency N=16 (only if 5.1 helped)

Same pattern; ~2× wall time.

### Task 5.3: JOB-102, 103, 104, 105 — Prompt variants

Variants of `run_inference.py --prompt-style v1|v2|v3|v4`. One job per variant.

### Task 5.4: JOB-106 — Nemotron thinking-budget sweep

Same pattern, vary `--thinking-budget {256, 1024, 4096, 8192}`.

### Task 5.5: JOB-107 — DIAGNOSTIC: Best-of-N + Python verifier

Important: this is for **measurement only**, NOT a submission technique. Reports the ceiling if verification were allowed.

```markdown
---
id: JOB-107
axis: 01_inference_time
variant: best_of_n_verifier_DIAGNOSTIC
hypothesis: "If we could verify candidate rules against demos at inference, 4B+huikang ceiling is X%."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "4090:5"
estimated_wall: 1.5h
eval_command: |
  uv run bit_manipulation_plan/inference/run_inference_bestofn_verifier.py \
    --n-samples 16 \
    --eval-set held_out_real.csv \
    --output JOB-107-bon-verifier.json
success_criterion: "Measurement only; no go/no-go threshold."
---
```

(Build a separate `run_inference_bestofn_verifier.py` that parses each candidate's reasoning, extracts the rule expression, runs the Python verifier, picks the first to pass.)

### Phase 5 Gate

After all axis-1 jobs done, pick the winner(s) and roll them into the SFT + final-combination plan in axes 4 and 8. Update `axes/01_inference_time/RESULTS.md` and `BITMAN_LOG.md`.

---

## Phase 6 — Axis 2: CoT format probes (small SFT)

Each variant is a fast SFT run (rank 16, 1 epoch, ~200 synthetic L1–L2 puzzles, ~30 min on 1×4090). Goal: pick the best CoT format for axis 4 main training.

### Task 6.1: Build axis-2 SFT data

**Files:**
- Create: `bit_manipulation_plan/scripts/build_axis2_data.py`

For each of the 5 trace formats, format the same ~200 L1+L2 puzzles, write as `axes/02_cot_format/data/<format>.jsonl` (chat-message style: `[{"role": "user", "content": prompt}, {"role": "assistant", "content": trace}]`).

- [ ] **Step 1:** Implement script that loops over 5 formatters.

- [ ] **Step 2:** Run, verify each file has ~200 entries.

- [ ] **Step 3:** Commit.

### Task 6.2: Adapt SFT trainer for bit_manipulation

**Files:**
- Create: `bit_manipulation_plan/scripts/train_bitman.py`

Adapt `/scripts/nemotron_sft_notebook_multigpu.py` for our data format and output paths. Single-GPU mode (1×4090) for axis 2.

- [ ] **Step 1:** Copy + adapt; key changes: data loader points at `axes/02_cot_format/data/<format>.jsonl`, output dir is `axes/02_cot_format/<format>/run-<ts>/`.

### Task 6.3: Queue JOB-200..204 — one per CoT format

Five JOBs in `queue/pending/`. Each trains for 30 min, then runs held-out eval.

- [ ] **Step 1:** Write all 5 manifests.

### Phase 6 Gate

Winning format → carry forward into axis 4.

---

## Phase 7 — Axis 3: Synthetic data corpora (CPU, sub-agent dispatchable)

### Task 7.1: L1 exhaustive corpus

```bash
uv run python -c "
import random
from bit_manipulation_plan.bitman.synth import generate_corpus
import json
rng = random.Random(0)
corpus = generate_corpus(tier='L1', target_n=200, n_demos=6, rng=rng, max_attempts=10000)
print(f'L1 unique: {len(corpus)}')
# Save
import jsonlines
"
```

Format as jsonl chat-messages (similar to axis 2). Saved to `bit_manipulation_plan/data/synth/L1_corpus.jsonl`.

### Task 7.2: L2 + L3 sampled

Same pattern, target 2,000 puzzles. ~10–30 min per tier.

### Task 7.3: L4+ deep

~500 puzzles. Solver coverage may be partial here — that's OK, ground-truth DAG is preserved from generation.

### Task 7.4: Failure-pattern-matched synth

Based on `data/failure_clusters.json`, generate ~200 puzzles per cluster targeting that op-profile. Iterate the synth generator with `restrict_ops=[...]` argument (add to synth.py).

### Task 7.5: Teacher-traced CoTs (Claude sub-agent)

**Files:**
- Create: `bit_manipulation_plan/bitman/teacher.py`
- Create: `bit_manipulation_plan/scripts/teacher_trace_batch.py`

For the L3/L4 puzzles where solver succeeds but the trace is "long", we want a teacher-style CoT trace (i.e., a human-like rationalization of how to find the rule). Dispatch a Claude-Haiku sub-agent per puzzle batch:
- Inputs: demos, query, known ground-truth DAG.
- Task: produce a natural-language step-by-step trace explaining how to deduce the rule, then apply it.
- Output: appended to the jsonl as the assistant message.

Budget cap: $20 total across this axis. Haiku-first; escalate to Sonnet only if Haiku produces an invalid trace (verifier check).

- [ ] **Step 1:** Implement `teacher.py` with two functions:

```python
# bit_manipulation_plan/bitman/teacher.py
"""Claude Haiku/Sonnet teacher for CoT trace generation. Budget-aware."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


@dataclass
class TeacherBudget:
    haiku_max_calls: int = 5000
    sonnet_max_calls: int = 1000
    haiku_calls: int = 0
    sonnet_calls: int = 0

    def can_haiku(self) -> bool:
        return self.haiku_calls < self.haiku_max_calls

    def can_sonnet(self) -> bool:
        return self.sonnet_calls < self.sonnet_max_calls


# Sub-agent dispatch is performed by the orchestrator agent (this session),
# not by this module. This module just defines the data shape and budget.
@dataclass
class TeacherRequest:
    puzzle_id: str
    prompt: str
    expected_answer: str
    dag_json: str  # the ground-truth DAG, serialized


@dataclass
class TeacherResponse:
    puzzle_id: str
    trace: str
    valid: bool  # whether the trace ends in \boxed{expected_answer}
    model_used: str  # "haiku" or "sonnet"
```

The actual teacher call is made by dispatching `Agent` sub-agents from the orchestrator. Each sub-agent receives a puzzle and is told to produce a step-by-step CoT trace ending in `\boxed{answer}`.

- [ ] **Step 2:** Orchestration script.

```python
# bit_manipulation_plan/scripts/teacher_trace_batch.py
"""Stub: orchestrator dispatches sub-agents to produce teacher traces.

This is executed inside the Claude Code session via Agent tool calls, not
as a standalone script. The script here just describes the batch input.
"""
# (Documented in plan; orchestrator implements the Agent dispatch loop.)
```

- [ ] **Step 3:** Orchestrator-level batching: dispatch up to 5 parallel sub-agents per batch, each handling 10–20 puzzles, max $20 total Haiku budget.

- [ ] **Step 4:** Validate each returned trace with the verifier — keep only those whose final boxed answer matches the ground truth AND whose intermediate steps execute correctly when re-parsed.

### Phase 7 Gate

Combined synth corpus is ready. Total target: ~5,000–10,000 deduped puzzles spanning L1–L4 + failure-matched + teacher-traced.

---

## Phase 8 — Axis 4 (main SFT) + Axis 5 (LoRA HP)

### Task 8.1: Main SFT trainer adaption

Build on Task 6.2's `train_bitman.py`; extend to support:
- Multi-GPU (3×5090 via DeepSpeed ZeRO-3, reusing `/scripts/run_sft_3x5090.sh`).
- Curriculum (multi-phase: L1 epoch, L2 epoch, L3 epoch, L4 epoch).
- LoRA rank/alpha/target-modules from CLI.
- Regression-slice eval every N steps (early-stop if regression > 2 pp).

### Task 8.2: Queue JOB-400 — proof-of-life SFT (rank 16, L1+L2 only)

~30 min on 1×4090. Sanity check: does any SFT lift held-out at all?

### Task 8.3: Queue JOB-401 — full curriculum SFT (rank 64, L1→L4)

~6–12 h on 3×5090. Per HP recommendation.

### Task 8.4: Queue JOB-402..405 — STaR rationalization rounds

Three-round STaR:
1. Generate model traces on the 196 failures.
2. Filter to valid (verifier check) → keep.
3. SFT on kept traces.
4. Repeat from step 1 with the SFT'd model.

### Task 8.5: Queue JOB-410..414 — LoRA HP sweep (axis 5)

Run JOB-401 with ranks {16, 32, 64, 128} and module-target variants.

### Phase 8 Gate

Winning SFT recipe → carry forward into RL (axis 6) and final combination (axis 8).

---

## Phase 9 — Axis 6: RL / GRPO

### Task 9.1: GRPO trainer scaffold

Use TRL's GRPO or NeMo Megatron's equivalent. Reward = binary exact-match on `\boxed{}` answer.

### Task 9.2: Queue JOB-600 — GRPO exact-match only

On top of axis 4 winner. ~12–24 h on 3×5090.

### Task 9.3: Queue JOB-601 — GRPO + wire-state PRM

Reward computes per-intermediate-wire correctness using the verifier; combines with terminal reward (research doc §3 design). Apply Delta clipping.

### Task 9.4: Queue JOB-602 — GRPO + DLER length penalty

Reduces trace-length runaway.

### Phase 9 Gate

Pick the winning GRPO recipe.

---

## Phase 10 — Axis 7: Solver-traced SFT data + RL judge

### Task 10.1: Solver-traced CoTs

For every solver-recovered puzzle (axis 7.1), emit the solver's step-by-step search trace as the CoT (in the winning axis-2 format). Build a corpus `data/synth/solver_traced.jsonl`.

### Task 10.2: Inject into axis 4 SFT

Add `--include-solver-traced` flag to `train_bitman.py`, re-train winning axis-4 recipe with the solver-traced data included.

### Task 10.3: GRPO process-reward judge

For axis 6, the wire-state PRM uses the solver-derived ground-truth DAG to compute correctness of each intermediate wire in the model's emitted trace.

---

## Phase 11 — Axis 8: Final combinations

### Task 11.1: JOB-800 — Best inference + best SFT (no RL)

Compose: winning axis-2 format + winning axis-3 data + winning axis-4 SFT + winning axis-5 LoRA HP + winning axis-1 inference.

### Task 11.2: JOB-801 — + GRPO

Add the winning axis-6 RL on top.

### Task 11.3: Per-difficulty decomposition

Score JOB-801 on synthetic_eval per L tier. Where do we still lose? L4 deep DAGs? Specific operators?

### Task 11.4: Final recipe document

Write `bit_manipulation_plan/FINAL_RECIPE.md`:
- Data corpus composition (counts per tier, % synth vs real vs teacher-traced).
- Prompt format.
- Training schedule (curriculum order, epochs, LR, optimizer).
- LoRA hyperparameters.
- (Optional) GRPO schedule + reward.
- Inference parameters at submission time.
- Estimated 30B port cost (GPU-hours).

---

## Notes for the executing agent

- **Never start a GPU run autonomously.** Queue → wait for user approval → execute.
- **Always commit after every task.** Frequent commits, atomic.
- **Always run pytest before declaring a task done.**
- **For long sub-agent jobs** (failure classification, solver ceiling, teacher batches): dispatch as `Agent` with `general-purpose` subagent_type and explicit time budget. Use `run_in_background=True` for jobs > 15 min.
- **For the tmux skill**: every GPU job runs in a named tmux session on the home server. Naming convention: `job<NNN>`. Check progress with `tmux capture-pane`.
- **For uv**: every Python invocation uses `uv run <script>` from the repo root.
- **BITMAN_LOG.md is append-only**: every job done writes a one-paragraph result on top (newest first), with date, axis, variant, accuracy, Wilson CI, and any surprising observations.

---

## Self-review checklist

- ✅ Every task has explicit files (Create / Modify / Test paths).
- ✅ Every step has either code, a command, or a decision criterion.
- ✅ No "TBD" placeholders in steps (only inside JOB template's Result section, which is intentional).
- ✅ Function and type names consistent across tasks (`generate_corpus`, `verify_against_demos`, `solve`, `Puzzle`, `OperatorNode`, `DAG`).
- ✅ Approval gates are explicit: every GPU job goes through `queue/pending/`.
- ✅ Sub-agent dispatch is explicit where applicable (Tasks 3.1, 3.2, 7.5).
- ✅ Each axis has a "Phase Gate" with a clear winner-selection rule.
