"""Unit tests for cryptag.op_semantics.OP_TABLE.

Phase 0 F3 — covers high-confidence arithmetic operators, division/modulo
by-zero handling, and digit-wise bitwise operators with operand-widening.
The ambiguous `<` and `>` semantics are resolved empirically in Step 6 and
asserted at the bottom of the file once the resolver picks a winner.
"""
from cryptag.op_semantics import OP_TABLE


# --- High-confidence canonical arithmetic ---

def test_add():
    assert OP_TABLE["+"](12, 34) == 46


def test_sub():
    assert OP_TABLE["-"](34, 12) == 22


def test_mul():
    assert OP_TABLE["*"](12, 34) == 408


def test_div_floor():
    assert OP_TABLE["/"](34, 5) == 6  # floor division (real puzzles produce integer outputs)


def test_div_by_zero_returns_sentinel():
    # Real puzzles never have division-by-zero in solvable form.
    # Convention: return None to signal "unsolvable under this operator".
    assert OP_TABLE["/"](34, 0) is None


def test_mod():
    assert OP_TABLE["%"](34, 5) == 4


def test_mod_by_zero_returns_none():
    assert OP_TABLE["%"](34, 0) is None


# --- Digit-wise bitwise operators ---

def test_digit_or():
    # 13 | 24 -> "13" "24" -> digit-wise (1|2, 3|4) -> (3, 7) -> 37
    assert OP_TABLE["|"](13, 24) == 37


def test_digit_and():
    assert OP_TABLE["&"](13, 24) == 0


def test_digit_xor():
    assert OP_TABLE["^"](13, 24) == 37


def test_digit_op_widens():
    # 5 | 22 -> pad 5 -> "05" "22" -> (0|2, 5|2) = (2, 7) -> 27
    assert OP_TABLE["|"](5, 22) == 27


# --- Ambiguous operators (chosen semantics; see op_semantics.md for rationale) ---

def test_lt_canonical():
    # < canonical = less-than compare: returns 1 if a < b else 0
    assert OP_TABLE["<"](5, 9) == 1
    assert OP_TABLE["<"](9, 5) == 0
    assert OP_TABLE["<"](7, 7) == 0


def test_gt_canonical():
    # > canonical = greater-than compare: returns 1 if a > b else 0
    assert OP_TABLE[">"](9, 5) == 1
    assert OP_TABLE[">"](5, 9) == 0
    assert OP_TABLE[">"](7, 7) == 0


def test_all_10_ops_present():
    expected = set("+-*/%|&^<>")
    assert set(OP_TABLE.keys()) == expected


def test_ambiguous_candidates_exposed():
    """F2 solver consumes AMBIGUOUS_CANDIDATES for per-puzzle operator search."""
    from cryptag.op_semantics import AMBIGUOUS_CANDIDATES
    assert "<" in AMBIGUOUS_CANDIDATES
    assert ">" in AMBIGUOUS_CANDIDATES
    # Canonical semantics must appear in the candidate dict (as the default).
    assert "lt_compare" in AMBIGUOUS_CANDIDATES["<"]
    assert "gt_compare" in AMBIGUOUS_CANDIDATES[">"]
