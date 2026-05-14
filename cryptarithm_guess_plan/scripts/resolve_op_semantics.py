"""Empirical resolver: for ambiguous operator chars, find the candidate
semantics that best explains real cryptarithm_guess puzzles.

Approach (single-op mode, as specified by Phase 0 plan Step 6):
For each puzzle that uses ONLY the ambiguous op in its examples,
try each candidate semantics. Count puzzles whose digit-symbol bijection
is consistent under that candidate. Pick the candidate with the highest hit rate.

Approach (mixed-op mode, added because the dataset's example blocks are nearly
always mixed-operator — see resolution log for empirical motivation):
For each puzzle that contains the ambiguous op-char in any LHS, enumerate
plausible (operator-per-example, candidate-semantics) assignments. The
operator for an example is a single OP_CHAR position in the LHS; the rest of
the OP_CHARS in that LHS are treated as cipher symbols. Test each candidate
semantics for the ambiguous char (canonical for all others) for consistency.
A hit means: there exists at least one assignment under which a consistent
digit-symbol bijection exists for the puzzle.
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
from itertools import permutations, product

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cryptag.op_semantics import _digit_op_factory, OP_TABLE  # noqa: E402


OP_CHARS = set("+-*/%|&^<>")


CANDIDATES = {
    "<": {
        "lt_compare": lambda a, b: 1 if a < b else 0,
        "shift_left_decimal": lambda a, b: a * (10 ** b) if 0 <= b <= 9 else None,
        "min": lambda a, b: min(a, b),
        "max": lambda a, b: max(a, b),
        "prepend": lambda a, b: int(f"{a}{b}"),  # same as concat
        "digit_lt": _digit_op_factory(lambda x, y: 1 if x < y else 0),
    },
    ">": {
        "gt_compare": lambda a, b: 1 if a > b else 0,
        "shift_right_decimal": lambda a, b: a // (10 ** b) if 0 <= b <= 9 else None,
        "min": lambda a, b: min(a, b),
        "max": lambda a, b: max(a, b),
        "append_reverse": lambda a, b: int(f"{b}{a}"),  # reverse-concat
        "digit_gt": _digit_op_factory(lambda x, y: 1 if x > y else 0),
    },
}


# ---------------------------------------------------------------------------
# Prompt parsing helpers
# ---------------------------------------------------------------------------

def parse_eq_line(line: str) -> tuple[str, str] | None:
    if "=" not in line:
        return None
    lhs, _, rhs = line.partition("=")
    return lhs.strip(), rhs.strip()


def extract_example_lines(prompt: str) -> list[str]:
    example_block = prompt.split("Now, determine the result for:")[0]
    return [
        ln.strip() for ln in example_block.strip().splitlines()
        if "=" in ln and not ln.startswith("In Alice") and not ln.startswith("Below are")
    ]


def symbol_set(s: str) -> set[str]:
    return {c for c in s if c not in OP_CHARS and not c.isspace() and c != "="}


# ---------------------------------------------------------------------------
# Single-op consistency check (as in plan Step 6)
# ---------------------------------------------------------------------------

def tokenize_single_op(s: str, op_char: str) -> list[str]:
    """Split s by op_char, expecting all non-op chars to be cipher symbols."""
    return s.split(op_char)


def is_consistent_single_op(examples: list[tuple[str, str]], op_char: str, op_fn) -> bool:
    """Plan-spec consistency check: every LHS uses EXACTLY op_char as the operator."""
    all_syms: set[str] = set()
    for lhs, rhs in examples:
        all_syms |= symbol_set(lhs)
        all_syms |= symbol_set(rhs)
    if len(all_syms) > 10:
        return False
    syms = sorted(all_syms)
    n = len(syms)
    for perm in permutations(range(10), n):
        mapping = dict(zip(syms, perm))
        ok = True
        for lhs, rhs in examples:
            operands = tokenize_single_op(lhs, op_char)
            if len(operands) < 2:
                ok = False
                break
            try:
                int_operands = [
                    int("".join(str(mapping[ch]) for ch in operand)) if operand else None
                    for operand in operands
                ]
                expected = int("".join(str(mapping[ch]) for ch in rhs))
            except KeyError:
                ok = False
                break
            if any(o is None for o in int_operands):
                ok = False
                break
            # Apply op_fn left-to-right
            acc = int_operands[0]
            for operand in int_operands[1:]:
                res = op_fn(acc, operand)
                if res is None:
                    acc = None
                    break
                acc = res
            if acc is None or acc != expected:
                ok = False
                break
        if ok:
            return True
    return False


# ---------------------------------------------------------------------------
# Mixed-op consistency check (handles real-world mixed-operator examples)
# ---------------------------------------------------------------------------

def candidate_operator_positions(lhs: str, forbidden: set[str]) -> list[tuple[int, str]]:
    """Return all (index, char) pairs where lhs[index] is an OP_CHAR AND can
    plausibly be the operator. The char must NOT be in `forbidden` (i.e., known
    to be a cipher symbol — typically because it appears in some RHS).

    Edge positions are allowed (treated as operator with one empty/zero operand);
    edge-position consistency is unusual but observed in the dataset, where
    some example lines have the OP_CHAR at the LAST position with no obvious
    interior alternative.
    """
    out = []
    for i, c in enumerate(lhs):
        if c not in OP_CHARS:
            continue
        if c in forbidden:
            continue
        out.append((i, c))
    return out


def chars_in_any_rhs(examples: list[tuple[str, str]]) -> set[str]:
    """Chars appearing in any RHS — these are guaranteed cipher symbols."""
    s = set()
    for _lhs, rhs in examples:
        for c in rhs:
            if c != "=" and not c.isspace():
                s.add(c)
    return s


def make_op_lookup(amb_char: str, amb_fn):
    """Return a function {op_char -> callable(int,int)->int|None} that uses
    amb_fn for amb_char and the canonical OP_TABLE for everything else."""
    def lookup(op_char):
        if op_char == amb_char:
            return amb_fn
        return OP_TABLE[op_char]
    return lookup


def is_consistent_mixed_op(
    examples: list[tuple[str, str]],
    amb_char: str,
    amb_fn,
    max_perms: int = 10**6,
) -> bool:
    """Mixed-op check: for the puzzle, enumerate (operator-position-per-example)
    choices, and for each choice find a digit-bijection consistent with all
    examples. Returns True if at least one (assignment, bijection) works.

    Cap the bijection search per (assignment, n_symbols) by `max_perms` to
    avoid pathological runtime. With ≤8 distinct symbols → ≤8! = 40320 perms,
    which is fine. With 10 distinct symbols → 10! = 3.6M; we cap there.
    """
    op_lookup = make_op_lookup(amb_char, amb_fn)
    # Chars that appear in any RHS are cipher symbols (operators cannot
    # appear in a RHS, which holds the numeric result).
    rhs_chars = chars_in_any_rhs(examples)
    # For each example, list candidate operator positions
    per_example_positions = []
    for lhs, _rhs in examples:
        positions = candidate_operator_positions(lhs, rhs_chars)
        if not positions:
            return False  # no operator at all → unsolvable in this framing
        per_example_positions.append(positions)

    # Lower bound on cipher-symbol count: (a) non-OP_CHAR characters anywhere,
    # plus (b) any character that appears in some RHS (since RHS holds no
    # operator). If that lower bound already exceeds 10, no bijection into
    # 0..9 exists.
    forced_syms = set()
    for lhs, rhs in examples:
        for c in lhs:
            if c != "=" and not c.isspace() and c not in OP_CHARS:
                forced_syms.add(c)
        for c in rhs:
            if c != "=" and not c.isspace():
                forced_syms.add(c)
    if len(forced_syms) > 10:
        return False

    # Enumerate operator-position assignments (product over examples). For each
    # assignment, derive the operator-char-per-example and the cipher-symbol
    # set (= superset minus operator chars at their chosen positions). Then try
    # all bijections.
    assignment_iter = product(*per_example_positions)
    n_assignments = 1
    for ps in per_example_positions:
        n_assignments *= len(ps)
    # Cap assignments to avoid blowup; allow modest enumeration depth.
    if n_assignments > 4096:
        return False

    for assignment in assignment_iter:
        # assignment is a tuple of (idx, op_char) — one per example
        # operator chars used (per example)
        op_chars_used = [a[1] for a in assignment]
        # Cipher symbols = superset minus chars used as operator (per example)
        # Note: an op_char can appear at non-op positions in *other* examples
        # and be treated as cipher symbol there. So we cannot exclude the char
        # from the cipher set globally if it ALSO appears at a non-op position
        # somewhere. We include in cipher set the chars that appear at
        # non-operator positions in any LHS, plus all non-op chars.
        cipher_syms = set()
        for k, (lhs, rhs) in enumerate(examples):
            op_idx = assignment[k][0]
            for i, ch in enumerate(lhs):
                if i == op_idx:
                    continue
                cipher_syms.add(ch)
            for ch in rhs:
                cipher_syms.add(ch)
        # Drop spaces and '='
        cipher_syms.discard("=")
        cipher_syms.discard(" ")
        if len(cipher_syms) > 10:
            continue

        syms = sorted(cipher_syms)
        n = len(syms)
        # Cap permutations
        perm_count = 1
        for k in range(10, 10 - n, -1):
            perm_count *= k
        if perm_count > max_perms:
            continue

        # Pre-compute, per example: (operands_as_lists_of_syms, op_char, rhs_syms)
        prepared = []
        for k, (lhs, rhs) in enumerate(examples):
            op_idx = assignment[k][0]
            op_char = assignment[k][1]
            left_seg = lhs[:op_idx]
            right_seg = lhs[op_idx + 1:]
            # Edge-position operator: treat empty side as integer 0 (handled
            # in the bijection-evaluation step).
            prepared.append((list(left_seg), list(right_seg), op_char, list(rhs)))

        # Try every bijection of cipher symbols → distinct digits
        for perm in permutations(range(10), n):
            mapping = dict(zip(syms, perm))
            ok = True
            for left_seg, right_seg, op_char, rhs_syms in prepared:
                try:
                    left_val = (
                        int("".join(str(mapping[c]) for c in left_seg))
                        if left_seg else 0
                    )
                    right_val = (
                        int("".join(str(mapping[c]) for c in right_seg))
                        if right_seg else 0
                    )
                    expected = int("".join(str(mapping[c]) for c in rhs_syms))
                except KeyError:
                    ok = False
                    break
                fn = op_lookup(op_char)
                res = fn(left_val, right_val)
                if res is None or res != expected:
                    ok = False
                    break
            if ok:
                return True
    return False


# ---------------------------------------------------------------------------
# Puzzle filtering
# ---------------------------------------------------------------------------

def load_guess_puzzles() -> pd.DataFrame:
    train = pd.read_csv("dataset/train.csv")
    cats = pd.read_csv("dataset/train_categories.csv")
    g = train.merge(cats[["id", "category"]], on="id", how="left")
    return g[g["category"] == "cryptarithm_guess"].reset_index(drop=True)


def filter_single_op_puzzles(g: pd.DataFrame, op_char: str):
    """Plan Step 6 filter: examples use ONLY op_char (no other OP_CHAR in any LHS)."""
    puzzles = []
    for _, row in g.iterrows():
        example_lines = extract_example_lines(row["prompt"])
        ops_in_examples = set()
        for ln in example_lines:
            lhs, _, _ = ln.partition("=")
            ops_in_examples.update(c for c in lhs if c in OP_CHARS)
        if ops_in_examples == {op_char}:
            examples = []
            ok = True
            for ln in example_lines:
                p = parse_eq_line(ln)
                if p is None:
                    ok = False
                    break
                examples.append(p)
            if ok:
                puzzles.append((row["id"], examples))
    return puzzles


def filter_mixed_op_puzzles(g: pd.DataFrame, op_char: str, max_lhs_op_chars: int = 5):
    """Mixed-op filter: at least one example has op_char as a plausible operator
    (interior position, not in rhs), AND no LHS has more than `max_lhs_op_chars`
    op-char positions (cap enumeration size)."""
    puzzles = []
    for _, row in g.iterrows():
        example_lines = extract_example_lines(row["prompt"])
        examples = []
        ok = True
        for ln in example_lines:
            p = parse_eq_line(ln)
            if p is None:
                ok = False
                break
            examples.append(p)
            lhs, rhs = p
            if sum(1 for c in lhs if c in OP_CHARS) > max_lhs_op_chars:
                ok = False
                break
        if not ok or not examples:
            continue
        # Does any example have op_char as a plausible operator?
        rhs_chars = chars_in_any_rhs(examples)
        any_evidence = any(
            any(c == op_char for _, c in candidate_operator_positions(lhs, rhs_chars))
            for lhs, _rhs in examples
        )
        if any_evidence:
            puzzles.append((row["id"], examples))
    return puzzles


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    g = load_guess_puzzles()
    print(f"loaded {len(g)} cryptarithm_guess puzzles")

    for op_char in ["<", ">"]:
        print()
        print("=" * 72)
        print(f"Resolving operator '{op_char}'")
        print("=" * 72)

        # --- Single-op mode (as specified in plan Step 6) ---
        single = filter_single_op_puzzles(g, op_char)
        print(f"single-op puzzles (examples use ONLY '{op_char}'): {len(single)}")
        if single:
            print("  candidate            hits / total   pct")
            for name, fn in CANDIDATES[op_char].items():
                t0 = time.time()
                hits = 0
                for _pid, ex in single:
                    try:
                        if is_consistent_single_op(ex, op_char, fn):
                            hits += 1
                    except Exception:
                        pass
                dt = time.time() - t0
                pct = 100 * hits / max(1, len(single))
                print(f"  {name:<22} {hits:>3} / {len(single):>3}    {pct:5.1f}%   ({dt:.1f}s)")
        else:
            print(f"  (no single-op puzzles for '{op_char}' — see mixed-op mode below)")

        # --- Mixed-op mode ---
        mixed = filter_mixed_op_puzzles(g, op_char)
        print(f"\nmixed-op puzzles (LHS contains '{op_char}' somewhere): {len(mixed)}")
        if mixed:
            print("  candidate            hits / total   pct")
            for name, fn in CANDIDATES[op_char].items():
                t0 = time.time()
                hits = 0
                for _pid, ex in mixed:
                    try:
                        if is_consistent_mixed_op(ex, op_char, fn):
                            hits += 1
                    except Exception:
                        pass
                dt = time.time() - t0
                pct = 100 * hits / max(1, len(mixed))
                print(f"  {name:<22} {hits:>3} / {len(mixed):>3}    {pct:5.1f}%   ({dt:.1f}s)")


if __name__ == "__main__":
    main()
