"""Synthetic cryptarithm_guess generator using the rule grammar from solver_v2.

Every generated puzzle has a known (rule, bijection, transform) and a gold
answer that is correct by construction (the generator applies the rule to
known operands and encodes them with the bijection).

Solver-verification note: solver_v2 is used as a quality filter. If the solver
finds the gold answer within the time budget, `solver_verified=True`. If not
(ambiguous / timeout / wrong vote), we still accept the puzzle and mark
`solver_verified=False`. All accepted puzzles have correct gold answers by
construction. For SFT purposes this is sufficient.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import random
from pathlib import Path
from typing import Optional

from .solver_v2 import OP_FUNCS, EX_OP_SEMANTICS, ALL_QUERY_SEMANTICS, TRANSFORMS, _reverse_int

# v2 (fixed): symbols use real special chars; operators strictly from +-*/%|&^<>
# v3 (new): per-puzzle operator/symbol assignment so |&^<> can be EITHER role.
# In real puzzles, |, &, ^, <, > often serve as digit symbols (not operators).
# _DUAL_CHARS can be operator OR symbol depending on per-puzzle sampling.
_OP_CHARS = set("+-*/%|&^<>")           # chars the teacher_cot can parse as ops
_PRIMARY_OPS = list("+-*/%")             # always operators, never symbols (familiar arithmetic)
_DUAL_CHARS = list("|&^<>")             # can be op OR symbol per puzzle
_PRIMARY_SYMS = list("'#]`[)\\$}\"{(@?!:~")  # always symbols (cipher-like chars)
_PUZZLE_OPS = list("+-*/%|&^<>")        # kept for backward-compat; use per-puzzle in v3

# Semantics that are straightforward for the solver (no weird edge cases)
_SAFE_EX_SEMANTICS = ["add", "sub", "abs_diff", "mul", "concat", "reverse_concat", "min", "max"]
_SAFE_QUERY_SEMANTICS = list(OP_FUNCS.keys())


@dataclass
class SynthConfig:
    seed: int = 42
    n_examples_range: tuple = (3, 5)
    operand_width_range: tuple = (2, 3)  # 2-3 digit operands (fast solver)
    mixed_op_fraction: float = 0.5
    n_symbols: int = 8  # fixed pool size: simpler than variable
    max_retries: int = 50
    solver_verify: bool = False  # set True to attempt solver round-trip (slow)
    solver_time_budget_s: float = 3.0
    v3_per_puzzle_ops: bool = False  # v3: per-puzzle operator assignment so |&^<> can be symbols


def _apply_transform(a: int, b: int, op_sem: str, rev_ops: bool, rev_res: bool, drop_lz: bool) -> Optional[int]:
    """Compute result with optional transform. Returns None if computation fails."""
    if rev_ops:
        a = _reverse_int(a) if a > 0 else 0
        b = _reverse_int(b) if b > 0 else 0
    fn = OP_FUNCS.get(op_sem)
    if fn is None:
        return None
    try:
        r = fn(a, b)
    except Exception:
        return None
    if r is None or r < 0:
        return None
    if rev_res:
        r = _reverse_int(r)
    if r < 0:
        return None
    return r


def _forward_verify(prompt: str, answer: str, digit_map: dict, op_to_sem: dict,
                    query_op_sem: str, rev_ops: bool, rev_res: bool, drop_lz: bool,
                    puzzle_op_chars: Optional[set] = None) -> bool:
    """Re-decode the prompt and verify the gold answer is correct by construction."""
    op_chars = puzzle_op_chars if puzzle_op_chars is not None else _OP_CHARS
    inv = {str(v): k for k, v in digit_map.items()}
    sym_to_digit = {k: str(v) for k, v in digit_map.items()}

    def decode_sym(s: str) -> Optional[int]:
        digits = ""
        for c in s:
            if c not in sym_to_digit:
                return None
            digits += sym_to_digit[c]
        try:
            return int(digits)
        except ValueError:
            return None

    lines = prompt.split("\n")
    for line in lines:
        line = line.strip()
        if not line or not any(c in line for c in op_chars):
            continue
        if "Now, determine" in line:
            # This is the query line
            query_part = line.split("Now, determine the result for:")[1].strip() if "Now, determine" in line else None
            if query_part is None:
                continue
            # Find op char (use the known op_to_sem keys + query_op_char from context)
            op_char = None
            for c in op_chars:
                if c in query_part:
                    op_char = c
                    break
            if op_char is None:
                return False
            lhs, _, rhs = query_part.partition(op_char)
            a_val = decode_sym(lhs.strip())
            b_val = decode_sym(rhs.strip())
            if a_val is None or b_val is None:
                return False
            r = _apply_transform(a_val, b_val, query_op_sem, rev_ops, rev_res, drop_lz)
            if r is None:
                return False
            r_str = str(r)
            if drop_lz:
                r_str = r_str.lstrip("0") or "0"
            try:
                expected_answer = "".join(inv[d] for d in r_str)
            except KeyError:
                return False
            return expected_answer == answer
    return False


def generate_puzzle(cfg: SynthConfig, rng: random.Random) -> Optional[dict]:
    """Generate one puzzle. Returns dict if successful, None if max_retries exhausted."""
    for attempt in range(cfg.max_retries):
        # 1. Sample bijection (symbol -> digit) + operator set (per-puzzle in v3)
        if cfg.v3_per_puzzle_ops:
            # v3: per-puzzle assignment — |&^<> can be either operator or symbol.
            # Randomly assign some dual chars as operators, rest go to symbol pool.
            mixed = rng.random() < cfg.mixed_op_fraction
            n_ex_ops = 2 if mixed else 1
            # Need n_ex_ops example op chars + 1 query op char (all different).
            # Draw from _PRIMARY_OPS (always safe as ops) + some _DUAL_CHARS.
            n_dual_as_ops = rng.randint(0, min(n_ex_ops + 1, len(_DUAL_CHARS)))
            dual_as_ops = rng.sample(_DUAL_CHARS, n_dual_as_ops)
            dual_as_syms = [c for c in _DUAL_CHARS if c not in dual_as_ops]
            puzzle_op_pool = _PRIMARY_OPS + dual_as_ops
            puzzle_sym_pool = _PRIMARY_SYMS + dual_as_syms
            if len(puzzle_op_pool) < n_ex_ops + 1:
                continue  # not enough distinct op chars — retry
            example_op_chars = rng.sample(puzzle_op_pool, n_ex_ops)
            symbols = rng.sample(puzzle_sym_pool, cfg.n_symbols)
            puzzle_op_chars_set = set(puzzle_op_pool)
        else:
            # v2: fixed global pools
            mixed = rng.random() < cfg.mixed_op_fraction
            n_ex_ops = 2 if mixed else 1
            example_op_chars = rng.sample(_PUZZLE_OPS, n_ex_ops)
            symbols = rng.sample(_PRIMARY_SYMS, cfg.n_symbols)
            puzzle_op_chars_set = _OP_CHARS

        # Avoid leading-zero issues by not using 0 as first digit in multi-digit numbers.
        if cfg.n_symbols >= 10:
            digit_pool = list(range(10))
        else:
            digit_pool = rng.sample(range(1, 10), cfg.n_symbols)  # no zeros in small pool
        digit_map = dict(zip(symbols, digit_pool))
        inv = {v: k for k, v in digit_map.items()}  # digit (int) -> symbol
        digit_set = {str(d) for d in digit_pool}

        # 2. Pick transform — prefer no-transform (most solver-friendly)
        # Weight the simpler transforms more heavily
        tx_weights = [5, 2, 2, 1, 1, 1, 1, 1]
        transform = rng.choices(TRANSFORMS, weights=tx_weights, k=1)[0]
        rev_ops, rev_res, drop_lz = transform

        # 3. Op semantics for example operators
        op_to_sem = {c: rng.choice(_SAFE_EX_SEMANTICS) for c in example_op_chars}

        # 4. Generate examples
        n_examples = rng.randint(*cfg.n_examples_range)
        examples = []
        for i in range(n_examples):
            op_char = example_op_chars[i % len(example_op_chars)]
            op_sem = op_to_sem[op_char]
            placed = False
            for _ in range(50):
                wa = rng.randint(*cfg.operand_width_range)
                wb = rng.randint(*cfg.operand_width_range)
                a = rng.randint(10 ** (wa - 1), 10 ** wa - 1)
                b = rng.randint(10 ** (wb - 1), 10 ** wb - 1)
                if not (set(str(a)) | set(str(b))).issubset(digit_set):
                    continue
                r = _apply_transform(a, b, op_sem, rev_ops, rev_res, drop_lz)
                if r is None:
                    continue
                r_str = str(r)
                if drop_lz:
                    r_str = r_str.lstrip("0") or "0"
                if not set(r_str).issubset(digit_set):
                    continue
                if not drop_lz and len(r_str) > 1 and r_str[0] == "0":
                    continue  # no leading zeros in encoded result
                try:
                    lhs_sym = (
                        "".join(inv[int(d)] for d in str(a))
                        + op_char
                        + "".join(inv[int(d)] for d in str(b))
                    )
                    rhs_sym = "".join(inv[int(d)] for d in r_str)
                except KeyError:
                    continue
                examples.append((lhs_sym, rhs_sym, op_char, op_sem))
                placed = True
                break
            if not placed:
                break

        if len(examples) != n_examples:
            continue

        # 5. Pick query operator (NOT in example_op_chars — the "guess" property)
        if cfg.v3_per_puzzle_ops:
            candidates = [c for c in puzzle_op_pool if c not in example_op_chars]
        else:
            candidates = [c for c in _PUZZLE_OPS if c not in example_op_chars]
        if not candidates:
            continue
        query_op_char = rng.choice(candidates)
        query_op_sem = rng.choice(_SAFE_QUERY_SEMANTICS)

        # 6. Generate query
        query_placed = False
        query_lhs = None
        answer = None
        for _ in range(50):
            wa = rng.randint(*cfg.operand_width_range)
            wb = rng.randint(*cfg.operand_width_range)
            a = rng.randint(10 ** (wa - 1), 10 ** wa - 1)
            b = rng.randint(10 ** (wb - 1), 10 ** wb - 1)
            if not (set(str(a)) | set(str(b))).issubset(digit_set):
                continue
            r = _apply_transform(a, b, query_op_sem, rev_ops, rev_res, drop_lz)
            if r is None:
                continue
            r_str = str(r)
            if drop_lz:
                r_str = r_str.lstrip("0") or "0"
            if not set(r_str).issubset(digit_set):
                continue
            if not drop_lz and len(r_str) > 1 and r_str[0] == "0":
                continue
            try:
                query_lhs = (
                    "".join(inv[int(d)] for d in str(a))
                    + query_op_char
                    + "".join(inv[int(d)] for d in str(b))
                )
                answer = "".join(inv[int(d)] for d in r_str)
            except KeyError:
                continue
            query_placed = True
            break

        if not query_placed:
            continue

        # 7. Build prompt
        example_lines = "\n".join(f"{lhs} = {rhs}" for lhs, rhs, _, _ in examples)
        prompt = (
            "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
            "Below are a few examples:\n"
            f"{example_lines}\n"
            f"Now, determine the result for: {query_lhs}"
        )
        puzzle_id = hashlib.sha256(prompt.encode()).hexdigest()[:12]

        # 8. Forward-verify by construction (instant, 100% reliable)
        # Re-decode the prompt symbols and verify the rule applies correctly
        if not _forward_verify(prompt, answer, digit_map, op_to_sem, query_op_sem,
                               rev_ops, rev_res, drop_lz, puzzle_op_chars_set):
            continue  # construction bug — skip

        # 9. Optional solver round-trip (slow, best-effort quality filter)
        solver_verified = False
        if cfg.solver_verify:
            from .solver_v2 import solve
            s = solve(prompt, time_budget_s=cfg.solver_time_budget_s)
            solver_verified = (s.answer == answer and s.outcome.value in ("unique", "ambiguous"))

        return {
            "id": puzzle_id,
            "prompt": prompt,
            "answer": answer,
            "rule": {
                "example_op_semantics": op_to_sem,
                "query_op_char": query_op_char,
                "query_op_semantic": query_op_sem,
                "transform": {"rev_ops": rev_ops, "rev_res": rev_res, "drop_lz": drop_lz},
            },
            "digit_map": digit_map,
            "mixed_op": mixed,
            "example_count": n_examples,
            "solver_verified": solver_verified,
        }
    return None


def generate_batch(cfg: SynthConfig, n: int) -> list[dict]:
    """Generate n verified puzzles. Returns however many were generated within safety cap."""
    out: list[dict] = []
    attempts = 0
    safety_cap = n * 20
    while len(out) < n and attempts < safety_cap:
        attempts += 1
        sub_rng = random.Random(cfg.seed + attempts)
        puzzle = generate_puzzle(cfg, sub_rng)
        if puzzle is not None:
            out.append(puzzle)
    return out


def _cli():
    import argparse
    import time

    ap = argparse.ArgumentParser(description="Generate synthetic cryptarithm_guess puzzles")
    ap.add_argument("--n", type=int, required=True, help="Number of puzzles to generate")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--solver-verify", action="store_true",
                    help="Also attempt solver round-trip (slow: ~5s/puzzle)")
    args = ap.parse_args()

    cfg = SynthConfig(seed=args.seed, solver_verify=args.solver_verify)
    t0 = time.monotonic()
    batch = generate_batch(cfg, args.n)
    elapsed = time.monotonic() - t0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for p in batch:
            f.write(json.dumps(p) + "\n")

    rate = len(batch) / elapsed * 60 if elapsed > 0 else 0
    print(f"Generated {len(batch)}/{args.n} puzzles in {elapsed:.1f}s ({rate:.1f} puzzles/min)")
    print(f"Wrote to {args.out}")


if __name__ == "__main__":
    _cli()
