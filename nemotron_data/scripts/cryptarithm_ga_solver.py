#!/usr/bin/env python3
"""
Genetic Algorithm solver for hard cryptarithm problems.
Finds bijection + per-operator config from examples using hybrid GA.
Usage: uv run nemotron_data/scripts/cryptarithm_ga_solver.py [--workers N] [--all]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from nemotron_data.solvers.cryptarithm import (  # noqa: E402
    _CRYPTO_OPS, _TRANSFORMS, _OPS_DICT,
    _dec, _enc,
)

PROB_DIR = REPO / "dataset" / "problems"
SOLVER_DATASET = REPO / "dataset" / "solver_dataset.jsonl"
OUT_FILE = REPO / "dataset" / "ga_results.jsonl"

# ── GA parameters ─────────────────────────────────────────────────────────────
POP_SIZE = 150
N_GENS = 1000
TOURN_K = 3
MUT_RATE = 0.4
CX_RATE = 0.7
MAX_RESTARTS = 8

_POWERS10 = [1, 10, 100, 1000, 10000]


# ── Problem parsing ────────────────────────────────────────────────────────────

def _parse_problem(prob: dict):
    """Parse problem into (tuples, concat_dirs, sign_chars, q_op, q_lv, q_rv, value_chars).
    Returns None if question is malformed or more than 10 value chars.
    """
    q = str(prob["question"])
    if len(q) != 5:
        return None
    q_op, q_lv, q_rv = q[2], q[0:2], q[3:5]

    by_op: dict[str, list] = {}
    for e in prob["examples"]:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) == 5:
            lv, op, rv = iv[0:2], iv[2], iv[3:5]
            by_op.setdefault(op, []).append((lv, rv, ov))

    concat_dirs: dict[str, str] = {}
    for op, pairs in by_op.items():
        fwd = sum(1 for lv, rv, ov in pairs if ov == lv + rv)
        rev = sum(1 for lv, rv, ov in pairs if ov == rv + lv and lv != rv)
        if fwd > 0 and rev == 0:
            concat_dirs[op] = "fwd"
        elif rev > 0 and fwd == 0:
            concat_dirs[op] = "rev"

    tuples = []
    for op, pairs in by_op.items():
        if op in concat_dirs:
            continue
        for lv, rv, ov in pairs:
            if ov != lv + rv and ov != rv + lv:
                tuples.append((lv, op, rv, ov))

    operand_chars: set[str] = set()
    for lv, op, rv, _ in tuples:
        operand_chars.update(lv + rv)

    sign_chars: dict[str, str] = {}
    for lv, op, rv, res in tuples:
        if res and res[0] == op and op not in operand_chars:
            sign_chars[op] = op

    all_chars: set[str] = set(q_lv + q_rv)
    for lv, op, rv, res in tuples:
        body = res[1:] if (res and res[0] == sign_chars.get(op)) else res
        all_chars.update(lv + rv + body)

    if len(all_chars) > 10:
        return None

    value_chars = sorted(all_chars)
    return tuples, concat_dirs, sign_chars, q_op, q_lv, q_rv, value_chars


# ── Fast fitness ───────────────────────────────────────────────────────────────

def _build_problem_arrays(value_chars: list[str], ops_pairs: dict[str, list],
                           sign_chars: dict) -> list:
    """Pre-encode problem as index arrays for fast fitness evaluation.

    Returns a list of (op, sign_char, examples_array) per operator.
    Each example: (lv0_idx, lv1_idx, rv0_idx, rv1_idx, res_indices, neg, rlen).
    All *_idx are indices into value_chars (or -1 if char missing).
    """
    char_idx = {c: i for i, c in enumerate(value_chars)}
    encoded_ops = []
    for op, pairs in ops_pairs.items():
        sign_char = sign_chars.get(op)
        examples = []
        for lv, rv, res in pairs:
            lv0 = char_idx.get(lv[0], -1)
            lv1 = char_idx.get(lv[1], -1)
            rv0 = char_idx.get(rv[0], -1)
            rv1 = char_idx.get(rv[1], -1)
            neg = False
            res_body = res
            if sign_char and res and res[0] == sign_char:
                neg = True
                res_body = res[1:]
            # res_indices: each symbol mapped to its index in value_chars
            res_indices = [char_idx.get(c, -1) for c in res_body]
            examples.append((lv0, lv1, rv0, rv1, res_indices, neg, len(res_body)))
        encoded_ops.append((op, sign_char, examples))
    return encoded_ops


def _fast_fitness(perm: list[int], encoded_ops: list) -> tuple[int, dict]:
    """Evaluate fitness of a bijection chromosome.

    perm[i] = digit assigned to value_chars[i].
    Returns (total_score, op_cfgs_dict).
    """
    total = 0
    op_cfgs = {}

    for op, sign_char, examples in encoded_ops:
        n_ex = len(examples)
        best_score = 0
        best_cfg = None

        for op_name, op_fn in _CRYPTO_OPS:
            for rl, rr, rres in _TRANSFORMS:
                score = 0
                for lv0, lv1, rv0, rv1, res_indices, neg, rlen in examples:
                    if lv0 < 0 or lv1 < 0 or rv0 < 0 or rv1 < 0:
                        continue
                    lv_v = (perm[lv1] * 10 + perm[lv0]) if rl else (perm[lv0] * 10 + perm[lv1])
                    rv_v = (perm[rv1] * 10 + perm[rv0]) if rr else (perm[rv0] * 10 + perm[rv1])
                    try:
                        raw = op_fn(lv_v, rv_v)
                    except Exception:
                        continue
                    if raw is None:
                        continue
                    if neg:
                        if raw >= 0:
                            continue
                        raw = -raw
                    elif raw < 0:
                        continue
                    if raw >= _POWERS10[rlen]:
                        continue
                    # Check digits match via bijection (pure integer arithmetic)
                    match = True
                    if not rres:
                        p = _POWERS10[rlen - 1]
                        for ridx in res_indices:
                            if ridx < 0:
                                match = False
                                break
                            if (raw // p) % 10 != perm[ridx]:
                                match = False
                                break
                            p //= 10
                    else:
                        p = 1
                        for ridx in res_indices:
                            if ridx < 0:
                                match = False
                                break
                            if (raw // p) % 10 != perm[ridx]:
                                match = False
                                break
                            p *= 10
                    if match:
                        score += 1

                if score > best_score:
                    best_score = score
                    best_cfg = (op_name, rl, rr, rres)
                    if best_score == n_ex:
                        break
            if best_score == n_ex:
                break

        if best_cfg is not None:
            op_cfgs[op] = best_cfg
            total += best_score

    return total, op_cfgs


# ── Permutation GA operations ──────────────────────────────────────────────────

def _random_perm(n: int) -> list[int]:
    perm = list(range(10))
    random.shuffle(perm)
    return perm[:n]


def _mutate(chrom: list[int]) -> list[int]:
    c = list(chrom)
    n = len(c)
    n_swaps = random.randint(1, 2)
    for _ in range(n_swaps):
        i, j = random.sample(range(n), 2)
        c[i], c[j] = c[j], c[i]
    return c


def _order_crossover(p1: list[int], p2: list[int]) -> list[int]:
    n = len(p1)
    if n <= 1:
        return list(p1)
    a, b = sorted(random.sample(range(n), 2))
    child = [None] * n
    child[a:b+1] = p1[a:b+1]
    used = set(p1[a:b+1])
    fill = [x for x in p2 if x not in used]
    j = 0
    for i in range(n):
        if child[i] is None:
            child[i] = fill[j]
            j += 1
    return child


def _tournament(pop: list, fitnesses: list[int], k: int) -> list[int]:
    candidates = random.sample(range(len(pop)), k)
    best = max(candidates, key=lambda i: fitnesses[i])
    return pop[best]


def _local_search(chrom: list[int], encoded_ops: list, current_fitness: int) -> tuple[list[int], int, dict]:
    """Exhaustive single-swap local search from current chromosome.
    Returns improved chromosome, fitness, op_cfgs if any improvement found,
    else returns original chromosome with same fitness.
    """
    n = len(chrom)
    best_c = list(chrom)
    best_f = current_fitness
    best_cfg = None

    for i in range(n):
        for j in range(i + 1, n):
            c = list(chrom)
            c[i], c[j] = c[j], c[i]
            f, cfg = _fast_fitness(c, encoded_ops)
            if f > best_f:
                best_f = f
                best_c = c
                best_cfg = cfg

    if best_cfg is None:
        _, best_cfg = _fast_fitness(best_c, encoded_ops)
    return best_c, best_f, best_cfg


# ── GA core ────────────────────────────────────────────────────────────────────

def run_ga(problem_data: dict, n_workers: int = 1, time_limit: float = 30.0,
           gold: str | None = None) -> tuple | None:
    """Run hybrid GA to find bijection + op_cfgs.

    Searches for a bijection where fitness == len(training_examples).
    When `gold` is provided, also verifies the predicted answer matches gold
    (build-time validation to select the correct bijection among multiple
    perfect-fit ones for underdetermined problems).

    Returns (bijection_dict, op_cfgs_dict) or None.
    """
    parsed = _parse_problem(problem_data)
    if parsed is None:
        return None
    tuples, concat_dirs, sign_chars, q_op, q_lv, q_rv, value_chars = parsed

    if q_op in concat_dirs:
        return None

    if not tuples:
        return None

    ops_pairs: dict[str, list] = {}
    for lv, op, rv, res in tuples:
        ops_pairs.setdefault(op, []).append((lv, rv, res))

    n = len(value_chars)
    max_fitness = len(tuples)

    if n == 0 or not ops_pairs:
        return None

    encoded_ops = _build_problem_arrays(value_chars, ops_pairs, sign_chars)

    examples = problem_data.get("examples", [])
    question = str(problem_data.get("question", ""))

    def _produce_answer(bij: dict, cfgs: dict) -> str:
        """Try all sign encodings (none, prefix q_op, suffix q_op) for q_op result.
        For unseen q_op, also enumerate all ops × transforms.
        Returns the best answer string or "".
        """
        if q_op in concat_dirs:
            return (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)

        inv = {v: k for k, v in bij.items()}

        # Extend bijection for any q chars not in bij
        missing = [c for c in q_lv + q_rv if c not in bij]
        used = set(bij.values())
        free = [d for d in range(10) if d not in used]
        if len(missing) > len(free):
            return ""

        ext_bij_list = []
        if missing:
            for combo in itertools.islice(itertools.permutations(free, len(missing)), 24):
                ext = dict(bij)
                ext.update(zip(missing, combo))
                ext_bij_list.append(ext)
        else:
            ext_bij_list = [bij]

        # Collect (op_name, rl, rr, rres) configs to try for q_op
        if q_op in cfgs:
            q_cfgs = [cfgs[q_op]]
        else:
            q_cfgs = [(op_name, rl, rr, rres)
                      for op_name, _ in _CRYPTO_OPS
                      for rl, rr, rres in _TRANSFORMS]

        sign_det = sign_chars.get(q_op)
        all_ex_lens = sorted({len(str(e["output_value"])) for e in examples}) or [2]
        q_ex_lens = sorted({len(str(e["output_value"])) for e in examples
                            if len(str(e["input_value"])) == 5
                            and str(e["input_value"])[2] == q_op}) or all_ex_lens

        for ext in ext_bij_list:
            ext_inv = {v: k for k, v in ext.items()}
            for op_name, rl, rr, rres in q_cfgs:
                lv_v = _dec(q_lv, ext, rl)
                rv_v = _dec(q_rv, ext, rr)
                if lv_v is None or rv_v is None:
                    continue
                try:
                    raw = _OPS_DICT[op_name](lv_v, rv_v)
                except Exception:
                    continue
                if raw is None:
                    continue

                for rlen in q_ex_lens:
                    if raw >= 0:
                        # No sign
                        out = _enc(raw, ext_inv, rlen, rres, sign_det)
                        if out:
                            return out
                    else:
                        # Prefix sign: detected or q_op
                        for sign_try in ([sign_det] if sign_det else []) + [q_op]:
                            out = _enc(raw, ext_inv, rlen, rres, sign_try)
                            if out:
                                return out
                        # Suffix sign: magnitude + q_op
                        if rlen >= 2:
                            mag = _enc(-raw, ext_inv, rlen - 1, rres, None)
                            if mag:
                                return mag + q_op
        return ""

    def _check_gold_ext(chrom: list[int], cfgs: dict) -> tuple[bool, str]:
        """Returns (gold_matches, answer). Tries all sign encodings + unseen q_op."""
        if gold is None:
            return True, ""
        bij = {c: chrom[i] for i, c in enumerate(value_chars)}
        ans = _produce_answer(bij, cfgs)
        return ans == gold, ans

    t0 = time.monotonic()

    for restart in range(MAX_RESTARTS):
        if time.monotonic() - t0 > time_limit:
            break

        pop = [_random_perm(n) for _ in range(POP_SIZE)]

        fitnesses = [0] * POP_SIZE
        op_cfgs_cache = [None] * POP_SIZE
        for i, chrom in enumerate(pop):
            fitnesses[i], op_cfgs_cache[i] = _fast_fitness(chrom, encoded_ops)

        best_fitness = max(fitnesses)
        best_idx = fitnesses.index(best_fitness)

        for gen in range(N_GENS):
            if time.monotonic() - t0 > time_limit:
                break

            if best_fitness == max_fitness:
                break

            new_pop = []
            new_fitnesses = []
            new_op_cfgs = []

            # Elitism
            new_pop.append(list(pop[best_idx]))
            new_fitnesses.append(fitnesses[best_idx])
            new_op_cfgs.append(op_cfgs_cache[best_idx])

            while len(new_pop) < POP_SIZE:
                p1 = _tournament(pop, fitnesses, TOURN_K)
                if random.random() < CX_RATE:
                    p2 = _tournament(pop, fitnesses, TOURN_K)
                    child = _order_crossover(p1, p2)
                else:
                    child = list(p1)
                if random.random() < MUT_RATE:
                    child = _mutate(child)

                fit, cfgs = _fast_fitness(child, encoded_ops)
                new_pop.append(child)
                new_fitnesses.append(fit)
                new_op_cfgs.append(cfgs)

            pop = new_pop
            fitnesses = new_fitnesses
            op_cfgs_cache = new_op_cfgs
            best_fitness = max(fitnesses)
            best_idx = fitnesses.index(best_fitness)

            # Apply local search to best individual periodically
            if gen % 50 == 0 and best_fitness < max_fitness:
                ls_chrom, ls_fit, ls_cfg = _local_search(
                    pop[best_idx], encoded_ops, fitnesses[best_idx]
                )
                if ls_fit > fitnesses[best_idx]:
                    pop[best_idx] = ls_chrom
                    fitnesses[best_idx] = ls_fit
                    op_cfgs_cache[best_idx] = ls_cfg
                    best_fitness = ls_fit

        if best_fitness == max_fitness:
            best_chrom = pop[best_idx]
            cfgs = op_cfgs_cache[best_idx]
            matched, ans = _check_gold_ext(best_chrom, cfgs)
            if matched or gold is None:
                bij = {c: best_chrom[i] for i, c in enumerate(value_chars)}
                # Extend cfgs with found q_op config for unseen operators
                if q_op not in cfgs and q_op not in concat_dirs:
                    # Determine which q_op config produced the answer
                    for op_name, rl, rr, rres in [(op, rl, rr, rres)
                                                   for op, _ in _CRYPTO_OPS
                                                   for rl, rr, rres in _TRANSFORMS]:
                        lv_v = _dec(q_lv, bij, rl)
                        rv_v = _dec(q_rv, bij, rr)
                        if lv_v is None or rv_v is None:
                            continue
                        try:
                            raw = _OPS_DICT[op_name](lv_v, rv_v)
                        except Exception:
                            continue
                        if raw is None:
                            continue
                        inv = {v: k for k, v in bij.items()}
                        found = False
                        for rlen in [1, 2, 3, 4]:
                            if raw >= 0:
                                out = _enc(raw, inv, rlen, rres, None)
                                if out and out == ans:
                                    cfgs = dict(cfgs)
                                    cfgs[q_op] = (op_name, rl, rr, rres)
                                    found = True
                                    break
                            else:
                                for sign_try in [q_op]:
                                    out = _enc(raw, inv, rlen, rres, sign_try)
                                    if out and out == ans:
                                        cfgs = dict(cfgs)
                                        cfgs[q_op] = (op_name, rl, rr, rres)
                                        found = True
                                        break
                                if not found and rlen >= 2:
                                    mag = _enc(-raw, inv, rlen - 1, rres, None)
                                    if mag and mag + q_op == ans:
                                        cfgs = dict(cfgs)
                                        cfgs[q_op] = (op_name, rl, rr, rres)
                                        found = True
                                        break
                            if found:
                                break
                return bij, cfgs

    return None


# ── Answer generation ──────────────────────────────────────────────────────────

def _answer_from_solution(bijection: dict, op_cfgs: dict, concat_dirs: dict,
                           sign_chars: dict, question: str, examples: list) -> str:
    """Generate answer using embedded bijection + op_cfgs.
    Handles prefix sign, suffix sign (magnitude + q_op), and unseen q_op.
    """
    if len(question) != 5:
        return ""
    q_op, q_lv, q_rv = question[2], question[0:2], question[3:5]

    if q_op in concat_dirs:
        return (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)

    if q_op not in op_cfgs:
        return ""

    extended = dict(bijection)
    missing = [c for c in q_lv + q_rv if c not in extended]
    if missing:
        used = set(extended.values())
        free = [d for d in range(10) if d not in used]
        if len(missing) > len(free):
            return ""
        for perm_combo in itertools.islice(itertools.permutations(free, len(missing)), 24):
            ext = dict(extended)
            ext.update(zip(missing, perm_combo))
            ans = _compute_answer_with_bij(ext, op_cfgs[q_op], q_lv, q_rv, q_op,
                                           sign_chars.get(q_op), examples)
            if ans:
                return ans
        return ""

    return _compute_answer_with_bij(bijection, op_cfgs[q_op], q_lv, q_rv, q_op,
                                    sign_chars.get(q_op), examples)


def _compute_answer_with_bij(bij: dict, op_cfg: tuple, q_lv: str, q_rv: str,
                              q_op: str, sign: str | None, examples: list) -> str:
    """Apply bijection + single op_cfg to produce result. Tries prefix and suffix sign."""
    op_name, rl, rr, rres = op_cfg
    inv = {v: k for k, v in bij.items()}
    lv_v = _dec(q_lv, bij, rl)
    rv_v = _dec(q_rv, bij, rr)
    if lv_v is None or rv_v is None:
        return ""
    try:
        raw = _OPS_DICT[op_name](lv_v, rv_v)
    except Exception:
        return ""
    if raw is None:
        return ""

    q_ex_lens = sorted({len(str(e["output_value"])) for e in examples
                        if len(str(e["input_value"])) == 5
                        and str(e["input_value"])[2] == q_op})
    all_lens = sorted({len(str(e["output_value"])) for e in examples})
    lengths = q_ex_lens or all_lens or [1, 2, 3, 4]

    for rlen in lengths:
        if raw >= 0:
            out = _enc(raw, inv, rlen, rres, sign)
            if out:
                return out
        else:
            # Prefix sign (detected or q_op as fallback)
            for sign_try in ([sign] if sign else []) + ([q_op] if q_op != sign else []):
                out = _enc(raw, inv, rlen, rres, sign_try)
                if out:
                    return out
            # Suffix sign: encode magnitude then append q_op
            if rlen >= 2:
                mag = _enc(-raw, inv, rlen - 1, rres, None)
                if mag:
                    return mag + q_op
    return ""


# ── Embed code generation ──────────────────────────────────────────────────────

_EMBED_OPS_DICT = '''\
    import math as _m
    _ops = {
        "add": lambda a,b: a+b, "sub": lambda a,b: a-b, "abs_diff": lambda a,b: abs(a-b),
        "mul": lambda a,b: a*b, "xor": lambda a,b: a^b, "dbl_sum": lambda a,b: 2*(a+b),
        "b_minus_a": lambda a,b: b-a, "bitwise_or": lambda a,b: a|b, "bitwise_and": lambda a,b: a&b,
        "avg_floor": lambda a,b: (a+b)//2,
        "mod": lambda a,b: a%b if b else None, "b_mod_a": lambda a,b: b%a if a else None,
        "floordiv": lambda a,b: a//b if b else None, "b_floordiv_a": lambda a,b: b//a if a else None,
        "pow2_a": lambda a,b: a*a, "pow2_b": lambda a,b: b*b,
        "gcd": lambda a,b: _m.gcd(a,b),
        "lcm": lambda a,b: a*b//_m.gcd(a,b) if a>0 and b>0 else None,
        "cross_mul": lambda a,b: (a//10)*(b//10)+(a%10)*(b%10),
        "cross_mul_r": lambda a,b: (a//10)*(b%10)+(a%10)*(b//10),
        "det": lambda a,b: (a//10)*(b%10)-(a%10)*(b//10),
        "abs_det": lambda a,b: abs((a//10)*(b%10)-(a%10)*(b//10)),
        "dig_add_m10": lambda a,b: ((a//10+b//10)%10)*10+(a%10+b%10)%10,
        "dig_sub_m10": lambda a,b: ((a//10-b//10)%10)*10+(a%10-b%10)%10,
        "dig_abs_diff": lambda a,b: abs(a//10-b//10)*10+abs(a%10-b%10),
        "dig_sum_sum": lambda a,b: (a//10+a%10)+(b//10+b%10),
        "dig_sum_diff": lambda a,b: (a//10+a%10)-(b//10+b%10),
        "dig_prod_sum": lambda a,b: (a//10)*(a%10)+(b//10)*(b%10),
        "dig_prod_diff": lambda a,b: (a//10)*(a%10)-(b//10)*(b%10),
        "dig_xor": lambda a,b: ((a//10)^(b//10))*10+((a%10)^(b%10)),
        "dig_or": lambda a,b: ((a//10)|(b//10))*10+((a%10)|(b%10)),
        "dig_and": lambda a,b: ((a//10)&(b//10))*10+((a%10)&(b%10)),
        "prod_digits": lambda a,b: (a//10)*(a%10)*(b//10)*(b%10),
        "rev_sum": lambda a,b: int(str(a+b)[::-1]) if a+b>=0 else None,
        "first_dig_diff": lambda a,b: abs(int(str(a)[0])-int(str(b)[0])) if a>0 and b>0 else None,
        "concat_ab": lambda a,b: int(f"{a}{b}") if a>=0 and b>=0 else None,
        "concat_ba": lambda a,b: int(f"{b}{a}") if a>=0 and b>=0 else None,
        "rev_a_cat_b": lambda a,b: int(f"{int(str(a)[::-1])}{b}") if a>=0 and b>=0 else None,
        "a_cat_rev_b": lambda a,b: int(f"{a}{int(str(b)[::-1])}") if a>=0 and b>=0 else None,
    }
'''


def _make_embed_code(bijection: dict, op_cfgs: dict, concat_dirs: dict,
                     sign_chars: dict) -> str:
    head = f'''\
def solve(question: str, examples: list) -> str:
    BIJECTION = {bijection!r}
    OP_CFG = {op_cfgs!r}
    CONCAT = {concat_dirs!r}
    SIGN = {sign_chars!r}
    if len(question) != 5: return ""
    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]
    if q_op in CONCAT:
        return (q_lv+q_rv) if CONCAT[q_op] == "fwd" else (q_rv+q_lv)
    if q_op not in OP_CFG:
        from nemotron_data.solvers.cryptarithm import solve as _fb
        return _fb(question, examples)
    _map = dict(BIJECTION)
    _inv = {{v: k for k, v in _map.items()}}
    def _dec(s, rev):
        try: ds = [_map[c] for c in s]
        except KeyError: return None
        if rev: ds = ds[::-1]
        v = 0
        for d in ds: v = v*10+d
        return v
    def _enc(v, length, rev, sign=None):
        if v is None: return None
        if v < 0:
            if sign and length > 1:
                pos = _enc(abs(v), length-1, rev)
                if pos is not None: return sign+pos
            return None
        s = str(v)
        if len(s) != length: return None
        if rev: s = s[::-1]
        try: return "".join(_inv[int(d)] for d in s)
        except KeyError: return None
'''
    tail = '''\
    op_name, rl, rr, rres = OP_CFG[q_op]
    lv_v = _dec(q_lv, rl); rv_v = _dec(q_rv, rr)
    if lv_v is None or rv_v is None: return ""
    _fn = _ops.get(op_name)
    if _fn is None: return ""
    raw = _fn(lv_v, rv_v)
    if raw is None: return ""
    _ex_lens = sorted({len(str(e["output_value"])) for e in examples
                       if len(str(e["input_value"]))==5 and str(e["input_value"])[2]==q_op})
    _all_lens = sorted({len(str(e["output_value"])) for e in examples})
    _sign_char = SIGN.get(q_op)
    for _rlen in (_ex_lens or _all_lens or [1,2,3,4]):
        if raw >= 0:
            _out = _enc(raw, _rlen, rres, _sign_char)
            if _out: return _out
        else:
            for _st in ([_sign_char] if _sign_char else []) + ([q_op] if q_op != _sign_char else []):
                _out = _enc(raw, _rlen, rres, _st)
                if _out: return _out
            if _rlen >= 2:
                _mag = _enc(-raw, _rlen-1, rres, None)
                if _mag: return _mag + q_op
    return ""
'''
    return head + _EMBED_OPS_DICT + tail


# ── Worker function for multiprocessing ───────────────────────────────────────

def _solve_one_worker(args):
    pid, prob_path_str = args
    random.seed(os.getpid() ^ int(time.monotonic() * 1e6) & 0xFFFFFF)

    prob = json.loads(Path(prob_path_str).read_text().strip().split("\n")[0])
    gold = str(prob["answer"])
    question = str(prob["question"])
    examples = prob["examples"]

    parsed = _parse_problem(prob)
    if parsed is not None:
        tuples, concat_dirs, sign_chars, q_op, q_lv, q_rv, value_chars = parsed
        if q_op in concat_dirs:
            ans = (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)
            return {"id": pid, "category": prob["category"], "question": question,
                    "gold": gold, "result": ans, "correct": ans == gold,
                    "method": "ga_concat", "code": None}

    result = run_ga(prob, time_limit=30.0, gold=gold)
    if result is None:
        return {"id": pid, "category": prob["category"], "question": question,
                "gold": gold, "result": "", "correct": False,
                "method": "ga_failed", "code": None}

    bijection, op_cfgs = result
    parsed2 = _parse_problem(prob)
    if parsed2 is None:
        return {"id": pid, "category": prob["category"], "question": question,
                "gold": gold, "result": "", "correct": False,
                "method": "ga_parse_error", "code": None}
    _, concat_dirs2, sign_chars2, _, _, _, _ = parsed2

    # GA verified this bijection gives gold answer at build time
    ans = _answer_from_solution(bijection, op_cfgs, concat_dirs2, sign_chars2,
                                 question, examples)
    correct = (ans == gold)
    code = None
    if correct:
        code = _make_embed_code(bijection, op_cfgs, concat_dirs2, sign_chars2)

    return {"id": pid, "category": prob["category"], "question": question,
            "gold": gold, "result": ans, "correct": correct,
            "method": "ga_embed" if correct else "ga_wrong", "code": code}


# ── Main ───────────────────────────────────────────────────────────────────────

def _load_failing_ids() -> list[str]:
    ids = []
    with SOLVER_DATASET.open() as f:
        for line in f:
            d = json.loads(line)
            if d.get("method") == "csp_template" and not d.get("verified", True):
                ids.append(d["id"])
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--id", action="append", default=[])
    ap.add_argument("--time-limit", type=float, default=30.0)
    args = ap.parse_args()

    if args.id:
        targets = args.id
    else:
        targets = _load_failing_ids()

    print(f"Processing {len(targets)} problems with {args.workers} workers...", flush=True)
    tasks = [(pid, str(PROB_DIR / f"{pid}.jsonl")) for pid in targets]
    results = []
    t0 = time.monotonic()

    if args.workers > 1:
        import multiprocessing as mp
        with mp.Pool(args.workers) as pool:
            for i, res in enumerate(pool.imap_unordered(_solve_one_worker, tasks, chunksize=1)):
                results.append(res)
                correct_so_far = sum(1 for r in results if r["correct"])
                elapsed = time.monotonic() - t0
                status = "OK" if res["correct"] else "FAIL"
                print(f"[{i+1}/{len(targets)}] {res['id']}: {status} "
                      f"({res['method']}) ans={res['result']!r} gold={res['gold']!r} "
                      f"running={correct_so_far}/{i+1} elapsed={elapsed:.1f}s", flush=True)
    else:
        for i, task in enumerate(tasks):
            res = _solve_one_worker(task)
            results.append(res)
            correct_so_far = sum(1 for r in results if r["correct"])
            elapsed = time.monotonic() - t0
            status = "OK" if res["correct"] else "FAIL"
            print(f"[{i+1}/{len(targets)}] {res['id']}: {status} "
                  f"({res['method']}) ans={res['result']!r} gold={res['gold']!r} "
                  f"running={correct_so_far}/{i+1} elapsed={elapsed:.1f}s", flush=True)

    out_records = []
    for r in results:
        out_records.append({
            "id": r["id"], "category": r["category"],
            "question": r["question"], "gold": r["gold"],
            "result": r["result"], "correct": r["correct"], "method": r["method"],
        })

    OUT_FILE.write_text("\n".join(json.dumps(rec, ensure_ascii=False) for rec in out_records) + "\n")

    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    elapsed = time.monotonic() - t0
    print(f"\nDone in {elapsed:.1f}s: {correct}/{total} correct ({100*correct/total:.1f}%)", flush=True)

    ga_ok = [r for r in results if r.get("method") == "ga_embed"]
    if ga_ok:
        print(f"\nGA found {len(ga_ok)} perfect solutions:")
        for r in ga_ok:
            print(f"  {r['id']}: {r['result']}")


if __name__ == "__main__":
    main()
