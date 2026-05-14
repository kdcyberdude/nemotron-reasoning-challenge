"""Synthetic puzzle generator — tier-controlled, truth-table-hash deduped."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple

from bit_manipulation_plan.bitman.dag import DAG, execute, sample_dag, truth_table_hash


@dataclass(frozen=True)
class Puzzle:
    dag: DAG
    demos: List[Tuple[int, int]]
    query_input: int
    query_output: int
    tier: str


def _is_constant_output(tt: List[int]) -> bool:
    return len(set(tt)) == 1


def generate_puzzle(tier: str, n_demos: int, rng: random.Random) -> Puzzle:
    """Sample a non-degenerate DAG and a demo set. Rejects constant-output DAGs."""
    while True:
        dag = sample_dag(tier=tier, rng=rng)
        tt = [execute(dag, x) for x in range(256)]
        if _is_constant_output(tt):
            continue
        # Pick distinct demo inputs + one query
        inputs = rng.sample(range(256), n_demos + 1)
        demos = [(x, tt[x]) for x in inputs[:n_demos]]
        q_in = inputs[n_demos]
        return Puzzle(
            dag=dag,
            demos=demos,
            query_input=q_in,
            query_output=tt[q_in],
            tier=tier,
        )


def generate_corpus(
    tier: str,
    target_n: int,
    n_demos: int,
    rng: random.Random,
    max_attempts: int = 5000,
) -> List[Puzzle]:
    """Generate up to target_n puzzles, deduped by truth-table-hash."""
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
