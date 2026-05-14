"""Build synthetic_eval.csv — 125 puzzles per tier (L1-L4), 500 total.

Each row carries:
- id, tier, prompt, answer (same shape as real eval rows)
- tt_hash (truth-table sha256 for leakage audit)
- dag_json (serialized ground-truth DAG for ablation / process-reward use)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bit_manipulation_plan.bitman.dag import (  # noqa: E402
    DAG,
    OperatorNode,
    execute,
    truth_table_hash,
)
from bit_manipulation_plan.bitman.synth import generate_corpus  # noqa: E402
from bit_manipulation_plan.bitman.verifier import format_binary, parse_binary  # noqa: E402

EVAL_DIR = REPO / "bit_manipulation_plan" / "eval"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

PROMPT_TEMPLATE = (
    "In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit "
    "binary numbers. The transformation involves operations like bit shifts, "
    "rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.\n"
    "\n"
    "Here are some examples of input -> output:\n"
    "{demos}\n"
    "\n"
    "Now, determine the output for: {query}"
)


def main():
    rows: list[dict] = []
    rng = random.Random(0)
    for tier in ("L1", "L2", "L3", "L4"):
        corpus = generate_corpus(
            tier=tier,
            target_n=125,
            n_demos=8,
            rng=rng,
            max_attempts=20000,
        )
        print(f"  {tier}: generated {len(corpus)} unique puzzles")
        for i, p in enumerate(corpus):
            demos_str = "\n".join(
                f"{format_binary(inp)} -> {format_binary(out)}"
                for inp, out in p.demos
            )
            prompt = PROMPT_TEMPLATE.format(
                demos=demos_str,
                query=format_binary(p.query_input),
            )
            rows.append({
                "id": f"synth_{tier}_{i:04d}",
                "tier": tier,
                "prompt": prompt,
                "answer": format_binary(p.query_output),
                "tt_hash": truth_table_hash(p.dag),
                "dag_json": json.dumps([
                    {"op": n.op, "args": list(n.args), "n": n.n}
                    for n in p.dag.nodes
                ]),
            })

    df = pd.DataFrame(rows)
    out = EVAL_DIR / "synthetic_eval.csv"
    df.to_csv(out, index=False)
    print(f"\n  Wrote {len(df)} rows to {out}")

    # Round-trip verify a sample to catch any serialization bugs
    n_verify = min(50, len(df))
    sample = df.sample(n=n_verify, random_state=0)
    n_ok = 0
    for _, r in sample.iterrows():
        nodes = [
            OperatorNode(op=n["op"], args=tuple(n["args"]), n=n["n"])
            for n in json.loads(r["dag_json"])
        ]
        dag = DAG(nodes=nodes)
        q = parse_binary(r["prompt"].rsplit("Now, determine the output for:", 1)[1].strip())
        expected = parse_binary(r["answer"])
        if execute(dag, q) == expected:
            n_ok += 1
    print(f"  Round-trip verified: {n_ok} / {n_verify}")
    assert n_ok == n_verify, "Serialization round-trip failed"


if __name__ == "__main__":
    main()
