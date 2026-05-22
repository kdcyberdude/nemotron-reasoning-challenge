"""Generate chain-of-thought reasoning traces for cryptarithm_deduce problems.

Reads all 659 cryptarithm_deduce problems from all_cryptarithm.jsonl, runs the
reasoning trace generator, verifies correctness, and writes valid traces to
dataset/reasoning_cryptarithm_deduce.jsonl.

Usage:
    python dataset/generate_reasoning_cryptarithm_deduce.py [--hard-only]

--hard-only: only generate for the 605 hard problems (in failed_predictions.jsonl)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from nemotron_data.solvers.reasoners.cryptarithm_deduce import reasoning_cryptarithm_deduce


def extract_boxed(trace: str) -> str:
    marker = r'\boxed{'
    idx = trace.rfind(marker)
    if idx < 0:
        return ''
    start = idx + len(marker)
    end = trace.rfind('}')
    return trace[start:end] if end >= start else ''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--hard-only', action='store_true',
                        help='Only generate traces for hard problems (in failed_predictions.jsonl)')
    args = parser.parse_args()

    # Load problem data
    problems: dict[str, dict] = {}
    src = 'nemotron_data/crypto_solver/all_cryptarithm.jsonl'
    with open(src) as f:
        for line in f:
            d = json.loads(line)
            if d.get('category') == 'cryptarithm_deduce':
                problems[d['id']] = d
    print(f'Loaded {len(problems)} cryptarithm_deduce problems')

    # Optionally filter to hard problems only
    if args.hard_only:
        hard_ids: set[str] = set()
        with open('dataset/failed_predictions.jsonl') as f:
            for line in f:
                d = json.loads(line)
                if d.get('category') == 'cryptarithm_deduce':
                    hard_ids.add(d['id'])
        problems = {pid: p for pid, p in problems.items() if pid in hard_ids}
        print(f'Filtered to {len(problems)} hard problems')

    out_path = 'dataset/reasoning_cryptarithm_deduce.jsonl'
    n_total = n_ok = n_skip = n_wrong = 0
    t_start = time.time()

    with open(out_path, 'w') as fout:
        for pid, prob in sorted(problems.items()):
            n_total += 1
            gold = str(prob.get('answer', ''))
            t0 = time.time()
            trace = reasoning_cryptarithm_deduce(prob)
            elapsed = time.time() - t0

            if trace is None:
                n_skip += 1
                print(f'[{n_total}/{len(problems)}] {pid}: SKIP ({elapsed:.1f}s)')
                continue

            pred = extract_boxed(trace)
            if pred != gold:
                n_wrong += 1
                print(f'[{n_total}/{len(problems)}] {pid}: WRONG pred={repr(pred)} gold={repr(gold)} ({elapsed:.1f}s)')
                continue

            n_ok += 1
            record = {
                'id': pid,
                'category': 'cryptarithm_deduce',
                'prompt': prob.get('prompt', ''),
                'question': prob.get('question', ''),
                'answer': gold,
                'reasoning_trace': trace,
            }
            fout.write(json.dumps(record) + '\n')
            fout.flush()
            print(f'[{n_total}/{len(problems)}] {pid}: OK ({elapsed:.1f}s)')

    elapsed_total = time.time() - t_start
    print(f'\nDone: {n_ok} OK, {n_skip} skipped, {n_wrong} wrong / {n_total} total')
    print(f'Output: {out_path}')
    print(f'Total time: {elapsed_total:.0f}s')


if __name__ == '__main__':
    main()
