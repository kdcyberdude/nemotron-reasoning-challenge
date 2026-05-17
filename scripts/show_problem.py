#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["tokenizers"]
# ///
"""Show detokenized content for one or more problems from the raw dataset.

Usage:
    uv run scripts/show_problem.py 1
    uv run scripts/show_problem.py 2
    uv run scripts/show_problem.py 1,2,3
    uv run scripts/show_problem.py 1 2 3
"""

import json
import sys
from pathlib import Path

from tokenizers import Tokenizer  # type: ignore[import-untyped]

UPSTREAM = Path(__file__).parent.parent / "dataset" / "huikang-upstream"
RAW_DIR = UPSTREAM / "raw"
TOKENIZER_PATH = UPSTREAM / "tokenizer.json"

IM_START = 10  # <|im_start|>


def load_problems() -> list[Path]:
    return sorted(RAW_DIR.iterdir())


def load_tokens(problem_dir: Path) -> list[int]:
    tokens = []
    for f in sorted(problem_dir.iterdir()):
        for line in open(f):
            tokens.append(json.loads(line)["token_id"])
    return tokens


def first_completion(tokens: list[int]) -> list[int]:
    """Return tokens for the first completion only (system+user+assistant = 3 im_starts).
    The 4th im_start begins the next completion."""
    im_starts = [i for i, t in enumerate(tokens) if t == IM_START]
    cut = im_starts[3] if len(im_starts) >= 4 else len(tokens)
    return tokens[:cut]


def show(problem_num: int, problems: list[Path], tok: Tokenizer) -> None:
    if problem_num < 1 or problem_num > len(problems):
        print(f"Error: problem {problem_num} out of range (1–{len(problems)})")
        return

    path = problems[problem_num - 1]
    tokens = load_tokens(path)
    completion = first_completion(tokens)
    text = tok.decode(completion, skip_special_tokens=False)

    print(f"\n{'═' * 72}")
    print(f"  Problem {problem_num:>4}  │  {path.name}  │  {len(completion)} tokens")
    print(f"{'═' * 72}\n")
    print(text)


def parse_args(argv: list[str]) -> list[int]:
    nums = []
    for arg in argv:
        for part in arg.split(","):
            part = part.strip()
            if part:
                nums.append(int(part))
    return nums


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    import os
    os.system("clear")

    nums = parse_args(sys.argv[1:])
    if not nums:
        print("No problem numbers given.")
        sys.exit(1)

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    problems = load_problems()

    print(f"Dataset: {RAW_DIR}  ({len(problems)} problems total)")

    for n in nums:
        show(n, problems, tok)


if __name__ == "__main__":
    main()
