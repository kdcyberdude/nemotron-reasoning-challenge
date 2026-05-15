"""Derive substitution-cipher σ from a real cipher problem's demos + answer.

A real cipher problem in train.csv gives us:
  - demos:  list of (ciphertext, plaintext) word pairs
  - query:  ciphertext to decrypt
  - answer: plaintext of the query

We can extract σ (the cipher→plain bijection) by aligning each demo character-by-
character. If any letter appears in both demos and the query+answer, we have full
σ for those letters.

Returns:
  - sigma: dict mapping cipher_char -> plain_char  (partial — only letters seen)
  - is_consistent: bool — True iff demos+answer all agree on σ
  - coverage: set of letters σ covers
"""
from __future__ import annotations

import re
from typing import NamedTuple


DEMO_LINE = re.compile(r"^\s*([a-z ]+)\s*->\s*([a-z ]+)\s*$")
QUERY_LINE = re.compile(r"^Now,\s*decrypt\s*the following text:\s*(.*)$", re.IGNORECASE)


class CipherProblem(NamedTuple):
    demos: list[tuple[str, str]]
    query: str
    answer: str


def parse_problem(prompt: str, answer: str) -> CipherProblem:
    """Parse a real cipher prompt into (demos, query, answer)."""
    demos: list[tuple[str, str]] = []
    query: str | None = None
    for line in prompt.splitlines():
        m = DEMO_LINE.match(line)
        if m:
            demos.append((m.group(1).strip(), m.group(2).strip()))
            continue
        m = QUERY_LINE.match(line)
        if m:
            query = m.group(1).strip()
    assert query is not None, f"no query line in prompt: {prompt[:120]!r}..."
    return CipherProblem(demos=demos, query=query, answer=answer.strip())


def derive_sigma(problem: CipherProblem) -> tuple[dict[str, str], bool, set[str]]:
    """Build σ by character-aligning every demo (and the query→answer) pair.

    Returns (sigma, is_consistent, coverage).
    """
    sigma: dict[str, str] = {}
    conflicts = False

    def align(cipher: str, plain: str) -> None:
        nonlocal conflicts
        if len(cipher) != len(plain):
            conflicts = True
            return
        for c, p in zip(cipher, plain):
            if c == " " and p == " ":
                continue
            if c == " " or p == " ":
                conflicts = True
                return
            if c in sigma and sigma[c] != p:
                conflicts = True
                return
            sigma[c] = p

    for cipher, plain in problem.demos:
        align(cipher, plain)

    # Also align query→answer (we know the answer for train problems)
    align(problem.query, problem.answer)

    coverage = set(sigma.keys())
    return sigma, not conflicts, coverage


def main() -> None:
    """Smoke test: derive σ for a sample real cipher problem."""
    sample_prompt = """In Alice's Wonderland, secret encryption rules are used on text. Here are some examples:
ucoov pwgtfyoqg vorq yrjjoe -> queen discovers near valley
pqrsfv pqorzg wvgwpo trgbjo -> dragon dreams inside castle
gbcpovb tqorbog bxo zrswtrj pffq -> student creates the magical door
bxo sfjpov pqrsfv dfjjfig -> the golden dragon follows
nqwvtogg qorpg bxo zegboqwfcg gotqob -> princess reads the mysterious secret
Now, decrypt the following text: trb wzrswvog hffk"""
    sample_answer = "cat imagines book"

    problem = parse_problem(sample_prompt, sample_answer)
    sigma, consistent, coverage = derive_sigma(problem)
    print(f"σ size: {len(sigma)}/26")
    print(f"consistent: {consistent}")
    print(f"σ: {dict(sorted(sigma.items()))}")
    print(f"coverage (letters seen): {sorted(coverage)}")


if __name__ == "__main__":
    main()
