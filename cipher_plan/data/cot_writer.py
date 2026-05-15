"""Deterministic CoT writer for cipher problems.

Given a parsed CipherProblem and its known σ, produce a natural-language
chain-of-thought that matches the base 4B model's writing style. Keeping
the prose close to the base distribution should reduce the SFT loss gap
that crushed JOB-003/004/005.

Output shape:

  Let's decode this substitution cipher. Each cipher letter maps to one
  plain letter; spaces are preserved.

  Looking at the demos:
    Demo 1: "<cipher>" -> "<plain>"
      <cipher_char> -> <plain_char>
      ...
    Demo 2: ...

  Combined mapping:
    a -> ?, b -> y, c -> g, ...

  Decrypting the query "<cipher>":
    <cipher_char> -> <plain_char>
    ...

  Putting it together: <plaintext>

  \boxed{<plaintext>}

The prose deliberately avoids markdown headers (## STEP 1 …) — those clash
with the base model's prior. The structure is "alignment table -> apply
mapping -> answer."
"""
from __future__ import annotations

import string
from typing import Iterable

from .derive_sigma import CipherProblem, derive_sigma, parse_problem

ALPHA = string.ascii_lowercase


def _format_alignment(cipher_word: str, plain_word: str) -> list[str]:
    """Pairs of (cipher_char, plain_char) for a single word. Spaces skipped."""
    lines = []
    for c, p in zip(cipher_word, plain_word):
        if c == " " or p == " ":
            continue
        lines.append(f"      {c} -> {p}")
    return lines


def _format_demos(demos: list[tuple[str, str]]) -> list[str]:
    lines = ["Looking at the demos:"]
    for i, (cipher, plain) in enumerate(demos, 1):
        lines.append(f'  Demo {i}: "{cipher}" -> "{plain}"')
        # Show alignment for the demo line (word-by-word, alignment within words)
        cipher_words = cipher.split()
        plain_words = plain.split()
        for cw, pw in zip(cipher_words, plain_words):
            if len(cw) == len(pw):
                lines.extend(_format_alignment(cw, pw))
        lines.append("")
    return lines


def _format_sigma_table(sigma: dict[str, str]) -> list[str]:
    """Print σ as a compact mapping list, sorted by cipher letter."""
    pairs = sorted(sigma.items())
    chunks = []
    for i in range(0, len(pairs), 6):
        chunks.append(", ".join(f"{c}->{p}" for c, p in pairs[i:i + 6]))
    return ["Combined mapping (cipher -> plain):"] + [f"  {chunk}" for chunk in chunks]


def _format_query_decryption(query: str, sigma: dict[str, str]) -> tuple[list[str], str]:
    """Apply σ to the query character-by-character. Returns (lines, decoded)."""
    lines = [f'Decrypting the query "{query}":']
    decoded_chars = []
    for c in query:
        if c == " ":
            decoded_chars.append(" ")
            continue
        p = sigma.get(c)
        if p is None:
            # Unknown letter — fall back to identity and mark
            decoded_chars.append(c)
            lines.append(f"  {c} -> ? (not in demos, leaving as is)")
        else:
            decoded_chars.append(p)
            lines.append(f"  {c} -> {p}")
    return lines, "".join(decoded_chars)


def write_cot(problem: CipherProblem, sigma: dict[str, str], answer: str | None = None) -> str:
    """Produce a deterministic, base-style CoT trace.

    If `answer` is None, the function derives the answer by applying σ to the
    query. Otherwise it uses the provided answer (e.g., from train.csv).
    """
    body = [
        "Let's decode this substitution cipher. Each cipher letter maps to one plain letter; spaces are preserved.",
        "",
    ]
    body.extend(_format_demos(problem.demos))
    body.extend(_format_sigma_table(sigma))
    body.append("")

    decrypt_lines, decoded = _format_query_decryption(problem.query, sigma)
    body.extend(decrypt_lines)
    body.append("")

    final_answer = answer if answer is not None else decoded
    body.append(f"Putting it together: {final_answer}")
    body.append("")
    body.append(f"\\boxed{{{final_answer}}}")
    return "\n".join(body)


def main() -> None:
    """Smoke test on the same sample problem used in derive_sigma.py."""
    sample_prompt = """In Alice's Wonderland, secret encryption rules are used on text. Here are some examples:
ucoov pwgtfyoqg vorq yrjjoe -> queen discovers near valley
pqrsfv pqorzg wvgwpo trgbjo -> dragon dreams inside castle
gbcpovb tqorbog bxo zrswtrj pffq -> student creates the magical door
bxo sfjpov pqrsfv dfjjfig -> the golden dragon follows
nqwvtogg qorpg bxo zegboqwfcg gotqob -> princess reads the mysterious secret
Now, decrypt the following text: trb wzrswvog hffk"""
    sample_answer = "cat imagines book"
    problem = parse_problem(sample_prompt, sample_answer)
    sigma, consistent, _ = derive_sigma(problem)
    assert consistent
    print(write_cot(problem, sigma, answer=sample_answer))


if __name__ == "__main__":
    main()
