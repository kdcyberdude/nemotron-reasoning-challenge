"""Shorter deterministic CoT writer — emphasis on σ + query application.

JOB-006 (cot_writer v1) trace was ~520 tokens, mostly redundant character
alignment per demo word. The model overfit on the answer-distribution
(Wonderland vocab) and never learned the σ→answer procedure.

v2 is ~150 tokens, focused on:
  1. σ table (cipher→plain) derived from demos
  2. Apply σ⁻¹ to query character-by-character
  3. \boxed{answer}

Format:

  σ (derived from demos): a→?, b→t, c→u, d→f, e→y, ..., z→m

  Decoding query "trb wzrswvog hffk":
    trb → cat
    wzrswvog → imagines
    hffk → book

  \boxed{cat imagines book}

Compared to v1:
- No demo-by-demo alignment unrolling (the σ table captures the same info)
- No "Putting it together" sentence before \boxed{} (less answer-memorize shortcut)
- ~3.5× shorter → loss gradient concentrates on the procedure
"""
from __future__ import annotations

import string

from .derive_sigma import CipherProblem


ALPHA = string.ascii_lowercase


def _format_sigma_compact(sigma: dict[str, str]) -> str:
    """Compact one-line σ table: a->x, b->y, ..."""
    pairs = sorted(sigma.items())
    return ", ".join(f"{c}->{p}" for c, p in pairs)


def _decode_query_words(query: str, sigma: dict[str, str]) -> list[tuple[str, str]]:
    """Decode each word of the query separately. Returns [(cipher_word, plain_word)]."""
    words = []
    for cipher_word in query.split():
        plain_chars = []
        for c in cipher_word:
            plain_chars.append(sigma.get(c, c))
        words.append((cipher_word, "".join(plain_chars)))
    return words


def write_cot(problem: CipherProblem, sigma: dict[str, str], answer: str | None = None) -> str:
    """Produce a short, procedure-focused CoT trace."""
    body = [
        f"σ (derived from demos): {_format_sigma_compact(sigma)}",
        "",
        f'Decoding query "{problem.query}":',
    ]
    decoded_words = _decode_query_words(problem.query, sigma)
    for cipher_word, plain_word in decoded_words:
        body.append(f"  {cipher_word} -> {plain_word}")
    body.append("")
    final_answer = answer if answer is not None else " ".join(p for _, p in decoded_words)
    body.append(f"\\boxed{{{final_answer}}}")
    return "\n".join(body)


def main() -> None:
    """Smoke test."""
    from .derive_sigma import parse_problem, derive_sigma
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
    cot = write_cot(problem, sigma, answer=sample_answer)
    print(cot)
    print(f"\n--- length: {len(cot)} chars, ~{len(cot)//4} tokens")


if __name__ == "__main__":
    main()
