# cipher_plan/tests/test_generator.py
import re

from cipher_plan.data.generator import generate_problem
from cipher_plan.data.verifier import apply_substitution, build_substitution


def test_generated_problem_has_prompt_and_answer():
    p = generate_problem(seed=0, n_demos=5, query_words=3, vocab=["the", "cat", "imagines", "book"])
    assert "prompt" in p and "answer" in p and "sigma" in p
    assert "In Alice's Wonderland" in p["prompt"]


def test_generated_demo_lines_roundtrip():
    p = generate_problem(seed=1, n_demos=5, query_words=2, vocab=["the", "cat", "imagines", "book", "dragon"])
    sigma = p["sigma"]
    # extract demo lines from prompt and verify each
    demo_re = re.compile(r"^([a-z ]+)\s*->\s*([a-z ]+)$", re.MULTILINE)
    for ct, pt in demo_re.findall(p["prompt"]):
        ct, pt = ct.strip(), pt.strip()
        assert apply_substitution(pt, sigma) == ct, f"demo σ mismatch: {pt!r}->{ct!r}"


def test_generated_answer_matches_query_decrypt():
    p = generate_problem(seed=2, n_demos=5, query_words=2, vocab=["the", "cat", "imagines", "book", "dragon"])
    # extract query line (the line after "Now, decrypt the following text:")
    m = re.search(r"Now, decrypt the following text:\s*(.*)$", p["prompt"], re.IGNORECASE)
    assert m, "query line missing"
    ciphertext = m.group(1).strip()
    sigma = p["sigma"]
    # the answer should be the decryption of the ciphertext under σ
    inv = {v: k for k, v in sigma.items()}
    assert apply_substitution(ciphertext, inv) == p["answer"]


def test_generator_is_deterministic_with_seed():
    p1 = generate_problem(seed=99, n_demos=5, query_words=2, vocab=["a", "b", "c", "d", "e"])
    p2 = generate_problem(seed=99, n_demos=5, query_words=2, vocab=["a", "b", "c", "d", "e"])
    assert p1 == p2
