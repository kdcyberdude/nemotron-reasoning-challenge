"""Unit tests for the failure classifier."""
from __future__ import annotations

from cipher_plan.scripts.classify_failures import classify


def test_category_d_no_boxed_no_quotes():
    assert classify("I think the answer is cat imagines book", "cat imagines book") == "d"


def test_category_d_empty_boxed():
    assert classify(r"My answer: \boxed{}", "cat imagines book") == "d"


def test_category_c_word_count_mismatch():
    # extracted has 2 words, answer has 3
    assert classify(r"\boxed{cat imagines}", "cat imagines book") == "c"


def test_category_c_char_count_mismatch_same_word_count():
    # 3 words each but very different lengths
    assert classify(r"\boxed{a b c}", "cat imagines book") == "c"


def test_category_b_inconsistent_mapping_within_query():
    # Cipher "abc" with answer "xyz" (3 distinct chars → 3 distinct chars = consistent)
    # But "aba" → "xyz" would map a→x AND a→z, inconsistent.
    prompt = "Now, decrypt the following text: aba"
    # extracted = "xyz" decodes a→x, b→y, a→z → inconsistent
    result = classify(r"\boxed{xyz}", "xyx", prompt=prompt)
    assert result == "b"


def test_category_a_consistent_but_wrong():
    # cipher "abc" decoded as "xyz" — fully consistent mapping, but wrong answer.
    prompt = "Now, decrypt the following text: abc"
    assert classify(r"\boxed{xyz}", "cat", prompt=prompt) == "a"


def test_category_e_truncation():
    # Long generation near max_tokens (use 30000 chars to be safely above MAX_TOKEN_PROXY_CHAR_LEN)
    long_pred = "x" * 30001 + r" \boxed{wrong}"
    assert classify(long_pred, "answer") == "e"
