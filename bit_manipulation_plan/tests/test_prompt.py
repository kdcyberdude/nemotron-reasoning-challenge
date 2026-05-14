"""TDD tests for the prompt parser."""
from __future__ import annotations

import pytest

from bit_manipulation_plan.bitman.prompt import parse_demos_and_query


SAMPLE_PROMPT = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers.

Here are some examples of input -> output:
10001110 -> 00100110
10011001 -> 01000100
01100100 -> 00010001

Now, determine the output for: 11100000"""


def test_parse_basic():
    demos, q = parse_demos_and_query(SAMPLE_PROMPT)
    assert len(demos) == 3
    assert demos[0] == (0b10001110, 0b00100110)
    assert demos[1] == (0b10011001, 0b01000100)
    assert demos[2] == (0b01100100, 0b00010001)
    assert q == 0b11100000


def test_no_query_raises():
    bad = "Here are some examples:\n01010001 -> 11011101"
    with pytest.raises(ValueError):
        parse_demos_and_query(bad)


def test_empty_demos_ok_if_query():
    prompt = "Now, determine the output for: 11111111"
    demos, q = parse_demos_and_query(prompt)
    assert demos == []
    assert q == 0xFF
