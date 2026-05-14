from eqnum.classify import classify_row, parse_prompt

_PROMPT_DEDUCE = (
    "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
    "Below are a few examples:\n"
    "52{43 = 9\n"
    "31*15 = 46\n"
    "37{26 = 11\n"
    "17{92 = 24\n"
    "Now, determine the result for: 75*97"
)

_PROMPT_GUESS = (
    "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
    "Below are a few examples:\n"
    "19}15 = 1464\n"
    "74!78 = 7874\n"
    "64!23 = 2364\n"
    "Now, determine the result for: 43*96"
)

_PROMPT_NEGATIVE_RESULT = (
    "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
    "Below are a few examples:\n"
    "06+67 = 731\n"
    "45+99 = 451\n"
    "51-05 = -53\n"
    "Now, determine the result for: 56*02"
)


def test_parse_prompt_deduce():
    parsed = parse_prompt(_PROMPT_DEDUCE)
    assert parsed["k_examples"] == 4
    assert parsed["probe_lhs"] == "75*97"
    assert parsed["probe_operator"] == "*"
    assert parsed["probe_operands"] == ("75", "97")
    assert parsed["example_operators"] == ["{", "*", "{", "{"]
    assert parsed["examples"][0] == {
        "lhs": "52{43",
        "operator": "{",
        "operands": ("52", "43"),
        "rhs": "9",
    }


def test_parse_prompt_guess():
    parsed = parse_prompt(_PROMPT_GUESS)
    assert parsed["k_examples"] == 3
    assert parsed["probe_operator"] == "*"
    assert "*" not in parsed["example_operators"]


def test_parse_prompt_negative_rhs():
    parsed = parse_prompt(_PROMPT_NEGATIVE_RESULT)
    assert parsed["k_examples"] == 3
    # The third example has rhs "-53" (negative). Parser must preserve.
    assert parsed["examples"][2]["rhs"] == "-53"


def test_classify_row_subtype():
    row_d = classify_row(
        {"id": "x", "prompt": _PROMPT_DEDUCE, "answer": "631"},
        category="equation_numeric_deduce",
    )
    assert row_d["subtype"] == "deduce"
    assert row_d["probe_operator_unseen"] is False

    row_g = classify_row(
        {"id": "y", "prompt": _PROMPT_GUESS, "answer": "*53"},
        category="equation_numeric_guess",
    )
    assert row_g["subtype"] == "guess"
    assert row_g["probe_operator_unseen"] is True


def test_parse_prompt_rejects_non_wonderland():
    import pytest

    with pytest.raises(ValueError):
        parse_prompt("convert 10 m to inches")
