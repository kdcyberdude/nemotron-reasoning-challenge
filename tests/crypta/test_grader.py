from scripts.crypta.grader import extract_answer, verify


def test_extract_prefers_boxed():
    text = "Some reasoning\nFinal answer: 99\n\\boxed{42}"
    assert extract_answer(text) == "42"


def test_extract_boxed_with_whitespace():
    text = "ok \\boxed{  1234  }"
    assert extract_answer(text) == "1234"


def test_extract_falls_back_to_final_answer_pattern():
    text = "Reasoning text\nFinal answer: hello\nmore text"
    assert extract_answer(text) == "hello"


def test_extract_falls_back_to_last_number():
    text = "Steps: 12 then 34 then 56."
    assert extract_answer(text) == "56"


def test_extract_empty_returns_not_found():
    assert extract_answer("") == "NOT_FOUND"


def test_extract_negative_decimal():
    text = "Total is -3.14"
    assert extract_answer(text) == "-3.14"


def test_verify_exact_string_match():
    assert verify("hello", "hello") is True
    assert verify("Hello", "HELLO") is True  # case-insensitive
    assert verify("hi", "bye") is False


def test_verify_numeric_tolerance():
    assert verify("3.14", "3.141") is True
    assert verify("100", "100.01") is True
    assert verify("0", "0.5") is False


def test_verify_handles_binary_strings():
    # bit-manip answers are strings, not numbers
    assert verify("01010001", "01010001") is True
    assert verify("01010001", "01010000") is False
