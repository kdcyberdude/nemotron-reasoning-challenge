from cryptag.grader import extract_answer, verify


def test_extracts_boxed():
    assert extract_answer("Reasoning... \\boxed{42}") == "42"


def test_verifies_string():
    assert verify("'}&'", "'}&'") is True
    assert verify("'}&'", "'a'") is False


def test_verifies_numeric_tolerance():
    assert verify("42", "42.0") is True
    assert verify("42", "43") is False
