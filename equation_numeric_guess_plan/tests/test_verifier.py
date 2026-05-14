from eqnum.verifier import is_correct, normalize


def test_exact_match():
    assert is_correct("42", "42") is True


def test_leading_zero_is_meaningful():
    # 51/732 of train.csv answers have meaningful leading zeros (e.g. "0271").
    # Predicted "271" must NOT match gold "0271".
    assert is_correct("042", "42") is False
    assert is_correct("42", "042") is False
    assert is_correct("0271", "0271") is True


def test_quirky_suffix_required():
    assert is_correct("17/", "17/") is True
    assert is_correct("17", "17/") is False
    assert is_correct("*53", "*53") is True


def test_whitespace_stripped():
    assert is_correct(" 42 ", "42") is True
    assert is_correct("\n42\t", "42") is True


def test_negative_numbers():
    assert is_correct("-53", "-53") is True
    assert is_correct("-53", "-053") is False   # leading zero is meaningful even with sign


def test_normalize_just_strips_whitespace():
    assert normalize("  hello  ") == "hello"
    assert normalize("042") == "042"
    assert normalize("0") == "0"


def test_none_inputs_return_false():
    assert is_correct(None, "42") is False
    assert is_correct("42", None) is False


def test_non_string_inputs_stringified():
    assert is_correct(42, "42") is True
    assert is_correct("42", 42) is True
