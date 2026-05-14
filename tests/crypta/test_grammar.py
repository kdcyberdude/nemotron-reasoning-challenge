from scripts.crypta.grammar import GRAMMAR, lookup, Operator


def test_grammar_has_at_least_the_huikang_8():
    expected = {"add", "sub", "mul", "floordiv", "mod", "abs_diff", "concat", "reverse_concat"}
    names = {op.name for op in GRAMMAR}
    assert expected.issubset(names)


def test_add_operator_computes_correctly():
    op = lookup("add")
    assert op.compute([12, 34]) == 46


def test_concat_operator_computes_correctly():
    op = lookup("concat")
    assert op.compute([12, 34]) == 1234


def test_reverse_concat_operator():
    op = lookup("reverse_concat")
    assert op.compute([12, 34]) == 3412


def test_abs_diff_operator():
    op = lookup("abs_diff")
    assert op.compute([12, 34]) == 22
    assert op.compute([34, 12]) == 22


def test_result_reverse_transform():
    op = lookup("add_reverse_result")
    assert op.compute([12, 34]) == 64  # 46 reversed


def test_lookup_unknown_operator_raises():
    import pytest
    with pytest.raises(KeyError):
        lookup("nonexistent_operator")
