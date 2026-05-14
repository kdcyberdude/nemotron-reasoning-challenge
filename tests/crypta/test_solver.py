from scripts.crypta.solver import solve, ParsedPuzzle, Outcome, parse_examples


def test_parse_examples_concat_style():
    text = "`!*[{ = '\"[\n\\'*'> = ![@"
    examples = parse_examples(text)
    assert len(examples) == 2
    assert examples[0] == ("`!*[{", "'\"[")
    assert examples[1] == ("\\'*'>", "![@")


def test_solve_pure_concat_puzzle():
    # Symbols a,b → digits 1,2; query: ab → result is concat(a,b) reversed = 21
    examples = [
        ("ab", "21"),  # if a=1, b=2 and op=reverse_concat: reverse_concat(1,2)=21 ✓
        ("ba", "12"),  # reverse_concat(2,1)=12 ✓
    ]
    res = solve(examples, query_operands_str="ab")
    assert res.outcome == Outcome.UNIQUE
    assert res.answer == "21"
    assert "concat" in res.rule_signature.lower() or "reverse" in res.rule_signature.lower()


def test_solve_unsolvable_returns_unknown():
    # No operator in grammar makes 'A op B = noise' consistent
    examples = [
        ("12", "QQQ"),
        ("34", "ZZZ"),
    ]
    res = solve(examples, query_operands_str="12")
    assert res.outcome in (Outcome.UNKNOWN_OPERATOR, Outcome.AMBIGUOUS)


def test_solve_simple_add_with_digit_only_symbols():
    # No symbol mapping needed when operands are already digit strings
    examples = [
        ("12,34", "46"),  # 12 + 34
        ("5,7", "12"),
        ("10,20", "30"),
    ]
    res = solve(examples, query_operands_str="100,200", operand_separator=",")
    assert res.outcome == Outcome.UNIQUE
    assert res.answer == "300"


def test_solve_huikang_real_example():
    # From dataset/train.csv id 00457d26:
    #   `!*[{ = '"[
    #   \'*'> = ![@
    #   \'-!` = \\
    #   `!*\& = '@'{
    #   query: [[-!'  →  @&
    # This is one real cryptarithm; solver should at least not crash
    examples = [
        ("`!*[{", "'\"["),
        ("\\'*'>", "![@"),
        ("\\'-!`", "\\"),
        ("`!*\\&", "'@'{"),
    ]
    res = solve(examples, query_operands_str="[[-!'", time_limit_ms=30000)
    # Don't assert correctness — assert it returns a well-formed Outcome
    assert res.outcome in list(Outcome)
    assert isinstance(res.rule_signature, str)
