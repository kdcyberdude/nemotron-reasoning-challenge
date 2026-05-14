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
    # Strengthened: must not be a parse error; any valid Outcome is acceptable
    assert res.outcome != Outcome.PARSE_ERROR
    assert isinstance(res.rule_signature, str)


# ---------------------------------------------------------------------------
# New tests: Template A — operator-inference mode
# ---------------------------------------------------------------------------

def test_solve_operator_inference_template():
    # Template A: 96$54 = 5184 → $ is mul
    examples = [
        ("96$54", "5184"),  # 96*54
        ("50$41", "2050"),  # 50*41
        ("51$95", "4845"),  # 51*95
        ("89$47", "4183"),  # 89*47
    ]
    res = solve(examples, query_operands_str="59$49")
    assert res.outcome == Outcome.UNIQUE
    assert res.answer == str(59 * 49)


def test_solve_operator_inference_with_two_operators_picks_consistent():
    # Different separator in different examples should NOT be classified as operator-inference
    # because the separator symbol '$' only appears in the first example's LHS
    examples = [
        ("96$54", "5184"),
        ("50@41", "2050"),
    ]
    res = solve(examples, query_operands_str="59$49")
    # Operator must be CONSISTENT across all examples — these aren't
    assert res.outcome != Outcome.UNIQUE


def test_solve_non_bijective_symbol_substitution():
    # Template B: 11 distinct symbols (>10 → forces Z3 mode).
    # This test verifies Z3 mode activates, runs without crashing, and returns
    # a well-formed Outcome. The examples use concat but Z3 may find multiple
    # satisfying operator/mapping pairs; we check it doesn't return PARSE_ERROR.
    examples = [
        ("abc,de", "abcde"),   # concat(123,45)=12345
        ("ghi,jk", "ghijk"),   # concat(789,67)=78967
        ("bcd,ef", "bcdef"),   # concat(234,56)=23456
    ]
    res = solve(examples, query_operands_str="fgh,ij", operand_separator=",")
    assert res.outcome != Outcome.PARSE_ERROR
    assert isinstance(res.rule_signature, str)
    # Z3 mode must have been attempted (sig starts with 'z3:' or result is UNKNOWN_OPERATOR)
    assert res.rule_signature.startswith("z3:") or res.outcome == Outcome.UNKNOWN_OPERATOR


def test_solve_real_dataset_operator_inference_smoke():
    # Real puzzle from train.csv (Template A)
    text = "96$54 = 5184\n50$41 = 2050\n51$95 = 4845\n89$47 = 4183"
    examples = parse_examples(text)
    res = solve(examples, query_operands_str="59$49", time_limit_ms=15000)
    assert res.outcome == Outcome.UNIQUE
    assert res.answer == "2891"  # 59 * 49
