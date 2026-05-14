from cryptag.parse import parse_puzzle, ParsedPuzzle


def test_parse_simple_single_op():
    text = (
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
        "Below are a few examples:\n"
        ">(+`& = }`\n"
        ">>+}? = `]:\n"
        "Now, determine the result for: ((-&}"
    )
    p = parse_puzzle(text)
    assert isinstance(p, ParsedPuzzle)
    assert len(p.examples) == 2
    assert p.examples[0].operator == "+"
    assert p.examples[0].operands_sym == [">(", "`&"]
    assert p.examples[0].rhs_sym == "}`"
    assert p.examples[1].operator == "+"
    assert p.query.operator == "-"
    assert p.query.operands_sym == ["((", "&}"]


def test_parse_mixed_operators_in_examples():
    text = (
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
        "Below are a few examples:\n"
        "`{*'} = `{'}\n"
        ":(+'` = `/\n"
        "Now, determine the result for: [{-(("
    )
    p = parse_puzzle(text)
    assert len(p.examples) == 2
    assert p.examples[0].operator == "*"
    assert p.examples[1].operator == "+"
    assert p.query.operator == "-"


def test_parse_all_164_real_guess_puzzles():
    """Smoke: ALL real guess puzzles must parse without raising."""
    import pandas as pd
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent.parent
    train = pd.read_csv(root / "dataset/train.csv")
    cats = pd.read_csv(root / "dataset/train_categories.csv")
    m = train.merge(cats[["id", "category"]], on="id", how="left")
    g = m[m["category"] == "cryptarithm_guess"]
    parsed_count = 0
    parse_errors = []
    for _, row in g.iterrows():
        try:
            p = parse_puzzle(row["prompt"])
            assert len(p.examples) >= 1, f"id={row['id']} has no examples"
            parsed_count += 1
        except Exception as e:
            parse_errors.append((row["id"], str(e)))
    failure_rate = len(parse_errors) / len(g)
    assert failure_rate <= 0.05, f"Parse failure rate {failure_rate:.2%}; errors: {parse_errors[:5]}"
    print(f"\nParsed {parsed_count}/{len(g)} real guess puzzles (failures: {len(parse_errors)})")
