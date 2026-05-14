"""Tests for ahc.categories."""
from pathlib import Path

from all_hard_categories_plan.ahc import categories


def test_category_enum_has_six_hard():
    expected = {
        "cipher",
        "bit_manipulation",
        "equation_numeric_deduce",
        "equation_numeric_guess",
        "cryptarithm_deduce",
        "cryptarithm_guess",
    }
    assert {c.value for c in categories.Category} == expected


def test_classify_bit_manipulation_by_eight_bit_prompt():
    prompt = (
        "In Alice's Wonderland, a secret bit manipulation rule transforms "
        "8-bit binary numbers. The transformation involves operations like "
        "bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or "
        "choice functions.\n\n"
        "Here are some examples of input -> output:\n"
        "01010001 -> 11011101\n"
        "Now, determine the output for: 00110100"
    )
    assert categories.classify_prompt(prompt) == categories.Category.BIT_MANIPULATION


def test_classify_cipher_by_decrypt_keyword():
    prompt = (
        "In Alice's Wonderland, secret encryption rules are used on text. "
        "Here are some examples:\n"
        "ucoov pwgtfyoqg vorq yrjjoe -> queen discovers near valley\n"
        "Now, decrypt the following text: trb wzrswvog hffk"
    )
    assert categories.classify_prompt(prompt) == categories.Category.CIPHER


def test_classify_cryptarithm_deduce_uses_symbol_alphabet():
    prompt = (
        "In Alice's Wonderland, a secret set of transformation rules is applied "
        "to equations. Below are a few examples:\n"
        "`!*[{ = '\"[\n"
        "'*'> = ![@\n"
        "'-!` = \\\n"
        "`!*\\& = '@'{\n"
        "Now, determine the result for: [[-!'"
    )
    assert categories.classify_prompt(prompt) == categories.Category.CRYPTARITHM_DEDUCE


def test_classify_equation_numeric_deduce_uses_digit_alphabet():
    prompt = (
        "In Alice's Wonderland, a secret set of transformation rules is applied "
        "to equations. Below are a few examples:\n"
        "34/44 = 1\n"
        "41/32 = 9\n"
        "34|25 = 69\n"
        "87\\64 = 8853\n"
        "Now, determine the result for: 69/52"
    )
    assert categories.classify_prompt(prompt) == categories.Category.EQUATION_NUMERIC_DEDUCE


def test_classify_unknown_prompt_returns_none():
    assert categories.classify_prompt("hello, world!") is None


def test_reconcile_against_real_dataset_high_agreement():
    """Heuristic must agree with train_categories.csv on >= 99% of hard rows."""
    repo_root = Path(__file__).resolve().parents[2]
    cat_csv = repo_root / "dataset" / "train_categories.csv"
    train_csv = repo_root / "dataset" / "train.csv"
    if not cat_csv.exists() or not train_csv.exists():
        import pytest
        pytest.skip("dataset files not present")
    report = categories.reconcile(train_csv=train_csv, categories_csv=cat_csv)
    # Hard rows only: of the rows whose csv label is one of our six hard cats,
    # our classify_prompt must return the same value at least 99% of the time.
    assert report.hard_total > 0
    assert report.hard_agreement_rate >= 0.99, (
        f"hard agreement too low: {report.hard_agreement_rate:.3%} "
        f"({report.hard_agreed}/{report.hard_total})"
    )
