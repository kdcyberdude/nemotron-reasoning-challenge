import pandas as pd
from pathlib import Path
from scripts.crypta.classify import is_cryptarithm, classify_one, extract_examples_and_query


CRYPTA_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
`!*[{ = '"[
\\'*'> = ![@
Now, determine the result for: [[-!'"""


def test_is_cryptarithm_positive():
    assert is_cryptarithm(CRYPTA_PROMPT) is True


def test_is_cryptarithm_negative():
    assert is_cryptarithm("convert 10 m to wonderland units") is False


def test_extract_examples_and_query():
    ex, query = extract_examples_and_query(CRYPTA_PROMPT)
    assert len(ex) == 2
    assert ex[0] == ("`!*[{", "'\"[")
    assert query == "[[-!'"


def test_classify_one_returns_record():
    rec = classify_one(id="00457d26", prompt=CRYPTA_PROMPT, gold_answer="@&")
    assert rec["id"] == "00457d26"
    assert rec["subtype"] in {"deduce", "guess", "ambiguous", "unsolvable"}
    assert "rule_signature" in rec
    assert "n_consistent_rules" in rec
    assert "elapsed_ms" in rec
