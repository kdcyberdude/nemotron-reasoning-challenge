"""Tests for ahc.verifiers.cipher."""
from all_hard_categories_plan.ahc.verifiers import cipher


def _build_pairs(plain: list[str], shift: int) -> list[tuple[str, str]]:
    """Caesar-shift each plaintext to build (cipher, plain) pairs."""
    def enc(s: str) -> str:
        out = []
        for ch in s:
            if ch.isalpha():
                base = ord("a") if ch.islower() else ord("A")
                out.append(chr((ord(ch) - base + shift) % 26 + base))
            else:
                out.append(ch)
        return "".join(out)
    return [(enc(p), p) for p in plain]


def test_verifier_accepts_correct_answer():
    pairs = _build_pairs(
        ["queen discovers near valley", "dragon dreams inside castle", "the golden dragon follows"],
        shift=3,
    )
    query_cipher = "fdw"  # caesar(3) of "cat"
    assert cipher.verify(examples=pairs, query=query_cipher, candidate="cat") is True


def test_verifier_rejects_wrong_answer():
    pairs = _build_pairs(["queen discovers"], shift=3)
    assert cipher.verify(examples=pairs, query="fdw", candidate="dog") is False


def test_verifier_returns_false_when_examples_inconsistent():
    pairs = [("aa", "bb"), ("aa", "cc")]
    assert cipher.verify(examples=pairs, query="aa", candidate="dd") is False


def test_verifier_handles_unmappable_query_char_gracefully():
    pairs = _build_pairs(["hello"], shift=5)
    assert cipher.verify(examples=pairs, query="zzz", candidate="anything") is False


def test_apply_map_returns_string():
    pairs = _build_pairs(
        [
            "queen discovers near valley",
            "the magic book brings tigers",
        ],
        shift=3,
    )
    out = cipher.apply_map(pairs, "fdw lpdjlqhv errn")
    assert out == "cat imagines book"
