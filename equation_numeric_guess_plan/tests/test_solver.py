from eqnum.solver import fit_operators


def test_fit_unique_concat():
    # 06+67=0667, 12+34=1234 → only string-concat fits
    examples = [("06", "67", "0667"), ("12", "34", "1234")]
    res = fit_operators(examples)
    assert "concat" in res.consistent_families
    # int-concat also fits if leading zero is preserved by re-parsing
    # 06+67 → 667 (int_concat), but rhs is "0667" with leading zero → only concat fits
    assert res.consistent_families == ["concat"]
    assert res.unique is True


def test_fit_unique_reverse_concat_int():
    examples = [("12", "34", "3412"), ("05", "78", "7805")]
    res = fit_operators(examples, candidates=["concat", "reverse_concat", "reverse_concat_int"])
    # 05's "78" + "05" = "7805" matches both reverse_concat (string) AND reverse_concat_int
    # (since int(7805) = 7805, no leading zero stripped)
    assert "reverse_concat" in res.consistent_families
    assert "reverse_concat_int" in res.consistent_families
    assert "concat" not in res.consistent_families


def test_fit_mul():
    examples = [("96", "54", "5184"), ("50", "41", "2050")]
    res = fit_operators(examples, candidates=["mul", "concat", "abs_diff"])
    assert res.consistent_families == ["mul"]
    assert res.unique is True


def test_fit_returns_empty_when_no_family_matches():
    examples = [("06", "67", "9999")]
    res = fit_operators(examples)
    assert res.consistent_families == []
    assert res.unique is False


def test_fit_with_zero_divisor_doesnt_crash():
    # floordiv_safe / mod_safe must return None and be rejected.
    examples = [("10", "0", "anything")]
    res = fit_operators(examples)
    assert "floordiv_safe" not in res.consistent_families
    assert "mod_safe" not in res.consistent_families


def test_signature_is_stable():
    examples = [("00", "00", "0")]
    res = fit_operators(examples, candidates=["abs_diff", "concat_int", "sub"])
    # All three return "0" when a=b=0
    assert res.signature == "abs_diff|concat_int|sub"
