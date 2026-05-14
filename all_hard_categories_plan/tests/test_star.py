"""Tests for ahc.star (STaR rejection-sampling loop)."""
from all_hard_categories_plan.ahc import star


def test_star_keeps_only_positive_samples():
    # generate_fn returns K candidates per prompt; verifier_fn says which match
    def gen(prompt, k):
        return [f"{prompt}-cand-{i}" for i in range(k)]

    def verify(prompt, candidate):
        return candidate.endswith("-2")  # only candidate index 2 is correct

    rows = [{"id": "a", "prompt": "p1", "answer": "X"}, {"id": "b", "prompt": "p2", "answer": "Y"}]
    positives = star.run(rows, generate_fn=gen, verifier_fn=verify, k=4)
    assert len(positives) == 2
    assert all(p["candidate"].endswith("-2") for p in positives)
    assert all("rationalised" in p for p in positives)


def test_star_rationalises_when_no_sample_passes():
    def gen(prompt, k):
        if "rationalise:" in prompt:
            return [f"{prompt}-with-gold"]
        return [f"{prompt}-bad-{i}" for i in range(k)]

    def verify(prompt, candidate):
        return "with-gold" in candidate

    rows = [{"id": "x", "prompt": "p", "answer": "A"}]
    positives = star.run(rows, generate_fn=gen, verifier_fn=verify, k=3, rationalise=True)
    assert len(positives) == 1
    assert positives[0]["rationalised"] is True
