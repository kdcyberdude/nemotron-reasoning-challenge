# cipher_plan/tests/test_split.py
from cipher_plan.eval.split import is_held_out, partition_ids


def test_is_held_out_deterministic():
    # last 2 hex chars in [00..1f] => held-out (12.5% slice)
    assert is_held_out("aaaaaa00") is True
    assert is_held_out("aaaaaa1f") is True
    assert is_held_out("aaaaaa20") is False
    assert is_held_out("aaaaaaff") is False


def test_partition_disjoint_and_complete():
    ids = [f"{i:08x}" for i in range(1000)]
    held, train = partition_ids(ids)
    assert set(held).isdisjoint(set(train))
    assert set(held) | set(train) == set(ids)


def test_held_out_slice_size_reasonable():
    ids = [f"{i:08x}" for i in range(10_000)]
    held, train = partition_ids(ids)
    # roughly 12.5% (32/256)
    assert 0.10 * len(ids) < len(held) < 0.15 * len(ids)
