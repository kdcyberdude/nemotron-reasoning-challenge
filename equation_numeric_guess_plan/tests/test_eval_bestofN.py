from eqnum.score import extract_boxed  # sanity: package importable

# Direct import of aggregate (lives in scripts/, not in eqnum/)
import sys
from pathlib import Path
_SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPT_DIR))
from eval_bestofN import aggregate


def test_aggregate_majority_pick():
    samples = [r"\boxed{42}", r"\boxed{42}", r"\boxed{7}", r"\boxed{42}"]
    chosen, agreement = aggregate(samples, "majority")
    assert chosen == "42"
    assert agreement == 3 / 4


def test_aggregate_majority_tie_breaks_to_first_seen():
    # Counter.most_common preserves insertion order on ties → 'a' wins.
    samples = [r"\boxed{a}", r"\boxed{b}", r"\boxed{a}", r"\boxed{b}"]
    chosen, agreement = aggregate(samples, "majority")
    assert chosen == "a"
    assert agreement == 2 / 4


def test_aggregate_majority_no_boxed_returns_empty():
    samples = ["no boxed here", "still none"]
    chosen, agreement = aggregate(samples, "majority")
    assert chosen == ""
    assert agreement == 0.0


def test_aggregate_first():
    samples = [r"\boxed{first}", r"\boxed{second}", r"\boxed{third}"]
    chosen, agreement = aggregate(samples, "first")
    assert chosen == "first"
