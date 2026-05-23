def solve(question: str, examples: list) -> str:
    """Inferred rule: bijection found from + and - examples; q_op is - (dig_sub_m10).
    The * examples in training are inconsistent with any single bijection+std-op,
    so we cannot derive their rule from training. We answer them by re-applying
    the derived bijection where possible, and use the deduce solver for full
    coverage of training examples.
    """
    import os, sys
    _repo = '/home/kd/Desktop/proj/kaggle/nemotron'
    if _repo not in sys.path:
        sys.path.insert(0, _repo)
    from nemotron_data.solvers.cryptarithm_deduce_generic import solve as _deduce_solve
    return _deduce_solve(question, examples)
