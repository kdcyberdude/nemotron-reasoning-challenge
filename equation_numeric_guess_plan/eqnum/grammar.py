"""Operator-family taxonomy for equation_numeric puzzles.

Symbols in the real dataset are arbitrary per puzzle, so we key on
FAMILY (e.g. 'concat', 'sub', 'abs_diff') rather than on symbol.

Each family has a deterministic `apply(a: str, b: str) -> str` (or None
if the operation is undefined for the inputs, e.g. division by zero).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

_SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "grammar_seed.json"


# --- Family implementations -------------------------------------------------

def _z2(x) -> str:
    return f"{int(x):02d}"


def _f_concat(a: str, b: str) -> str:
    return str(a) + str(b)


def _f_concat_int(a: str, b: str) -> str:
    return str(int(str(a) + str(b)))


def _f_reverse_concat(a: str, b: str) -> str:
    return str(b) + str(a)


def _f_reverse_concat_int(a: str, b: str) -> str:
    return str(int(str(b) + str(a)))


def _f_add(a: str, b: str) -> str:
    return str(int(a) + int(b))


def _f_sub(a: str, b: str) -> str:
    return str(int(a) - int(b))


def _f_rsub(a: str, b: str) -> str:
    return str(int(b) - int(a))


def _f_mul(a: str, b: str) -> str:
    return str(int(a) * int(b))


def _f_abs_diff(a: str, b: str) -> str:
    return str(abs(int(a) - int(b)))


def _f_signed_diff(a: str, b: str) -> str:
    return str(int(a) - int(b))


def _f_floordiv_safe(a: str, b: str) -> str | None:
    if int(b) == 0:
        return None
    return str(int(a) // int(b))


def _f_mod_safe(a: str, b: str) -> str | None:
    if int(b) == 0:
        return None
    return str(int(a) % int(b))


def _f_digit_xor(a: str, b: str) -> str:
    return str(int(a) ^ int(b))


def _f_sum_mod10(a: str, b: str) -> str:
    return str((int(a) + int(b)) % 10)


def _f_pairwise_sum(a: str, b: str) -> str:
    """Concat of digit-wise (a+b) % 10 over zero-padded 2-digit operands."""
    return "".join(str((int(da) + int(db)) % 10) for da, db in zip(_z2(a), _z2(b)))


def _f_pairwise_diff(a: str, b: str) -> str:
    """Concat of digit-wise abs differences over zero-padded 2-digit operands."""
    return "".join(str(abs(int(da) - int(db))) for da, db in zip(_z2(a), _z2(b)))


# --- Catalog ---------------------------------------------------------------

@dataclass(frozen=True)
class Family:
    name: str
    complexity: int
    description: str
    apply: Callable[[str, str], str | None]


_FAMILY_FNS: dict[str, Callable[[str, str], str | None]] = {
    "concat": _f_concat,
    "concat_int": _f_concat_int,
    "reverse_concat": _f_reverse_concat,
    "reverse_concat_int": _f_reverse_concat_int,
    "add": _f_add,
    "sub": _f_sub,
    "rsub": _f_rsub,
    "mul": _f_mul,
    "abs_diff": _f_abs_diff,
    "signed_diff": _f_signed_diff,
    "floordiv_safe": _f_floordiv_safe,
    "mod_safe": _f_mod_safe,
    "digit_xor": _f_digit_xor,
    "sum_mod10": _f_sum_mod10,
    "pairwise_sum": _f_pairwise_sum,
    "pairwise_diff": _f_pairwise_diff,
}


def load_families() -> dict[str, Family]:
    """Return the family catalog, merging seed metadata with implementations."""
    if _SEED_PATH.exists():
        seed = json.loads(_SEED_PATH.read_text())
        meta = seed.get("well_defined_families", {})
    else:
        meta = {}
    catalog: dict[str, Family] = {}
    for name, fn in _FAMILY_FNS.items():
        info = meta.get(name, {})
        catalog[name] = Family(
            name=name,
            complexity=int(info.get("complexity", 1)),
            description=info.get("description", ""),
            apply=fn,
        )
    return catalog


FAMILIES: dict[str, Family] = load_families()


def evaluate(family: str, a: str, b: str) -> str | None:
    """Apply named family to operands. Raises KeyError on unknown family."""
    if family not in FAMILIES:
        raise KeyError(f"unknown family {family!r}")
    return FAMILIES[family].apply(a, b)


def gym_families() -> list[str]:
    """Family names listed in grammar_seed.json's synthetic_gym_families."""
    if not _SEED_PATH.exists():
        return list(_FAMILY_FNS.keys())
    return json.loads(_SEED_PATH.read_text()).get("synthetic_gym_families", list(_FAMILY_FNS.keys()))


def held_out_family() -> str:
    """Family name reserved for synthetic_unseen_operator_family.csv eval."""
    if not _SEED_PATH.exists():
        return "digit_xor"
    return json.loads(_SEED_PATH.read_text()).get("unseen_family_for_OOD_eval", "digit_xor")
