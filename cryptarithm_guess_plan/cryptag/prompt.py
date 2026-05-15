"""Prompt template variants for cryptarithm_guess evaluation.

At submission time temperature is 0.0 (greedy); the only diversity route is
prompt variation. This module exposes the canonical templates.
"""
from __future__ import annotations
from dataclasses import dataclass


_BOXED_INSTR = "Please put your final answer within \\boxed{}."


@dataclass
class PromptTemplate:
    name: str
    system: str = ""
    user_prefix: str = ""
    user_suffix: str = "\n\n" + _BOXED_INSTR


TEMPLATES = {
    "plain": PromptTemplate(name="plain"),
    "operator_vocab": PromptTemplate(
        name="operator_vocab",
        system=(
            "Operators in these puzzles come from: + (add), - (subtract), * (multiply), "
            "/ (floor divide), % (modulo), | (digit-wise OR), & (digit-wise AND), "
            "^ (digit-wise XOR), < (per puzzle context), > (per puzzle context). "
            "Symbols are digit substitutions."
        ),
    ),
    "stepwise": PromptTemplate(
        name="stepwise",
        user_prefix="Reason step by step. Identify the digit-symbol mapping from the examples, then apply the query operator.\n\n",
    ),
    "verify": PromptTemplate(
        name="verify",
        user_prefix="Decode the digit-symbol mapping. Verify it against ALL examples. Then compute the query.\n\n",
    ),
}


def render(template: PromptTemplate, puzzle_prompt: str) -> tuple[str, str]:
    """Returns (system_text, user_text)."""
    user = (template.user_prefix or "") + puzzle_prompt + (template.user_suffix or "")
    return template.system, user
