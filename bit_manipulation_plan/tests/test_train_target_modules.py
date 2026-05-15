"""Test that the SFT trainer's default target_modules covers Nemotron-H's Mamba layers.

This catches the JOB-200 bug class: target_modules excluding in_proj/out_proj
means 23 of 29 Nemotron-H layers stay frozen and the SFT can't change the
model's reasoning style.
"""
from __future__ import annotations

import re
from pathlib import Path


def test_default_target_modules_includes_mamba_and_lm_head():
    """Per huikang's notebook_tinker.py, Nemotron-H SFT MUST adapt Mamba layers."""
    trainer_path = Path(__file__).resolve().parents[1] / "sft" / "train_bitman_4b.py"
    src = trainer_path.read_text()

    # Find the default target_modules block
    m = re.search(r"target_modules\s*=\s*args\.target_modules\.split\(\",\"\)\s*if\s*args\.target_modules\s*else\s*(\[[^\]]+\])", src)
    assert m is not None, "could not locate default target_modules in train_bitman_4b.py"
    block = m.group(1)

    # Required modules per huikang's reference recipe
    required = ["in_proj", "out_proj", "lm_head", "q_proj", "k_proj", "v_proj", "o_proj"]
    for mod in required:
        assert f'"{mod}"' in block, (
            f"target_modules MUST include {mod!r} for Nemotron-H. "
            "Excluding Mamba SSM layers (in_proj/out_proj) makes the LoRA adapt only "
            "the ~6 attention layers out of 29 total — JOB-200 burned 2.5h of GPU time "
            "to discover this."
        )


def test_coverage_assertion_present():
    """The trainer should warn if trainable_pct is below 0.7%."""
    trainer_path = Path(__file__).resolve().parents[1] / "sft" / "train_bitman_4b.py"
    src = trainer_path.read_text()
    assert "trainable_pct" in src and "0.7" in src, (
        "Trainer is missing the coverage assertion. "
        "After JOB-200 wasted 2.5h with only 0.51% trainable params, we added an "
        "assertion that warns when trainable_pct < 0.7%. Re-add it."
    )
