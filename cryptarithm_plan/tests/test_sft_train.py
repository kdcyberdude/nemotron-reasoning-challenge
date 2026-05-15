"""SFT trainer unit tests — focused on the data-prep + assertions path
(no heavy model load). The real training pass needs GPU and is covered
by smoke runs, not pytest.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from crypta.sft_train import SFTConfig, _assert_trainable, _render_text


def test_sft_config_defaults_cover_mamba_layers():
    cfg = SFTConfig()
    # Mamba SSM layers
    assert "in_proj" in cfg.target_modules
    assert "out_proj" in cfg.target_modules
    # Attention layers
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        assert name in cfg.target_modules
    # MLP layers
    for name in ("up_proj", "down_proj"):
        assert name in cfg.target_modules
    # Head
    assert "lm_head" in cfg.target_modules


def test_render_text_falls_back_when_enable_thinking_unsupported():
    tok = MagicMock()
    # First call (with enable_thinking) raises TypeError; second call succeeds
    tok.apply_chat_template.side_effect = [
        TypeError("unexpected keyword argument 'enable_thinking'"),
        "USER:X\nASSIST:Y",
    ]
    out = _render_text(tok, [{"role": "user", "content": "X"}, {"role": "assistant", "content": "Y"}])
    assert out == "USER:X\nASSIST:Y"
    assert tok.apply_chat_template.call_count == 2


def test_render_text_uses_enable_thinking_when_supported():
    tok = MagicMock()
    tok.apply_chat_template.return_value = "<think>\nY"
    out = _render_text(tok, [{"role": "user", "content": "X"}, {"role": "assistant", "content": "Y"}])
    assert out == "<think>\nY"
    # Verify enable_thinking was passed
    kwargs = tok.apply_chat_template.call_args.kwargs
    assert kwargs["enable_thinking"] is True
    assert kwargs["add_generation_prompt"] is False


def test_assert_trainable_passes_when_above_threshold():
    model = MagicMock()
    p_train = MagicMock(); p_train.numel.return_value = 50_000_000
    p_train.requires_grad = True
    p_frozen = MagicMock(); p_frozen.numel.return_value = 1_000_000_000
    p_frozen.requires_grad = False
    model.parameters.return_value = [p_train, p_frozen]
    # 50M / 1.05B ≈ 4.76% > 1.0%
    _assert_trainable(model, min_trainable_pct=1.0)  # should not raise


def test_assert_trainable_raises_with_clear_message_below_threshold():
    model = MagicMock()
    p_train = MagicMock(); p_train.numel.return_value = 5_000_000
    p_train.requires_grad = True
    p_frozen = MagicMock(); p_frozen.numel.return_value = 1_000_000_000
    p_frozen.requires_grad = False
    model.parameters.return_value = [p_train, p_frozen]
    # 5M / 1.005B ≈ 0.497% < 1.0%
    with pytest.raises(RuntimeError) as exc:
        _assert_trainable(model, min_trainable_pct=1.0)
    msg = str(exc.value)
    assert "trainable" in msg.lower()
    assert "in_proj" in msg  # message should mention the actionable fix


def test_dry_run_cli_emits_config_without_loading_model(tmp_path: Path, monkeypatch, capsys):
    import sys
    from crypta import sft_train

    out = tmp_path / "out"
    sft_jsonl = tmp_path / "sft.jsonl"
    sft_jsonl.write_text(json.dumps({"id": "a", "messages": [{"role": "user", "content": "X"}, {"role": "assistant", "content": "Y"}]}) + "\n")

    monkeypatch.setattr(
        sys, "argv",
        [
            "sft_train",
            "--model", "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
            "--sft-jsonl", str(sft_jsonl),
            "--out", str(out),
            "--dry-run",
        ],
    )
    sft_train._cli()
    captured = capsys.readouterr().out
    data = json.loads(captured)
    assert data["would_run"]["model_id"] == "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
    assert data["would_run"]["epochs"] == 3
    assert "in_proj" in data["would_run"]["target_modules"]
