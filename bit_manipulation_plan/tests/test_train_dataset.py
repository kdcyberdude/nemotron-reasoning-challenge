"""CPU-only smoke test for SFT trainer dataset construction.

Loads a few rows from huikang_cot_corpus.jsonl, the Nemotron tokenizer, and
verifies the chat-template prefix masking is correct: label[i] == -100 for
prefix tokens, label[i] == input_ids[i] for assistant tokens.

Skips automatically if `transformers` / corpus / tokenizer not available.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CORPUS = REPO / "bit_manipulation_plan" / "data" / "huikang_cot_corpus.jsonl"


@pytest.mark.skipif(not CORPUS.exists(), reason="huikang_cot_corpus.jsonl not generated yet")
def test_build_dataset_masks_prefix():
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    from transformers import AutoTokenizer

    from bit_manipulation_plan.sft.train_bitman_4b import (
        BOXED_SUFFIX,
        build_dataset,
        load_corpus,
    )

    rows = load_corpus([CORPUS], include_held_out=False, include_failures=None)
    assert len(rows) > 100, f"expected >100 valid rows, got {len(rows)}"
    sample = rows[:3]

    tokenizer = AutoTokenizer.from_pretrained(
        "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds = build_dataset(sample, tokenizer, max_seq=8192)
    assert len(ds) == 3

    for example in ds:
        input_ids = example["input_ids"]
        labels = example["labels"]
        attn = example["attention_mask"]
        assert len(input_ids) == len(labels) == len(attn)

        # Prefix must be masked (labels = -100); assistant section must have real labels
        n_masked = sum(1 for L in labels if L == -100)
        n_unmasked = sum(1 for L in labels if L != -100)
        assert n_masked > 0, "no prefix tokens were masked — chat-template prefix detection broken"
        assert n_unmasked > 0, "no assistant tokens to train on — prefix consumed entire sequence"
        # Unmasked labels should equal corresponding input_ids
        for i, L in enumerate(labels):
            if L != -100:
                assert L == input_ids[i], f"label[{i}]={L} != input_ids[{i}]={input_ids[i]}"
        # The masked-then-unmasked pattern should be contiguous: all -100s first, then real labels
        first_unmasked = next(i for i, L in enumerate(labels) if L != -100)
        for i in range(first_unmasked, len(labels)):
            assert labels[i] != -100, (
                f"non-monotonic mask at position {i}: expected all real labels after first_unmasked={first_unmasked}"
            )


@pytest.mark.skipif(not CORPUS.exists(), reason="huikang_cot_corpus.jsonl not generated yet")
def test_load_corpus_filters_held_out_by_default():
    from bit_manipulation_plan.sft.train_bitman_4b import load_corpus

    rows = load_corpus([CORPUS], include_held_out=False, include_failures=None)
    raw = [json.loads(l) for l in CORPUS.open()]
    # Total valid count
    n_valid_train = sum(1 for r in raw if r.get("trace_valid") and not r.get("in_held_out"))
    assert len(rows) == n_valid_train, f"loaded {len(rows)}, expected {n_valid_train}"


@pytest.mark.skipif(not CORPUS.exists(), reason="huikang_cot_corpus.jsonl not generated yet")
def test_load_corpus_excludes_failures_when_requested():
    from bit_manipulation_plan.sft.train_bitman_4b import load_corpus

    with_fail = load_corpus([CORPUS], include_held_out=False, include_failures=None)
    without_fail = load_corpus([CORPUS], include_held_out=False, include_failures=False)
    assert len(without_fail) < len(with_fail), "excluding failures should reduce row count"
