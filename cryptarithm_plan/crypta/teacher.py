"""Claude API teacher for CoT distillation on cryptarithm puzzles.

The 4B Nemotron baseline scores 12.4% on cryptarithm holdout (EXP-B01); the
gap to ~95% comes from learning *how* to reason about these puzzles, not
from base capability. This module asks Claude to solve each cryptarithm
puzzle with explicit chain-of-thought, then keeps only the traces whose
final answer matches the gold answer. Those verified traces become the
SFT training corpus for 4B.

Why Claude and not a local teacher:
  - The local server has a Gemma-4-31B run already saturating GPUs 0/1/4
    on a different workstream's distillation queue.
  - Pure-Python API calls don't compete for GPU.
  - Quality is gated by the verify() check: bad teacher answers get
    dropped regardless of how confident the model sounds.

Cost-control:
  - Default model is `claude-sonnet-4-6` (good cryptarithm reasoning,
    1/5th the price of Opus).
  - Verify each completion before keeping; throw out wrong answers.
  - Caller can checkpoint progress so a crash doesn't waste budget.
"""
from __future__ import annotations
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from anthropic import Anthropic, APIError, RateLimitError

from .grader import extract_answer, verify


_BOXED_SUFFIX = (
    "\n\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)


@dataclass
class TeacherConfig:
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 8000
    temperature: float = 0.0
    boxed_suffix: str = _BOXED_SUFFIX
    # Retries for transient API failures (rate limits, timeouts).
    max_retries: int = 4
    retry_backoff_s: float = 2.0


@dataclass
class TeachResult:
    id: str
    gold: str
    predicted: str
    completion: str
    matches_gold: bool
    input_tokens: int
    output_tokens: int
    model: str
    error: str | None = None
    cost_usd: float | None = None


# Public-listed prices as of 2026-05-15, per 1M tokens.
# Refresh if you change the default model.
_PRICE_PER_M_TOKENS = {
    "claude-opus-4-7": (15.0, 75.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5-20251001": (1.0, 5.0),
}


def _estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    base = model.rsplit("-2", 1)[0] if "-20" in model else model
    if base not in _PRICE_PER_M_TOKENS:
        return None
    in_price, out_price = _PRICE_PER_M_TOKENS[base]
    return (input_tokens / 1_000_000) * in_price + (output_tokens / 1_000_000) * out_price


def teach_one(prompt: str, gold: str, id_: str, cfg: TeacherConfig, client: Anthropic) -> TeachResult:
    """Ask the teacher once. Retries on transient errors. Returns verified result."""
    full_prompt = prompt + cfg.boxed_suffix
    last_err: str | None = None
    for attempt in range(cfg.max_retries):
        try:
            msg = client.messages.create(
                model=cfg.model,
                max_tokens=cfg.max_tokens,
                temperature=cfg.temperature,
                messages=[{"role": "user", "content": full_prompt}],
            )
            text = "".join(block.text for block in msg.content if getattr(block, "type", None) == "text")
            pred = extract_answer(text)
            return TeachResult(
                id=id_,
                gold=gold,
                predicted=pred,
                completion=text,
                matches_gold=verify(gold, pred),
                input_tokens=msg.usage.input_tokens,
                output_tokens=msg.usage.output_tokens,
                model=cfg.model,
                error=None,
                cost_usd=_estimate_cost(cfg.model, msg.usage.input_tokens, msg.usage.output_tokens),
            )
        except RateLimitError as e:
            last_err = f"rate_limit:{e!s}"
            time.sleep(cfg.retry_backoff_s * (2**attempt))
        except APIError as e:
            last_err = f"api:{e!s}"
            time.sleep(cfg.retry_backoff_s * (2**attempt))
        except Exception as e:  # network glitches, etc.
            last_err = f"{type(e).__name__}:{e!s}"
            time.sleep(cfg.retry_backoff_s * (2**attempt))
    return TeachResult(
        id=id_,
        gold=gold,
        predicted="",
        completion="",
        matches_gold=False,
        input_tokens=0,
        output_tokens=0,
        model=cfg.model,
        error=last_err or "unknown",
    )


def teach_many(
    rows: Iterable[dict],
    cfg: TeacherConfig,
    out_jsonl: Path,
    progress_every: int = 25,
) -> dict:
    """Run the teacher on (id, prompt, answer) rows. Stream results to JSONL.

    Skips ids already present in out_jsonl (so the loop is resumable).
    Returns aggregate stats.
    """
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    if out_jsonl.exists():
        with out_jsonl.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done_ids.add(str(rec["id"]))
                except (json.JSONDecodeError, KeyError):
                    pass
    client = Anthropic()  # picks up env vars

    n_total = n_matched = n_errored = 0
    total_in = total_out = 0
    total_cost = 0.0
    t0 = time.monotonic()

    with out_jsonl.open("a") as f:
        for row in rows:
            id_ = str(row["id"])
            if id_ in done_ids:
                continue
            n_total += 1
            res = teach_one(
                prompt=str(row["prompt"]),
                gold=str(row["answer"]),
                id_=id_,
                cfg=cfg,
                client=client,
            )
            f.write(
                json.dumps(
                    {
                        "id": res.id,
                        "gold": res.gold,
                        "predicted": res.predicted,
                        "matches_gold": res.matches_gold,
                        "completion": res.completion,
                        "input_tokens": res.input_tokens,
                        "output_tokens": res.output_tokens,
                        "model": res.model,
                        "error": res.error,
                        "cost_usd": res.cost_usd,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()
            if res.error:
                n_errored += 1
            if res.matches_gold:
                n_matched += 1
            total_in += res.input_tokens
            total_out += res.output_tokens
            if res.cost_usd is not None:
                total_cost += res.cost_usd
            if n_total % progress_every == 0:
                elapsed = time.monotonic() - t0
                rate = n_total / max(elapsed, 1e-6)
                print(
                    f"  [{n_total}] matched={n_matched} err={n_errored} "
                    f"in={total_in} out={total_out} cost=${total_cost:.3f} "
                    f"rate={rate:.2f}/s"
                )

    return {
        "n_total": n_total,
        "n_matched": n_matched,
        "n_errored": n_errored,
        "match_rate": n_matched / max(n_total, 1),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_cost_usd": total_cost,
        "out_jsonl": str(out_jsonl),
    }


def _cli() -> None:
    import argparse
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, type=Path, help="parquet with id, prompt, answer")
    ap.add_argument("--out", required=True, type=Path, help="jsonl to append verified traces")
    ap.add_argument("--model", default="claude-sonnet-4-6")
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--limit", type=int, default=None, help="cap rows for smoke testing")
    args = ap.parse_args()

    df = pd.read_parquet(args.split)
    rows = df[["id", "prompt", "answer"]].to_dict(orient="records")
    if args.limit:
        rows = rows[: args.limit]
    cfg = TeacherConfig(model=args.model, max_tokens=args.max_tokens)
    stats = teach_many(rows, cfg, args.out)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    _cli()
