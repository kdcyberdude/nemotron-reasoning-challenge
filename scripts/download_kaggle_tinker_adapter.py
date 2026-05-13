#!/usr/bin/env python3
"""Download the public Kiên Tinker LoRA from Kaggle Models into the repo (kagglehub).

Default slug matches `nemotron-inference.ipynb` / `ADAPTER_VALIDATE_SUBMIT.md`.

  uv sync --extra kaggle
  uv run --extra kaggle python scripts/download_kaggle_tinker_adapter.py \\
    --output submissions/kaggle-tinker-adapter

Requires Kaggle credentials for gated models; this public model usually works
with `~/.kaggle/kaggle.json` or `kagglehub.login()` if prompted.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

DEFAULT_SLUG = "kienngx/nemotron-nano-30b-trained/triton/tinker-adapter/1"


def main() -> None:
    try:
        import kagglehub
    except ImportError:
        print("Install kagglehub: uv sync --extra kaggle", file=sys.stderr)
        raise SystemExit(1) from None

    p = argparse.ArgumentParser(description="Download Nemotron Tinker adapter from Kaggle Models.")
    p.add_argument(
        "--model-slug",
        default=DEFAULT_SLUG,
        help="Kaggle Models handle (see kagglehub.model_download).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "submissions" / "kaggle-tinker-adapter",
        help="Directory to copy adapter_config.json + adapter_model.safetensors into.",
    )
    args = p.parse_args()

    print(f"Downloading: {args.model_slug}")
    src = Path(kagglehub.model_download(args.model_slug))
    if not (src / "adapter_config.json").is_file():
        raise SystemExit(f"Unexpected layout under {src}: missing adapter_config.json")

    out: Path = args.output.expanduser().resolve()
    if out.exists():
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, out)
    st = (out / "adapter_model.safetensors").stat()
    print(f"Copied adapter to {out} (adapter_model.safetensors {st.st_size / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
