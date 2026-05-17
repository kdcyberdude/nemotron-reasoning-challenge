"""Run F8 regression baseline: 400-row non-guess sample on unmodified 4B."""
import json
from pathlib import Path

from cryptag.regression_monitor import run_monitor
from cryptag.eval import _load_vllm_backend

backend = _load_vllm_backend("nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8", None, 7680)
result = run_monitor(
    sample_path=Path("cryptarithm_guess_plan/data/regression_monitor_sample.parquet"),
    backend=backend,
    max_tokens=7680,
)
out = Path("cryptarithm_guess_plan/runs/F8_regression_baseline/4b.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2))
print("=== F8 DONE ===")
print("Per-category acc:", result["per_category_acc"])
