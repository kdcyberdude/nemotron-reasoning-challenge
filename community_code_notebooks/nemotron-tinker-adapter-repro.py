import os
import zipfile
from pathlib import Path


MODEL_PATH = Path(
    "/kaggle/input/models/kienngx/nemotron-nano-30b-trained/triton/tinker-adapter/1"
)
OUTPUT_ZIP = Path("/kaggle/working/submission.zip")


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Adapter path not found: {MODEL_PATH}")

    files = [p for p in MODEL_PATH.rglob("*") if p.is_file()]
    if not files:
        raise RuntimeError(f"No files found under adapter path: {MODEL_PATH}")

    print(f"Packaging {len(files)} adapter files from {MODEL_PATH}")
    for path in files:
        print(f"- {path.relative_to(MODEL_PATH)} ({path.stat().st_size / 1024:.1f} KiB)")

    OUTPUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT_ZIP.exists():
        OUTPUT_ZIP.unlink()

    # The adapter weights are already a large safetensors blob, so storing is much
    # faster than trying to deflate ~3.5 GB of mostly incompressible data.
    with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_STORED) as zf:
        for path in files:
            zf.write(path, arcname=str(path.relative_to(MODEL_PATH)))

    with zipfile.ZipFile(OUTPUT_ZIP) as zf:
        names = set(zf.namelist())
        print("Zip contents:", sorted(names))
        if "adapter_config.json" not in names:
            raise RuntimeError("submission.zip is missing adapter_config.json at the root")

    print(f"Wrote {OUTPUT_ZIP} ({OUTPUT_ZIP.stat().st_size / 1024 / 1024:.2f} MiB)")


if __name__ == "__main__":
    main()
