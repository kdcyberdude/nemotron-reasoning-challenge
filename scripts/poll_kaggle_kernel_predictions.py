#!/usr/bin/env python3
"""Poll a Kaggle notebook for predictions.jsonl and keep the five newest snapshots."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
from kagglesdk.kernels.services.kernels_api_service import KernelsApiClient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download predictions.jsonl from a Kaggle kernel on a fixed interval."
    )
    parser.add_argument(
        "--kernel",
        default="kdcyberdude/nemotron-inference",
        help="Kaggle kernel slug in owner/name form.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("kaggle/downloads/nemotron-inference"),
        help="Directory for snapshots and the latest copy.",
    )
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=180,
        help="Seconds between download attempts.",
    )
    parser.add_argument(
        "--keep",
        type=int,
        default=5,
        help="Number of validated snapshots to retain.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single download attempt and exit.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Inspect kernel output availability and exit.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Validate snapshot rotation logic on a synthetic JSONL file.",
    )
    return parser.parse_args()


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def validate_jsonl(path: Path) -> tuple[int, int]:
    line_count = 0
    byte_count = 0
    with path.open("rb") as handle:
        for raw_line in handle:
            byte_count += len(raw_line)
            line = raw_line.strip()
            if not line:
                continue
            json.loads(line)
            line_count += 1
    if byte_count == 0:
        raise ValueError("predictions.jsonl is empty")
    return line_count, byte_count


def prune_snapshots(snapshot_dir: Path, keep: int) -> None:
    snapshots = sorted(
        snapshot_dir.glob("predictions-*.jsonl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for stale in snapshots[keep:]:
        stale.unlink()


def save_snapshot(downloaded: Path, output_dir: Path, keep: int) -> tuple[Path, int, int]:
    snapshot_dir = output_dir / "snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    line_count, byte_count = validate_jsonl(downloaded)
    snapshot_path = snapshot_dir / f"predictions-{utc_stamp()}.jsonl"
    shutil.copy2(downloaded, snapshot_path)

    latest_path = output_dir / "predictions.jsonl"
    shutil.copy2(downloaded, latest_path)

    prune_snapshots(snapshot_dir, keep)
    return snapshot_path, line_count, byte_count


def list_output_files(api: KaggleApi, kernel: str) -> list[str]:
    response = api.kernels_list_files(kernel, page_size=200)
    return [item.name for item in (response.files or []) if item and item.name]


def get_saved_version(api: KaggleApi, kernel: str) -> int:
    owner, slug = kernel.split("/", 1)
    with api.build_kaggle_client() as client:
        request = ApiGetKernelRequest()
        request.user_name = owner
        request.kernel_slug = slug
        metadata = KernelsApiClient(client._http_client).get_kernel(request).metadata
    return int(metadata.current_version_number or 0)


def run_kaggle_download(kernel: str, staging_dir: Path) -> Path:
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "kaggle",
        "kernels",
        "output",
        kernel,
        "-p",
        str(staging_dir),
        "--file-pattern",
        r"^predictions\.jsonl$",
        "-o",
        "-q",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)

    downloaded = staging_dir / "predictions.jsonl"
    if not downloaded.is_file():
        raise FileNotFoundError(
            f"Kaggle did not return predictions.jsonl for kernel {kernel}"
        )
    return downloaded


def inspect_kernel(api: KaggleApi, kernel: str) -> dict[str, object]:
    owner, slug = kernel.split("/", 1)
    with api.build_kaggle_client() as client:
        request = ApiGetKernelRequest()
        request.user_name = owner
        request.kernel_slug = slug
        metadata = KernelsApiClient(client._http_client).get_kernel(request).metadata

    files = list_output_files(api, kernel)
    return {
        "kernel": kernel,
        "saved_version": int(metadata.current_version_number or 0),
        "last_run_time": str(metadata.last_run_time or ""),
        "output_files": files,
    }


def print_check_report(report: dict[str, object]) -> None:
    print(f"kernel: {report['kernel']}")
    print(f"saved_version: {report['saved_version']}")
    print(f"last_run_time: {report['last_run_time']}")
    output_files = report["output_files"]
    if output_files:
        print("output_files:")
        for name in output_files:
            print(f"  - {name}")
    else:
        print("output_files: none")


def attempt_download(api: KaggleApi, kernel: str, output_dir: Path, keep: int) -> bool:
    staging_dir = output_dir / ".staging"
    try:
        files = list_output_files(api, kernel)
        if "predictions.jsonl" not in files:
            saved_version = get_saved_version(api, kernel)
            raise FileNotFoundError(
                "predictions.jsonl is not published in Kaggle kernel output yet. "
                f"saved_version={saved_version}, output_files={files or ['none']}. "
                "In the notebook editor, use Save Version so /kaggle/working/predictions.jsonl "
                "is exposed to the Kaggle API."
            )

        downloaded = run_kaggle_download(kernel, staging_dir)
        snapshot_path, line_count, byte_count = save_snapshot(
            downloaded, output_dir, keep
        )
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        stdout = (exc.stdout or "").strip()
        detail = stderr or stdout or str(exc)
        print(f"[{utc_stamp()}] download failed: {detail}", file=sys.stderr)
        return False
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"[{utc_stamp()}] rejected snapshot: {exc}", file=sys.stderr)
        return False
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    print(
        f"[{utc_stamp()}] saved {snapshot_path.name} "
        f"({line_count} rows, {byte_count} bytes) -> {output_dir / 'predictions.jsonl'}"
    )
    return True


def run_self_test(output_dir: Path, keep: int) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        sample = Path(tmp) / "predictions.jsonl"
        sample.write_text(
            "\n".join(
                json.dumps({"id": str(i), "prediction": str(i)})
                for i in range(3)
            )
            + "\n"
        )
        snapshot_path, line_count, byte_count = save_snapshot(sample, output_dir, keep)
    print(
        f"self-test ok: {line_count} rows, {byte_count} bytes, snapshot={snapshot_path.name}"
    )
    return 0


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.self_test:
        return run_self_test(args.output_dir, args.keep)

    api = KaggleApi()
    api.authenticate()

    if args.check:
        report = inspect_kernel(api, args.kernel)
        print_check_report(report)
        if "predictions.jsonl" not in report["output_files"]:
            return 2
        return 0 if attempt_download(api, args.kernel, args.output_dir, args.keep) else 1

    print(
        f"Polling {args.kernel} every {args.interval_seconds}s; "
        f"keeping {args.keep} snapshots under {args.output_dir.resolve()}"
    )

    while True:
        attempt_download(api, args.kernel, args.output_dir, args.keep)
        if args.once:
            return 0
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
