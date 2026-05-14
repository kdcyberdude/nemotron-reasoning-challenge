# cipher_plan/scripts/queue.py
"""Queue CLI for cipher_plan GPU jobs.

Subcommands:
  list                       — show jobs in each state
  show JOB-ID                — print the manifest body
  approve JOB-ID             — pending -> approved
  reject  JOB-ID --reason X  — pending -> rejected (records reason in file)
  start   JOB-ID             — approved -> running
  done    JOB-ID --result X  — running  -> done (records result link in file)

Defaults to cipher_plan/queue/ relative to the repo root.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_QUEUE = REPO / "cipher_plan" / "queue"
STATES = ("pending", "approved", "running", "done", "rejected")


def list_jobs(root: Path) -> dict[str, list[str]]:
    return {s: sorted(p.name for p in (root / s).glob("JOB-*.md")) for s in STATES}


def _find_job(root: Path, job_id: str) -> Path:
    for s in STATES:
        cand = root / s / f"{job_id}.md"
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{job_id} not found in {root}")


def move_job(root: Path, job_id: str, target_state: str, *, reason: str | None = None, result: str | None = None) -> Path:
    assert target_state in STATES, f"unknown state {target_state}"
    src = _find_job(root, job_id)
    dst = root / target_state / src.name
    if reason:
        with src.open("a") as f:
            f.write(f"\n\n## Rejection reason\n\n{reason}\n")
    if result:
        with src.open("a") as f:
            f.write(f"\n\n## Result\n\n{result}\n")
    shutil.move(str(src), str(dst))
    return dst


def _cmd_list(args, root: Path) -> int:
    j = list_jobs(root)
    for s in STATES:
        print(f"{s}:")
        for name in j[s]:
            print(f"  {name}")
    return 0


def _cmd_show(args, root: Path) -> int:
    path = _find_job(root, args.id)
    print(path.read_text())
    return 0


def _cmd_move(args, root: Path) -> int:
    target = args.target
    reason = getattr(args, "reason", None)
    result = getattr(args, "result", None)
    dst = move_job(root, args.id, target, reason=reason, result=result)
    print(f"moved {args.id} -> {dst}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="cipher_plan queue CLI")
    p.add_argument("--root", default=str(DEFAULT_QUEUE))
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list").set_defaults(func=_cmd_list)

    sp = sub.add_parser("show")
    sp.add_argument("id")
    sp.set_defaults(func=_cmd_show)

    for state in ("approve", "reject", "start", "done"):
        sp = sub.add_parser(state)
        sp.add_argument("id")
        sp.add_argument("--reason", default=None)
        sp.add_argument("--result", default=None)
        sp.set_defaults(
            func=_cmd_move,
            target={"approve": "approved", "reject": "rejected", "start": "running", "done": "done"}[state],
        )

    args = p.parse_args(argv)
    root = Path(args.root)
    return args.func(args, root)


if __name__ == "__main__":
    sys.exit(main())
