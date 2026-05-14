# cipher_plan/tests/test_queue.py
import shutil
from pathlib import Path

from cipher_plan.scripts.queue import list_jobs, move_job


def setup_tmp_queue(tmp_path: Path) -> Path:
    root = tmp_path / "queue"
    for d in ["pending", "approved", "running", "done", "rejected"]:
        (root / d).mkdir(parents=True)
    return root


def test_list_jobs_empty(tmp_path):
    root = setup_tmp_queue(tmp_path)
    assert list_jobs(root) == {"pending": [], "approved": [], "running": [], "done": [], "rejected": []}


def test_move_job_pending_to_approved(tmp_path):
    root = setup_tmp_queue(tmp_path)
    f = root / "pending" / "JOB-001.md"
    f.write_text("---\nid: JOB-001\n---\nHello\n")
    moved = move_job(root, "JOB-001", "approved")
    assert moved.exists()
    assert moved.parent.name == "approved"
    assert not f.exists()


def test_move_job_missing_raises(tmp_path):
    root = setup_tmp_queue(tmp_path)
    import pytest
    with pytest.raises(FileNotFoundError):
        move_job(root, "JOB-NOPE", "approved")


def test_move_job_with_reason_appends_to_file(tmp_path):
    root = setup_tmp_queue(tmp_path)
    f = root / "pending" / "JOB-002.md"
    f.write_text("---\nid: JOB-002\n---\n")
    moved = move_job(root, "JOB-002", "rejected", reason="generator quality test pending")
    body = moved.read_text()
    assert "rejection reason" in body.lower()
    assert "generator quality test pending" in body
