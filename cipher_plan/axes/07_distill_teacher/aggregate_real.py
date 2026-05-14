"""Aggregate per-problem REAL teacher traces into a single JSONL training corpus.

Reads:
  - cipher_plan/axes/07_distill_teacher/real_problems_100.jsonl  (problems with known answers)
  - cipher_plan/axes/07_distill_teacher/traces_real/<id>.txt        (one trace per problem id)

Writes:
  - cipher_plan/data/corpora/teacher_real_correct.jsonl  (SFT-ready, only correct traces)
  - cipher_plan/data/corpora/teacher_real_all.jsonl      (all traces, for analysis)
  - cipher_plan/axes/07_distill_teacher/quality_report_real.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO.parent))
from cipher_plan.eval.score import extract_boxed  # noqa: E402


def main() -> None:
    axis_dir = REPO / "axes" / "07_distill_teacher"
    problems_path = axis_dir / "real_problems_100.jsonl"
    traces_dir = axis_dir / "traces_real"
    out_all = REPO / "data" / "corpora" / "teacher_real_all.jsonl"
    out_correct = REPO / "data" / "corpora" / "teacher_real_correct.jsonl"
    out_report = axis_dir / "quality_report_real.md"
    out_all.parent.mkdir(parents=True, exist_ok=True)

    problems = {}
    with problems_path.open() as f:
        for line in f:
            d = json.loads(line)
            problems[d["id"]] = d

    rows_all = []
    rows_correct = []
    for problem_id, p in problems.items():
        trace_path = traces_dir / f"{problem_id}.txt"
        if not trace_path.exists():
            rows_all.append({**p, "teacher_cot": None, "extracted": None, "correct": False, "skipped": True})
            continue
        trace = trace_path.read_text()
        extracted = (extract_boxed(trace) or "").strip()
        correct = extracted == p["answer"].strip()
        record = {
            "id": p["id"],
            "prompt": p["prompt"],
            "teacher_cot": trace,
            "answer": p["answer"],
            "extracted": extracted,
            "correct": correct,
        }
        rows_all.append(record)
        if correct:
            rows_correct.append(record)

    # Write JSONLs
    with out_all.open("w") as f:
        for r in rows_all:
            f.write(json.dumps(r) + "\n")
    with out_correct.open("w") as f:
        for r in rows_correct:
            f.write(json.dumps(r) + "\n")

    # Quality report
    n_total = len(rows_all)
    n_with_trace = sum(1 for r in rows_all if not r.get("skipped"))
    n_correct = len(rows_correct)
    avg_correct_chars = (
        sum(len(r["teacher_cot"]) for r in rows_correct) / max(1, len(rows_correct))
    )
    lines = [
        "# Real-problem teacher distillation — quality report",
        "",
        f"- Source problems: {problems_path.relative_to(REPO.parent)}",
        f"- Source traces: {traces_dir.relative_to(REPO.parent)}/",
        f"- Output (correct only): {out_correct.relative_to(REPO.parent)}",
        f"- Output (all): {out_all.relative_to(REPO.parent)}",
        "",
        "## Overall",
        "",
        f"- Total problems in dataset: {n_total}",
        f"- Traces produced (file exists): {n_with_trace}",
        f"- Correct (boxed answer matches ground truth): {n_correct}/{n_with_trace} = {100*n_correct/max(1, n_with_trace):.1f}%",
        f"- Mean correct trace length: {avg_correct_chars:.0f} chars",
        "",
        "## Failures (boxed answer != ground truth)",
        "",
        "| id | expected | extracted |",
        "|---|---|---|",
    ]
    for r in rows_all:
        if r.get("skipped"):
            continue
        if not r["correct"]:
            ans = r["answer"][:60].replace("|", "\\|")
            ext = (r["extracted"] or "")[:60].replace("|", "\\|")
            lines.append(f"| {r['id']} | {ans} | {ext} |")

    lines += [
        "",
        "## Per-problem summary",
        "",
        "| id | correct | answer | extracted |",
        "|---|---|---|---|",
    ]
    for r in rows_all:
        ok = "✓" if r.get("correct") else "✗"
        ans = r["answer"][:50].replace("|", "\\|")
        ext = (r.get("extracted") or "")[:50].replace("|", "\\|")
        lines.append(f"| {r['id']} | {ok} | {ans} | {ext} |")

    out_report.write_text("\n".join(lines))
    print(f"Wrote correct corpus: {out_correct}  ({n_correct} traces)")
    print(f"Wrote all corpus: {out_all}  ({n_with_trace} traces)")
    print(f"Wrote report: {out_report}")
    print(f"\nPass rate: {n_correct}/{n_with_trace} ({100*n_correct/max(1, n_with_trace):.1f}%)")


if __name__ == "__main__":
    main()
