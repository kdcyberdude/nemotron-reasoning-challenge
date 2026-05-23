#!/usr/bin/env python3
"""
Update equation_numeric_guess solvers in dataset/solver_dataset.jsonl.

Creates a self-contained bundled solver from the current eqnum_guess + eqnum_deduce
modules, verifies it against gold answers, and updates verified=True records.
"""
from __future__ import annotations

import json
import re
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

OUT = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"


def _make_bundle() -> str:
    """Bundle eqnum_deduce + eqnum_guess into a self-contained solve function."""
    deduce_src = (REPO / "nemotron_data/solvers/eqnum_deduce.py").read_text()
    guess_src = (REPO / "nemotron_data/solvers/eqnum_guess.py").read_text()

    def _strip_file_header(src: str) -> str:
        """Remove shebang, top-level docstring, and module-level imports."""
        lines = src.splitlines()
        out = []
        in_docstring = False
        docstring_char = None
        skip_blank_after_header = True

        for line in lines:
            stripped = line.strip()
            # Skip shebang
            if stripped.startswith("#!/"):
                continue
            # Skip module docstring (triple-quoted at top level)
            if not in_docstring and stripped.startswith(('"""', "'''")):
                docstring_char = stripped[:3]
                if stripped.count(docstring_char) >= 2 and len(stripped) > 3:
                    # Single-line docstring
                    continue
                in_docstring = True
                continue
            if in_docstring:
                if docstring_char in stripped:
                    in_docstring = False
                continue
            # Skip top-level imports
            if stripped.startswith("from __future__"):
                continue
            if stripped.startswith("import ") or stripped.startswith("from "):
                # Only skip if at top level (no indentation)
                if not line[0].isspace():
                    continue
            out.append(line)

        return "\n".join(out)

    deduce_body = _strip_file_header(deduce_src)
    guess_body = _strip_file_header(guess_src)

    # In guess, replace '_d.' prefix with direct references (they'll be in scope)
    # and remove the 'from nemotron_data... import eqnum_deduce as _d' line
    guess_body_lines = []
    for line in guess_body.splitlines():
        stripped = line.strip()
        if "eqnum_deduce" in stripped and (
            stripped.startswith("from ") or stripped.startswith("import ")
        ):
            continue
        # Replace _d.<name> with <name>
        line = re.sub(r"\b_d\.(\w+)", r"\1", line)
        guess_body_lines.append(line)
    guess_body = "\n".join(guess_body_lines)

    # Both files define _apply, _rows_fit, and _core_from_cfg with different semantics.
    # Rename the guess versions to _g_apply, _g_rows_fit, _g_core_from_cfg so they
    # don't shadow the deduce versions that deduce's internals depend on.
    # Exception: inside guess's _apply, the fallback 'return _apply(...)' (was _d._apply)
    # must stay as _apply to call deduce's version rather than recursing.
    guess_body = re.sub(r"(?<![_a-zA-Z0-9])_apply\(", "_g_apply(", guess_body)
    # Un-rename the specific fallback line so it calls deduce's _apply:
    guess_body = guess_body.replace(
        "return _g_apply(name, a, b, sa, sb)",
        "return _apply(name, a, b, sa, sb)",
    )
    guess_body = re.sub(r"(?<![_a-zA-Z0-9])_rows_fit\(", "_g_rows_fit(", guess_body)
    guess_body = re.sub(r"(?<![_a-zA-Z0-9])_core_from_cfg\(", "_g_core_from_cfg(", guess_body)

    # The deduce module has a function named 'solve'; rename it to avoid
    # conflict with the outer solve function.
    deduce_body = re.sub(r"\bdef solve\b", "def _deduce_solve", deduce_body)

    # In guess, fix calls to deduce's 'solve' — they now must be '_deduce_solve'.
    # After _d. substitution, _d.solve(...) became solve(...).
    # Replace bare solve( calls with _deduce_solve( except inside 'def solve(' definition.
    guess_body_fixed = []
    for line in guess_body.splitlines():
        stripped = line.strip()
        if stripped.startswith("def solve("):
            guess_body_fixed.append(line)
        else:
            line = re.sub(r"(?<![_a-zA-Z0-9])solve\(", "_deduce_solve(", line)
            guess_body_fixed.append(line)
    guess_body = "\n".join(guess_body_fixed)

    # Indent both bodies by 4 spaces (inside the outer solve function)
    deduce_indented = textwrap.indent(deduce_body.strip(), "    ")
    guess_indented = textwrap.indent(guess_body.strip(), "    ")

    bundle = f"""\
def solve(question: str, examples: list) -> str:
    import re
    from collections import Counter
    from dataclasses import dataclass
    import statistics

    # ─── eqnum_deduce (inlined) ─────────────────────────────────────────────
{deduce_indented}

    # ─── eqnum_guess (inlined) ──────────────────────────────────────────────
{guess_indented}

    return solve(question, examples)
"""
    return bundle


def _validate_bundle(bundle: str) -> bool:
    """Test the bundle against all equation_numeric_guess problems."""
    ns: dict = {}
    try:
        exec(compile(bundle, "<bundle>", "exec"), ns)
    except Exception as e:
        print(f"  Bundle compile error: {e}")
        return False

    fn = ns.get("solve")
    if fn is None:
        print("  Bundle has no 'solve' function")
        return False

    correct = 0
    total = 0
    for p in sorted(PROB_DIR.glob("*.jsonl")):
        prob = json.loads(p.read_text())
        if prob.get("category") != "equation_numeric_guess":
            continue
        total += 1
        try:
            got = str(fn(str(prob["question"]), prob["examples"]))
        except Exception:
            got = ""
        if got == str(prob["answer"]):
            correct += 1
        else:
            print(f"  MISS {prob['id']}: got={got!r} gold={prob['answer']!r}")

    print(f"  Bundle accuracy: {correct}/{total}")
    return correct == total


def _validate_one(bundle: str, examples: list, question: str, gold: str) -> bool:
    ns: dict = {}
    exec(compile(bundle, "<bundle>", "exec"), ns)
    fn = ns.get("solve")
    if fn is None:
        return False
    try:
        got = str(fn(str(question), examples))
    except Exception:
        return False
    return got == str(gold)


def main() -> None:
    print("Building self-contained eqnum_guess bundle...")
    bundle = _make_bundle()
    print(f"  Bundle size: {len(bundle)} chars, {bundle.count(chr(10))} lines")

    print("Validating bundle against all equation_numeric_guess problems...")
    ok = _validate_bundle(bundle)
    if not ok:
        print("Bundle validation FAILED — aborting.")
        sys.exit(1)
    print("Bundle validation PASSED.")

    # Update failing equation_numeric_guess records
    records = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    by_id = {r["id"]: r for r in records}

    targets = [
        r["id"]
        for r in records
        if r.get("category") == "equation_numeric_guess"
        and not r.get("verified", True)
    ]
    print(f"\nUpdating {len(targets)} failing equation_numeric_guess records...")

    updated = 0
    for pid in targets:
        prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())
        gold = str(prob["answer"])
        if _validate_one(bundle, prob["examples"], str(prob["question"]), gold):
            rec = by_id[pid]
            rec["python_solver"] = bundle
            rec["method"] = "eqnum_guess_bundle"
            rec["verified"] = True
            updated += 1
        else:
            print(f"  SKIP {pid}: bundle doesn't give correct answer")

    OUT.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
    )
    print(f"\nUpdated {updated}/{len(targets)} records.")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
