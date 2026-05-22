#!/usr/bin/env python3
"""Extract independent solver functions from subagent outputs and integrate into solver_dataset.jsonl."""
import json
import os
import re
import sys
import textwrap
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK_DIR = "/tmp/claude-1000/-home-kd-Desktop-proj-kaggle-nemotron/334a326a-09ba-4b04-b885-0c01d431fd46/tasks"

# Manually written solvers for problems where subagents failed
MANUAL_SOLVERS: dict[str, str] = {
    # TT encoding (pinned by '*' examples), neg_abs_diff for '-' (all training ta<tb → degenerate)
    "12d4a2df": """
def solve(question: str, examples: list) -> str:
    import re

    def parse_expr(s):
        m = re.match(r'^(\\d+)([^0-9\\s=]+|\\+|\\-|\\*|/)(\\d+)$', s.strip())
        if not m:
            return None
        return m.group(1), m.group(2), m.group(3)

    parsed = []
    for ex in examples:
        ex = ex.strip()
        if '=' not in ex:
            continue
        lhs, rhs = ex.split('=', 1)
        parts = parse_expr(lhs.strip())
        if parts is None:
            continue
        parsed.append((parts[0], parts[1], parts[2], rhs.strip().strip('"')))

    # Detect encoding: try TT first using '*' or '+' examples
    def detect_encoding():
        for rev_a in [True, False]:
            for rev_b in [True, False]:
                for rev_res in [True, False]:
                    for a_s, op, b_s, ans in parsed:
                        if op not in ('*', '+'):
                            continue
                        ta = int(a_s[::-1]) if rev_a else int(a_s)
                        tb = int(b_s[::-1]) if rev_b else int(b_s)
                        raw = ta * tb if op == '*' else ta + tb
                        raw_s = str(raw)
                        predicted = raw_s[::-1] if rev_res else raw_s
                        if predicted == ans:
                            return rev_a, rev_b, rev_res
        return False, False, False

    rev_a, rev_b, rev_res = detect_encoding()

    parts = parse_expr(question.strip())
    if parts is None:
        return ""
    a_s, q_op, b_s = parts

    ta = int(a_s[::-1]) if rev_a else int(a_s)
    tb = int(b_s[::-1]) if rev_b else int(b_s)

    # For '-': if all training examples have ta < tb, use neg_abs_diff (always negative)
    sub_egs = [(int(a[::-1]) if rev_a else int(a), int(b[::-1]) if rev_b else int(b))
               for a, op, b, _ in parsed if op == q_op]

    if q_op == '-' and sub_egs and all(ta2 < tb2 for ta2, tb2 in sub_egs):
        raw = -abs(ta - tb)
    elif q_op == '-':
        raw = ta - tb
    elif q_op == '+':
        raw = ta + tb
    elif q_op == '*':
        raw = ta * tb
    else:
        return ""

    if raw < 0:
        mag_s = str(abs(raw))
        return '-' + (mag_s[::-1] if rev_res else mag_s)
    raw_s = str(raw)
    return raw_s[::-1] if rev_res else raw_s
""",

    # TT+rev+neg_abs_diff: all training '-' examples are always negative (neg_abs_diff confirmed)
    "7ac90433": """
def solve(question: str, examples: list) -> str:
    import re

    def parse_expr(s):
        m = re.match(r'^(\\d+)([\\+\\-\\*\\/])(\\d+)$', s.strip())
        if not m:
            return None
        return m.group(1), m.group(2), m.group(3)

    parsed = []
    for ex in examples:
        ex = ex.strip()
        if '=' not in ex:
            continue
        lhs, rhs = ex.split('=', 1)
        parts = parse_expr(lhs.strip())
        if parts is None:
            continue
        parsed.append((parts[0], parts[1], parts[2], rhs.strip().strip('"')))

    parts = parse_expr(question.strip())
    if parts is None:
        return ""
    a_s, q_op, b_s = parts

    op_egs = [(a, op, b, ans) for a, op, b, ans in parsed if op == q_op]

    # Verify TT+rev+neg_abs_diff matches all training examples for q_op
    rev_a, rev_b = True, True
    valid = True
    for a_str, op, b_str, ans in op_egs:
        ta = int(a_str[::-1])
        tb = int(b_str[::-1])
        raw = -abs(ta - tb)
        mag_s = str(abs(raw))
        predicted = '-' + mag_s[::-1]
        if predicted != ans:
            valid = False
            break

    if valid and op_egs:
        ta = int(a_s[::-1])
        tb = int(b_s[::-1])
        raw = -abs(ta - tb)
        mag_s = str(abs(raw))
        return '-' + mag_s[::-1]

    # Fallback: TT+rev+sub_ab
    ta = int(a_s[::-1])
    tb = int(b_s[::-1])
    raw = ta - tb
    if raw < 0:
        return '-' + str(abs(raw))[::-1]
    return str(raw)[::-1]
""",

    # Derives encoding+formula from q_op training examples directly (handles '+' with unusual op)
    "3b2e0cc3": """
def solve(question: str, examples: list) -> str:
    import re

    def parse_expr(s):
        m = re.match(r'^(\\d+)([\\+\\-\\*\\/])(\\d+)$', s.strip())
        if not m:
            return None
        return m.group(1), m.group(2), m.group(3)

    parsed = []
    for ex in examples:
        ex = ex.strip()
        if '=' not in ex:
            continue
        lhs, rhs = ex.split('=', 1)
        parts = parse_expr(lhs.strip())
        if parts is None:
            continue
        parsed.append((parts[0], parts[1], parts[2], rhs.strip().strip('"')))

    parts = parse_expr(question.strip())
    if parts is None:
        return ""
    a_s, q_op, b_s = parts

    op_egs = [(a, op, b, ans) for a, op, b, ans in parsed if op == q_op]

    formulas = [
        ('abs_diff', lambda ta, tb: abs(ta - tb)),
        ('sub_ab', lambda ta, tb: ta - tb),
        ('sub_ba', lambda ta, tb: tb - ta),
        ('add', lambda ta, tb: ta + tb),
        ('mul', lambda ta, tb: ta * tb),
    ]

    for rev_a in [True, False]:
        for rev_b in [True, False]:
            for rev_res in [True, False]:
                for _, fn in formulas:
                    valid = True
                    for a_str, op, b_str, ans in op_egs:
                        ta = int(a_str[::-1]) if rev_a else int(a_str)
                        tb = int(b_str[::-1]) if rev_b else int(b_str)
                        raw = fn(ta, tb)
                        if raw < 0:
                            mag_s = str(abs(raw))
                            predicted = '-' + (mag_s[::-1] if rev_res else mag_s)
                        else:
                            raw_s = str(raw)
                            predicted = raw_s[::-1] if rev_res else raw_s
                        if predicted != ans:
                            valid = False
                            break
                    if valid and op_egs:
                        ta = int(a_s[::-1]) if rev_a else int(a_s)
                        tb = int(b_s[::-1]) if rev_b else int(b_s)
                        raw = fn(ta, tb)
                        if raw < 0:
                            mag_s = str(abs(raw))
                            return '-' + (mag_s[::-1] if rev_res else mag_s)
                        raw_s = str(raw)
                        return raw_s[::-1] if rev_res else raw_s

    return ""
""",

    # TT+rev+sub_ba+neg_suffix: appends op_char when sub_ba is negative, no suffix when positive
    "96efb93a": """
def solve(question: str, examples: list) -> str:
    import re

    def parse_lhs(s):
        m = re.match(r'^(\\d+)([^0-9\\s=]+)(\\d+)$', s.strip())
        if not m:
            return None
        return m.group(1), m.group(2), m.group(3)

    parsed = []
    for ex in examples:
        ex = ex.strip()
        if '=' not in ex:
            continue
        lhs, rhs = ex.split('=', 1)
        parts = parse_lhs(lhs.strip())
        if parts is None:
            continue
        ans = rhs.strip()
        parsed.append((parts[0], parts[1], parts[2], ans))

    parts = parse_lhs(question.strip())
    if parts is None:
        return ""
    a_s, q_op, b_s = parts

    op_egs = [(a, op, b, ans) for a, op, b, ans in parsed if op == q_op]

    for rev_a in [True, False]:
        for rev_b in [True, False]:
            valid = True
            for a_str, op, b_str, ans in op_egs:
                ta = int(a_str[::-1]) if rev_a else int(a_str)
                tb = int(b_str[::-1]) if rev_b else int(b_str)
                raw = tb - ta  # sub_ba
                if raw < 0:
                    predicted = str(abs(raw))[::-1] + q_op
                else:
                    predicted = str(raw)[::-1]
                if predicted != ans:
                    valid = False
                    break
            if valid and op_egs:
                ta = int(a_s[::-1]) if rev_a else int(a_s)
                tb = int(b_s[::-1]) if rev_b else int(b_s)
                raw = tb - ta
                if raw < 0:
                    return str(abs(raw))[::-1] + q_op
                return str(raw)[::-1]

    return ""
""",

    # TT encoding (from '+' pinning TT), sub_ab with neg_prefix (q_op + reversed magnitude)
    "50630ad8": """
def solve(question: str, examples: list) -> str:
    import re

    def parse_lhs(s):
        m = re.match(r'^(\\d+)([^0-9\\s=]+)(\\d+)$', s.strip())
        if not m:
            return None
        return m.group(1), m.group(2), m.group(3)

    parsed = []
    for ex in examples:
        ex = ex.strip()
        if '=' not in ex:
            continue
        lhs, rhs = ex.split('=', 1)
        parts = parse_lhs(lhs.strip())
        if parts is None:
            continue
        parsed.append((parts[0], parts[1], parts[2], rhs.strip().strip('"')))

    parts = parse_lhs(question.strip())
    if parts is None:
        return ""
    a_s, q_op, b_s = parts

    # Detect encoding from arithmetic operators (+, *, -)
    def detect_encoding():
        for rev_a in [True, False]:
            for rev_b in [True, False]:
                for rev_res in [True, False]:
                    for a_str, op, b_str, ans in parsed:
                        if op not in ('+', '-', '*'):
                            continue
                        ta = int(a_str[::-1]) if rev_a else int(a_str)
                        tb = int(b_str[::-1]) if rev_b else int(b_str)
                        raw = ta + tb if op == '+' else ta * tb if op == '*' else ta - tb
                        raw_s = str(abs(raw))
                        candidate = raw_s[::-1] if rev_res else raw_s
                        if candidate == ans.lstrip('-'):
                            return rev_a, rev_b, rev_res
        return False, False, False

    rev_a, rev_b, rev_res = detect_encoding()

    ta = int(a_s[::-1]) if rev_a else int(a_s)
    tb = int(b_s[::-1]) if rev_b else int(b_s)
    raw = ta - tb  # sub_ab

    mag_s = str(abs(raw))
    mag_result = mag_s[::-1] if rev_res else mag_s

    if raw < 0:
        return q_op + mag_result
    return mag_result
""",
}
PROBLEMS_DIR = os.path.join(ROOT, "dataset", "problems")
SOLVER_DATASET = os.path.join(ROOT, "dataset", "solver_dataset.jsonl")

# Map: problem_id -> task output file (primary agent)
TASK_FOR_PROBLEM = {
    "00d8b3db": "a31b6b8d5f554232c.output",
    "0bcffccd": "a138dd3a2d91888cd.output",
    "12d4a2df": "a29397ca1cb64a10f.output",
    "2049f01d": "a0d79ecb4c507fcec.output",
    "2afebbc3": "a223ba9f72fbb88e5.output",
    "2beb5851": "afc50992f5f9eb005.output",
    "31eb8247": "a6a077b5f8a72f5d9.output",
    "3b2e0cc3": "a72ae2ebd0f0c3f91.output",
    "45076dc9": "a02b33f9c153cef10.output",
    "4cb5e927": "af5e266f5a7bd0e5a.output",
    "50630ad8": "a3a08a2fdfa730886.output",
    "55f19327": "a8d7d0bb32a14c812.output",
    "64fe405e": "a4cca4eb5b2d60f6d.output",
    "7ac90433": "aa39b8a7d87367b73.output",
    "7c5c7b73": "ac25a38bdc0fd52cd.output",
    "81c7ba7a": "a50c19f6a72113389.output",
    "87711597": "a1f6cdd49956047d9.output",
    "878c843c": "ac9acc9309ea79d98.output",
    "891942ba": "a2e5a8d4e140109fe.output",
    "92471ca4": "a1bb8669d25f6f8bd.output",
    "9461b22b": "a4492688bc4de57bf.output",
    "96efb93a": "a31d41cd6bb2d3491.output",
    "c7a7b13a": "a7cb71cae09022e85.output",
    "d1bd7478": "a8bbfb63601976ec2.output",
    "db5a5b71": "a4df2e10fc1fe33ff.output",
    "fc759a1a": "a291cff936db81ba7.output",
}

# Fallback solvers for problems where the primary agent gave bad output
FALLBACK_TASKS = {
    "50630ad8": "a66a39cb564669b6a.output",
    "12d4a2df": "a5bec77a8a9dd9793.output",
    "3b2e0cc3": "acfd2acb8de3814e4.output",
    "2049f01d": "a267fed7ca672cec4.output",
}


def extract_agent_output(path: str) -> str:
    """Extract assistant text messages from agent JSON output file."""
    texts = []
    with open(path) as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            msg = obj.get("message", {})
            if msg.get("role") == "assistant":
                content = msg.get("content", "")
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            texts.append(block.get("text", ""))
                elif isinstance(content, str):
                    texts.append(content)
    return "\n".join(texts)


_EXAMPLE_NORM_LINES = [
    "# Normalize examples: accept both dict {input_value, output_value} and string form",
    "_norm = []",
    "for _ex in examples:",
    "    if isinstance(_ex, dict):",
    "        _norm.append(f\"{_ex['input_value']} = {_ex['output_value']}\")",
    "    else:",
    "        _norm.append(str(_ex))",
    "examples = _norm",
]


def inject_example_normalization(code: str) -> str:
    """Inject example normalization right after the def solve(...): line."""
    lines = code.split("\n")
    result = []
    injected = False
    for i, line in enumerate(lines):
        result.append(line)
        if not injected and line.strip().startswith("def solve(") and line.rstrip().endswith(":"):
            # Find the indentation of the first non-empty body line
            indent = 4
            for j in range(i + 1, len(lines)):
                stripped = lines[j].strip()
                if stripped:
                    indent = len(lines[j]) - len(lines[j].lstrip())
                    break
            prefix = " " * indent
            for norm_line in _EXAMPLE_NORM_LINES:
                # Add extra indent for nested lines (continuation of for/if)
                result.append(prefix + norm_line)
            injected = True
    return "\n".join(result)


def extract_solve_function(content: str) -> str | None:
    """Extract the def solve(...) function from agent output text."""
    # Prefer last python code block containing def solve
    code_blocks = re.findall(r"```python\n(.*?)```", content, re.DOTALL)
    for block in reversed(code_blocks):
        if "def solve" in block:
            return block.strip()
    # Try without language tag
    code_blocks = re.findall(r"```\n(.*?)```", content, re.DOTALL)
    for block in reversed(code_blocks):
        if "def solve" in block:
            return block.strip()
    return None


def load_problem(pid: str) -> dict | None:
    """Load problem data from problems directory."""
    for fname in os.listdir(PROBLEMS_DIR):
        if not fname.endswith(".jsonl"):
            continue
        with open(os.path.join(PROBLEMS_DIR, fname)) as f:
            p = json.loads(f.readline())
        if p["id"] == pid:
            return p
    return None


def parse_examples(prompt: str) -> list[str]:
    """Extract example lines from problem prompt."""
    examples = []
    for line in prompt.split("\n"):
        line = line.strip()
        if re.match(r".+=\s*", line) and "=" in line:
            examples.append(line)
    return examples


def test_solver(code: str, problem: dict) -> tuple[bool, str]:
    """Test a solver function against a problem. Returns (passed, got)."""
    # Build the solver namespace
    ns = {}
    try:
        exec(textwrap.dedent(code), ns)
    except Exception as e:
        return False, f"exec_error: {e}"

    if "solve" not in ns:
        return False, "no_solve_fn"

    examples = parse_examples(problem.get("prompt", ""))
    question = problem.get("question", "")
    expected = problem.get("answer", "")

    try:
        got = ns["solve"](question, examples)
    except Exception as e:
        return False, f"runtime_error: {e}\n{traceback.format_exc()}"

    got = str(got).strip()
    expected = str(expected).strip()
    return got == expected, got


def main():
    # Load all problems
    print("Loading problems...")
    problems = {}
    for pid in TASK_FOR_PROBLEM:
        p = load_problem(pid)
        if p is None:
            print(f"  WARNING: problem {pid} not found")
        else:
            problems[pid] = p

    # Extract and test all solver functions
    print("\nExtracting and testing solver functions...")
    good_solvers = {}  # pid -> code
    failed_pids = []

    for pid in sorted(TASK_FOR_PROBLEM):
        # Manual solvers take priority — skip agent extraction
        manual = MANUAL_SOLVERS.get(pid)
        if manual:
            p = problems.get(pid)
            if p is None:
                failed_pids.append(pid)
                continue
            m_passed, m_got = test_solver(manual, p)
            expected = p.get("answer", "")
            if m_passed:
                good_solvers[pid] = inject_example_normalization(manual.strip())
                print(f"  {pid}: PASS (manual) → {m_got!r}")
            else:
                print(f"  {pid}: FAIL (manual) → got={m_got!r} expected={expected!r}")
                failed_pids.append(pid)
            continue

        task_file = TASK_FOR_PROBLEM[pid]
        path = os.path.join(TASK_DIR, task_file)

        content = extract_agent_output(path)
        code = extract_solve_function(content)

        if code is None or len(code) < 50:
            # Try fallback
            fallback = FALLBACK_TASKS.get(pid)
            if fallback:
                fb_path = os.path.join(TASK_DIR, fallback)
                fb_content = extract_agent_output(fb_path)
                code = extract_solve_function(fb_content)

        if code is None or len(code) < 50:
            print(f"  {pid}: NO CODE EXTRACTED")
            failed_pids.append(pid)
            continue

        p = problems.get(pid)
        if p is None:
            failed_pids.append(pid)
            continue

        passed, got = test_solver(code, p)
        expected = p.get("answer", "")

        if passed:
            good_solvers[pid] = inject_example_normalization(code)
            print(f"  {pid}: PASS → {got!r}")
        else:
            # Try fallback solver
            fallback = FALLBACK_TASKS.get(pid)
            if fallback and fallback != task_file:
                fb_path = os.path.join(TASK_DIR, fallback)
                fb_content = extract_agent_output(fb_path)
                fb_code = extract_solve_function(fb_content)
                if fb_code:
                    fb_passed, fb_got = test_solver(fb_code, p)
                    if fb_passed:
                        good_solvers[pid] = inject_example_normalization(fb_code)
                        print(f"  {pid}: PASS (fallback) → {fb_got!r}")
                        continue

            # Try manual solver
            manual = MANUAL_SOLVERS.get(pid)
            if manual:
                m_passed, m_got = test_solver(manual, p)
                if m_passed:
                    good_solvers[pid] = inject_example_normalization(manual.strip())
                    print(f"  {pid}: PASS (manual) → {m_got!r}")
                    continue
                print(f"  {pid}: FAIL (manual also failed: {m_got!r}) → got={got!r} expected={expected!r}")
            else:
                print(f"  {pid}: FAIL → got={got!r} expected={expected!r}")
            failed_pids.append(pid)

    print(f"\nPassed: {len(good_solvers)}/26, Failed: {len(failed_pids)}")
    if failed_pids:
        print(f"Failed: {failed_pids}")

    if not good_solvers:
        print("No solvers to integrate. Exiting.")
        return

    # Integrate into solver_dataset.jsonl
    print(f"\nIntegrating {len(good_solvers)} solvers into solver_dataset.jsonl...")

    records = []
    with open(SOLVER_DATASET) as f:
        for line in f:
            records.append(json.loads(line))

    updated = 0
    for i, rec in enumerate(records):
        pid = rec.get("id")
        if pid in good_solvers:
            rec["python_solver"] = good_solvers[pid]
            updated += 1

    print(f"  Updated {updated} records")

    with open(SOLVER_DATASET, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print("Done.")


if __name__ == "__main__":
    main()
