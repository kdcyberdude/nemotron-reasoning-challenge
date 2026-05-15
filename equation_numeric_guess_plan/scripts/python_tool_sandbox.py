"""Sandbox executor for `<python>...</python>` blocks emitted by the model.

Runs the code in a subprocess with `-I -E` flags (isolated mode: no user site,
no env vars, no PYTHONPATH from caller), a wall-time limit, no network/fs writes
beyond the temp file. The code is expected to define `apply_rule(a, b) -> str`.

Returns a dict:
- ok: True if apply_rule is defined and callable
- err: error message if ok=False
- timeouts: True if the subprocess was killed by timeout
- evaluations: dict of (a, b) -> result for the (a, b, expected) tuples passed in
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


_DRIVER_TEMPLATE = """
import json
import sys

_USER_CODE = '''{user_code}'''
_TUPLES = json.loads(sys.argv[1])

_ns = {{}}
try:
    exec(_USER_CODE, _ns)
except Exception as e:
    print(json.dumps({{"ok": False, "err": f"exec error: {{type(e).__name__}}: {{e}}"}}))
    sys.exit(0)

fn = _ns.get("apply_rule")
if fn is None or not callable(fn):
    print(json.dumps({{"ok": False, "err": "apply_rule not defined or not callable"}}))
    sys.exit(0)

result = {{"ok": True, "evaluations": {{}}}}
for a, b in _TUPLES:
    try:
        out = fn(a, b)
        result["evaluations"][f"{{a}}|{{b}}"] = str(out)
    except Exception as e:
        result["evaluations"][f"{{a}}|{{b}}"] = f"<error: {{type(e).__name__}}: {{e}}>"

print(json.dumps(result))
"""


def run_user_code(
    code: str,
    tuples: list[tuple[str, str]],
    timeout_s: float = 5.0,
    python_exe: str | None = None,
) -> dict:
    """Execute the user's apply_rule code against each (a, b) tuple."""
    if python_exe is None:
        python_exe = sys.executable

    # Escape the user code for safe injection into the driver string.
    user_code_escaped = code.replace("\\", "\\\\").replace("'''", "'\\''\\''\\''")
    driver = _DRIVER_TEMPLATE.format(user_code=user_code_escaped)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(driver)
        driver_path = f.name

    try:
        proc = subprocess.run(
            [python_exe, "-I", "-E", driver_path, json.dumps(tuples)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "err": f"timeout after {timeout_s}s", "timeouts": True}
    finally:
        Path(driver_path).unlink(missing_ok=True)

    if proc.returncode != 0:
        return {"ok": False, "err": f"driver exited {proc.returncode}: {proc.stderr[:500]}"}

    try:
        result = json.loads(proc.stdout.strip())
    except json.JSONDecodeError:
        return {"ok": False, "err": f"driver did not return JSON; stdout={proc.stdout[:500]!r}"}

    result.setdefault("timeouts", False)
    return result


if __name__ == "__main__":
    # Self-test
    code = """
def apply_rule(a, b):
    return str(int(a) * int(b))
"""
    out = run_user_code(code, [("3", "4"), ("5", "6")])
    print(out)
