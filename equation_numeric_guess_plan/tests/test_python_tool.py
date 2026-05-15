import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPT_DIR))

from python_tool_sandbox import run_user_code
from eval_with_python_tool import extract_python, evaluate_with_tool


def test_extract_python_basic():
    text = "blah <python>\nx = 1\n</python> after"
    assert extract_python(text).strip() == "x = 1"


def test_extract_python_missing():
    assert extract_python("no tags here") is None
    assert extract_python(None) is None


def test_run_user_code_mul():
    code = """
def apply_rule(a, b):
    return str(int(a) * int(b))
"""
    out = run_user_code(code, [("3", "4"), ("5", "6")])
    assert out["ok"] is True
    assert out["evaluations"]["3|4"] == "12"
    assert out["evaluations"]["5|6"] == "30"


def test_run_user_code_missing_apply_rule():
    out = run_user_code("x = 1", [("1", "2")])
    assert out["ok"] is False
    assert "apply_rule" in out["err"]


def test_run_user_code_syntax_error():
    out = run_user_code("def apply_rule(a, b)\n    return a", [("1", "2")])
    assert out["ok"] is False
    assert "exec error" in out["err"]


def test_run_user_code_timeout():
    code = """
def apply_rule(a, b):
    while True:
        pass
"""
    out = run_user_code(code, [("1", "2")], timeout_s=1.0)
    assert out["ok"] is False
    assert out.get("timeouts") is True


def test_evaluate_with_tool_all_examples_pass():
    completion = """
<python>
def apply_rule(a, b):
    return str(int(a) + int(b))
</python>
"""
    examples = [("3", "4", "7"), ("5", "6", "11")]
    probe = ("10", "20")
    result = evaluate_with_tool("dummy prompt", completion, examples, probe)
    assert result["had_python"] is True
    assert result["all_examples_pass"] is True
    assert result["tool_answer"] == "30"
    assert result["fallback_used"] is False


def test_evaluate_with_tool_examples_fail():
    completion = """
<python>
def apply_rule(a, b):
    return "always_wrong"
</python>
"""
    examples = [("3", "4", "7"), ("5", "6", "11")]
    probe = ("10", "20")
    result = evaluate_with_tool("dummy prompt", completion, examples, probe)
    assert result["had_python"] is True
    assert result["all_examples_pass"] is False
    assert result["tool_answer"] is None
    assert result["fallback_used"] is True


def test_evaluate_with_tool_no_python_block():
    completion = "I cannot solve this puzzle. \\boxed{42}"
    examples = [("3", "4", "7")]
    probe = ("10", "20")
    result = evaluate_with_tool("dummy prompt", completion, examples, probe)
    assert result["had_python"] is False
    assert result["fallback_used"] is True
    assert result["tool_answer"] is None
