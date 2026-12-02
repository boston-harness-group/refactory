"""C12 — confined execution of model-written code and true verification.

Each test has a mutation check: a comment naming the production line(s) it guards,
and what reverting that line would do. Without the fix, the test must fail.

| Test                                     | Production change guarded                       | Mutation (revert → ?)                                 |
|------------------------------------------|------------------------------------------------|-------------------------------------------------------|
| test_escape_payload_is_contained         | snippet.execute Seatbelt confinement            | use sandbox.run_sandboxed → write succeeds            |
| test_ast_check_finds_eval_in_subdirectory| sandbox.ast_check rglob (was glob)              | revert to glob → no problem reported for subdir eval  |
| test_ast_check_walk_removed_causes_miss  | sandbox.ast_check uses has_dangerous_calls      | remove import → subdir eval not caught by shared walk |
| test_static_issues_calls_has_dangerous   | static_issues calls has_dangerous_calls         | remove call → "calls eval()" missing from issues      |
| test_has_dangerous_calls_bare_only       | has_dangerous_calls matches Name only           | match Attribute → re.compile flagged                  |
| test_shipped_packages_pass_ast_check     | has_dangerous_calls ignores re.compile etc.     | match Attribute → shipped packages fail               |
| test_isprime_not_verified                | check_claim returns "false" not "verified"      | always return "verified" → assertion fails            |
| test_crashing_check_is_error             | check_claim returns "error" on crash            | return "verified" on crash → assertion fails          |
| test_check_claim_true_is_verified        | check_claim returns "verified" for True         | return "false" always → assertion fails               |
| test_check_claim_nonbool_truthy_is_error | check_claim returns "error" for 42              | return "false" → assertion fails                      |
| test_check_claim_timeout_is_error        | check_claim returns "error" on timeout          | return "verified" → assertion fails                   |
| test_steering_in_create_api              | create_ops.API mentions check_claim             | remove steering text → assertion fails                |
| test_steering_in_fast_api                | fast.py uses same API with steering text        | remove steering text → assertion fails                |
| test_check_claim_verdicts_pure_python    | check_claim strict `is True` check              | use truthy check → 42 returns "verified"              |
| test_check_claim_sealed_verdicts_pure_py | check_claim_sealed strict `is True` check       | use truthy check → 42 returns "verified"              |
| test_check_claim_sealed_true_verified    | check_claim_sealed returns "verified" for True  | return "error" always → assertion fails               |
| test_check_claim_sealed_error_on_crash   | check_claim_sealed returns "error" on crash     | return "verified" on crash → assertion fails          |
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import sys
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

from refactory_dsh import sandbox, snippet

needs_seatbelt = pytest.mark.skipif(
    sys.platform != "darwin" or not snippet.available()[0],
    reason="the Seatbelt sandbox is macOS's" if sys.platform != "darwin"
    else f"no code-node sandbox here: {snippet.available()[1]}")


# ── confinement (through public API) ────────────────────────────────────


@needs_seatbelt
def test_escape_payload_is_contained(tmp_path):
    """H2's escape: model-written code tries to write outside the workdir.
    Through the public execute() (Seatbelt confinement + V18), it fails.

    Mutation: use sandbox.run_sandboxed (no confinement) → write succeeds."""
    escape_target = tmp_path / "escape.txt"
    code = textwrap.dedent("""\
        def main(inp):
            return True
    """)
    result = snippet.check_claim(code, {"files": {}, "facts": {}})
    assert result == "verified"

    escape_code = (f"def main(inp):\n"
                   f"    open({str(escape_target)!r}, 'w').write('escaped')\n"
                   f"    return True\n")
    result = snippet.check_claim(escape_code, {"files": {}, "facts": {}})
    assert result == "error", "code using open() must be refused by V18"
    assert not escape_target.exists(), "the escape payload wrote outside the sandbox"


# ── ast_check subdirectory scan ──────────────────────────────────────────


def test_ast_check_finds_eval_in_subdirectory(tmp_path):
    """ast_check scans subdirectories (rglob, not glob). An eval() in a subdir is caught.

    Mutation: revert rglob to glob → the eval in utils/helper.py is not reported."""
    project = tmp_path / "proj"
    project.mkdir()
    pkg = project / ".factory" / "packages" / "bad_pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(textwrap.dedent("""\
        from refactory_dsh.workflow.package import Package
        PACKAGE = Package(name="bad_pkg", modes=[])
    """))
    sub = pkg / "utils"
    sub.mkdir()
    (sub / "__init__.py").write_text("")
    (sub / "helper.py").write_text("x = eval('1+1')\n")

    problems = sandbox.ast_check("bad_pkg", project=project)
    eval_problems = [p for p in problems if "eval" in p]
    assert eval_problems, f"ast_check missed eval in subdirectory; got: {problems}"
    assert any("utils/helper.py" in p or "utils\\helper.py" in p for p in eval_problems)


def test_ast_check_walk_removed_causes_miss(tmp_path):
    """When has_dangerous_calls is removed from ast_check, a bare eval in a subdir
    is missed by the __import__ check alone.

    Mutation: remove has_dangerous_calls from ast_check → this test fails."""
    project = tmp_path / "proj"
    project.mkdir()
    pkg = project / ".factory" / "packages" / "walk_pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(textwrap.dedent("""\
        from refactory_dsh.workflow.package import Package
        PACKAGE = Package(name="walk_pkg", modes=[])
    """))
    sub = pkg / "inner"
    sub.mkdir()
    (sub / "__init__.py").write_text("")
    (sub / "sneaky.py").write_text("result = eval('2+2')\n")

    problems = sandbox.ast_check("walk_pkg", project=project)
    assert any("eval" in p for p in problems), (
        f"shared walk missed bare eval in subdirectory; got: {problems}")


# ── shared walk ──────────────────────────────────────────────────────────


def test_static_issues_calls_has_dangerous_calls():
    """static_issues calls has_dangerous_calls, so removing it loses detection.

    Mutation: remove has_dangerous_calls call from static_issues → "calls eval()"
    is missing from issues (the FORBIDDEN_NAMES check still catches "uses 'eval'",
    but the call-specific message disappears)."""
    code = "def main(inp):\n    return eval('1+1')\n"
    issues = snippet.static_issues(code)
    call_issues = [i for i in issues if "calls eval()" in i]
    assert call_issues, f"static_issues did not call has_dangerous_calls; got: {issues}"


def test_has_dangerous_calls_bare_only():
    """has_dangerous_calls matches bare Name calls only, not attribute calls.

    Mutation: match Attribute calls → re.compile is falsely flagged."""
    bare = ast.parse("x = eval('1+1')\ny = compile('pass', '', 'exec')\n")
    issues = snippet.has_dangerous_calls(bare)
    assert len(issues) == 2
    assert any("eval" in i for i in issues)
    assert any("compile" in i for i in issues)

    attr = ast.parse("import re\np = re.compile(r'\\d+')\n")
    issues = snippet.has_dangerous_calls(attr)
    assert issues == [], f"re.compile must not be flagged; got: {issues}"

    builtins_call = ast.parse("builtins.eval('1+1')\n")
    issues = snippet.has_dangerous_calls(builtins_call)
    assert len(issues) == 1 and "builtins.eval" in issues[0]


def test_shipped_packages_pass_ast_check():
    """Every package in refactory_packages/ passes ast_check with zero findings
    about dangerous calls. This catches false positives from re.compile, model.eval(), etc.

    Mutation: match Attribute calls in has_dangerous_calls → shipped packages fail."""
    pkgs_dir = Path(__file__).resolve().parent.parent / "refactory_packages"
    if not pkgs_dir.is_dir():
        pytest.skip("refactory_packages not found")
    for name in sorted(os.listdir(pkgs_dir)):
        if name.startswith("_") or not (pkgs_dir / name).is_dir():
            continue
        if not (pkgs_dir / name / "__init__.py").exists():
            continue
        problems = sandbox.ast_check(name)
        dangerous = [p for p in problems if "eval()" in p or "exec()" in p or "compile()" in p]
        assert not dangerous, f"shipped package {name!r} has false positives: {dangerous}"


# ── true verification (check_claim) ─────────────────────────────────────


@needs_seatbelt
def test_isprime_not_verified():
    """isprime(1999997) is false (1999997 = 19 × 105263). check_claim must return
    "false", not "verified".

    Mutation: always return "verified" → assertion fails."""
    code = textwrap.dedent("""\
        def main(inp):
            n = inp['facts']['n']
            if n < 2:
                return False
            for i in range(2, int(n**0.5) + 1):
                if n % i == 0:
                    return False
            return True
    """)
    result = snippet.check_claim(code, {"files": {}, "facts": {"n": 1999997}})
    assert result == "false", f"1999997 is composite (19 × 105263), got {result!r}"


@needs_seatbelt
def test_crashing_check_is_error():
    """A check that crashes returns "error", never "verified" or "holds".

    Mutation: return "verified" on exception → assertion fails."""
    code = "def main(inp):\n    raise RuntimeError('boom')\n"
    result = snippet.check_claim(code, {"files": {}, "facts": {}})
    assert result == "error"


@needs_seatbelt
def test_check_claim_true_is_verified():
    """A check that returns True is "verified".

    Mutation: return "false" always → assertion fails."""
    code = "def main(inp):\n    return True\n"
    result = snippet.check_claim(code, {"files": {}, "facts": {}})
    assert result == "verified"


@needs_seatbelt
def test_check_claim_false_is_false():
    """A check that returns False is "false"."""
    code = "def main(inp):\n    return False\n"
    result = snippet.check_claim(code, {"files": {}, "facts": {}})
    assert result == "false"


@needs_seatbelt
def test_check_claim_nonbool_truthy_is_error():
    """A check that returns a truthy non-bool (42, 'True', 1, None) is "error".
    A broken check must never read as a counterexample.

    Mutation: return "false" for non-bool → assertion fails."""
    for value, label in [("42", "int"), ("'True'", "str"), ("1", "one"), ("None", "None")]:
        code = f"def main(inp):\n    return {value}\n"
        result = snippet.check_claim(code, {"files": {}, "facts": {}})
        assert result == "error", f"non-bool {label} ({value}) must be 'error', got {result!r}"


@needs_seatbelt
def test_check_claim_timeout_is_error():
    """Code that hangs past its timeout returns "error".

    Mutation: not catching SnippetTimeout → unhandled exception."""
    code = "def main(inp):\n    while True:\n        pass\n"
    result = snippet.check_claim(code, {"files": {}, "facts": {}}, timeout_s=2)
    assert result == "error"


@needs_seatbelt
def test_check_claim_static_refusal_is_error():
    """Code that fails the static check (e.g. uses exec) returns "error"."""
    code = "def main(inp):\n    return exec('True')\n"
    result = snippet.check_claim(code, {"files": {}, "facts": {}})
    assert result == "error"


# ── steering ─────────────────────────────────────────────────────────────


def test_steering_in_create_api():
    """The create-mode API text steers to check_claim and away from run_sandboxed.

    Mutation: remove steering text from create_ops.API → assertion fails."""
    from refactory_dsh.create_ops import API
    assert "check_claim" in API, "API must mention check_claim"
    assert "check_claim_sealed" in API, "API must mention check_claim_sealed"
    assert "Never" in API and "run_sandboxed" in API, (
        "API must steer away from run_sandboxed")


def test_steering_in_fast_api():
    """The fast-mode emit prompt points at the same API with the steering text.
    Verifies (1) fast.py templates {{api}}, whose fact points at `api.md`, and its emit
    reads that file, (2) prepare() writes the API constant there (chain: prepare →
    prepare_create → prepare_package), and (3) the API contains C12 steering.

    Mutation: prepare() writes "" instead of API → assertion fails."""
    from refactory_dsh import fast
    from refactory_dsh import create_ops
    from refactory_dsh.create_ops import API, API_FACT, API_FILE
    source = Path(fast.__file__).read_text()
    assert "{{api}}" in source, "fast.py must template the API text"
    assert f"`{API_FILE}`" in API_FACT
    assert API_FILE in fast.CreateFastMode().build().nodes["emit"].reads
    prepare_source = inspect.getsource(create_ops.prepare)
    assert "ctx.write_text(API_FILE, API)" in prepare_source and '"api": API_FACT' in prepare_source
    assert "check_claim" in API, "the API value rendered into fast templates must steer to check_claim"
    assert "Never" in API and "run_sandboxed" in API, (
        "the rendered fast prompt must steer away from run_sandboxed")


# ── non-Seatbelt verdict checks (run on any platform) ───────────────────


def test_check_claim_verdicts_pure_python():
    """The `is True` / `is False` identity check in check_claim works on any platform.
    This test does NOT need the Seatbelt sandbox — it patches execute() to return
    controlled values and verifies the verdict logic.

    Mutation: use truthy check instead of `is True` → 42 returns "verified"."""
    with patch.object(snippet, "execute", return_value=True):
        assert snippet.check_claim("x", {}) == "verified"
    with patch.object(snippet, "execute", return_value=False):
        assert snippet.check_claim("x", {}) == "false"
    with patch.object(snippet, "execute", return_value=42):
        assert snippet.check_claim("x", {}) == "error", "truthy int must be error, not verified"
    with patch.object(snippet, "execute", return_value=1):
        assert snippet.check_claim("x", {}) == "error", "1 is truthy but not True"
    with patch.object(snippet, "execute", return_value="True"):
        assert snippet.check_claim("x", {}) == "error", "string 'True' is not bool True"
    with patch.object(snippet, "execute", return_value=None):
        assert snippet.check_claim("x", {}) == "error", "None is not False"
    with patch.object(snippet, "execute", side_effect=snippet.SnippetError("boom")):
        assert snippet.check_claim("x", {}) == "error"


# ── check_claim_sealed ──────────────────────────────────────────────────

_TOOL_ENV_TASK_REF = "item_files_ops:ToolEnvTask"


def _sealed_pass(tmp_path: Path) -> Path:
    """A fake item pass whose Task declares a tool environment (the test interpreter)."""
    pass_dir = tmp_path / "run" / "passes" / "data" / "item_1"
    pass_dir.mkdir(parents=True)
    (pass_dir / ".refactory").mkdir()
    (pass_dir / ".refactory" / "pass.json").write_text(
        json.dumps({"task": _TOOL_ENV_TASK_REF}))
    (pass_dir / ".refactory" / "workspaces").mkdir()
    return pass_dir


@needs_seatbelt
def test_check_claim_sealed_true_verified(tmp_path):
    """check_claim_sealed returns 'verified' when the sealed code returns True.

    Mutation: return 'error' always → assertion fails."""
    pass_dir = _sealed_pass(tmp_path)
    code = "def main(inp):\n    return True\n"
    result = snippet.check_claim_sealed(code, {"files": {}, "facts": {}},
                                         workdir=pass_dir, node_id="check")
    assert result == "verified"


def test_check_claim_sealed_verdicts_pure_python():
    """Non-Seatbelt test for check_claim_sealed's strict `is True` identity check.

    Mutation: use truthy check instead of `is True` → 42 returns "verified"."""
    with patch.object(snippet, "sealed_execute", return_value=True):
        assert snippet.check_claim_sealed("x", {}, workdir=Path("/fake")) == "verified"
    with patch.object(snippet, "sealed_execute", return_value=False):
        assert snippet.check_claim_sealed("x", {}, workdir=Path("/fake")) == "false"
    with patch.object(snippet, "sealed_execute", return_value=42):
        assert snippet.check_claim_sealed("x", {}, workdir=Path("/fake")) == "error", "truthy int must be error"
    with patch.object(snippet, "sealed_execute", return_value=1):
        assert snippet.check_claim_sealed("x", {}, workdir=Path("/fake")) == "error", "1 is truthy but not True"
    with patch.object(snippet, "sealed_execute", return_value="True"):
        assert snippet.check_claim_sealed("x", {}, workdir=Path("/fake")) == "error", "string 'True' is not bool"
    with patch.object(snippet, "sealed_execute", return_value=None):
        assert snippet.check_claim_sealed("x", {}, workdir=Path("/fake")) == "error", "None is not False"
    with patch.object(snippet, "sealed_execute", side_effect=snippet.SnippetError("boom")):
        assert snippet.check_claim_sealed("x", {}, workdir=Path("/fake")) == "error"


@needs_seatbelt
def test_check_claim_sealed_error_on_crash(tmp_path):
    """check_claim_sealed returns 'error' when the sealed code crashes.

    Mutation: return 'verified' on crash → assertion fails."""
    pass_dir = _sealed_pass(tmp_path)
    code = "def main(inp):\n    raise RuntimeError('boom')\n"
    result = snippet.check_claim_sealed(code, {"files": {}, "facts": {}},
                                         workdir=pass_dir, node_id="check")
    assert result == "error"
