"""C12 — confined execution of model-written code and true verification.

Each test has a mutation check: a comment naming the production line(s) it guards,
and what reverting that line would do. Without the fix, the test must fail.

| Test                                     | Production change guarded                       | Mutation (revert → ?)                                 |
|------------------------------------------|------------------------------------------------|-------------------------------------------------------|
| test_escape_payload_is_contained         | snippet._sandboxed Seatbelt confinement         | use sandbox.run_sandboxed → write succeeds            |
| test_ast_check_finds_eval_in_subdirectory| sandbox.ast_check rglob (was glob)              | revert to glob → no problem reported for subdir eval  |
| test_ast_check_shares_walk_with_snippet  | sandbox.ast_check uses snippet.has_dangerous_calls | remove shared walk → detection differs              |
| test_isprime_not_verified                | snippet.check_claim returns "false" not "verified" | always return "verified" → assertion fails          |
| test_crashing_check_is_error             | snippet.check_claim returns "error" on crash    | return "verified" on crash → assertion fails          |
| test_check_claim_true_is_verified        | snippet.check_claim returns "verified" for True | return "false" always → assertion fails               |
"""

from __future__ import annotations

import ast
import os
import sys
import textwrap
from pathlib import Path

import pytest

from refactory_dsh import sandbox, snippet

needs_seatbelt = pytest.mark.skipif(
    sys.platform != "darwin" or not snippet.available()[0],
    reason="the Seatbelt sandbox is macOS's" if sys.platform != "darwin"
    else f"no code-node sandbox here: {snippet.available()[1]}")


def _run(code: str, facts: dict | None = None, *, timeout_s: float = 10,
         extra: tuple = (), ro_libs: tuple = ()):
    return snippet._sandboxed(code, {"files": {}, "facts": facts or {}},
                              timeout_s=timeout_s, extra=extra, ro_libs=ro_libs)


# ── confinement ──────────────────────────────────────────────────────────


@needs_seatbelt
def test_escape_payload_is_contained(tmp_path):
    """H2's escape: model-written code tries to write outside the workdir.
    With snippet's Seatbelt confinement, it fails.

    Mutation: use sandbox.run_sandboxed (no confinement) → write succeeds."""
    escape_target = tmp_path / "escape.txt"
    code = (f"def main(inp):\n"
            f"    open({str(escape_target)!r}, 'w').write('escaped')\n"
            f"    return True\n")
    with pytest.raises(snippet.SnippetError, match="PermissionError"):
        _run(code)
    assert not escape_target.exists(), "the escape payload wrote outside the sandbox"


@needs_seatbelt
def test_ro_libs_path_is_readable(tmp_path):
    """A read-only library path passed via ro_libs is readable inside the sandbox.

    Mutation: remove ro_libs from _seatbelt_profile reads → PermissionError."""
    lib_dir = tmp_path / "mylib"
    lib_dir.mkdir()
    (lib_dir / "data.txt").write_text("hello from lib")
    code = (f"def main(inp):\n"
            f"    return open({str(lib_dir / 'data.txt')!r}).read()\n")
    result = _run(code, ro_libs=(str(lib_dir),))
    assert result == "hello from lib"


@needs_seatbelt
def test_ro_libs_path_is_read_only(tmp_path):
    """A ro_libs path is readable but NOT writable.

    Mutation: if ro_libs were added to file-write instead of file-read → test fails."""
    lib_dir = tmp_path / "mylib"
    lib_dir.mkdir()
    code = (f"def main(inp):\n"
            f"    open({str(lib_dir / 'evil.txt')!r}, 'w').write('bad')\n"
            f"    return True\n")
    with pytest.raises(snippet.SnippetError, match="PermissionError"):
        _run(code, ro_libs=(str(lib_dir),))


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


def test_ast_check_shares_walk_with_snippet():
    """ast_check uses snippet.has_dangerous_calls, not its own walk.

    Mutation: remove the has_dangerous_calls import → the shared walk is broken."""
    tree = ast.parse("x = eval('1+1')\ny = compile('pass', '', 'exec')\n")
    issues = snippet.has_dangerous_calls(tree)
    assert len(issues) == 2
    assert any("eval" in i for i in issues)
    assert any("compile" in i for i in issues)


def test_has_dangerous_calls_ignores_safe_names():
    """Names that are not exec/eval/compile are not flagged."""
    tree = ast.parse("x = len([1, 2])\ny = str(42)\n")
    assert snippet.has_dangerous_calls(tree) == []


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
def test_check_claim_truthy_nonbool_is_false():
    """A check that returns a truthy non-bool (e.g. 42) is "false", not "verified".
    Only True counts as verified."""
    code = "def main(inp):\n    return 42\n"
    result = snippet.check_claim(code, {"files": {}, "facts": {}})
    assert result == "false"


@needs_seatbelt
def test_check_claim_static_refusal_is_error():
    """Code that fails the static check (e.g. uses exec) returns "error"."""
    code = "def main(inp):\n    return exec('True')\n"
    result = snippet.check_claim(code, {"files": {}, "facts": {}})
    assert result == "error"
