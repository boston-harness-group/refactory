"""The operations `write_test` calls: check a given fix first, judge the test, report.
Borrowed from remote-factory's contributed workflows (`swebench`, `featurebench`): a
deterministic study of the repository before the model works, "do not guess, read the
source", and the last run's output fed back on a reloop. Not borrowed: their gates grep
pytest output and trust the builder's account; this one reads `outcomes` and the test's
own code.

What ties the test to the bug, not just to some failure (`assert 1 == 2` fails too):
- every assertion in a judged test is about a value the repository's code produced (the
  test imports it; `tied_tests` follows the names it assigns), and only those tests are
  judged;
- no float is compared with `==` (`0.1 + 0.2 == 0.3` fails on correct code);
- with a fix patch, the test must also pass once the fix is applied: the only check that
  it fails *because of this bug*. Without one, the run says so (`reproduced`, not
  `resolved`), and the README's limits say what that leaves unchecked.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
from pathlib import Path, PurePosixPath
from typing import Any

from refactory_dsh import outcomes, repo_change, worktree
from refactory_dsh.nn import Verdict
from refactory_dsh.outcomes import run_tests

FEEDBACK = "feedback.txt"
QUIET = ["-p", "no:cacheprovider"]
ENV = {"PYTHONDONTWRITEBYTECODE": "1"}
CONFIG = frozenset({"conftest.py", "pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml"})


def prepare(ctx: Any) -> dict[str, Any]:
    """Refuse empty input; with a fix patch, check before any model call that the bug's
    code is there (the patch applies) and not already fixed (it applies in reverse)."""
    task = dict(getattr(ctx, "task", {}) or {})
    target = str(task.get("target") or ctx.knob("target", "") or "").strip()
    from refactory_dsh import run_inputs
    check_target = run_inputs.original(ctx.workdir, run_inputs.TARGET) or target
    folder = Path(check_target).expanduser() if check_target else None
    if folder is None or not folder.is_dir() or not any(
            path.is_file() for path in folder.rglob("*") if ".git" not in path.parts):
        raise ValueError(f"write_test needs a repository with code in it; target {check_target!r} "
                         "is missing or empty")
    bug = str(ctx.knob("bug", "") or "").strip()
    if not bug:
        raise ValueError("write_test needs the bug to reproduce (the `bug` knob)")
    test_file = str(ctx.knob("test_file", "tests/test_repro.py")).strip()
    name = PurePosixPath(test_file).name
    if not (name.startswith("test_") and name.endswith(".py")) or name in CONFIG:
        raise ValueError(f"test_file {test_file!r} must be a new test_*.py file")
    located = repo_change.locate(ctx, "repro_test", {**task, "target": check_target})
    copy = Path(worktree.recorded(ctx.workdir).path)
    files = sorted(str(p.relative_to(copy)) for p in copy.rglob("*") if p.is_file() and ".git" not in p.parts)
    ctx.write_text("study.md", "# The repository's files\n\n" + "\n".join(f"- {f}" for f in files) + "\n")
    ctx.write_text(FEEDBACK, "(no test has run yet)\n")
    holds = True
    patch = str(ctx.knob("fix_patch", "") or "").strip()
    ctx.write_text("fix.patch", Path(patch).expanduser().read_text() if patch else "")
    if patch:
        forward, backward = (_applies(copy, ctx.workdir / "fix.patch", reverse) for reverse in (False, True))
        if not forward and not backward:
            raise ValueError(f"the fix patch {patch!r} does not apply to the repository")
        holds = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, outcomes.ClaimRun(
            holds=forward, detail="the fix patch applies: the code it fixes is there" if forward
            else "the fix patch is already applied: the bug is not in this code",
            output=f"git apply --check: {forward}; git apply --check --reverse: {backward}")).holds
    return {"name": "repro_test", "bug": bug, "test_file": test_file, "claim_holds": holds,
            "feedback": "(no test has run yet)", **located}


def _applies(repo: Path, patch: Path, reverse: bool) -> bool:
    try:
        worktree.git(repo, "apply", "--check", *(["--reverse"] if reverse else []), str(patch))
        return True
    except ValueError:
        return False


def reproduced(ctx: Any) -> str:
    return "proceed" if ctx.facts.get("claim_holds") else "honest"


def honest(ctx: Any) -> dict[str, Any]:
    """The bug is not in this code: report "not reproducible", change nothing."""
    verdict = outcomes.not_reproducible(ctx.workdir, outcomes.read_claim(ctx.workdir, outcomes.BEFORE))
    ctx.write_json("result.json", {"bug": ctx.facts["bug"], **verdict})
    return {"claim_verdict": verdict["verdict"]}


def judge(ctx: Any) -> Any:
    """Proceed only when the new test file is the only change, its judged tests assert on
    the repository's code and fail by assertion now, and pass with the fix when given."""
    refused = repo_change.refused(ctx)
    if refused:
        return _again(ctx, f"emit.txt could not be applied ({refused}); before that: "
                           f"{ctx.facts.get('feedback')}")
    found = worktree.recorded(ctx.workdir)
    copy, test_file = Path(found.path), str(ctx.facts["test_file"])
    changes = worktree.git(copy, "diff", "--name-status", "--no-renames", found.base, "HEAD").splitlines()
    if changes != [f"A\t{test_file}"]:
        return _again(ctx, f"only the new file {test_file} may change; this attempt changed {changes or 'nothing'}")
    try:
        tied, floats = tied_tests(ast.parse((copy / test_file).read_text()), copy)
    except SyntaxError as exc:
        return _again(ctx, f"{test_file} is not valid Python: {exc}")
    if floats:
        return _again(ctx, "floats compared with == (" + "; ".join(floats) + "): use pytest.approx, "
                           "or decimal.Decimal for money and other decimal amounts")
    if not tied:
        return _again(ctx, "no test asserts only on values the repository's code produced; a "
                           "failure that does not come from the code reproduces nothing")
    judged = [f"{test_file}::{name}" for name in tied]
    now = run_tests([*QUIET, test_file], cwd=copy, env=ENV, judge=judged)
    ctx.write_json("verdict.json", {"judged": judged, "today": now.summary})
    ctx.set_fact("verdict", now.summary)
    if now.crashed:
        return _again(ctx, f"the test crashed, which reproduces nothing: {now.summary}")
    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, outcomes.claim_from_tests(now))
    if not before.holds:
        if ctx.attempt >= int(ctx.knob("attempts", 2)):
            return "honest"
        return _again(ctx, f"the test does not fail on today's code: {now.summary}")
    if not ctx.read_text("fix.patch").strip():
        ctx.set_fact("claim_verdict", "reproduced")
        return "proceed"
    fixed = Path(ctx.workdir) / "fixed-copy"
    shutil.rmtree(fixed, ignore_errors=True)
    shutil.copytree(copy, fixed, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    # A plain folder, not a repository: git must not find the run's enclosing one.
    worktree.git(fixed, "apply", str(Path(ctx.workdir) / "fix.patch"),
                 env={**os.environ, "GIT_CEILING_DIRECTORIES": str(fixed.parent)})
    then = run_tests([*QUIET, test_file], cwd=fixed, env=ENV, judge=judged)
    after = outcomes.record_claim(ctx.workdir, outcomes.AFTER, outcomes.claim_from_tests(then))
    ctx.write_json("verdict.json", {"judged": judged, "today": now.summary, "fixed": then.summary})
    if then.all_passed and not after.holds:
        ctx.set_fact("claim_verdict", outcomes.RESOLVED)
        return "proceed"
    return _again(ctx, f"the test does not pass once the fix is applied, so it does not test this "
                       f"bug: {then.summary}")


def tied_tests(tree: ast.Module, copy: Path) -> tuple[list[str], list[str]]:
    """The test functions whose every assertion (or `pytest.raises` body) uses a value the
    repository's code produced, and every `==` that has a float literal on one side."""
    code = {alias.asname or alias.name.split(".")[0] for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom)) and _from_repo(node, copy)
            for alias in node.names}
    floats = [f"line {node.lineno}" for node in ast.walk(tree) if isinstance(node, ast.Compare)
              and any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops)
              and any(isinstance(side, ast.Constant) and isinstance(side.value, float)
                      for side in (node.left, *node.comparators))]
    tests = [node for node in ast.walk(tree)
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test")]
    tied = []
    for test in tests:
        tainted, grew = set(code), True
        while grew:  # names assigned from the code's values carry them
            before = len(tainted)
            for node in ast.walk(test):
                if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and node.value is not None \
                        and _uses(node.value, tainted):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    tainted |= {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
            grew = len(tainted) > before
        checks = [node.test for node in ast.walk(test) if isinstance(node, ast.Assert)]
        raises = [item for node in ast.walk(test) if isinstance(node, ast.With) for item in node.items
                  if "raises" in ast.unparse(item.context_expr) and _uses(node, tainted)]
        if (checks or raises) and all(_uses(check, tainted) for check in checks):
            tied.append(test.name)
    return tied, floats


def _from_repo(node: ast.Import | ast.ImportFrom, copy: Path) -> bool:
    """An import of a module that is the repository's own source, not a test or a library."""
    if isinstance(node, ast.ImportFrom) and node.level:
        return True
    modules = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
    for module in filter(None, modules):
        parts = Path(*module.split("."))
        for base in (copy, copy / "src"):
            for found in (base / f"{parts}.py", base / parts / "__init__.py"):
                if found.is_file() and not found.name.startswith("test_") and "tests" not in found.parts:
                    return True
    return False


def _uses(node: ast.AST, names: set[str]) -> bool:
    return any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(node))


def _again(ctx: Any, feedback: str) -> Verdict:
    """Another attempt with what went wrong, until this gate's visits (`ctx.attempt`, from
    1) reach the `attempts` knob; then an error."""
    if ctx.attempt >= int(ctx.knob("attempts", 2)):
        raise ValueError(f"no reproducing test after {ctx.attempt} attempt(s): {feedback}")
    ctx.write_text(FEEDBACK, feedback + "\n")
    ctx.set_fact("feedback", feedback)
    return Verdict("reloop", feedback)


def report(ctx: Any) -> dict[str, Any]:
    """The test as `result/changes.patch` and `result/files/`, and how it ran."""
    payload = repo_change.report(ctx, "result.json", {
        "test_file": ctx.facts["test_file"], "verdict": ctx.facts.get("verdict"),
        "claim": ctx.facts.get("claim_verdict")})
    return {"result": json.dumps(payload, default=str)}
