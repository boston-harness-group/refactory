"""The operations `fix` calls: reproduce before any model call, judge the fix, report.
Borrowed from remote-factory's contributed workflows (`swebench`, `legacybench`): a
deterministic study of the repository first, the minimal fix that leaves tests alone,
and a bounded reloop with the test output. Not borrowed: their gates grep the
builder's account and `auto_merge` copies the fix into the real checkout; here
`outcomes` decides, the diff is checked file by file, and the fix comes back as a patch.
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any

from refactory_dsh import outcomes, repo_change, worktree
from refactory_dsh.nn import Verdict
from refactory_dsh.outcomes import run_tests

FEEDBACK = "feedback.txt"
#: pytest without its cache, so a run leaves nothing in its copy but the fix.
QUIET = ["-p", "no:cacheprovider"]
ENV = {"PYTHONDONTWRITEBYTECODE": "1"}
#: Files that decide how tests run, wherever they are: changing one can make a test pass
#: without fixing anything (a conftest.py that monkeypatches the code under test).
CONFIG = frozenset({"conftest.py", "pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml",
                    "noxfile.py", ".coveragerc", "sitecustomize.py", "usercustomize.py"})
TEST_DIRS = frozenset({"test", "tests", "testing"})


def protected(path: str, *, claim_target: str = "") -> bool:
    """A test file, a file under a test folder, a file that configures how tests run, or a
    source ``__init__.py`` (unless the claim's target names it)."""
    name = PurePosixPath(path)
    if name.name in CONFIG or name.name.startswith("test_") or name.name.endswith("_test.py"):
        return True
    if any(part in TEST_DIRS for part in name.parts[:-1]):
        return True
    if name.name == "__init__.py" and str(name) not in claim_target:
        return True
    return False


def prepare(ctx: Any) -> dict[str, Any]:
    """Refuse an empty target, work in the run's copy, and run the test there before any
    change: the claim ("this test fails") is checked, and kept, before a model is called."""
    task = dict(getattr(ctx, "task", {}) or {})
    target = str(task.get("target") or ctx.knob("target", "") or "").strip()
    from refactory_dsh import run_inputs
    check_target = run_inputs.original(ctx.workdir, run_inputs.TARGET) or target
    folder = Path(check_target).expanduser() if check_target else None
    if folder is None or not folder.is_dir() or not any(
            path.is_file() for path in folder.rglob("*") if ".git" not in path.parts):
        raise ValueError(f"fix needs a repository with code in it; target {check_target!r} is missing or empty")
    test = str(ctx.knob("test", "") or "").strip()
    if not test:
        raise ValueError("fix needs the failing test (the `test` knob), e.g. tests/test_calc.py::test_add")
    located = repo_change.locate(ctx, "fix_repro", {**task, "target": check_target})
    copy = Path(worktree.recorded(ctx.workdir).path)
    files = sorted(str(p.relative_to(copy)) for p in copy.rglob("*") if p.is_file() and ".git" not in p.parts)
    ctx.write_text("study.md", "# The repository's files\n\n" + "\n".join(f"- {f}" for f in files) + "\n")
    original_target = Path(check_target).expanduser()
    claim_cwd = original_target if original_target.is_dir() else copy
    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, outcomes.claim_from_tests(
        run_tests([*QUIET, test], cwd=claim_cwd, env=ENV, judge=[test])))
    if before.crashed:
        raise ValueError(f"the test crashes on today's code, so it shows nothing to fix: {before.detail}")
    said = before.output[-4000:]
    ctx.write_text(FEEDBACK, said + "\n")
    return {"name": "fix_repro", "test": test, "suite": str(ctx.knob("suite", "tests")),
            "feedback": said, "claim_holds": before.holds, **located}


def reproduced(ctx: Any) -> str:
    """On to the model only when the test failed by its assertion before any change."""
    return "proceed" if ctx.facts.get("claim_holds") else "honest"


def honest(ctx: Any) -> dict[str, Any]:
    """The test passes on the code as it is: report "not reproducible", change nothing."""
    before = outcomes.read_claim(ctx.workdir, outcomes.BEFORE)
    verdict = outcomes.not_reproducible(ctx.workdir, before)
    ctx.write_json("result.json", {"test": ctx.facts["test"], **verdict,
                                   "said": "the test does not fail on today's code: nothing to fix"})
    return {"claim_verdict": verdict["verdict"]}


def judge(ctx: Any) -> Any:
    """Proceed only when the change touches source files alone and the test and the
    suite pass, nothing crashed. The test's run after the change is kept as the claim's
    after-run (`result/claim-after.json`, `result/claim.json`)."""
    refused = repo_change.refused(ctx)
    if refused:
        return _again(ctx, f"emit.txt could not be applied ({refused}); before that: "
                           f"{ctx.facts.get('feedback')}")
    found = worktree.recorded(ctx.workdir)
    test, suite = str(ctx.facts["test"]), str(ctx.facts["suite"])
    changes = [line.split("\t") for line in worktree.git(
        Path(found.path), "diff", "--name-status", "--no-renames", found.base, "HEAD").splitlines() if line]
    refused_paths = [path for status, path in changes
                     if status.startswith("D") or protected(path, claim_target=test)
                     or not path.endswith(".py")]
    if refused_paths or not changes:
        return _again(ctx, "only source files may change (no test, conftest.py, pytest "
                           f"configuration or deletion); this attempt changed {refused_paths or 'nothing'}")
    target = run_tests([*QUIET, test], cwd=found.path, env=ENV, judge=[test])
    rest = run_tests([*QUIET, suite], cwd=found.path, env=ENV)
    after = outcomes.record_claim(ctx.workdir, outcomes.AFTER, outcomes.claim_from_tests(target))
    ctx.write_json("verdict.json", {"test": target.summary, "suite": rest.summary})
    ctx.set_fact("verdict", f"{test}: {target.summary}; {suite}: {rest.summary}")
    if target.all_passed and rest.all_passed and not after.holds:
        ctx.set_fact("claim_verdict", outcomes.RESOLVED)
        return "proceed"
    return _again(ctx, f"not fixed yet. {test}: {target.summary}. {suite}: {rest.summary}\n"
                       f"{(target.tail + rest.tail)[-4000:]}")


def _again(ctx: Any, feedback: str) -> Verdict:
    """Another attempt with what went wrong, until this gate's visits (`ctx.attempt`, from
    1) reach the `attempts` knob; then an error."""
    if ctx.attempt >= int(ctx.knob("attempts", 3)):
        raise ValueError(f"not fixed after {ctx.attempt} attempt(s): {feedback[:2000]}")
    ctx.write_text(FEEDBACK, feedback + "\n")
    ctx.set_fact("feedback", feedback)
    return Verdict("reloop", feedback[:2000])


def report(ctx: Any) -> dict[str, Any]:
    """The fix as `result/changes.patch` and `result/files/`, and what the tests said."""
    payload = repo_change.report(ctx, "result.json", {
        "test": ctx.facts["test"], "verdict": ctx.facts.get("verdict"),
        "claim": ctx.facts.get("claim_verdict")})
    return {"result": json.dumps(payload, default=str)}
