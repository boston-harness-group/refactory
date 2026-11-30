"""The operations `fix` calls: reproduce, judge the fix, report it.
Borrowed from remote-factory's contributed workflows (`swebench`, `legacybench`): a
deterministic study of the repository first, the minimal fix that leaves tests alone,
and a bounded reloop with the test output. Not borrowed: their gates grep the
builder's account and `auto_merge` copies the fix into the real checkout; here
`outcomes` decides and the fix comes back as a patch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from refactory_dsh import repo_change, worktree
from refactory_dsh.nn import Verdict
from refactory_dsh.outcomes import run_tests

FEEDBACK = "feedback.txt"
#: pytest without its cache, so a run leaves nothing in its copy but the fix.
QUIET = ["-p", "no:cacheprovider"]
ENV = {"PYTHONDONTWRITEBYTECODE": "1"}


def prepare(ctx: Any) -> dict[str, Any]:
    """Refuse an empty target, work in the run's copy, and reproduce the failure there."""
    task = dict(getattr(ctx, "task", {}) or {})
    target = str(task.get("target") or ctx.knob("target", "") or "").strip()
    folder = Path(target).expanduser() if target else None
    if folder is None or not folder.is_dir() or not any(
            path.is_file() for path in folder.rglob("*") if ".git" not in path.parts):
        raise ValueError(f"fix needs a repository with code in it; target {target!r} is missing or empty")
    test = str(ctx.knob("test", "") or "").strip()
    if not test:
        raise ValueError("fix needs the failing test (the `test` knob), e.g. tests/test_calc.py::test_add")
    located = repo_change.locate(ctx, "fix_repro", {**task, "target": target})
    copy = Path(worktree.recorded(ctx.workdir).path)
    files = sorted(str(p.relative_to(copy)) for p in copy.rglob("*") if p.is_file() and ".git" not in p.parts)
    ctx.write_text("study.md", "# The repository's files\n\n" + "\n".join(f"- {f}" for f in files) + "\n")
    found = worktree.recorded(ctx.workdir)
    outcome = run_tests([*QUIET, test], cwd=found.path, env=ENV, judge=[test])
    ctx.write_json("reproduced.json", {"summary": outcome.summary, "crashed": outcome.crashed})
    if outcome.crashed:
        raise ValueError(f"the test crashes on today's code, so it reproduces nothing: {outcome.summary}")
    if not outcome.failed_for_the_right_reason:
        raise ValueError(f"the test does not fail on today's code, so there is nothing to fix: {outcome.summary}")
    said = outcome.tail[-4000:]
    ctx.write_text(FEEDBACK, said + "\n")
    return {"name": "fix_repro", "test": test, "suite": str(ctx.knob("suite", "tests")),
            "feedback": said, **located}


def judge(ctx: Any) -> Any:
    """Proceed only when the test is unchanged and it and the suite pass, nothing crashed."""
    refused = repo_change.refused(ctx)
    if refused:
        return _again(ctx, f"emit.txt could not be applied ({refused}); before that: "
                           f"{ctx.facts.get('feedback')}")
    found = worktree.recorded(ctx.workdir)
    test, suite = str(ctx.facts["test"]), str(ctx.facts["suite"])
    changed = worktree.git(Path(found.path), "diff", "--name-only", found.base, "HEAD").split()
    if test.split("::", 1)[0] in changed:
        return _again(ctx, f"the fix changed the test {test.split('::', 1)[0]}; fix the code instead")
    target = run_tests([*QUIET, test], cwd=found.path, env=ENV, judge=[test])
    rest = run_tests([*QUIET, suite], cwd=found.path, env=ENV)
    ctx.write_json("verdict.json", {"test": target.summary, "suite": rest.summary})
    ctx.set_fact("verdict", f"{test}: {target.summary}; {suite}: {rest.summary}")
    if target.all_passed and rest.all_passed:
        return "proceed"
    return _again(ctx, f"not fixed yet. {test}: {target.summary}. {suite}: {rest.summary}\n"
                       f"{(target.tail + rest.tail)[-4000:]}")


def _again(ctx: Any, feedback: str) -> Verdict:
    """Another attempt with what went wrong, until the attempts run out; then an error."""
    used = int(ctx.facts.get("attempts_used", 1))
    if used >= int(ctx.knob("attempts", 3)):
        raise ValueError(f"not fixed after {used} attempt(s): {feedback[:2000]}")
    ctx.write_text(FEEDBACK, feedback + "\n")
    ctx.set_fact("feedback", feedback)
    ctx.set_fact("attempts_used", used + 1)
    return Verdict("reloop", feedback[:2000])


def report(ctx: Any) -> dict[str, Any]:
    """The fix as `result/changes.patch` and `result/files/`, and what the tests said."""
    payload = repo_change.report(ctx, "result.json", {
        "test": ctx.facts["test"], "verdict": ctx.facts.get("verdict"),
        "attempts": int(ctx.facts.get("attempts_used", 1))})
    return {"result": json.dumps(payload, default=str)}
