"""The operations `write_test` calls: refuse empty input, judge the test, report it.
Borrowed from remote-factory's contributed workflows (`swebench`, `featurebench`): a
deterministic study of the repository before the model works, "do not guess, read
the source", and the last run's output fed back on a reloop. Not borrowed: their gates
grep pytest output and trust the builder's account; this one reads `outcomes`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from refactory_dsh import repo_change, worktree
from refactory_dsh.nn import Verdict
from refactory_dsh.outcomes import run_tests

FEEDBACK = "feedback.txt"


def prepare(ctx: Any) -> dict[str, Any]:
    """Refuse a target that is missing or holds no files, then work in the run's copy."""
    task = dict(getattr(ctx, "task", {}) or {})
    target = str(task.get("target") or ctx.knob("target", "") or "").strip()
    folder = Path(target).expanduser() if target else None
    if folder is None or not folder.is_dir() or not any(
            path.is_file() for path in folder.rglob("*") if ".git" not in path.parts):
        raise ValueError(f"write_test needs a repository with code in it; target {target!r} "
                         "is missing or empty")
    bug = str(ctx.knob("bug", "") or "").strip()
    if not bug:
        raise ValueError("write_test needs the bug to reproduce (the `bug` knob)")
    test_file = str(ctx.knob("test_file", "tests/test_repro.py")).strip()
    located = repo_change.locate(ctx, "repro_test", {**task, "target": target})
    copy = Path(worktree.recorded(ctx.workdir).path)
    files = sorted(str(p.relative_to(copy)) for p in copy.rglob("*") if p.is_file() and ".git" not in p.parts)
    ctx.write_text("study.md", "# The repository's files\n\n" + "\n".join(f"- {f}" for f in files) + "\n")
    ctx.write_text(FEEDBACK, "(no test has run yet)\n")
    return {"name": "repro_test", "bug": bug, "test_file": test_file,
            "feedback": "(no test has run yet)", **located}


def judge(ctx: Any) -> Any:
    """Proceed only when the new test is the only change and fails by its own assertion."""
    refused = repo_change.refused(ctx)
    if refused:
        return _again(ctx, f"emit.txt could not be applied ({refused}); before that: "
                           f"{ctx.facts.get('feedback')}")
    found = worktree.recorded(ctx.workdir)
    test_file = str(ctx.facts["test_file"])
    changed = worktree.git(Path(found.path), "diff", "--name-only", found.base, "HEAD").split()
    others = [path for path in changed if path != test_file]
    if others or test_file not in changed:
        return _again(ctx, f"only {test_file} may change; this attempt changed {changed or 'nothing'}")
    outcome = run_tests(["-p", "no:cacheprovider", test_file], cwd=found.path,
                        env={"PYTHONDONTWRITEBYTECODE": "1"}, judge=[test_file])
    ctx.write_json("verdict.json", {"summary": outcome.summary, "crashed": outcome.crashed,
                                    "failed": [t.nodeid for t in outcome.failed]})
    ctx.set_fact("verdict", outcome.summary)
    if outcome.failed_for_the_right_reason:
        return "proceed"
    if outcome.crashed:
        return _again(ctx, f"the test crashed, which reproduces nothing: {outcome.summary}")
    return _again(ctx, f"the test does not fail on today's code: {outcome.summary}")


def _again(ctx: Any, feedback: str) -> Verdict:
    """Another attempt with what went wrong, until the attempts run out; then an error."""
    used = int(ctx.facts.get("attempts_used", 1))
    if used >= int(ctx.knob("attempts", 2)):
        raise ValueError(f"no reproducing test after {used} attempt(s): {feedback}")
    ctx.write_text(FEEDBACK, feedback + "\n")
    ctx.set_fact("feedback", feedback)
    ctx.set_fact("attempts_used", used + 1)
    return Verdict("reloop", feedback)


def report(ctx: Any) -> dict[str, Any]:
    """The test as `result/changes.patch` and `result/files/`, and how it failed."""
    payload = repo_change.report(ctx, "result.json", {
        "test_file": ctx.facts["test_file"], "verdict": ctx.facts.get("verdict"),
        "attempts": int(ctx.facts.get("attempts_used", 1))})
    return {"result": json.dumps(payload, default=str)}
