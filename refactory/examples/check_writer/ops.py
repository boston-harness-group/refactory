"""The operations `write_check` calls: refuse empty input, judge the check twice, report it.
Borrowed from remote-factory's contributed workflows (`swebench`, `programbench`): a
deterministic study of the repository first, and a failing run's output written
where the next attempt reads it. Not borrowed: a gate that reads exit codes or
output by hand; `outcomes.run_script` tells a crash from a failure on purpose.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from refactory_dsh import repo_change, worktree
from refactory_dsh.nn import Verdict
from refactory_dsh.outcomes import run_script

FEEDBACK = "feedback.txt"
ENV = {"PYTHONDONTWRITEBYTECODE": "1"}


def prepare(ctx: Any) -> dict[str, Any]:
    """Refuse a missing or empty target or patch, keep the patch, and work in the run's copy."""
    task = dict(getattr(ctx, "task", {}) or {})
    target = str(task.get("target") or ctx.knob("target", "") or "").strip()
    folder = Path(target).expanduser() if target else None
    if folder is None or not folder.is_dir() or not any(
            path.is_file() for path in folder.rglob("*") if ".git" not in path.parts):
        raise ValueError(f"write_check needs a repository with code in it; target {target!r} is missing or empty")
    patch = Path(str(ctx.knob("fix_patch", "") or "")).expanduser()
    if not patch.is_file() or not patch.read_text().strip():
        raise ValueError(f"write_check needs the fix as a patch file; fix_patch {str(patch)!r} is missing or empty")
    defect = str(ctx.knob("defect", "") or "").strip()
    if not defect:
        raise ValueError("write_check needs the defect to catch (the `defect` knob)")
    ctx.write_text("fix.patch", patch.read_text())
    located = repo_change.locate(ctx, "check_writer", {**task, "target": target})
    copy = Path(worktree.recorded(ctx.workdir).path)
    files = sorted(str(p.relative_to(copy)) for p in copy.rglob("*") if p.is_file() and ".git" not in p.parts)
    ctx.write_text("study.md", "# The repository's files\n\n" + "\n".join(f"- {f}" for f in files) + "\n")
    ctx.write_text(FEEDBACK, "(no check has run yet)\n")
    return {"name": "check_writer", "defect": defect, "check_file": str(ctx.knob("check_file")),
            "feedback": "(no check has run yet)", **located}


def judge(ctx: Any) -> Any:
    """Proceed only when the check is the only change, fails on purpose on today's code,
    and exits 0 on a copy with the fix applied."""
    refused = repo_change.refused(ctx)
    if refused:
        return _again(ctx, f"emit.txt could not be applied ({refused}); before that: "
                           f"{ctx.facts.get('feedback')}")
    found = worktree.recorded(ctx.workdir)
    check = str(ctx.facts["check_file"])
    changed = worktree.git(Path(found.path), "diff", "--name-only", found.base, "HEAD").split()
    if changed != [check]:
        return _again(ctx, f"only {check} may change; this attempt changed {changed or 'nothing'}")
    defect = run_script([sys.executable, check], cwd=found.path, env=ENV)
    fixed_copy = Path(ctx.workdir) / "fixed-copy"
    shutil.rmtree(fixed_copy, ignore_errors=True)
    shutil.copytree(found.path, fixed_copy, ignore=shutil.ignore_patterns(".git"))
    applied = subprocess.run(["git", "apply", str(Path(ctx.workdir) / "fix.patch")], cwd=fixed_copy,
                             capture_output=True, text=True)
    if applied.returncode != 0:
        raise ValueError(f"the fix patch does not apply to the repository: {applied.stderr.strip()}")
    fixed = run_script([sys.executable, check], cwd=fixed_copy, env=ENV)
    ctx.write_json("verdict.json", {"defect": defect.summary, "fixed": fixed.summary})
    ctx.set_fact("verdict", f"on the defect: {defect.summary}; on the fix: {fixed.summary}")
    if defect.crashed or fixed.crashed:
        crash = defect if defect.crashed else fixed
        return _again(ctx, f"the check crashed, which detects nothing: {crash.summary}\n{crash.stderr[-2000:]}")
    if not defect.failed_on_purpose:
        return _again(ctx, f"the check does not fail on the defect: {defect.summary}")
    if fixed.failed_on_purpose:
        return _again(ctx, f"the check still fails with the fix applied: {fixed.summary}\n{fixed.stdout[-2000:]}")
    return "proceed"


def _again(ctx: Any, feedback: str) -> Verdict:
    """Another attempt with what went wrong, until the attempts run out; then an error."""
    used = int(ctx.facts.get("attempts_used", 1))
    if used >= int(ctx.knob("attempts", 2)):
        raise ValueError(f"no working check after {used} attempt(s): {feedback[:2000]}")
    ctx.write_text(FEEDBACK, feedback + "\n")
    ctx.set_fact("feedback", feedback)
    ctx.set_fact("attempts_used", used + 1)
    return Verdict("reloop", feedback[:2000])


def report(ctx: Any) -> dict[str, Any]:
    """The check as `result/changes.patch` and `result/files/`, and how it ran."""
    payload = repo_change.report(ctx, "result.json", {
        "check_file": ctx.facts["check_file"], "verdict": ctx.facts.get("verdict"),
        "attempts": int(ctx.facts.get("attempts_used", 1))})
    return {"result": json.dumps(payload, default=str)}
