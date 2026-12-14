"""The operations `write_check` calls: check the fix first, judge the check twice, report.
Borrowed from remote-factory's contributed workflows (`swebench`, `programbench`): a
deterministic study of the repository first, and a failing run's output written
where the next attempt reads it. Not borrowed: a gate that reads exit codes or
output by hand; `outcomes.run_script` tells a crash from a failure on purpose.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import sys
from pathlib import Path, PurePosixPath
from typing import Any

from refactory_dsh import outcomes, repo_change, repro_gate, worktree
from refactory_dsh.nn import Verdict
from refactory_dsh.outcomes import run_script

FEEDBACK = "feedback.txt"
ENV = {"PYTHONDONTWRITEBYTECODE": "1"}
FOLDER = "checks"


def prepare(ctx: Any) -> dict[str, Any]:
    """Refuse a missing or empty target or patch, work in the run's copy, and check before
    any model call that the defect's code is there: the patch applies to the copy, and is
    not already applied (it would then apply in reverse)."""
    task = dict(getattr(ctx, "task", {}) or {})
    target = str(task.get("target") or ctx.knob("target", "") or "").strip()
    from refactory_dsh import run_inputs
    check_target = run_inputs.original(ctx.workdir, run_inputs.TARGET) or target
    folder = Path(check_target).expanduser() if check_target else None
    if folder is None or not folder.is_dir() or not any(
            path.is_file() for path in folder.rglob("*") if ".git" not in path.parts):
        raise ValueError(f"write_check needs a repository with code in it; target {check_target!r} is missing or empty")
    patch = Path(str(ctx.knob("fix_patch", "") or "")).expanduser()
    if not patch.is_file() or not patch.read_text().strip():
        raise ValueError(f"write_check needs the fix as a patch file; fix_patch {str(patch)!r} is missing or empty")
    defect = str(ctx.knob("defect", "") or "").strip()
    if not defect:
        raise ValueError("write_check needs the defect to catch (the `defect` knob)")
    check = str(ctx.knob("check_file", "checks/check_defect.py")).strip()
    if PurePosixPath(check).parts[:1] != (FOLDER,) or not check.endswith(".py"):
        raise ValueError(f"check_file {check!r} must be a .py file under {FOLDER}/")
    ctx.write_text("fix.patch", patch.read_text())
    located = repo_change.locate(ctx, "check_writer", {**task, "target": check_target})
    copy = Path(worktree.recorded(ctx.workdir).path)
    files = sorted(str(p.relative_to(copy)) for p in copy.rglob("*") if p.is_file() and ".git" not in p.parts)
    ctx.write_text("study.md", "# The repository's files\n\n" + "\n".join(f"- {f}" for f in files) + "\n")
    ctx.write_text(FEEDBACK, "(no check has run yet)\n")
    forward, backward = (_applies(copy, ctx.workdir / "fix.patch", reverse) for reverse in (False, True))
    if not forward and not backward:
        raise ValueError(f"the fix patch {str(patch)!r} does not apply to the repository")
    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, outcomes.ClaimRun(
        holds=forward, detail="the fix patch applies: the code it fixes is there" if forward
        else "the fix patch is already applied: the defect is not in this code",
        output=f"git apply --check: {forward}; git apply --check --reverse: {backward}"))
    return {"name": "check_writer", "defect": defect, "check_file": check, "claim_holds": before.holds,
            "feedback": "(no check has run yet)", **located}


def _applies(repo: Path, patch: Path, reverse: bool) -> bool:
    try:
        worktree.git(repo, "apply", "--check", *(["--reverse"] if reverse else []), str(patch))
        return True
    except ValueError:
        return False


def reproduced(ctx: Any) -> str:
    return "proceed" if ctx.facts.get("claim_holds") else "honest"


def honest(ctx: Any) -> dict[str, Any]:
    """The defect is not in this code: report "not reproducible", change nothing."""
    verdict = outcomes.not_reproducible(ctx.workdir, outcomes.read_claim(ctx.workdir, outcomes.BEFORE))
    ctx.write_json("result.json", {"defect": ctx.facts["defect"], **verdict})
    return {"claim_verdict": verdict["verdict"]}


def judge(ctx: Any) -> Any:
    """Proceed only when the new check is the only change, fails on purpose on today's
    code, and exits 0 on a copy with the fix applied. Both runs are kept as the claim's
    before- and after-run."""
    refused = repo_change.refused(ctx)
    if refused:
        return _again(ctx, f"emit.txt could not be applied ({refused}); before that: "
                           f"{ctx.facts.get('feedback')}")
    found = worktree.recorded(ctx.workdir)
    check = str(ctx.facts["check_file"])
    changes = worktree.git(Path(found.path), "diff", "--name-status", "--no-renames", found.base, "HEAD").splitlines()
    if changes != [f"A\t{check}"]:
        return _again(ctx, f"only the new file {check} may change; this attempt changed {changes or 'nothing'}")
    try:
        tree = ast.parse((Path(found.path) / check).read_text())
    except (OSError, SyntaxError):
        tree = None  # the run below reports a script that is not Python
    if tree is not None:
        faked = repro_gate.import_stubbing(tree, Path(found.path),
                                           source=Path(found.path) / check)
        if faked:
            return _again(ctx, "the check sets up an import of its own instead of importing "
                               f"the repository's real module ({'; '.join(faked)}); a stub or a "
                               "temporary copy for a dependency the code's import cannot find "
                               "detects nothing")
    defect = run_script([sys.executable, check], cwd=found.path, env=ENV)
    fixed_copy = Path(ctx.workdir) / "fixed-copy"
    shutil.rmtree(fixed_copy, ignore_errors=True)
    shutil.copytree(found.path, fixed_copy, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    # A plain folder, not a repository: git must not find the run's enclosing one.
    worktree.git(fixed_copy, "apply", str(Path(ctx.workdir) / "fix.patch"),
                 env={**os.environ, "GIT_CEILING_DIRECTORIES": str(fixed_copy.parent)})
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
    outcomes.record_claim(ctx.workdir, outcomes.BEFORE, outcomes.claim_from_script(defect))
    outcomes.record_claim(ctx.workdir, outcomes.AFTER, outcomes.claim_from_script(fixed))
    ctx.set_fact("claim_verdict", outcomes.RESOLVED)
    return "proceed"


def _again(ctx: Any, feedback: str) -> Verdict:
    """Another attempt with what went wrong, until this gate's visits (`ctx.attempt`, from
    1) reach the `attempts` knob; then an error."""
    if ctx.attempt >= int(ctx.knob("attempts", 2)):
        raise ValueError(f"no working check after {ctx.attempt} attempt(s): {feedback[:2000]}")
    ctx.write_text(FEEDBACK, feedback + "\n")
    ctx.set_fact("feedback", feedback)
    return Verdict("reloop", feedback[:2000])


def report(ctx: Any) -> dict[str, Any]:
    """The check as `result/changes.patch` and `result/files/`, and how it ran."""
    payload = repo_change.report(ctx, "result.json", {
        "check_file": ctx.facts["check_file"], "verdict": ctx.facts.get("verdict"),
        "claim": ctx.facts.get("claim_verdict")})
    return {"result": json.dumps(payload, default=str)}
