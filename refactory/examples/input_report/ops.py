"""The operations `report` calls: refuse empty input, check every quote, report.

Borrowed from remote-factory's contributed workflows (`swebench`, `featurebench`): a
deterministic study of the folder before the model works, and "do not guess, read the
file". Not borrowed: their gates read the agent's own account; this one reads the files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from refactory_dsh import repo_change, worktree
from refactory_dsh.nn import Verdict

from .mode import FORMAT

FEEDBACK = "feedback.txt"
REPORT = "report.json"


def prepare(ctx: Any) -> dict[str, Any]:
    """Refuse a folder that is missing or holds no files, then list the run's copy of it."""
    task = dict(getattr(ctx, "task", {}) or {})
    target = str(task.get("target") or ctx.knob("target", "") or "").strip()
    folder = Path(target).expanduser() if target else None
    if folder is None or not folder.is_dir() or not any(
            path.is_file() for path in folder.rglob("*") if ".git" not in path.parts):
        raise ValueError(f"report needs a folder with files in it; target {target!r} is missing or empty")
    question = str(ctx.knob("question", "") or "").strip()
    if not question:
        raise ValueError("report needs the question to answer (the `question` knob)")
    located = repo_change.locate(ctx, "input_report", {**task, "target": target})
    copy = Path(worktree.recorded(ctx.workdir).path)
    files = sorted(str(p.relative_to(copy)) for p in copy.rglob("*") if p.is_file() and ".git" not in p.parts)
    ctx.write_text("study.md", "# The folder's files\n\n" + "\n".join(f"- {name}" for name in files) + "\n")
    ctx.write_text(FEEDBACK, "(no report has been checked yet)\n")
    return {"name": "input_report", "question": question, "format": FORMAT,
            "feedback": "(no report has been checked yet)", **located}


def judge(ctx: Any) -> Any:
    """Proceed only when report.json is the only change, in the format, every quote found."""
    refused = repo_change.refused(ctx)
    if refused:
        return _again(ctx, f"emit.txt could not be applied ({refused}); before that: "
                           f"{ctx.facts.get('feedback')}")
    found = worktree.recorded(ctx.workdir)
    copy = Path(found.path)
    changed = worktree.git(copy, "diff", "--name-only", found.base, "HEAD").split()
    if changed != [REPORT]:
        return _again(ctx, f"only {REPORT} may change; this attempt changed {changed or 'nothing'}")
    try:
        findings = json.loads((copy / REPORT).read_text())
    except ValueError as exc:
        return _again(ctx, f"{REPORT} is not JSON: {exc}")
    if not isinstance(findings, list) or not all(
            isinstance(item, dict) and {"finding", "file", "quote"} <= set(item) for item in findings):
        return _again(ctx, f"{REPORT} is not {FORMAT}")
    unfounded = [item for item in findings if not _quoted(copy, item)]
    ctx.write_json("verdict.json", {"findings": len(findings), "unfounded": unfounded})
    ctx.set_fact("verdict", f"{len(findings)} finding(s), each quoting its file")
    if unfounded:
        return _again(ctx, "these findings quote text their file does not hold: "
                           + json.dumps(unfounded)[:2000])
    return "proceed"


def _quoted(copy: Path, item: dict[str, Any]) -> bool:
    """Whether the finding's quote is in the file it names, inside the folder. A file that
    is not text is an error: its findings cannot be checked, so no report is claimed."""
    path = (copy / str(item["file"])).resolve()
    quote = str(item["quote"]).strip()
    if not quote or not path.is_relative_to(copy.resolve()) or not path.is_file() or path.name == REPORT:
        return False
    try:
        return quote in path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{item['file']} is not text, so its findings cannot be checked: {exc}") from exc


def _again(ctx: Any, feedback: str) -> Verdict:
    """Another attempt with what went wrong, until the attempts run out; then an error."""
    used = int(ctx.facts.get("attempts_used", 1))
    if used >= int(ctx.knob("attempts", 2)):
        raise ValueError(f"no report with every finding found after {used} attempt(s): {feedback[:2000]}")
    ctx.write_text(FEEDBACK, feedback + "\n")
    ctx.set_fact("feedback", feedback)
    ctx.set_fact("attempts_used", used + 1)
    return Verdict("reloop", feedback[:2000])


def report(ctx: Any) -> dict[str, Any]:
    """The report as `result/files/report.json` (and `result/changes.patch`)."""
    payload = repo_change.report(ctx, "result.json", {
        "report": f"result/files/{REPORT}", "verdict": ctx.facts.get("verdict")})
    return {"result": json.dumps(payload, default=str)}
