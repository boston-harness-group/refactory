"""The operations `report` calls: scan the input, check the report against it, report.

Borrowed from remote-factory's contributed workflows (`swebench`, `featurebench`): a
deterministic study of the folder before the model works, and "do not guess, read the
file". Not borrowed: their gates read the agent's own account; this one reads the files.

What is not taken on the model's word: which lines the report covers (a scan for the
`pattern` decides, so an empty report is checked against the input, never accepted
because the model wrote `[]`), and every quote (a whole line of the file it names, long
enough to identify it). The finding's text is the model's: the README says so.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from refactory_dsh import outcomes, repo_change, worktree
from refactory_dsh.nn import Verdict

from .mode import FORMAT

FEEDBACK = "feedback.txt"
REPORT = "report.json"
MATCHES = "matches.json"
#: The shortest quote that can identify a line (a lone "d" is in every file).
MIN_QUOTE = 12


def prepare(ctx: Any) -> dict[str, Any]:
    """Refuse a missing or empty folder, work in the run's copy, and scan every file for
    the pattern before any model call: the lines found are what the report must cover."""
    task = dict(getattr(ctx, "task", {}) or {})
    target = str(task.get("target") or ctx.knob("target", "") or "").strip()
    from refactory_dsh import run_inputs
    check_target = run_inputs.original(ctx.workdir, run_inputs.TARGET) or target
    folder = Path(check_target).expanduser() if check_target else None
    if folder is None or not folder.is_dir() or not any(
            path.is_file() for path in folder.rglob("*") if ".git" not in path.parts):
        raise ValueError(f"report needs a folder with files in it; target {check_target!r} is missing or empty")
    question = str(ctx.knob("question", "") or "").strip()
    pattern = str(ctx.knob("pattern", "") or "").strip()
    if not question or not pattern:
        raise ValueError("report needs the question to answer and the pattern to scan for "
                         "(the `question` and `pattern` knobs)")
    try:
        wanted = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"pattern {pattern!r} is not a regular expression: {exc}") from exc
    located = repo_change.locate(ctx, "input_report", {**task, "target": check_target})
    copy = Path(worktree.recorded(ctx.workdir).path)
    files = sorted(p for p in copy.rglob("*") if p.is_file() and ".git" not in p.parts)
    matches = []
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path.relative_to(copy)} is not text, so it cannot be scanned and "
                             f"no report can say it covered the folder: {exc}") from exc
        matches += [{"file": str(path.relative_to(copy)), "line": number, "text": line.strip()}
                    for number, line in enumerate(lines, 1) if wanted.search(line)]
    ctx.write_json(MATCHES, matches)
    ctx.write_text("study.md", "# The folder's files\n\n"
                   + "\n".join(f"- {p.relative_to(copy)}" for p in files) + "\n")
    ctx.write_text(FEEDBACK, "(no report has been checked yet)\n")
    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, outcomes.ClaimRun(
        holds=bool(matches), detail=f"{len(matches)} line(s) match {pattern!r}"))
    return {"name": "input_report", "question": question, "format": FORMAT,
            "claim_holds": before.holds, "feedback": "(no report has been checked yet)", **located}


def found(ctx: Any) -> str:
    return "proceed" if ctx.facts.get("claim_holds") else "honest"


def honest(ctx: Any) -> dict[str, Any]:
    """No line matches: the empty report is the scan's, not the model's."""
    verdict = outcomes.not_reproducible(ctx.workdir, outcomes.read_claim(ctx.workdir, outcomes.BEFORE))
    ctx.write_json("result.json", {"findings": [], **verdict,
                                   "said": "no line in the folder matches the pattern"})
    return {"claim_verdict": verdict["verdict"]}


def judge(ctx: Any) -> Any:
    """Proceed only when report.json is the only change, in the format, every quote a
    whole line of the file it names, and every line the scan found quoted."""
    refused = repo_change.refused(ctx)
    if refused:
        return _again(ctx, f"emit.txt could not be applied ({refused}); before that: "
                           f"{ctx.facts.get('feedback')}")
    found_at = worktree.recorded(ctx.workdir)
    copy = Path(found_at.path)
    changes = worktree.git(copy, "diff", "--name-status", "--no-renames", found_at.base, "HEAD").splitlines()
    if changes != [f"A\t{REPORT}"]:
        return _again(ctx, f"only the new file {REPORT} may change; this attempt changed {changes or 'nothing'}")
    try:
        findings = json.loads((copy / REPORT).read_text())
    except ValueError as exc:
        return _again(ctx, f"{REPORT} is not JSON: {exc}")
    if not isinstance(findings, list) or not all(
            isinstance(item, dict) and {"finding", "file", "quote"} <= set(item)
            and str(item["finding"]).strip() for item in findings):
        return _again(ctx, f"{REPORT} is not {FORMAT}")
    unfounded = [item for item in findings if not quoted(copy, item)]
    covered = {(str(item["file"]), line) for item in findings if item not in unfounded
               for line in str(item["quote"]).splitlines()}
    missed = [m for m in ctx.read_json(MATCHES, []) if (m["file"], m["text"]) not in
              {(file, line.strip()) for file, line in covered}]
    ctx.write_json("verdict.json", {"findings": len(findings), "unfounded": unfounded, "missed": missed})
    ctx.set_fact("verdict", f"{len(findings)} finding(s), each quoting a whole line of its file")
    if unfounded:
        return _again(ctx, f"these findings do not quote a whole line (at least {MIN_QUOTE} "
                           "characters) of a file in the folder: " + json.dumps(unfounded)[:2000])
    if missed:
        return _again(ctx, "these lines match the pattern and no finding quotes them: "
                           + json.dumps(missed)[:2000])
    ctx.set_fact("claim_verdict", "reported")
    return "proceed"


def quoted(copy: Path, item: dict[str, Any]) -> bool:
    """Whether the quote is one or more whole lines, in order, of the file it names: a file
    inside the folder, never the report itself, the quote at least `MIN_QUOTE` long."""
    path = (copy / str(item["file"])).resolve()
    quote = [line.strip() for line in str(item["quote"]).strip().splitlines()]
    if len("\n".join(quote)) < MIN_QUOTE or not path.is_relative_to(copy.resolve()) \
            or not path.is_file() or path == (copy / REPORT).resolve():
        return False
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return any(lines[start:start + len(quote)] == quote for start in range(len(lines)))


def _again(ctx: Any, feedback: str) -> Verdict:
    """Another attempt with what went wrong, until this gate's visits (`ctx.attempt`, from
    1) reach the `attempts` knob; then an error."""
    if ctx.attempt >= int(ctx.knob("attempts", 2)):
        raise ValueError(f"no checked report after {ctx.attempt} attempt(s): {feedback[:2000]}")
    ctx.write_text(FEEDBACK, feedback + "\n")
    ctx.set_fact("feedback", feedback)
    return Verdict("reloop", feedback[:2000])


def report(ctx: Any) -> dict[str, Any]:
    """The report as `result/files/report.json` (and `result/changes.patch`)."""
    payload = repo_change.report(ctx, "result.json", {
        "report": f"result/files/{REPORT}", "verdict": ctx.facts.get("verdict"),
        "claim": ctx.facts.get("claim_verdict")})
    return {"result": json.dumps(payload, default=str)}
