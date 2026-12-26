"""What a run says when it ends: what it made, how to use it, where things are, how it went.

A headless run's last words used to be a JSON line of facts and the CEO's report cut at
400 characters: no command to run what was built, nothing about where its results land.
`ending` reads what the run recorded (``facts.json``, the status file both runtimes write,
``.refactory/run-config.json``, the reports in the run directory) and writes a short block
a person can act on:

- a **finished create or edit run**: what was built and where it is installed, the exact
  command to run it from the project (its README's, with the project folder), where each
  run of it writes its results, and the self-check, check and smoke in one line;
- a **halted or draft run**: why, where the work is kept, and the one command that
  continues the run or takes the draft;
- **any other finished run** (a built mode, design): where its results are -- the patch
  and files under ``result/`` with the command that applies them, the branch, the pull
  request, or the files in the run folder.

A run waiting at a user gate is not ended: the gate's own message says how to answer it.
Every block ends by naming the CEO's full report when the run kept one (`FINAL_REPORT`),
so nothing a person reads here stands in for it truncated.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
from pathlib import Path
from typing import Any

#: Where the graph runner keeps the CEO's whole final report (`packages/bundle/graph`).
FINAL_REPORT = Path(".refactory") / "final-report.md"

#: The authoring modes whose product is a package of modes.
PACKAGE_MODES = frozenset({
    "default_pack/create", "default_pack/edit",
})

#: Files the runtime keeps in every run folder: not what a mode produced.
_RUN_FILES = frozenset({
    "facts.json", "brief.json", "graphs", "ledger.jsonl", "intent.md", "task.md",
})

#: How many of a run folder's own files the ending names before it says how many more.
_SHOWN_FILES = 8

#: The statuses a run that stopped before its end has.
_STOPPED = frozenset({"halted", "failed", "cancelled", "refused"})


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _fact(facts: dict[str, Any], key: str) -> Any:
    """A fact, with a JSON-encoded mapping decoded (the ``created`` fact is one)."""
    value = facts.get(key)
    if isinstance(value, str) and value.startswith("{"):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _user_gate_approval_line(workdir: Path, status_record: dict[str, Any]) -> str:
    """The approval line for a user gate the spine could not ask (§2.3)."""
    import re
    from refactory_dsh.narration import steer_command
    error = str(status_record.get("error") or "")
    m = re.search(r"gate (\S+) is answered by a person", error)
    gate = m.group(1) if m else "the_gate"
    cmd = steer_command(workdir, gate)
    return (f"refactory: Waiting for your approval. "
            f"Read: {workdir}/design.md · Approve: {cmd}")


def launcher() -> str:
    """How a person types refactory: ``refactory`` when it is on PATH, else this
    checkout's own launcher by its full path, so the printed command runs as it is."""
    if shutil.which("refactory"):
        return "refactory"
    from refactory_dsh.paths import venv_bin

    return str(venv_bin() / "refactory")


def _report_line(workdir: Path) -> list[str]:
    report = Path(workdir) / FINAL_REPORT
    return [f"  The run's full report: {report}"] if report.is_file() else []


def ending(workdir: Path) -> str:
    """The block a run prints when it ends, or '' while it waits for a person or when it
    recorded nothing to say."""
    workdir = Path(workdir).resolve()
    status_record = _json(workdir / ".refactory" / "spine-status.json")
    status = str(status_record.get("status") or "")
    error_text = str(status_record.get("error") or "")
    if status in ("waiting_user", "paused") or (
            status == "refused" and "waiting for a person" in error_text):
        return ""
    if status == "refused" and "is answered by a person" in error_text:
        return _user_gate_approval_line(workdir, status_record)
    facts = _json(workdir / "facts.json")
    config = _json(workdir / ".refactory" / "run-config.json")
    mode = str(config.get("mode") or "")
    if not status and not facts:
        return ""
    if mode in PACKAGE_MODES or (not mode and (workdir / "create.json").is_file()):
        lines = package_ending(workdir, status, status_record, facts, config)
    else:
        lines = run_ending(workdir, status, status_record, facts, config)
    return "\n".join([*lines, *_report_line(workdir)]) if lines else ""


# ── a create or edit run ───────────────────────────────────────────────────────────────


def package_ending(workdir: Path, status: str, status_record: dict[str, Any],
                   facts: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """The ending of a run whose product is a package (create, edit)."""
    created = _json(workdir / "create.json") or (_fact(facts, "created") if isinstance(
        _fact(facts, "created"), dict) else {})
    name = str(facts.get("name") or created.get("package") or "")
    result = str(facts.get("install_result") or created.get("install_result") or "")
    project = _project(config, facts, created, name)
    if status == "done" and result in ("", "installed"):
        return _built(workdir, name, project, facts, created)
    if status == "done" and result == "delivered-draft":
        reason = str(created.get("draft_reason") or facts.get("draft_reason") or "")
        draft_path = str(facts.get("draft_path") or created.get("draft_path") or "")
        lines = [f"refactory: Draft — {reason}." if reason else "refactory: Draft delivered."]
        if draft_path:
            lines.append(f"  Draft kept at: {draft_path} (not installed at run end)")
        install = install_draft_command(draft_path, project) if name else ""
        if install:
            lines.append(f"  Install as-is: {install}")
        from refactory_dsh.package_delivery import safety_categories

        safety = safety_categories(workdir)
        if safety:
            # Only the categories actually found: a reach-only draft does not warn about
            # a run on the person's folder or credential access.
            lines.append("  WARNING: this draft has safety findings ("
                         + ", ".join(safety) + "). Install only after reviewing the known "
                         "issues.")
        lines.append("  Known issues are listed in the draft's README.md.")
        lines.append("  Choose: install as-is, give guidance (re-run with feedback), or discard.")
        return lines
    why = (str(facts.get("install_note") or created.get("install_note") or "")
           or _stop_reason(status_record) or f"the run ended {status or 'early'}")
    label = "Draft" if result == "draft" else "Halted"
    lines = [f"refactory: {label} — {why}."]
    repo = workdir / "package-repo"
    commit = str(created.get("commit") or facts.get("commit") or "")
    if result in ("draft", "conflict") and (repo / ".git").exists() and commit and name and project:
        branch = str(created.get("branch") or "")
        where = f"{repo} (" + (f"branch {branch}, " if branch else "") + f"commit {commit[:12]})"
        destination = project / ".factory" / "packages" / name
        take = (f"mkdir -p {shlex.quote(str(destination))} && git -C {shlex.quote(str(repo))} "
                f"archive {commit} | tar -x -C {shlex.quote(str(destination))}")
        lines.append(f"  Work kept: {where}")
        lines.append("  Take the draft (installs it as it is, unreviewed"
                     + (", over the package another run installed" if result == "conflict" else "")
                     + f"): {take}")
        return lines
    lines.append(f"  Continue: {continue_command(workdir, status, config)}")
    lines.append(f"  Work kept: the run folder {workdir}"
                 + (f"; the attempts are commits in {repo}" if (repo / ".git").exists() else ""))
    return lines


def install_draft_command(draft_path: str, project: Path | None) -> str:
    """The command that installs a delivered draft as it is, or '' without both paths."""
    if not draft_path or project is None:
        return ""
    return (f"{launcher()} package add {shlex.quote(draft_path)}"
            f" --project {shlex.quote(str(project))}")


def delivered_draft(workdir: Path) -> bool:
    """Whether the run at ``workdir`` finished by delivering a draft, not its product: a
    create or edit whose package was kept aside uninstalled (``install_result``
    ``delivered-draft``), or a design whose pull request is a draft (``draft_delivery``).
    Such a run exits `package_delivery.EXIT_DELIVERED_DRAFT` on both runtimes."""
    from refactory_dsh.package_delivery import DELIVERED_DRAFT

    workdir = Path(workdir)
    facts = _json(workdir / "facts.json")
    created = _json(workdir / "create.json")
    result = str(facts.get("install_result") or created.get("install_result") or "")
    draft = facts.get("draft_delivery")
    return result == DELIVERED_DRAFT or (isinstance(draft, dict) and bool(draft))


def draft_summary(workdir: Path) -> str:
    """The last line a run that delivered a draft prints: that it is a draft, where it is
    and the command that takes it; never that anything was installed. '' for any other run."""
    workdir = Path(workdir).resolve()
    if not delivered_draft(workdir):
        return ""
    facts = _json(workdir / "facts.json")
    config = _json(workdir / ".refactory" / "run-config.json")
    draft = facts.get("draft_delivery")
    if isinstance(draft, dict) and draft:
        mode = str(config.get("mode") or "the run")
        where = " ".join(results(workdir, facts)[:1]).removeprefix("Results: ")
        return f"refactory: draft — {mode} delivered a draft, not a finished change" + (
            f": {where}" if where else "")
    created = _json(workdir / "create.json")
    name = str(facts.get("name") or created.get("package") or "the package")
    draft_path = str(facts.get("draft_path") or created.get("draft_path") or "")
    project = _project(config, facts, created, name)
    line = f"refactory: draft — {name} was not installed"
    if draft_path:
        line += f"; the draft is at {draft_path}"
    install = install_draft_command(draft_path, project)
    if install:
        line += f"; install it as-is: {install}"
    return line


def _project(config: dict[str, Any], facts: dict[str, Any], created: dict[str, Any],
             name: str) -> Path | None:
    """The project the package is installed in: the run's, else the one its path names."""
    if config.get("project"):
        return Path(str(config["project"]))
    installed = str(facts.get("package_path") or created.get("package_path") or "")
    if installed and name and Path(installed).name == name:
        return Path(installed).parent.parent.parent
    return None


def _built(workdir: Path, name: str, project: Path | None, facts: dict[str, Any],
           created: dict[str, Any]) -> list[str]:
    installed = Path(str(facts.get("package_path") or created.get("package_path") or ""))
    modes = _modes(facts, created, name)
    revised = str(facts.get("revision_of") or created.get("revision_of") or "")
    checks = checks_line(workdir, facts, created)
    if revised:
        outcome = f"Done. Revised {revised} as {name} ({checks})."
    else:
        outcome = f"Done. Package {name} installed ({checks})."
    lines = [f"refactory: {outcome}"]
    command = run_command(installed, name, modes)
    if command and project is not None:
        lines.append(f"  Run it: cd {shlex.quote(str(project))} && {command}")
    elif command:
        lines.append(f"  Run it from the project folder: {command}")
    if str(installed) not in ("", "."):
        lines.append(f"  Installed at: {installed}")
    if modes and project is not None:
        lines.append(f"  Results: {results_line(installed, project, modes[0])}")
    compared = comparison_line(facts, created, workdir)
    if compared:
        lines.append(f"  Compared: {compared}")
    from refactory_dsh.secrets import declared
    pkg_root = installed if installed.is_dir() else None
    secret_names = declared(pkg_root)
    if secret_names:
        lines.append(f"  Secrets: {', '.join(secret_names)} (dummies in self-check; first real run checks them live)")
    return lines


def plain_score(value: Any) -> str:
    """A score as a person reads it: two decimals at most (0.6666… is ``0.67``, 3.0 is
    ``3``), and ``not measured`` when there is none."""
    if value is None or isinstance(value, bool):
        return "not measured"
    try:
        return format(round(float(value), 2), "g")
    except (TypeError, ValueError):
        return str(value)


def _items_passed(workdir: Path | None) -> str:
    """``(2 of 3)``: how many of the smoke's items passed, from the item records its run
    folder kept; '' when they are not there."""
    if workdir is None:
        return ""
    smoke_dir = _json(Path(workdir) / "smoke.json").get("workdir")
    if not smoke_dir:
        return ""
    try:
        records = json.loads((Path(smoke_dir) / "item_records.json").read_text())
    except (OSError, ValueError):
        return ""
    if not isinstance(records, list) or not records:
        return ""
    passed = sum(1 for record in records if isinstance(record, dict) and record.get("passed"))
    return f" ({passed} of {len(records)})"


def comparison_line(facts: dict[str, Any], created: dict[str, Any],
                    workdir: Path | None = None) -> str:
    """An edit's comparison with the mode it revises, in plain words:
    ``before: not measured · after: 0.67 (2 of 3)``, then ``regressed`` (with why the
    revision was kept, when it says) when it did; '' for a run that compared nothing."""
    before = facts.get("before_score", created.get("before_score"))
    after = facts.get("after_score", created.get("after_score"))
    note = str(facts.get("revision_note") or created.get("revision_note") or "")
    if before is None and after is None and not note:
        return ""
    regressed = facts.get("regressed", created.get("regressed"))
    line = f"before: {plain_score(before)} · after: {plain_score(after)}"
    if after is not None:
        line += _items_passed(workdir)
    if regressed:
        line += " · regressed" + (f" ({note})" if note else "")
    return line


def _modes(facts: dict[str, Any], created: dict[str, Any], name: str) -> list[str]:
    registered = str(facts.get("registered") or created.get("registered") or "")
    found = [mode.strip() for mode in registered.split(",") if mode.strip()]
    if not found and isinstance(created.get("mode_contracts"), dict):
        found = sorted(created["mode_contracts"])
    return [mode if "/" in mode else f"{name}/{mode}" for mode in found]


def run_command(installed: Path, name: str, modes: list[str]) -> str:
    """The command that runs the package's mode: the first one its README documents for
    this package (`create_ops.readme_commands`), with refactory as a person types it
    (`launcher`); else the bare form for its first mode."""
    from refactory_dsh.create_ops import readme_argv, readme_commands

    readme = installed / "README.md"
    documented: list[str] = []
    try:
        documented = readme_commands(readme.read_text(errors="replace"))
    except OSError:
        pass
    for command in documented:
        argv = readme_argv(command) or []
        if len(argv) >= 2 and argv[0] in ("run", "ceo") and argv[1].split("/", 1)[0] == name:
            return launcher() + command[len("refactory"):]
    return f"{launcher()} run {modes[0]}" if modes else ""


def results_line(installed: Path, project: Path, mode: str) -> str:
    """Where a run of the built mode puts what it makes (`interactive.default_workdir`)."""
    folder = project / ".factory" / "interactive" / mode.replace("/", "-")
    line = f"each run writes to {folder}/ (--workdir picks another folder)"
    if _changes_a_repository(installed):
        line += ("; a change to a repository comes back there as result/changes.patch and "
                 "the changed files under result/files/, with the command that applies them "
                 "printed when the run ends")
    readme = installed / "README.md"
    if readme.is_file():
        line += f"; its README ({readme}) lists the outputs"
    return line


def _changes_a_repository(installed: Path) -> bool:
    """Whether the package's code works through `repo_change`, whose runs deliver a patch."""
    try:
        return any("repo_change" in path.read_text(errors="replace")
                   for path in installed.rglob("*.py"))
    except OSError:
        return False


def smoke_scored(workdir: Path) -> bool:
    """Whether the run's smoke ran a scored mode: False only when ``smoke.json`` says
    ``"scored": false`` (an unscored mode, whose smoke score is a placeholder)."""
    return _json(Path(workdir) / "smoke.json").get("scored") is not False


def checks_line(workdir: Path, facts: dict[str, Any], created: dict[str, Any]) -> str:
    """The self-check, the check and the smoke, in one line."""
    from refactory_dsh.invocations import SELF_CHECK_RECORD

    parts: list[str] = []
    entries = []
    try:
        for line in (workdir / SELF_CHECK_RECORD).read_text().splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict):
                entries.append(entry)
    except OSError:
        pass
    if entries:
        last = entries[-1]
        builds = len(entries)
        fixups = sum(1 for entry in entries
                     if "fixup" in str(entry.get("outcome") or "")
                     and entry.get("outcome") != "empty_diff_fixup")
        parts.append(f"self-check {'passed' if last.get('outcome') == 'pass' else last.get('outcome')}"
                     + f" after {builds} build{'s' if builds != 1 else ''}"
                     + (f" ({fixups} fix-up{'s' if fixups != 1 else ''})" if fixups else ""))
    check = _json(workdir / "check-record.json")
    if check.get("status"):
        parts.append("the check passed" if check["status"] == "pass" else f"the check: {check['status']}")
    smoke = facts.get("smoke_score", created.get("smoke_score"))
    if smoke is not None and not smoke_scored(workdir):
        from refactory_dsh import platform_cases

        found = platform_cases.open_findings(workdir)
        if found:
            parts.append(platform_cases.open_line(workdir, found))
        elif facts.get("smoke_ok", True):
            parts.append("the smoke ran (not scored)")
        else:
            parts.append("the smoke failed")
        if not found and platform_cases.could_not_run_line(workdir):
            parts.append(platform_cases.could_not_run_line(workdir))
    elif smoke is not None:
        from refactory_dsh import platform_cases

        found = platform_cases.open_findings(workdir)
        if found:
            # A platform case the mode failed on this commit (`platform_cases.findings`),
            # upheld or set aside by the judge: never "all checks passed".
            parts.append(platform_cases.open_line(workdir, found)
                         + (f" (checks scored {smoke})" if smoke != 1.0 else ""))
        elif smoke == 1.0 and facts.get("smoke_ok", True):
            parts.append(platform_cases.could_not_run_line(workdir) or "all checks passed")
        elif facts.get("smoke_ok", True):
            parts.append(f"checks scored {plain_score(smoke)}")
        else:
            parts.append(f"checks scored {plain_score(smoke)} (failed)")
    return " · ".join(parts) if parts else "no check recorded"


# ── any other run ───────────────────────────────────────────────────────────────────────


def run_ending(workdir: Path, status: str, status_record: dict[str, Any],
               facts: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """The ending of a run of any other mode: where its results are, or why it stopped."""
    if status in _STOPPED:
        why = _stop_reason(status_record) or f"the run ended {status}"
        lines = [f"refactory: Halted — {why}.",
                 f"  Continue: {continue_command(workdir, status, config)}",
                 f"  Work kept: the run folder {workdir}"]
        return lines
    if status and status != "done":
        return []
    mode = str(config.get("mode") or "the mode")
    draft = facts.get("draft_delivery")
    if isinstance(draft, dict) and draft:
        why = str(draft.get("reason") or "the run reached its limits")
        lines = [f"refactory: Draft — {mode} delivered a draft: {why}."]
        if draft.get("check_failing"):
            lines.append(f"  The check failed: {draft.get('check_failure') or 'on the draft head'}")
        unresolved = [str(item.get("text") if isinstance(item, dict) else item)
                      for item in draft.get("unresolved") or []]
        if unresolved:
            lines.append(f"  Unresolved: {'; '.join(unresolved[:5])}"
                         + (f" and {len(unresolved) - 5} more" if len(unresolved) > 5 else ""))
        return [*lines, *[f"  {line}" for line in results(workdir, facts)]]
    scored = score_line(workdir)
    return [f"refactory: Done. {mode} finished.", *([f"  {scored}"] if scored else []),
            *[f"  {line}" for line in results(workdir, facts)]]


def score_line(workdir: Path) -> str:
    """``Mean item score 0.33 on 3 items (1 passed, 2 errored)``: the mean of the finite
    scores the run's Task gave its items (``item_records.json``, or the records the
    spine's status kept when the run wrote none), each item counted once (its last
    record); '' when no item has a score. An item with an error or no finite score is
    "errored"."""
    import math

    try:
        records = json.loads((Path(workdir) / "item_records.json").read_text())
    except (OSError, ValueError):
        records = _json(Path(workdir) / ".refactory" / "spine-status.json").get("item_records")
    if not isinstance(records, list):
        return ""
    items: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        if isinstance(record, dict):
            items[str(record.get("id", f"#{index}"))] = record
    scores: list[float] = []
    passed = errored = 0
    for record in items.values():
        value = record.get("score")
        finite = (isinstance(value, (int, float)) and not isinstance(value, bool)
                  and math.isfinite(float(value)))
        if finite:
            scores.append(float(value))
        if record.get("error") or not finite:
            errored += 1
        elif record.get("passed"):
            passed += 1
    if not scores:
        return ""
    count = len(items)
    return (f"Mean item score {plain_score(sum(scores) / len(scores))} on {count} "
            f"item{'s' if count != 1 else ''} ({passed} passed"
            + (f", {errored} errored" if errored else "") + ")")


def _worktree_path(workdir: Path) -> Path | None:
    """The run's worktree, when it has one and it still exists on disk."""
    from refactory_dsh import worktree

    found = worktree.recorded(workdir)
    if found is not None:
        path = Path(found.path)
        if path.is_dir():
            return path
    return None


def results(workdir: Path, facts: dict[str, Any]) -> list[str]:
    """Where a finished run's results are, most specific first: the patch and files a run
    on a copy hands back (`target_snapshot.write_result`), a pull request, a branch, or the
    files in the run folder."""
    from refactory_dsh import target_snapshot

    lines: list[str] = []
    report = _change_report(workdir)
    patch = workdir / target_snapshot.RESULT / target_snapshot.PATCH
    if patch.is_file():
        files = workdir / target_snapshot.RESULT / target_snapshot.FILES
        lines.append(f"Results: the change is {patch}; the changed files are under {files}/")
        apply = str(report.get("apply") or "")
        if apply:
            lines.append(f"Apply it: {apply}")
        elif report.get("snapshot_of"):
            lines.append(f"Apply it: cd {shlex.quote(str(report['snapshot_of']))} && git apply "
                         f"{shlex.quote(str(patch))}")
        return lines
    pull = facts.get("pull_request") or report.get("pull_request")
    if pull:
        lines.append(f"Results: the pull request {pull}")
    if report.get("branch") and report.get("target"):
        lines.append(f"Results: the branch {report['branch']} in {report['target']}"
                     + (f" (head {str(report.get('head'))[:12]})" if report.get("head") else ""))
    wt = _worktree_path(workdir)
    if wt is not None:
        lines.append(f"  The files are in {wt}")
    if lines:
        return lines
    made = produced_files(workdir)
    if made:
        more = len(made) - _SHOWN_FILES
        lines.append(f"Results: in {workdir}/: {', '.join(made[:_SHOWN_FILES])}"
                     + (f" and {more} more" if more > 0 else ""))
    else:
        lines.append(f"Results: the run folder {workdir}/")
    return lines


def _change_report(workdir: Path) -> dict[str, Any]:
    """The report a repository-changing mode wrote (`repo_change.report`): the run folder's
    JSON file that names a patch or a branch."""
    for path in sorted(Path(workdir).glob("*.json")):
        found = _json(path)
        if found.get("apply") or found.get("patch") or (found.get("branch") and found.get("target")):
            return found
    return {}


def produced_files(workdir: Path) -> list[str]:
    """The run folder's own files, without the runtime's bookkeeping."""
    names = []
    for path in sorted(Path(workdir).iterdir()):
        if path.name.startswith(".") or path.name in _RUN_FILES:
            continue
        names.append(f"{path.name}/" if path.is_dir() else path.name)
    return names


# ── how to go on ────────────────────────────────────────────────────────────────────────


def _stop_reason(status_record: dict[str, Any]) -> str:
    error = str(status_record.get("error") or "")
    failure = status_record.get("last_failure")
    if not error and isinstance(failure, dict):
        node_error = str(failure.get("error") or "")
        error = _plain_error(node_error)
    else:
        error = _plain_error(error)
    return " ".join(error.split())


def _provider_error(error: str) -> str | None:
    """Map a provider failure to a plain-language line, or None when it is not one.

    Covers every provider refactory routes to: quota / out of credit, bad or
    missing key, rate limit, overload and network.  The raw message and request
    id stay in the run folder's log; this is the first thing a person reads.
    """
    import re

    lowered = error.lower()

    # ── provider name and key variable, when the error names one ──
    from refactory_dsh.model import PROVIDER_KEY_BY_DISPLAY as _KEY_VARS
    provider = "model provider"
    key_var = ""
    for name, markers in (
        ("DeepSeek", ("deepseek",)),
        ("Anthropic", ("anthropic", "claude")),
        ("OpenAI", ("openai",)),
        ("Google", ("google", "vertex", "gemini")),
        ("OpenRouter", ("openrouter",)),
        ("Fireworks", ("fireworks",)),
        ("Together", ("together",)),
    ):
        if any(m in lowered for m in markers):
            provider = name
            key_var = _KEY_VARS.get(name, "")
            break

    # ── quota / out of credit ──
    if any(phrase in lowered for phrase in (
        "insufficient balance", "quota", "exceeded your current quota",
        "out of credit", "billing", "payment required",
        "insufficient_quota", "budget",
    )):
        return (f"your {provider} account is out of credit or over its quota. "
                "Top up the account, then continue the run")
    # ── bad or missing key ──
    if any(phrase in lowered for phrase in (
        "invalid api key", "invalid x-api-key", "invalid_api_key",
        "authentication", "unauthorized", "permission denied",
        "permission_error", "invalid_grant", "invalid_client",
        "forbidden", "not logged in",
    )):
        fix = f"Set {key_var} to a valid key" if key_var else "Check that the key is valid"
        return f"the {provider} key was refused. " + fix
    # ── rate limit ──
    if "rate limit" in lowered or "rate_limit" in lowered or re.search(r'(?<!\d)429(?!\d)', lowered):
        return (f"the {provider} API is rate-limiting this account. "
                "Wait a few minutes, then continue the run")
    # ── overloaded ──
    if "overloaded" in lowered or re.search(r'(?<!\d)529(?!\d)', lowered):
        return (f"the {provider} API is overloaded. "
                "Wait a few minutes, then continue the run")
    # ── network ──
    if any(phrase in lowered for phrase in (
        "econnrefused", "econnreset", "etimedout", "enotfound",
        "enetunreach", "ehostunreach", "socket hang up",
        "fetch failed", "network error", "connection error",
        "could not resolve host",
    )):
        return "a network error stopped the run. Check the connection, then continue the run"
    return None


def _route_error(error: str) -> str | None:
    """DSH's refusal of a route, in plain words: a provider no route serves
    (``NO_ADAPTER``) or a key set nowhere (``MISSING_CREDENTIAL``); None otherwise."""
    import re

    adapter = re.search(r'NO_ADAPTER: no adapter registered for provider "([^"]+)"', error)
    if adapter:
        return (f"no provider {adapter.group(1)!r} is defined. Declare it under provider_config in "
                "the refactory.workers.json the run reads (see Models), or choose a defined one "
                "with `refactory model set`; `refactory doctor` checks the route; then continue "
                "the run")
    missing = re.search(r"MISSING_CREDENTIAL: .*?(?:store|export) ([A-Z][A-Z0-9_]*)", error)
    if missing:
        from refactory_dsh.dsh_profile import model_home

        name = missing.group(1)
        return (f"the key {name} is not set. Add {name}=<your key> to {model_home() / '.env'} "
                "(or save it in Settings → Models), then continue the run")
    return None


def _plain_error(error: str) -> str:
    """Translate internal error phrasing to plain language."""
    route = _route_error(error)
    if route is not None:
        return route
    provider = _provider_error(error)
    if provider is not None:
        return provider
    if "the driver moved" in error:
        error = error.replace(
            "the driver moved",
            "refactory's own code changed while the run was in progress",
        )
    import re
    error = re.sub(r'^[\w_]+:\s*', '', error)
    return error


def unrecorded_stop(workdir: Path, code: int) -> str:
    """The line a run that exited ``code`` without an ending of its own says, or ''. Such
    a run stopped before it recorded any status -- DSH itself refused to start it, as with
    ``NO_ADAPTER`` (no route serves the provider) -- so only DSH's own lines above say
    what happened; this one says what checks a model route."""
    status = str(_json(Path(workdir) / ".refactory" / "spine-status.json").get("status") or "")
    # Only a run that recorded no status at all: one that is running, ready, refused at a
    # gate or stopped says so itself, and an interrupt (130) is the person's own.
    if code in (0, 130) or status:
        return ""
    return (f"refactory: The run stopped before recording why (exit {code}); see the lines "
            "above. For a model-route error, run `refactory doctor`.")


def continue_command(workdir: Path, status: str, config: dict[str, Any]) -> str:
    """The one command that continues a stopped run: its own resume command
    (``run-config.json``), acknowledging a failure when the run failed."""
    command = str(config.get("resume_command") or f"refactory graph-control resume --run {workdir}")
    if status == "failed" and "graph-control resume" in command:
        command += " --acknowledge-failure"
    return command


def say_draft(workdir: Path, *, stream: Any = None) -> bool:
    """Print a run's draft line (`draft_summary`) on ``stream`` (stderr by default), as
    the last line a walker's main says for a run that delivered a draft. Whether it did."""
    import sys

    line = draft_summary(workdir)
    if line:
        print(line, file=stream if stream is not None else sys.stderr, flush=True)
    return bool(line)


#: The markers around the record `stamp_report` puts first in the run's report.
_OUTCOME_START = "<!-- run-outcome -->"
_OUTCOME_END = "<!-- /run-outcome -->"


def record_lines(workdir: Path, said: str) -> list[str]:
    """What the run's records say that its ending (``said``) does not already: the builds
    and checks (`checks_line`), the authored cases that failed on an earlier attempt and
    were not run again, and the corrections the person gave with how many of their
    points the judge found met (a message the person numbered counts once for each
    number), and what delivery did with the result
    (`delivery.RECORD`): a pull request opened, or the work kept local and why."""
    from refactory_dsh import delivery, judges
    from refactory_dsh.design_ops import gate_corrections_due

    workdir = Path(workdir)
    lines: list[str] = []
    facts = _json(workdir / "facts.json")
    checks = checks_line(workdir, facts, _json(workdir / "create.json"))
    if checks != "no check recorded" and checks not in said:
        lines.append(f"Builds and checks: {checks}")
    from refactory_dsh import success_author

    # A case the success author wrote is retired -- shown here in full and never run
    # again -- when the tool failed it, or unjudged when the package's code held its
    # text (`success_author._retire`): the checks line above is silent on both. A run
    # from before the reason was kept says only that they were retired.
    retired: dict[str, list[str]] = {}
    for path in sorted((workdir / success_author.RETIRED).glob("*")):
        if path.is_dir():
            why = str(_json(path / success_author.RETIRED_WHY).get("why") or "")
            retired.setdefault(why, []).append(path.name)
    where = f"(advisory; see {success_author.RETIRED}/ in the run folder)"
    for why, names in retired.items():
        said_as = {"failed": "Failed earlier and not run again",
                   "leaked": "Retired without being judged, because the package's code "
                             "already held the case's text"}.get(why, "Retired earlier and "
                                                                 "not run again")
        lines.append(f"{said_as}: {len(names)} authored case(s), {', '.join(names)} {where}")
    _approval, given = gate_corrections_due(workdir)
    judged = [item for item in _json(workdir / judges.OVERWATCH_VERDICT).get("corrections") or []
              if isinstance(item, dict)]
    if given or judged:
        met = sum(1 for item in judged if item.get("met") is True)
        count = sum(len(re.findall(r"(?m)^\d+[.)]\s", text)) or 1 for _key, text in given)
        lines.append(f"Corrections: {count} given by the person"
                     + (f"; the judge found {met} of {len(judged)} points met"
                        if judged else "; the judge judged none"))
    delivered = _json(workdir / delivery.RECORD)
    if delivered.get("status"):
        pull = str(delivered.get("pull_request") or "")
        why = " ".join(str(delivered.get("why") or "").split())
        lines.append(f"Delivery: {delivered['status']}" + (f", {pull}" if pull else "")
                     + (f" ({why[:300]}{'…' if len(why) > 300 else ''})" if why else ""))
    return lines


def stamp_report(workdir: Path, said: str) -> None:
    """Put the run's own record first in its report (`FINAL_REPORT`), writing the report
    when the run has none (no CEO drove it), so every run that ends has one and its facts
    -- how it ended, the builds and checks, the corrections, where the result is -- are
    read from the records, not from a model's summary: that summary is written from the
    warnings of every attempt and may tell an earlier attempt's as the outcome. ``said``
    is the ending (`ending`); a report stamped before is re-stamped, never stamped twice."""
    report = Path(workdir) / FINAL_REPORT
    if not said:
        return
    text = report.read_text() if report.is_file() else ""
    if _OUTCOME_START in text and _OUTCOME_END in text:
        text = text[text.index(_OUTCOME_END) + len(_OUTCOME_END):].lstrip("\n")
    quoted = [f"> {line.strip()}" for line in [*said.splitlines(), *record_lines(workdir, said)]
              if line.strip() and str(report) not in line]
    if not quoted:
        return
    quoted[0] = quoted[0].replace("> refactory: ", "> ", 1)
    block = "\n".join([_OUTCOME_START, "**How the run ended** (the run's own record; it "
                        "decides where this report differs):", "", *quoted, _OUTCOME_END])
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(f"{block}\n\n{text}" if text else f"{block}\n")


def say(workdir: Path, *, stream: Any = None) -> bool:
    """Print the run's ending on ``stream`` (stderr: a walker main's stdout is its JSON),
    never failing the run that ended: an ending that cannot be read names the folder.
    Whether anything was printed."""
    import sys

    out = stream if stream is not None else sys.stderr
    try:
        said = ending(workdir)
    except Exception as exc:  # noqa: BLE001 -- the ending is a report, not the run
        said = f"refactory: could not write the run's ending ({type(exc).__name__}: {exc}); see {workdir}"
    else:
        try:
            stamp_report(workdir, said)
            said = ending(workdir)  # names the report this call may have written
        except Exception:  # noqa: BLE001 -- the report is not the run
            pass  # the report stays as the CEO wrote it; the ending is still said
    if said:
        print(said, file=out, flush=True)
    return bool(said)
