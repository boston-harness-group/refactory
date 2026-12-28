"""What a run says when it ends (`refactory_dsh.ending`): a finished create run names what
it built, the exact command to run it, where its results land and how its checks went; a
halted or draft run says why, where the work is kept and the one command to go on; any
other run says where its results are. `test_create_runtimes` checks the ending a real
create run prints on each runtime.
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from refactory_dsh import ending
from refactory_dsh.invocations import SELF_CHECK_RECORD

README = """# looped_counter

Counts to a target.

## How to run it

From the project folder: `refactory run looped_counter/counter --knob target=3`

## Outputs

Each run writes `state.json` to `.factory/interactive/looped_counter-counter/`.

## Limits

Counts only.
"""


_REAL_WHICH = shutil.which


def _which(on_path: bool):
    def which(name, *args, **kwargs):
        if name == "refactory":
            return "/usr/bin/refactory" if on_path else None
        return _REAL_WHICH(name, *args, **kwargs)
    return which


@pytest.fixture(autouse=True)
def _refactory_on_path(monkeypatch):
    monkeypatch.setattr(ending.shutil, "which", _which(True))


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))


def _create_run(tmp_path: Path, *, status: str = "done", facts: dict | None = None,
                created: dict | None = None) -> tuple[Path, Path]:
    project, run = tmp_path / "project", tmp_path / "run"
    package = project / ".factory" / "packages" / "looped_counter"
    _write(package / "README.md", README)
    _write(package / "ops.py", "def start(ctx):\n    return {}\n")
    _write(run / ".refactory" / "run-config.json", {
        "mode": "default_pack/create", "project": str(project),
        "resume_command": f"refactory graph-control resume --run {run}"})
    _write(run / ".refactory" / "spine-status.json", {"status": status})
    _write(run / "facts.json", {"name": "looped_counter", **(facts or {})})
    _write(run / "create.json", {"package": "looped_counter", **(created or {})})
    return project, run


def test_a_finished_create_run_says_what_how_where_and_how_it_went(tmp_path):
    project, run = _create_run(tmp_path, facts={
        "install_result": "installed", "registered": "looped_counter/counter",
        "package_path": str(tmp_path / "project/.factory/packages/looped_counter"),
        "smoke_score": 3.0, "smoke_ok": True})
    _write(run / SELF_CHECK_RECORD, "\n".join(json.dumps(entry) for entry in (
        {"attempt": 1, "outcome": "fixup"}, {"attempt": 1, "outcome": "pass"})) + "\n")
    _write(run / "check-record.json", {"status": "pass"})
    _write(run / ".refactory" / "final-report.md", "The CEO's whole report.\n" * 50)
    said = ending.ending(run).splitlines()
    installed = project / ".factory" / "packages" / "looped_counter"
    assert said[0] == ("refactory: Done. Package looped_counter installed "
                       "(self-check passed after 2 builds (1 fix-up) · the check passed · "
                       "checks scored 3).")
    assert said[1] == f"  Run it: cd {project} && refactory run looped_counter/counter --knob target=3"
    assert said[2] == f"  Installed at: {installed}"
    assert said[3].startswith(f"  Results: each run writes to {project}/.factory/interactive/"
                              "looped_counter-counter/ (--workdir picks another folder)")
    assert f"its README ({installed / 'README.md'}) lists the outputs" in said[3]
    assert "result/changes.patch" not in said[3]
    assert said[4] == f"  The run's full report: {run / '.refactory' / 'final-report.md'}"
    assert len(said) == 5


def test_the_run_command_is_typed_as_this_machine_runs_refactory(tmp_path, monkeypatch):
    """Without `refactory` on PATH the command names this checkout's launcher, so it runs
    as printed; a package whose README shows no command gets the bare form."""
    monkeypatch.setattr(ending.shutil, "which", _which(False))
    project, run = _create_run(tmp_path, facts={"install_result": "installed",
                                                "registered": "looped_counter/counter"})
    (project / ".factory/packages/looped_counter/README.md").write_text("# looped_counter\n")
    from refactory_dsh.paths import venv_bin
    assert f"&& {venv_bin() / 'refactory'} run looped_counter/counter" in ending.ending(run)


def test_a_package_that_changes_a_repository_says_its_patch_lands_in_the_run_folder(tmp_path):
    project, run = _create_run(tmp_path, facts={"install_result": "installed",
                                                "registered": "looped_counter/counter"})
    (project / ".factory/packages/looped_counter/ops.py").write_text(
        "from refactory_dsh import repo_change\n")
    assert "result/changes.patch" in ending.ending(run)


def test_a_draft_says_why_where_the_work_is_and_how_to_take_it(tmp_path):
    project, run = _create_run(tmp_path, status="halted", facts={
        "install_result": "draft",
        "install_note": "the reviews did not pass within the run's limits (2 rounds), so "
                        "nothing was installed"}, created={"commit": "abc1234def5678", "branch": "refactory/run-1"})
    repo = run / "package-repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    said = ending.ending(run).splitlines()
    assert said[0] == ("refactory: Draft — the reviews did not pass within the run's limits "
                       "(2 rounds), so nothing was installed.")
    assert said[1] == f"  Work kept: {repo} (branch refactory/run-1, commit abc1234def56)"
    destination = project / ".factory" / "packages" / "looped_counter"
    assert said[2] == (f"  Take the draft (installs it as it is, unreviewed): mkdir -p {destination} && "
                       f"git -C {repo} archive abc1234def5678 | tar -x -C {destination}")
    assert len(said) == 3


def test_the_take_command_installs_the_drafts_commit(tmp_path):
    """The printed command, run as printed, puts the draft's files in the project."""
    project, run = _create_run(tmp_path, status="halted", facts={"install_result": "draft"})
    repo = run / "package-repo"
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    (repo / "mode.py").write_text("# the draft\n")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                    "-c", "commit.gpgsign=false", "commit", "-q", "-m", "draft"], check=True)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    _write(run / "create.json", {"package": "looped_counter", "commit": commit})
    take = next(line for line in ending.ending(run).splitlines() if "Take the draft" in line)
    subprocess.run(take.split("): ", 1)[1], shell=True, check=True)
    assert (project / ".factory/packages/looped_counter/mode.py").read_text() == "# the draft\n"


def test_a_halted_create_run_says_why_and_the_command_that_continues_it(tmp_path):
    _project, run = _create_run(tmp_path, status="failed")
    _write(run / ".refactory" / "spine-status.json", {
        "status": "failed", "last_failure": {"node": "emit", "error": "the model\n timed out"}})
    said = ending.ending(run).splitlines()
    assert said == [
        "refactory: Halted — the model timed out.",
        f"  Continue: refactory graph-control resume --run {run} --acknowledge-failure",
        f"  Work kept: the run folder {run.resolve()}",
    ]


def test_a_run_waiting_at_a_gate_has_no_ending_yet(tmp_path):
    _project, run = _create_run(tmp_path, status="waiting_user")
    assert ending.ending(run) == ""
    _write(run / ".refactory" / "spine-status.json",
           {"status": "refused", "error": "gate 'gate_strategy' is waiting for a person"})
    assert ending.ending(run) == ""


def _built_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    _write(run / ".refactory" / "run-config.json", {"mode": "fix_pack/fix"})
    _write(run / ".refactory" / "spine-status.json", {"status": "done"})
    _write(run / "facts.json", {"name": "fix"})
    return run


def test_a_built_mode_on_a_copy_says_where_the_patch_is_and_how_to_apply_it(tmp_path):
    run = _built_run(tmp_path)
    _write(run / "result" / "changes.patch", "diff --git a/x b/x\n")
    apply = "Your folder /src was only read. To bring the change into your folder, run `cd /src && git apply p`."
    _write(run / "fix.json", {"patch": str(run / "result/changes.patch"), "apply": apply})
    said = ending.ending(run).splitlines()
    assert said == [
        "refactory: Done. fix_pack/fix finished.",
        f"  Results: the change is {run.resolve()}/result/changes.patch; the changed files are "
        f"under {run.resolve()}/result/files/",
        f"  Apply it: {apply}",
    ]


def test_a_built_mode_on_a_branch_names_the_branch(tmp_path):
    run = _built_run(tmp_path)
    _write(run / "fix.json", {"branch": "refactory/run-7", "target": "/src/repo", "head": "0123456789abcdef"})
    assert ending.ending(run).splitlines()[1] == \
        "  Results: the branch refactory/run-7 in /src/repo (head 0123456789ab)"


def test_a_built_mode_with_a_worktree_names_the_worktree_path(tmp_path):
    run = _built_run(tmp_path)
    wt = tmp_path / "worktree"
    wt.mkdir()
    _write(run / "fix.json", {"branch": "refactory/run-7", "target": "/src/repo", "head": "0123456789abcdef"})
    from refactory_dsh.invocations import WORKTREE_RECORD
    _write(run / WORKTREE_RECORD, {"path": str(wt), "branch": "refactory/run-7",
                                    "base": "abc", "head": "def", "target": "/src/repo", "run": str(run)})
    lines = ending.ending(run).splitlines()
    assert any(f"The files are in {wt}" in line for line in lines)


def test_a_built_mode_lists_the_files_it_made(tmp_path):
    run = _built_run(tmp_path)
    for name in ("summary.md", "scores.json"):
        _write(run / name, "x")
    assert ending.ending(run).splitlines()[1] == \
        f"  Results: in {run.resolve()}/: scores.json, summary.md"


def test_a_halted_built_mode_says_why_and_how_to_go_on(tmp_path):
    run = _built_run(tmp_path)
    _write(run / ".refactory" / "spine-status.json", {"status": "halted", "error": "gate_x halted the run"})
    said = ending.ending(run).splitlines()
    assert said[0] == "refactory: Halted — gate_x halted the run."
    assert said[1] == f"  Continue: refactory graph-control resume --run {run.resolve()}"


def test_say_prints_the_ending_and_never_fails_the_run(tmp_path, monkeypatch):
    run = _built_run(tmp_path)
    out = io.StringIO()
    assert ending.say(run, stream=out) is True
    assert out.getvalue().startswith("refactory: Done. fix_pack/fix finished.\n")
    monkeypatch.setattr(ending, "ending", lambda _run: 1 / 0)
    out = io.StringIO()
    assert ending.say(run, stream=out) is True
    assert "could not write the run's ending (ZeroDivisionError" in out.getvalue()


def test_a_draft_whose_run_ended_done_is_a_draft_not_a_built_package(tmp_path):
    """A create run that delivered a draft can end with its status done: the ending says
    draft, never that it built and installed the package."""
    _project, run = _create_run(tmp_path, status="done", facts={
        "install_result": "draft", "install_note": "the reviews did not pass within the run's limits"})
    said = ending.ending(run)
    assert said.startswith("refactory: Draft — the reviews did not pass") and "Done" not in said


def test_a_regressed_edit_shows_its_scores_and_says_regressed(tmp_path):
    _project, run = _create_run(tmp_path, facts={
        "install_result": "installed", "registered": "looped_counter/counter",
        "revision_of": "looped_counter/counter", "before_score": 3.0, "after_score": 2.0,
        "regressed": True})
    compared = [line for line in ending.ending(run).splitlines() if "Compared" in line]
    assert compared == ["  Compared: before: 3 · after: 2 · regressed"]


def test_a_design_draft_says_draft_and_why_its_check_failed(tmp_path):
    run = _built_run(tmp_path)
    _write(run / ".refactory" / "run-config.json", {"mode": "default_pack/design"})
    _write(run / "facts.json", {"draft_delivery": {
        "reason": "the review limit was reached", "check_failing": True,
        "check_failure": "tests/test_x.py::test_y failed", "unresolved": [{"text": "QA-1 still open"}]},
        "pull_request": "https://github.com/acme/app/pull/7"})
    said = ending.ending(run).splitlines()
    assert said[:3] == [
        "refactory: Draft — default_pack/design delivered a draft: the review limit was reached.",
        "  The check failed: tests/test_x.py::test_y failed",
        "  Unresolved: QA-1 still open"]
    assert "  Results: the pull request https://github.com/acme/app/pull/7" in said


def test_the_design_walkers_halted_run_ends_with_why_and_how_to_go_on(tmp_path, monkeypatch, capsys):
    """`python -m refactory_dsh.design` on a run that halts prints the halt and then the
    ending: why, where the work is and the walker's own resume command."""
    from refactory_dsh import design, nn

    def halted(self, workdir, **_kwargs):
        _write(Path(workdir) / ".refactory" / "spine-status.json",
               {"status": "halted", "error": "gate_check halted the run: out of attempts"})
        return nn.RunResult(exit_ok=False, halted=True, error="gate_check halted the run")

    monkeypatch.setattr(design.DesignMode, "run", halted)
    monkeypatch.setattr("refactory_dsh.model.require_model_choice", lambda client, **_kwargs: client)
    monkeypatch.setattr("refactory_dsh.workers.claude_code_preflight", lambda *_a, **_k: None)
    monkeypatch.chdir(tmp_path)
    assert design.main(["--name", "tool", "--brief", "a tool", "--check", "true", "--workdir", "run",
                        "--no-worktree"]) == 2
    said = capsys.readouterr().err.splitlines()
    start = said.index("refactory: Halted — gate_check halted the run: out of attempts.")
    assert said[start + 1] == f"  Continue: python -m refactory_dsh.design --resume {Path('run')}"


# ── golden tests: outcome-first, no raw JSON, no "advisory:", no node ids ──


def test_ending_first_line_is_outcome(tmp_path):
    """Every ending's first line must be the outcome, not paths or details."""
    # Installed package
    _p, run = _create_run(tmp_path, facts={"install_result": "installed",
                                           "registered": "looped_counter/counter",
                                           "smoke_score": 1.0, "smoke_ok": True})
    said = ending.ending(run).splitlines()
    assert said[0].startswith("refactory: Done.")

    # Halted
    _p2, run2 = _create_run(tmp_path / "h", status="failed")
    _write(run2 / ".refactory" / "spine-status.json",
           {"status": "failed", "error": "timeout"})
    said2 = ending.ending(run2).splitlines()
    assert said2[0].startswith("refactory: Halted")


def test_ending_no_raw_json_or_advisory(tmp_path):
    """Endings must not contain raw JSON blobs or 'advisory:' prefixes."""
    _p, run = _create_run(tmp_path, facts={"install_result": "installed",
                                           "registered": "looped_counter/counter",
                                           "smoke_score": 1.0, "smoke_ok": True})
    text = ending.ending(run)
    assert "{" not in text or "cd " in text  # curly braces only in shell commands
    assert "advisory:" not in text


def test_smoke_score_reads_as_plain_language(tmp_path):
    """'smoke score 1.0' must read as 'all checks passed' in the ending."""
    _p, run = _create_run(tmp_path, facts={"install_result": "installed",
                                           "smoke_score": 1.0, "smoke_ok": True})
    text = ending.ending(run)
    assert "all checks passed" in text
    assert "smoke score" not in text


def test_checks_line_partial_score(tmp_path):
    """A non-perfect smoke score says 'checks scored X', not 'smoke score X'."""
    _p, run = _create_run(tmp_path, facts={"install_result": "installed",
                                           "smoke_score": 0.75, "smoke_ok": True})
    text = ending.ending(run)
    assert "checks scored 0.75" in text
    assert "smoke score" not in text


def test_the_self_check_line_counts_every_build_and_fix_up(tmp_path):
    """ea2 built 7 times (6 fix-ups, 2 of them sent back, 4 inline) and the line said
    "after 2 fix-ups"; it says what the run's own record holds."""
    _p, run = _create_run(tmp_path, facts={"install_result": "installed",
                                           "smoke_score": 1.0, "smoke_ok": True})
    outcomes = ["fixup_inline", "fixup_inline", "fixup", "fixup_inline", "fixup",
                "fixup_inline", "pass"]
    _write(run / SELF_CHECK_RECORD, "\n".join(
        json.dumps({"attempt": 1, "commit": f"c{i}", "outcome": outcome})
        for i, outcome in enumerate(outcomes)) + "\n")
    line = ending.checks_line(run, json.loads((run / "facts.json").read_text()), {})
    assert line.startswith("self-check passed after 7 builds (6 fix-ups) ·"), line
    _write(run / SELF_CHECK_RECORD, json.dumps({"attempt": 2, "outcome": "pass"}) + "\n")
    line = ending.checks_line(run, json.loads((run / "facts.json").read_text()), {})
    assert line.startswith("self-check passed after 1 build ·"), line
    # An emission that changed nothing counts as a build; fix-ups exclude it.
    _write(run / SELF_CHECK_RECORD, "\n".join(json.dumps(entry) for entry in (
        {"attempt": 1, "outcome": "empty_diff_fixup"}, {"attempt": 1, "outcome": "fixup"},
        {"attempt": 1, "outcome": "pass"})) + "\n")
    line = ending.checks_line(run, json.loads((run / "facts.json").read_text()), {})
    assert line.startswith("self-check passed after 3 builds (1 fix-up) ·"), line


def test_empty_diff_fixup_counts_as_a_build(tmp_path):
    """An empty_diff_fixup emitted code (the builder ran), so it is a build, matching the
    narration's attempt count. It is not a fix-up: nothing was actually fixed."""
    _p, run = _create_run(tmp_path, facts={"install_result": "installed",
                                           "smoke_score": 1.0, "smoke_ok": True})
    _write(run / SELF_CHECK_RECORD, "\n".join(json.dumps(entry) for entry in (
        {"attempt": 1, "outcome": "empty_diff_fixup"},
        {"attempt": 1, "outcome": "pass"})) + "\n")
    line = ending.checks_line(run, json.loads((run / "facts.json").read_text()), {})
    assert "after 2 builds" in line, line
    assert "fix-up" not in line, line


def test_an_unscored_mode_is_never_said_to_score_0(tmp_path):
    """An unscored mode's smoke score is a placeholder 0.0 (`smoke.json` "scored": false):
    neither the ending nor the run summary reports it as a score."""
    from refactory_dsh.interactive import run_summary

    _p, run = _create_run(tmp_path, facts={"install_result": "installed",
                                           "smoke_score": 0.0, "smoke_ok": True})
    _write(run / "smoke.json", {"ok": True, "score": 0.0, "scored": False})
    text = ending.ending(run)
    assert "scored 0.0" not in text and "the smoke ran (not scored)" in text, text
    assert "scored 0.0" not in run_summary(run)
    assert "not scored" in run_summary(run)
    # A scored mode's 0.0 is still said.
    _write(run / "smoke.json", {"ok": True, "score": 0.0, "scored": True})
    assert "checks scored 0" in ending.ending(run)
    assert "checks scored 0" in run_summary(run)


def test_unscored_mode_ending_names_open_findings(tmp_path):
    """An unscored mode with an open platform-case finding names it in the ending,
    not just 'the smoke ran (not scored)'.

    Mutation: removing the ``open_findings`` check from the unscored branch makes the
    ending say 'the smoke ran (not scored)' even with an open finding."""
    from refactory_dsh import platform_cases

    _p, run = _create_run(tmp_path, facts={"install_result": "installed",
                                           "smoke_score": 0.0, "smoke_ok": True})
    _write(run / "smoke.json", {"ok": True, "score": 0.0, "scored": False})
    _write(run / platform_cases.RECEIPT, {"cases": [
        {"family": "long_text", "name": "long text (repo)", "status": "finding",
         "reason": "crash on long text"},
    ]})
    text = ending.ending(run)
    assert "open platform-case finding" in text, text
    assert "long text (repo)" in text, text
    assert "not scored" not in text, text


def test_ending_does_not_say_all_checks_passed_with_inconclusive_cases(tmp_path):
    """When a platform case could not run (inconclusive) and the ending would otherwise
    say "all checks passed", it says "N platform case(s) could not run" instead.

    Mutation: removing the ``inconclusive_count`` check makes the ending say
    "all checks passed" even with an inconclusive case."""
    from refactory_dsh import platform_cases

    _p, run = _create_run(tmp_path, facts={"install_result": "installed",
                                           "smoke_score": 1.0, "smoke_ok": True})
    _write(run / "smoke.json", {"ok": True, "score": 1.0, "scored": True})
    _write(run / platform_cases.RECEIPT, {"cases": [
        {"family": "crash", "name": "crash", "status": "pass", "reason": "stopped"},
        {"family": "long_text", "name": "long text (repo)", "status": "inconclusive",
         "reason": "the case was stopped before it ended"},
    ]})
    text = ending.ending(run)
    assert "all checks passed" not in text, text
    assert "1 platform case could not run" in text, text


def test_run_summary_does_not_say_all_checks_passed_with_inconclusive_cases(tmp_path):
    """The interactive summary line also says a platform case could not run instead of
    "all checks passed", scored or not.

    Mutation: dropping ``could_not_run_line`` from ``run_summary`` makes it say
    "all checks passed"."""
    from refactory_dsh import platform_cases
    from refactory_dsh.interactive import run_summary

    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / "facts.json").write_text(json.dumps({
        "name": "my_tool", "install_result": "installed", "files": ["a.py"],
        "smoke_score": 1.0, "smoke_ok": True, "package_path": "/tmp/pkg/my_tool"}))
    _write(workdir / "smoke.json", {"ok": True, "score": 1.0, "scored": True})
    _write(workdir / platform_cases.RECEIPT, {"cases": [
        {"family": "long_text", "name": "long text (repo)", "status": "inconclusive",
         "reason": "the case was stopped before it ended"}]})
    text = run_summary(workdir)
    assert "all checks passed" not in text, text
    assert "1 platform case could not run" in text, text


def test_driver_moved_reads_as_plain_language(tmp_path):
    _p, run = _create_run(tmp_path, status="failed")
    _write(run / ".refactory" / "spine-status.json",
           {"status": "failed", "error": "overwatch: the driver moved since run started"})
    text = ending.ending(run)
    assert "refactory's own code changed while the run was in progress" in text
    assert "the driver moved" not in text


def test_run_summary_is_plain_not_json(tmp_path):
    """The run summary is a plain-language line, not a JSON blob."""
    from refactory_dsh.interactive import run_summary

    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / "facts.json").write_text(json.dumps({
        "name": "my_tool", "install_result": "installed", "files": ["a.py", "b.py", "c.py"],
        "smoke_score": 1.0, "smoke_ok": True,
        "package_path": "/tmp/pkg/my_tool",
    }))
    line = run_summary(workdir)
    assert line == "refactory: package my_tool installed (3 files, all checks passed)"
    assert "{" not in line


def test_run_warnings_no_node_id_or_advisory(tmp_path):
    """Warnings have a 'Warning:' prefix, no node ids, no 'advisory:' stacking."""
    from refactory_dsh.interactive import run_warnings
    from refactory_dsh import live

    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / ".refactory").mkdir()
    live.emit(workdir, "run_warning", node_id="overwatch",
              state="warning", summary="refactory: run warning: advisory: a problem happened")
    text = run_warnings(workdir)
    assert "Warning:" in text
    assert "overwatch:" not in text
    assert "advisory:" not in text
    assert "run warning:" not in text
    assert "A problem happened" in text


def test_stale_warnings_from_earlier_rounds_are_not_shown(tmp_path):
    """When a later build contradicts an earlier warning, only the final round's
    warnings appear in the ending."""
    from refactory_dsh.interactive import run_warnings
    from refactory_dsh import live

    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / ".refactory").mkdir()
    live.emit(workdir, "node_started", node_id="emit", state="running", summary="attempt 1")
    live.emit(workdir, "run_warning", node_id="overwatch",
              state="warning", summary="refactory: run warning: stale problem from round 1")
    live.emit(workdir, "node_started", node_id="emit", state="running", summary="attempt 2")
    live.emit(workdir, "run_warning", node_id="overwatch",
              state="warning", summary="refactory: run warning: current problem from round 2")
    text = run_warnings(workdir)
    assert "Current problem from round 2" in text
    assert "stale" not in text.lower()


def test_pre_loop_warning_survives_later_rounds(tmp_path):
    """A warning emitted before the build loop (a pre-loop or intake warning) survives
    regardless of how many rounds follow."""
    from refactory_dsh.interactive import run_warnings
    from refactory_dsh import live

    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / ".refactory").mkdir()
    live.emit(workdir, "run_warning", node_id="prepare",
              state="warning", summary="refactory: run warning: target has uncommitted changes")
    live.emit(workdir, "node_started", node_id="emit", state="running", summary="attempt 1")
    live.emit(workdir, "run_warning", node_id="check",
              state="warning", summary="refactory: run warning: stale check warning")
    live.emit(workdir, "node_started", node_id="emit", state="running", summary="attempt 2")
    live.emit(workdir, "run_warning", node_id="check",
              state="warning", summary="refactory: run warning: current check warning")
    text = run_warnings(workdir)
    assert "Target has uncommitted changes" in text
    assert "Current check warning" in text
    assert "stale" not in text.lower()


# ── provider error mapping ────────────────────────────────────────────────────


@pytest.mark.parametrize("error,expect", [
    ("dsh: QUOTA: Insufficient Balance (request id: req-abc123)",
     "your model provider account is out of credit"),
    ("model completion failed (exit 1): dsh: worker failed: API Error: 402 Payment Required "
     "(anthropic, request_id: req-456)",
     "your Anthropic account is out of credit"),
    ("exceeded your current quota (openai)",
     "your OpenAI account is out of credit"),
    ("model completion failed (exit 1): dsh: worker failed: API Error: 401 Unauthorized "
     "(deepseek, request_id: req-789)",
     "the DeepSeek key was refused"),
    ("authentication_error: invalid x-api-key (anthropic)",
     "the Anthropic key was refused"),
    ("permission_error: Your API key does not have permission",
     "key was refused"),
    ("API Error: 429 rate_limit_error (anthropic, request_id: req-012)",
     "rate-limiting"),
    ("model completion failed: dsh: worker failed: 429 Too Many Requests",
     "rate-limiting"),
    ("API Error: 529 overloaded_error (anthropic)",
     "overloaded"),
    ("Error: fetch failed (econnrefused)",
     "network error stopped the run"),
    ("getaddrinfo ENOTFOUND api.deepseek.com",
     "network error stopped the run"),
    ("invalid_grant: google oauth token refresh failed",
     "the Google key was refused"),
    # env var named in key-refused messages
    ("API Error: 401 Unauthorized (deepseek, request_id: req-001)",
     "Set DEEPSEEK_API_KEY to a valid key"),
    ("authentication_error: invalid x-api-key (anthropic)",
     "Set ANTHROPIC_API_KEY to a valid key"),
])
def test_provider_error_is_plain_language(tmp_path, error, expect):
    """Each provider failure class reaches the person as a plain-language line
    with the provider named and the action to take, never the raw error text."""
    _p, run = _create_run(tmp_path, status="failed")
    _write(run / ".refactory" / "spine-status.json",
           {"status": "failed", "last_failure": {"node": "emit", "error": error}})
    said = ending.ending(run)
    assert expect in said
    assert "Continue:" in said


def test_provider_error_does_not_show_request_id(tmp_path):
    """The request id stays in the run log, not the ending's first line."""
    _p, run = _create_run(tmp_path, status="failed")
    _write(run / ".refactory" / "spine-status.json",
           {"status": "failed", "last_failure": {
               "node": "emit",
               "error": "dsh: QUOTA: Insufficient Balance (request id: req-abc123)"}})
    said = ending.ending(run)
    assert "req-abc123" not in said
