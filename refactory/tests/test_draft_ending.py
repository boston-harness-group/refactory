"""A run that delivers a draft says so truthfully, and exits `EXIT_DELIVERED_DRAFT` (4).

The readme5 create (2026-12-10) exhausted its check attempts and delivered its best
attempt as a draft: its ending said "Draft … Choose: install as-is …", and then its last
line said "refactory: package game24_pack installed (6 files)", read from the ``name``
fact alone. Nothing was installed, and `refactory run --mode create` exited 0. The facts
below are that run's, recorded, with its paths moved under the test's folder.

A draft's last line says it is a draft, where it is and the command that takes it, and
never "installed"; the spine's exit code is 4 for a draft (create, edit, design), as the
walker's mains already return, and 0 for an installed package that passed. The callers
that read that exit (the console's `run`, which the GUI and the CEO's tool call, and the
supervisor a `graph-control resume` starts) treat it as a finished run, flagged.
"""
from __future__ import annotations

import json
import os
import signal
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from refactory_dsh import ending, interactive
from refactory_dsh.package_delivery import EXIT_DELIVERED_DRAFT


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))


@pytest.fixture(autouse=True)
def _refactory_on_path(monkeypatch):
    real = ending.shutil.which
    monkeypatch.setattr(ending.shutil, "which",
                        lambda name, *a, **k: "/usr/bin/refactory" if name == "refactory" else real(name, *a, **k))


#: The readme5 create's ``facts.json``, as recorded (`/home/lab/...` moved under the test).
FILES = ["README.md", "__init__.py", "mode.py", "ops.py", "tests/test_mode.py", "tests/test_ops.py"]


def _package_run(tmp_path: Path, *, mode: str = "default_pack/create", result: str = "delivered-draft",
                 extra: dict | None = None) -> tuple[Path, Path, Path]:
    """A finished create (or edit) run folder with the readme5 run's recorded facts."""
    project = tmp_path / "refactory-projects" / "game24_pack"
    run = tmp_path / "my-harnesses" / ".factory" / "interactive" / mode.replace("/", "-")
    draft = run / "delivered" / "game24_pack"
    installed = project / ".factory" / "packages" / "game24_pack"
    facts = {"name": "game24_pack", "install_result": result, "files": FILES,
             "package_path": str(installed), "smoke_score": None, **(extra or {})}
    created = {"package": "game24_pack", "installed": result == "installed", "install_result": result,
               "package_path": str(installed)}
    if result == "delivered-draft":
        facts["draft_path"] = created["draft_path"] = str(draft)
        created["draft"] = True
        created["draft_reason"] = "check attempts exhausted after 3 check failure(s)"
        for name in FILES:
            _write(draft / name, "# draft\n")
    else:
        for name in FILES:
            _write(installed / name, "# installed\n")
    _write(run / "facts.json", facts)
    _write(run / "create.json", created)
    _write(run / ".refactory" / "spine-status.json", {"status": "done"})
    _write(run / ".refactory" / "run-config.json", {
        "mode": mode, "project": str(project),
        "resume_command": f"refactory graph-control resume --run {run}"})
    return project, run, draft


def _design_draft_run(tmp_path: Path) -> Path:
    run = tmp_path / "design-run"
    _write(run / ".refactory" / "spine-status.json", {"status": "done"})
    _write(run / ".refactory" / "run-config.json", {"mode": "default_pack/design"})
    _write(run / "facts.json", {
        "name": "wordcount", "files": ["wc.py", "test_wc.py"],
        "pull_request": "https://github.com/acme/wordcount/pull/7",
        "delivery_result": "draft: https://github.com/acme/wordcount/pull/7",
        "draft_delivery": {"reason": "the review limit was reached", "unresolved": [{"text": "QA-1 open"}]}})
    return run


def _last_words(run: Path, capsys, code: int = 0) -> list[str]:
    interactive.say_end(run, code)
    out = capsys.readouterr()
    return [line for line in (out.err + out.out).splitlines() if line.strip()]


# ── the last line ────────────────────────────────────────────────────────────────────────


def test_a_delivered_drafts_last_line_says_draft_where_and_how_never_installed(tmp_path, capsys):
    """The readme5 create's facts: the last line it prints says it is a draft, where the
    draft is and the command that installs it; no line says it was installed."""
    project, run, draft = _package_run(tmp_path)
    said = _last_words(run, capsys)
    last = said[-1]
    assert last.startswith("refactory: draft — game24_pack was not installed"), last
    assert f"the draft is at {draft}" in last
    assert f"install it as-is: refactory package add {draft} --project {project}" in last
    assert not any("installed (" in line for line in said), said
    assert said[0] == "refactory: Draft — check attempts exhausted after 3 check failure(s)."


def test_an_edits_delivered_draft_never_says_revised(tmp_path, capsys):
    """An edit's draft is not a revision that was installed either."""
    _p, run, draft = _package_run(tmp_path, mode="default_pack/edit",
                                  extra={"revision_of": "game24_pack/solve"})
    said = _last_words(run, capsys)
    assert said[-1].startswith("refactory: draft — game24_pack was not installed"), said[-1]
    assert not any("revised game24_pack/solve" in line or "installed (" in line for line in said)


def test_a_design_drafts_last_line_says_draft_never_installed(tmp_path, capsys):
    """The readme5 design ended "refactory: package wordcount installed (2 files)": a design
    installs no package. A draft pull request's last line says draft, and where it is."""
    run = _design_draft_run(tmp_path)
    said = _last_words(run, capsys)
    assert said[-1] == ("refactory: draft — default_pack/design delivered a draft, not a finished change: "
                        "the pull request https://github.com/acme/wordcount/pull/7"), said[-1]
    assert not any("installed" in line for line in said), said


def test_a_finished_design_never_says_a_package_was_installed(tmp_path):
    run = _design_draft_run(tmp_path)
    facts = json.loads((run / "facts.json").read_text())
    del facts["draft_delivery"]
    facts["delivery_result"] = "opened: https://github.com/acme/wordcount/pull/7"
    _write(run / "facts.json", facts)
    line = interactive.run_summary(run)
    assert "installed" not in line, line
    assert line.startswith("refactory: wordcount finished (2 files)"), line


def test_an_installed_pass_still_says_installed(tmp_path, capsys):
    project, run, _draft = _package_run(tmp_path, result="installed", extra={"smoke_score": 1.0, "smoke_ok": True})
    said = _last_words(run, capsys)
    assert said[-1] == "refactory: package game24_pack installed (6 files, all checks passed)", said
    assert said[0].startswith("refactory: Done. Package game24_pack installed")


def test_a_run_with_no_install_result_is_never_said_installed(tmp_path):
    """"installed" is read from ``install_result`` only, never from the ``name`` fact."""
    _p, run, _d = _package_run(tmp_path, result="installed")
    facts = json.loads((run / "facts.json").read_text())
    del facts["install_result"]
    _write(run / "facts.json", facts)
    _write(run / "create.json", {"package": "game24_pack"})
    assert "installed" not in interactive.run_summary(run)


# ── the exit code ────────────────────────────────────────────────────────────────────────


def _main_exit(run: Path, monkeypatch, mode: str) -> int:
    """`refactory run --mode …`'s exit: `interactive.main` over a run that recorded ``run``'s
    facts and whose owner exited 0 (the spine said done)."""
    monkeypatch.setattr(interactive, "run", lambda *a, **k: 0)
    return interactive.main([mode, "--workdir", str(run), "--headless"])


@pytest.mark.parametrize("mode", ["default_pack/create", "default_pack/edit"])
def test_a_delivered_draft_exits_4_on_the_spine(tmp_path, monkeypatch, mode):
    _p, run, _d = _package_run(tmp_path, mode=mode)
    assert _main_exit(run, monkeypatch, mode) == EXIT_DELIVERED_DRAFT == 4


def test_a_design_draft_exits_4_on_the_spine(tmp_path, monkeypatch):
    run = _design_draft_run(tmp_path)
    assert _main_exit(run, monkeypatch, "default_pack/design") == 4


@pytest.mark.parametrize("mode", ["default_pack/create", "default_pack/edit"])
def test_an_installed_pass_exits_0(tmp_path, monkeypatch, mode):
    _p, run, _d = _package_run(tmp_path, mode=mode, result="installed")
    assert _main_exit(run, monkeypatch, mode) == 0


def test_a_stopped_run_keeps_its_own_exit(tmp_path, monkeypatch):
    """A draft's 4 is for a run that finished; a run that stopped keeps its code."""
    _p, run, _d = _package_run(tmp_path)
    monkeypatch.setattr(interactive, "run", lambda *a, **k: 2)
    assert interactive.main(["default_pack/create", "--workdir", str(run), "--headless"]) == 2


def test_the_design_walker_exits_4_for_a_draft_pull_request(tmp_path, monkeypatch):
    """Both runtimes: `python -m refactory_dsh.design` returns 4 for a draft, as the
    walker's create and edit mains already do."""
    from refactory_dsh import design, nn

    def drafted(self, workdir, **_kwargs):
        facts = json.loads((_design_draft_run(tmp_path / "src") / "facts.json").read_text())
        _write(Path(workdir) / "facts.json", facts)
        _write(Path(workdir) / ".refactory" / "spine-status.json", {"status": "done"})
        return nn.RunResult(exit_ok=True, facts=facts)

    monkeypatch.setattr(design.DesignMode, "run", drafted)
    monkeypatch.setattr("refactory_dsh.model.require_model_choice", lambda client, **_kwargs: client)
    monkeypatch.setattr("refactory_dsh.workers.claude_code_preflight", lambda *_a, **_k: None)
    monkeypatch.chdir(tmp_path)
    assert design.main(["--name", "wordcount", "--brief", "a tool", "--check", "true", "--workdir", "run",
                        "--no-worktree"]) == EXIT_DELIVERED_DRAFT


# ── the callers that read the exit ──────────────────────────────────────────────────────


def test_the_console_run_reports_a_draft_as_finished_and_flagged_not_a_failure(tmp_path, monkeypatch, capsys):
    """console `run` (what the GUI bridge and the CEO's tool call): exit 4 is a finished
    run that delivered a draft, ok, with the run's own draft line; the console exits 0."""
    from refactory_dsh import console, owned_process

    _p, run, _d = _package_run(tmp_path)
    interactive.say_end(run, 0)
    printed = capsys.readouterr().out

    def finished(argv, **kwargs):
        return SimpleNamespace(returncode=EXIT_DELIVERED_DRAFT, stdout=printed, stderr="a log line")

    monkeypatch.setattr(owned_process, "run_owned", finished)
    assert console.main(["run", "default_pack/create", "--workdir", str(run)]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert (answer["ok"], answer["draft"], answer["outcome"], answer["exit_code"]) == (True, True, "draft", 4)
    assert answer["draft_note"].startswith("refactory: draft — game24_pack was not installed")
    assert "error" not in answer
    assert answer["run"]["state"] == "finished"


def test_a_resumed_owner_that_delivers_a_draft_is_not_a_failed_start(tmp_path):
    """The supervisor `graph-control resume` starts: an owner that finished with a draft
    (exit 4) before the status it read changed is not "resume consumed but child failed"."""
    import hashlib

    from refactory_dsh import recovery, run_state
    from refactory_dsh import supervisor as sv
    from unittest.mock import patch

    _p, run, _d = _package_run(tmp_path)
    checkpoint = run / ".refactory" / "spine-checkpoint.json"
    _write(checkpoint, {"status": "done", "run_id": str(run), "graph": {"name": "default_pack-create"}})
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    _write(run / ".refactory" / "invocation.json", {"id": "test-inv"})
    starts = []

    class Finished:
        pid, returncode = 40001, EXIT_DELIVERED_DRAFT

        def wait(self):
            pass

        def poll(self):
            return self.returncode

    def start(root):
        starts.append(root)
        if len(starts) == 1:  # the first owner stopped; the person asks to resume
            _write(root / ".refactory" / "resume-pending.json", {"at": "2026-12-10T00:00:00+00:00",
                                                                 "checkpoint_sha256": sha})
        return Finished()

    with patch.object(sv, "_start_child", side_effect=start), \
            patch.object(recovery, "prepare", side_effect=lambda r, name, **kw: r / "graphs"):
        sv.supervise(run, max_respawns=3)
    assert len(starts) == 2
    assert not (run / ".refactory" / "start-failure.json").exists()
    assert run_state.read_supervision_history(run) == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_graph_control_resume_of_a_run_that_ends_in_a_draft_finishes_cleanly(tmp_path):
    """`refactory graph-control resume`, end to end through the real `recovery.start` and the
    detached supervisor it launches: the resumed owner finishes the run with a draft and
    exits 4; the supervisor stops there, records no failed start and respawns nothing, and
    the run reads finished."""
    from refactory_dsh import console, graph_control, run_state
    from refactory_dsh.recovery import fingerprint

    _p, run, _d = _package_run(tmp_path)
    _p.mkdir(parents=True, exist_ok=True)
    # The resumed owner: it ends the run as the readme5 create did, and exits 4.
    owner = textwrap.dedent(f"""
        import json, pathlib, sys
        root = pathlib.Path({str(run)!r})
        (root / ".refactory" / "spine-status.json").write_text(json.dumps({{"status": "done"}}))
        (root / "owner-ran").write_text(" ".join(sys.argv[1:]))
        sys.exit({EXIT_DELIVERED_DRAFT})
    """)
    source = run / "mode.py"
    source.write_text("answer = 42\n")
    config = json.loads((run / ".refactory" / "run-config.json").read_text())
    config.update({"owner_argv": ["-c", owner], "configuration_fingerprints": {str(source): fingerprint(source)}})
    _write(run / ".refactory" / "run-config.json", config)
    _write(run / ".refactory" / "spine-status.json", {"status": "halted"})
    _write(run / ".refactory" / "spine-checkpoint.json", {
        "run_id": str(run), "graph": {"name": "default_pack-create"}, "status": "halted",
        "owner_pid": 2 ** 22 + 12345, "file_fingerprints": {}})
    _write(run / ".refactory" / "invocation.json", {"id": "test-inv"})

    queued = graph_control.request(run, "resume")
    assert queued["status"] == "queued", queued
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            os.kill(queued["pid"], 0)
        except ProcessLookupError:
            break
        try:  # reap it when it is ours
            if os.waitpid(queued["pid"], os.WNOHANG)[0]:
                break
        except ChildProcessError:
            pass
        time.sleep(0.1)
    else:
        os.kill(queued["pid"], signal.SIGKILL)
        pytest.fail("the supervisor did not finish within 30 s")
    log = (run / ".refactory" / "supervisor.log").read_text(errors="replace") if (
        run / ".refactory" / "supervisor.log").exists() else ""
    assert (run / "owner-ran").exists(), log
    assert not (run / ".refactory" / "start-failure.json").exists(), log
    assert run_state.read_supervision_history(run) == [], log
    assert console.status(run)["state"] == "finished"
