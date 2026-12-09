"""`refactory run` from an agent's shell is run by the run's own process (`agent_commands`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from refactory_dsh import agent_commands


@pytest.fixture
def agent_shell(tmp_path, monkeypatch):
    """An agent's tool home, as `workers.write_patch` gives its shell."""
    tool_home = tmp_path / "work" / ".refactory" / "dsh-home"
    tool_home.mkdir(parents=True)
    monkeypatch.setenv("DSH_HOME", str(tool_home))
    monkeypatch.chdir(tmp_path / "work")
    return tool_home


def _fake_refactory(monkeypatch, script: str) -> None:
    monkeypatch.setattr(agent_commands, "_command",
                        lambda argv: [sys.executable, "-c", script, *argv])


def test_run_from_an_agent_shell_is_run_by_the_runs_process(agent_shell, tmp_path, monkeypatch, capsys):
    """The shell leaves the command; the run's process runs it in the shell's folder with
    the shell's project and relays its output and exit code. Mutation: `delegate`
    returning None (running in the shell) fails this."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    _fake_refactory(monkeypatch, "import os, sys; print('served', sys.argv[1:], os.getcwd(), "
                                 "os.environ['REFACTORY_PROJECT']); sys.exit(3)")
    with agent_commands.serve(agent_shell):
        code = agent_commands.delegate(["run", "pkg/mode", "--knob", "x=1"])
    out = capsys.readouterr().out
    assert code == 3
    assert "served ['run', 'pkg/mode', '--knob', 'x=1']" in out
    assert str(tmp_path / "work") in out and str(project) in out
    left = {p.name for p in agent_commands.requests_dir(agent_shell).iterdir()}
    assert not left - {agent_commands.ALIVE}, left


def test_only_run_is_served(agent_shell, monkeypatch):
    """Another verb is not delegated, and a request for one is refused by the service."""
    assert agent_commands.delegate(["status"]) is None
    _fake_refactory(monkeypatch, "raise SystemExit(0)")
    folder = agent_commands.requests_dir(agent_shell)
    with agent_commands.serve(agent_shell):
        (folder / "x.request").write_text(json.dumps(
            {"argv": ["package", "add", "y"], "cwd": str(Path.cwd()), "project": ""}))
        for _ in range(100):
            if (folder / "x.result").exists():
                break
            import time
            time.sleep(0.05)
    assert json.loads((folder / "x.result").read_text())["code"] == 2
    assert "only `refactory run`" in (folder / "x.log").read_text()


def test_without_a_live_service_the_command_runs_here(agent_shell):
    """Outside an agent's working time (or outside an agent's shell) nothing changes."""
    assert agent_commands.delegate(["run", "pkg/mode"]) is None
    with agent_commands.serve(agent_shell):
        pass
    assert agent_commands.delegate(["run", "pkg/mode"]) is None


def test_the_cli_hands_run_to_the_service(agent_shell, monkeypatch):
    """`refactory run` (and the `ceo` alias) go through `delegate` first."""
    from refactory_dsh import cli

    seen: list[list[str]] = []
    monkeypatch.setattr(agent_commands, "delegate", lambda argv: (seen.append(list(argv)), 7)[1])
    assert cli.main(["run", "pkg/mode"]) == 7
    assert cli.main(["ceo", "pkg/mode"]) == 7
    assert seen == [["run", "pkg/mode"], ["run", "pkg/mode"]]
