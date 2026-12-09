"""A served `refactory` command from an agent's shell runs in the run's own process."""

from __future__ import annotations

import json
import os
import sys
import time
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


def test_a_served_command_runs_in_the_runs_process(agent_shell, tmp_path, monkeypatch, capsys):
    """The shell leaves the command; the run's process runs it in the shell's folder and
    relays its output and exit code. Mutation: `delegate` returning None fails this."""
    _fake_refactory(monkeypatch, "import os, sys; print('served', sys.argv[1:], os.getcwd()); "
                                 "sys.exit(3)")
    with agent_commands.serve(agent_shell):
        code = agent_commands.delegate(["self-check", "ctx.json", "--full-check-here"])
    out = capsys.readouterr().out
    assert code == 3
    assert "served ['self-check', 'ctx.json', '--full-check-here']" in out
    assert str(tmp_path / "work") in out
    assert not list(agent_commands.requests_dir(agent_shell).iterdir()), "nothing left behind"


def test_the_output_names_none_of_the_runs_dsh_homes(agent_shell, tmp_path, monkeypatch, capsys):
    """A crash whose message names the run's DSH home (and the real path behind its
    symlink) reaches the shell with both redacted (#951 review: wave 18's leak class).
    Mutation: writing the line unredacted fails this."""
    real = tmp_path / "lab" / ".dsh"
    real.mkdir(parents=True)
    linked = tmp_path / "proof-dsh-home"
    linked.symlink_to(real)
    _fake_refactory(monkeypatch, "import os; raise SystemExit('Traceback: ProfileError at ' + "
                                 "os.environ['REAL_HOME'] + ' and ' + os.environ['LINKED_HOME'])")
    monkeypatch.setenv("REAL_HOME", str(real))
    monkeypatch.setenv("LINKED_HOME", str(linked))
    monkeypatch.setenv("REFACTORY_MODEL_DSH_HOME", str(linked))
    with agent_commands.serve(agent_shell):
        code = agent_commands.delegate(["self-check", "ctx.json"])
    out = capsys.readouterr().out
    assert code == 1
    assert str(real) not in out and str(linked) not in out, out
    assert agent_commands.REDACTED in out


def test_a_running_command_ends_with_the_agents_session(agent_shell, tmp_path, monkeypatch):
    """When the session ends, a command still running is stopped, not orphaned with the
    run's environment (#951 review). Mutation: no terminate in `serve`'s teardown."""
    pid_file = tmp_path / "pid"
    _fake_refactory(monkeypatch, f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
                                 "time.sleep(600)")
    folder = agent_commands.requests_dir(agent_shell)
    folder.mkdir()
    with agent_commands.serve(agent_shell):
        (folder / "x.request").write_text(json.dumps({"argv": ["self-check"], "cwd": str(tmp_path)}))
        for _ in range(100):
            if pid_file.exists() and pid_file.read_text():
                break
            time.sleep(0.05)
    pid = int(pid_file.read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(pid, 9)
        pytest.fail("the command outlived the agent's session")


def test_only_served_verbs_run(agent_shell, monkeypatch):
    """`run` and other verbs are not delegated, and a request for one is refused."""
    assert agent_commands.delegate(["run", "pkg/mode"]) is None
    assert agent_commands.delegate(["status"]) is None
    _fake_refactory(monkeypatch, "raise SystemExit(0)")
    folder = agent_commands.requests_dir(agent_shell)
    folder.mkdir()
    with agent_commands.serve(agent_shell):
        (folder / "x.request").write_text(json.dumps(
            {"argv": ["package", "add", "y"], "cwd": str(Path.cwd())}))
        for _ in range(100):
            if (folder / "x.result").exists():
                break
            time.sleep(0.05)
    assert json.loads((folder / "x.result").read_text())["code"] == 2
    assert "only `refactory self-check`" in (folder / "x.log").read_text()


def test_without_a_session_the_shell_gets_none(agent_shell):
    """No agent session serving this shell: `delegate` gives up and says so (None)."""
    assert agent_commands.delegate(["self-check", "ctx.json"]) is None
    with agent_commands.serve(agent_shell):
        pass
    assert agent_commands.delegate(["self-check", "ctx.json"]) is None


def test_the_service_creates_nothing_in_the_agents_folder(tmp_path):
    """A solver's scratch folder stays empty while its session is served."""
    scratch = tmp_path / "scratch-1"
    scratch.mkdir()
    with agent_commands.serve(scratch / ".refactory" / "dsh-home"):
        time.sleep(0.6)
    assert list(scratch.iterdir()) == []


def test_not_an_agents_shell(tmp_path, monkeypatch):
    """A person's own DSH home is never treated as an agent's tool home."""
    monkeypatch.setenv("DSH_HOME", str(tmp_path / ".dsh"))
    assert agent_commands.delegate(["self-check", "ctx.json"]) is None
    assert not (tmp_path / agent_commands.REQUESTS).exists()


def test_a_command_that_cannot_start_still_answers_the_shell(agent_shell, monkeypatch, capsys):
    """Whatever goes wrong in the run's process, the shell gets an answer, never a hang."""
    def broken(argv):
        raise RuntimeError("no refactory here")

    monkeypatch.setattr(agent_commands, "_command", broken)
    with agent_commands.serve(agent_shell):
        code = agent_commands.delegate(["self-check", "ctx.json"])
    assert code == 2
    assert "could not run the command: RuntimeError" in capsys.readouterr().out
