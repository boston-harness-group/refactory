"""A served `refactory` command from an agent's shell runs in the run's own process."""

from __future__ import annotations

import contextlib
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


_SLOW_OR_FAST = ("import os, sys, time\n"
                 "if 'slow' in sys.argv:\n"
                 "    open(os.environ['PID_FILE'], 'w').write(str(os.getpid())); time.sleep(600)\n"
                 "print('served', sys.argv[1:]); sys.exit(3)")


def _wait_for_pid(pid_file: Path) -> int:
    for _ in range(200):
        if pid_file.exists() and pid_file.read_text():
            return int(pid_file.read_text())
        time.sleep(0.05)
    pytest.fail("the slow command never started")


def _gone(pid: int, within_s: float) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.2)
    return False


def test_a_long_command_does_not_hold_back_the_next(agent_shell, tmp_path, monkeypatch, capsys):
    """A command still running never keeps the shell's next one from being picked up
    (wave 19: an orphaned full check held the service, and the builder's next two checks
    got "not available to this shell"). Mutation: answering requests one at a time on
    the service's own thread fails this (the second gets None)."""
    pid_file = tmp_path / "pid"
    monkeypatch.setenv("PID_FILE", str(pid_file))
    _fake_refactory(monkeypatch, _SLOW_OR_FAST)
    folder = agent_commands.requests_dir(agent_shell)
    folder.mkdir()
    with agent_commands.serve(agent_shell):
        (folder / "slow.request").write_text(json.dumps(
            {"argv": ["self-check", "slow"], "cwd": str(tmp_path)}))
        slow = _wait_for_pid(pid_file)
        code = agent_commands.delegate(["self-check", "fast"])
    assert code == 3
    assert "served ['self-check', 'fast']" in capsys.readouterr().out
    assert _gone(slow, 5), "the session's end stops the long command too"


def test_a_command_whose_shell_is_gone_is_stopped(agent_shell, tmp_path, monkeypatch):
    """The agent's tool call times out and its shell is killed mid-command: the run's
    process stops the command (it holds the run's environment, and nobody is waiting for
    it) while the session goes on, and leaves nothing behind. Mutation: no heartbeat
    watch (`_watch`) fails this."""
    import signal
    import subprocess

    pid_file = tmp_path / "pid"
    monkeypatch.setenv("PID_FILE", str(pid_file))
    monkeypatch.setattr(agent_commands, "ORPHAN_AFTER_S", 2.0)
    _fake_refactory(monkeypatch, _SLOW_OR_FAST)
    shell = subprocess.Popen(
        [sys.executable, "-c", "from refactory_dsh import agent_commands; "
                               "agent_commands.delegate(['self-check', 'slow'])"],
        cwd=str(tmp_path / "work"),
        # This checkout's `agent_commands`, as the test's service is.
        env={**os.environ, "DSH_HOME": str(agent_shell),
             "PYTHONPATH": str(Path(agent_commands.__file__).parents[1])},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    folder = agent_commands.requests_dir(agent_shell)
    try:
        with agent_commands.serve(agent_shell):
            slow = _wait_for_pid(pid_file)
            shell.send_signal(signal.SIGKILL)
            shell.wait(timeout=10)
            stopped = _gone(slow, 20)
            if not stopped:
                os.kill(slow, signal.SIGKILL)
            assert stopped, "the command outlived the shell that asked for it"
            for _ in range(50):
                if not list(folder.iterdir()):
                    break
                time.sleep(0.1)
            assert not list(folder.iterdir()), sorted(p.name for p in folder.iterdir())
    finally:
        if shell.poll() is None:
            shell.kill()


def test_a_quiet_command_that_works_is_said_to_be_working(agent_shell, monkeypatch, capsys):
    """A command printing nothing while its run works (a worker's activity file touched on
    each streamed frame, in the command's own temporary folder) keeps its shell told it is
    still working, so the quiet-command guard does not stop it. Mutation: no
    `_report_work` fails this."""
    monkeypatch.setattr(agent_commands, "PROGRESS_S", 0.3)
    _fake_refactory(monkeypatch, "import os, tempfile, time\n"
                                 "w = os.path.join(tempfile.mkdtemp(), 'run', '.refactory', 'workers')\n"
                                 "os.makedirs(w)\n"
                                 "for _ in range(12):\n"
                                 "    open(os.path.join(w, 'worker-1.activity'), 'w').write('x'); "
                                 "time.sleep(0.2)")
    with agent_commands.serve(agent_shell):
        code = agent_commands.delegate(["self-check", "ctx.json"])
    assert code == 0
    assert "`refactory self-check` is still working in the build's own process" in (
        capsys.readouterr().out)


def test_a_hung_command_goes_quiet(agent_shell, monkeypatch, capsys):
    """A command with no sign of work says nothing more, so the quiet-command guard stops
    it (#952 review: a timer's progress line kept a hung check alive for 4 h). Mutation:
    a progress line on a timer, whatever the work, fails this."""
    monkeypatch.setattr(agent_commands, "PROGRESS_S", 0.3)
    _fake_refactory(monkeypatch, "import time; time.sleep(2.5)")
    with agent_commands.serve(agent_shell):
        code = agent_commands.delegate(["self-check", "ctx.json"])
    assert code == 0
    assert "still working" not in capsys.readouterr().out


def test_a_commands_temporary_folder_goes_with_it(agent_shell, tmp_path, monkeypatch, capsys):
    """The command's own temporary folder (where its runs' work is looked for) is removed
    when it ends."""
    seen = tmp_path / "tmpdir"
    _fake_refactory(monkeypatch, f"import os; open({str(seen)!r}, 'w').write(os.environ['TMPDIR'])")
    with agent_commands.serve(agent_shell):
        assert agent_commands.delegate(["self-check", "ctx.json"]) == 0
    work = Path(seen.read_text())
    assert work.name.startswith("refactory-agent-command-") and not work.exists()


def test_a_shell_may_run_only_so_many_commands_at_once(agent_shell, tmp_path, monkeypatch, capsys):
    """Past `MAX_RUNNING` commands still running, the next is refused, not started."""
    pid_file = tmp_path / "pid"
    monkeypatch.setenv("PID_FILE", str(pid_file))
    monkeypatch.setattr(agent_commands, "MAX_RUNNING", 1)
    _fake_refactory(monkeypatch, _SLOW_OR_FAST)
    folder = agent_commands.requests_dir(agent_shell)
    folder.mkdir()
    with agent_commands.serve(agent_shell):
        (folder / "slow.request").write_text(json.dumps(
            {"argv": ["self-check", "slow"], "cwd": str(tmp_path)}))
        slow = _wait_for_pid(pid_file)
        code = agent_commands.delegate(["self-check", "fast"])
    assert code == 2
    assert "still running; wait for one to finish" in capsys.readouterr().out
    assert _gone(slow, 5)


def test_two_requests_picked_up_together_cannot_both_take_the_last_slot(
        agent_shell, tmp_path, monkeypatch):
    """The count and the slot are one step (#952 review): with one slot and two requests
    claimed in the same pass, one runs and the other is refused. Mutation: counting in
    one lock and taking the slot in another lets both start."""
    pids = tmp_path / "pids"
    monkeypatch.setattr(agent_commands, "MAX_RUNNING", 1)
    _fake_refactory(monkeypatch, "import os, time; "
                                 f"open({str(pids)!r}, 'a').write(str(os.getpid()) + chr(10)); "
                                 "time.sleep(600)")
    folder = agent_commands.requests_dir(agent_shell)
    folder.mkdir()
    for which in ("a", "b"):
        (folder / f"{which}.request").write_text(json.dumps(
            {"argv": ["self-check", which], "cwd": str(tmp_path)}))
    with agent_commands.serve(agent_shell):
        for _ in range(100):
            if list(folder.glob("*.result")):
                break
            time.sleep(0.05)
        time.sleep(1.0)
        started = pids.read_text().split() if pids.exists() else []
        refused = [r for r in folder.glob("*.result") if json.loads(r.read_text())["code"] == 2]
    assert len(started) == 1, started
    assert len(refused) == 1
    assert all(_gone(int(pid), 5) for pid in started)


def test_a_stopped_command_takes_what_it_started_with_it(agent_shell, tmp_path, monkeypatch):
    """A command's runs start process groups of their own (a smoke's spine); when the
    command is stopped, they stop too and write no more into its folder (#952 follow-up:
    a stopped check's spine wrote on for 25 s). Mutation: ending only the command's own
    process fails this."""
    import signal

    pids = tmp_path / "pids"
    monkeypatch.setattr(agent_commands, "ORPHAN_AFTER_S", 1.0)
    _fake_refactory(monkeypatch, "import os, subprocess, sys, time\n"
                                 "kid = subprocess.Popen([sys.executable, '-c', 'import time; "
                                 "time.sleep(600)'], start_new_session=True)\n"
                                 f"open({str(pids)!r}, 'w').write(f'{{os.getpid()}} {{kid.pid}}')\n"
                                 "time.sleep(600)")
    folder = agent_commands.requests_dir(agent_shell)
    folder.mkdir()
    with agent_commands.serve(agent_shell):
        (folder / "x.alive").touch()
        (folder / "x.request").write_text(json.dumps(
            {"argv": ["self-check"], "cwd": str(tmp_path), "heartbeat": True}))
        for _ in range(200):
            if pids.exists() and len(pids.read_text().split()) == 2:
                break
            time.sleep(0.05)
        command, kid = (int(pid) for pid in pids.read_text().split())
        stopped = _gone(command, 20) and _gone(kid, 10)
        if not stopped:
            for pid in (command, kid):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
    assert stopped, "the command's own process group outlived it"
