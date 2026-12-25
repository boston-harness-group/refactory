"""A person's Ctrl-C stops a run, says so, and leaves nothing running behind it.

The DSH child runs in a session of its own, so a terminal's interrupt reaches the owner
alone, which asks the child to shut down and waits. Found in a live design run: the first
Ctrl-C printed nothing while the child printed on as it finished, so it read as ignored; a
second one left the child running past its owner; and the detached code graph build
(`graphify extract`) outlived the run until it was killed by hand, with nothing saying that
the run's folder, worktree and branch were kept or how to continue.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from refactory_dsh import cli, code_graph, interactive
from refactory_dsh.owned_process import STOPPING

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX signals and sessions")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    status = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
    return bool(status.strip()) and not status.strip().startswith("Z")


def _until(condition, seconds: float = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return condition()


def test_ctrl_c_says_the_run_is_stopping_and_a_second_one_leaves_no_child_running(tmp_path):
    child = tmp_path / "child.py"
    pidfile = tmp_path / "child.pid"
    # A runtime that finishes what it was doing before it exits: it takes the shutdown
    # request and goes on printing, as DSH did.
    child.write_text(textwrap.dedent("""
        import os, signal, sys, time
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        open(sys.argv[1], "w").write(str(os.getpid()))
        while True:
            print("step", flush=True)
            time.sleep(0.2)
    """))
    owner_code = (f"import sys\nfrom refactory_dsh.owned_process import run_owned\n"
                  f"run_owned([sys.executable, {str(child)!r}, {str(pidfile)!r}])\n")
    errors = tmp_path / "owner.err"
    with open(errors, "w") as err:
        owner = subprocess.Popen([sys.executable, "-c", owner_code], stdout=subprocess.DEVNULL,
                                 stderr=err, start_new_session=True)
    try:
        assert _until(lambda: pidfile.is_file() and pidfile.read_text().strip()), "the child never started"
        child_pid = int(pidfile.read_text())
        owner.send_signal(signal.SIGINT)
        assert _until(lambda: STOPPING.strip() in errors.read_text()), errors.read_text()
        # Still finishing: the first interrupt asked, it did not kill.
        time.sleep(0.5)
        assert _alive(child_pid) and owner.poll() is None
        owner.send_signal(signal.SIGINT)
        owner.wait(timeout=10)
        assert owner.returncode != 0
        assert _until(lambda: not _alive(child_pid), 5), "the child outlived its owner"
    finally:
        if owner.poll() is None:
            owner.kill()
        if pidfile.is_file() and pidfile.read_text().strip() and _alive(int(pidfile.read_text())):
            os.kill(int(pidfile.read_text()), signal.SIGKILL)


def _build(run: Path, status: dict) -> Path:
    graph = run / code_graph.GRAPH_SUBDIR
    graph.mkdir(parents=True)
    (graph / "status.json").write_text(json.dumps(status))
    return graph / "status.json"


def test_stop_build_ends_a_build_still_going_with_its_group(tmp_path):
    build = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        status = _build(tmp_path, {"status": "building", "started": time.time(), "pid": build.pid})
        assert code_graph.stop_build(tmp_path) is True
        build.wait(timeout=10)
        assert json.loads(status.read_text())["status"] == "failed: stopped with its run"
    finally:
        if build.poll() is None:
            build.kill()


@pytest.mark.parametrize("status", [None, {"status": "ready"}, {"status": "building", "pid": 2 ** 22 + 17}])
def test_stop_build_leaves_alone_a_build_that_is_not_going(tmp_path, status):
    if status is not None:
        _build(tmp_path, status)
    assert code_graph.stop_build(tmp_path) is False


def test_stop_build_does_not_signal_a_group_the_build_did_not_start(tmp_path):
    # Our own pid leads no group of its own here: a reused pid must not end a stranger's group.
    assert os.getpgid(os.getpid()) != os.getpid() or pytest.skip("this process leads its own group")
    _build(tmp_path, {"status": "building", "pid": os.getpid()})
    assert code_graph.stop_build(tmp_path) is False


def test_an_interrupted_run_still_ends_like_a_run_and_says_what_was_kept(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    swept: list[str] = []

    def interrupted(argv, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(interactive, "require_build", lambda **_kwargs: None)
    monkeypatch.setattr("refactory_dsh.dsh_profile.require", lambda **_kwargs: None)
    monkeypatch.setattr("refactory_dsh.workers.run_graph_command", interrupted)
    monkeypatch.setattr(interactive, "run_owned", interrupted)
    monkeypatch.setattr("refactory_dsh.builder_probe.sweep_warm_clones", lambda run: swept.append("clones"))
    monkeypatch.setattr("refactory_dsh.workspace.sweep", lambda run: swept.append("workspaces"))
    monkeypatch.setattr(code_graph, "stop_build", lambda run: swept.append("graph") or True)
    run = tmp_path / "run"
    code = cli.main(["run", "counting_pack/fixed_step", "--knob", "target=4", "--workdir", str(run), "--headless"])
    err = capsys.readouterr().err
    assert code == 130, err
    assert swept == ["clones", "workspaces", "graph"]
    assert f"refactory: stopped. The run's folder is kept: {run}" in err
    assert "Its code graph build was stopped too." in err
