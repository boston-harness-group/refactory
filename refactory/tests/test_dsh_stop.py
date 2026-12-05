"""A spine run that is stopped stops promptly, however its DSH child behaves.

`dsh_runtime.run_on_dsh` reads the child's output on threads of its own. Its stop must
never wait on those pipes: a child that ignores SIGTERM, with a descendant holding its
output open (a worker, a model session, a node command), once made the stop wait for
that descendant -- closing a pipe a reader thread is blocked on waits for the reader --
for as long as it ran, and nothing, not even SIGTERM, could interrupt it.

The DSH command is a real process here (`_fake_dsh`), the rest of the run is stubbed.
"""
from __future__ import annotations

import json
import os
import signal
import sys
import textwrap
import time
from pathlib import Path

import pytest

from refactory_dsh import activity

#: The fake DSH child: it ignores SIGTERM, prints on and on (so it is never inactive),
#: and starts a descendant that ignores SIGTERM too and holds the child's stdout and
#: stderr. ``argv[1]`` is where the descendant writes its pid; ``argv[2]`` is ``group``
#: (it stays in the child's process group), ``escaped`` (a session of its own, as a DSH
#: worker runs) or ``recorded`` (escaped, and recorded in the run's watch directory, as
#: a worker records itself, `worker_node.main`).
_FAKE_DSH = textwrap.dedent("""
    import os, signal, subprocess, sys, time
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    pid_file, how = sys.argv[1], sys.argv[2]
    holder = (
        "import os, signal, sys, time\\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\\n"
        "if sys.argv[2] == 'recorded':\\n"
        "    from refactory_dsh import activity\\n"
        "    assert activity.record_process() is not None\\n"
        "open(sys.argv[1], 'w').write(str(os.getpid()))\\n"
        "time.sleep(90)\\n")
    subprocess.Popen([sys.executable, "-c", holder, pid_file, how],
                     start_new_session=how != "group")
    from refactory_dsh import activity
    while True:
        print("working", flush=True)
        activity.mark()
        time.sleep(0.2)
""")

#: How long the child gets to stop by itself, in these tests.
GRACE_S = 1


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie is gone
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _fake_dsh(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, how: str) -> Path:
    """Run ``_FAKE_DSH`` as the DSH command, with everything around it stubbed; return
    the file its descendant writes its pid into."""
    from refactory_dsh import dsh_profile, dsh_runtime, lowering, owned_process, workers

    script = tmp_path / "fake_dsh.py"
    script.write_text(_FAKE_DSH)
    pid_file = tmp_path / "holder.pid"
    monkeypatch.setattr(dsh_profile, "model_home", lambda x: tmp_path / "home")
    monkeypatch.setattr(dsh_profile, "requirement", lambda **kw: None)
    monkeypatch.setattr(dsh_profile, "stored_model_choice",
                        lambda h: {"provider": "", "model": ""})
    monkeypatch.setattr(dsh_runtime, "require_build", lambda **kw: None)
    # Everything the runtime appends goes to the fake as arguments it ignores.
    monkeypatch.setattr(dsh_runtime, "dsh_command",
                        lambda **kw: [sys.executable, str(script), str(pid_file), how])
    monkeypatch.setattr(dsh_runtime, "venv_bin", lambda: Path(sys.executable).parent)
    monkeypatch.setattr(lowering, "write_mode_graph", lambda *a, **kw: None)
    monkeypatch.setattr(lowering, "write_declarations", lambda *a, **kw: None)
    monkeypatch.setattr(lowering, "knob_environment", lambda s: {lowering.KNOBS_ENV: "{}"})
    monkeypatch.setattr(workers, "environment", lambda ctx: {})
    monkeypatch.setattr(workers, "session_patch", lambda wd: None)
    monkeypatch.setattr(owned_process, "SHUTDOWN_GRACE_S", GRACE_S)
    return pid_file


def _holder(pid_file: Path) -> int:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            return int(pid_file.read_text())
        except (OSError, ValueError):
            time.sleep(0.05)
    raise AssertionError("the fake DSH child's descendant never started")


@pytest.fixture
def holders():
    """The descendants a test started; any one a stop leaves alive is ended after it."""
    started: list[int] = []
    yield started
    for pid in started:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.parametrize("how", ["group", "escaped", "recorded"])
def test_a_timed_out_run_whose_child_ignores_sigterm_and_holds_its_pipes_stops_in_seconds(
        tmp_path, monkeypatch, holders, how):
    """The limit fires at 1 s; the stop takes the child's grace (1 s here), the group's
    (`activity.GROUP_STOP_GRACE_S`) and the readers' at most, not the descendant's 90 s.
    The child's group and every group the run recorded are ended with it; a descendant
    that escaped unrecorded is not the run's to find, and only its pipes are let go."""
    from refactory_dsh import dsh_runtime

    pid_file = _fake_dsh(monkeypatch, tmp_path, how)
    workdir = tmp_path / "run"
    workdir.mkdir()
    began = time.monotonic()
    result = dsh_runtime.run_on_dsh({"graph": {"nodes": {}}}, workdir, timeout_s=1,
                                    inactivity=how == "recorded")
    took = time.monotonic() - began
    holders.append(_holder(pid_file))
    assert result.returncode == -1 and "timed out" in result.stderr, result.stderr
    assert "forced exit" in result.stderr  # it ignored SIGTERM, so it was killed
    bound = 1 + GRACE_S + activity.GROUP_STOP_GRACE_S + dsh_runtime.READERS_GRACE_S + 5
    assert took < bound, f"the stop took {took:.1f}s"
    if how == "escaped":
        assert _alive(holders[0]), "escaped child should still be running"
    else:
        deadline = time.monotonic() + 2.0
        while _alive(holders[0]) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _alive(holders[0]), f"{how} child should be dead"


def test_a_run_at_its_backstop_says_how_long_the_backstop_was(tmp_path, monkeypatch, holders):
    """A run that keeps working is stopped at its backstop, not at its inactivity limit,
    and says so with the backstop's own length: d2_m6's case read "timed out (backstop)
    after 295s" when the backstop was 1180 s, which read as a stop 15 minutes late."""
    from refactory_dsh import dsh_runtime, sandbox

    monkeypatch.setattr(sandbox, "COMMAND_BACKSTOP_S", 3)
    pid_file = _fake_dsh(monkeypatch, tmp_path, "group")
    workdir = tmp_path / "run"
    workdir.mkdir()
    result = dsh_runtime.run_on_dsh({"graph": {"nodes": {}}}, workdir, timeout_s=2,
                                    inactivity=True)
    holders.append(_holder(pid_file))
    assert result.timeout_kind == "backstop", result.stderr
    assert result.stderr.startswith(
        "dsh timed out (backstop) after 3s, the backstop of its 2s inactivity limit"), result.stderr


def test_a_worker_records_its_process_group_while_it_runs(tmp_path, monkeypatch):
    """A worker (`worker_node.main`) records itself in a watched run's watch directory for
    as long as it runs, so a stop ends its group, its model session included
    (`dsh_runtime._stop_run`), and forgets the record once it has finished."""
    from refactory_dsh import worker_node

    watch = activity.watch_dir(tmp_path)
    monkeypatch.setenv(activity.WATCH_ENV, str(watch))
    monkeypatch.chdir(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"node_id": "write_check"}))
    monkeypatch.setattr(sys, "argv", ["worker_node", str(spec)])
    monkeypatch.setattr(worker_node, "_resolve_pin_python", lambda wd: None)
    monkeypatch.setattr(worker_node, "_check_driver_mid_run", lambda wd: None)
    seen: list[list[dict]] = []

    def execute(spec, cwd):
        seen.append([json.loads(path.read_text())
                     for path in (watch / activity.PROCESSES).glob("*.json")])
        return {"node": "write_check", "status": "completed"}

    monkeypatch.setattr(worker_node, "execute", execute)
    assert worker_node.main() == 0
    assert [record["pid"] for record in seen[0]] == [os.getpid()]
    assert not list((watch / activity.PROCESSES).glob("*.json"))
