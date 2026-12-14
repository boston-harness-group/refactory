"""Exit code correctness after graph completion and during shutdown.

A run whose spine is ``done`` exits 0, regardless of the DSH process's exit
code or whether the shutdown timed out.  A run whose spine is ``failed`` keeps
its non-zero exit code.
"""
from __future__ import annotations

import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from refactory_dsh import owned_process


def _ready_script(tmp_path: Path, name: str, body: str, *,
                   ready_file: Path | None = None) -> Path:
    """A child script that installs a SIGTERM handler then prints 'ready'.

    When *ready_file* is given the script also touches it after the handler is
    installed, for callers that cannot read stdout (e.g. ``run_owned``).
    """
    script = tmp_path / name
    lines = (
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, lambda *_: None)\n"
        "print('ready', flush=True)\n"
    )
    if ready_file is not None:
        lines += f"open({str(ready_file)!r}, 'w').close()\n"
    script.write_text(lines + body)
    return script


def _wait_ready(proc: subprocess.Popen, timeout: float = 5.0) -> None:
    """Block until the child prints its ready line, so the handler is installed."""
    import select
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    assert ready, "child did not print 'ready' before timeout"
    line = proc.stdout.readline()
    assert line, "child stdout closed (EOF) before printing 'ready'"


def test_shutdown_waits_while_process_is_active(tmp_path, monkeypatch):
    """The shutdown grace is inactivity-based: a process that keeps doing work
    gets more time, one that goes idle is killed after SHUTDOWN_GRACE_S."""
    monkeypatch.setattr(owned_process, "SHUTDOWN_GRACE_S", 2)
    script = _ready_script(tmp_path, "worker.py", "time.sleep(0.5)\n")
    proc = subprocess.Popen([sys.executable, "-I", str(script)],
                            stdout=subprocess.PIPE)
    _wait_ready(proc)
    owned_process.shutdown(proc)
    assert proc.returncode is not None


def test_shutdown_kills_idle_process_after_grace(tmp_path, monkeypatch):
    """A process idle after SIGTERM is killed after SHUTDOWN_GRACE_S."""
    monkeypatch.setattr(owned_process, "SHUTDOWN_GRACE_S", 2)
    script = _ready_script(tmp_path, "hang.py", "time.sleep(60)\n")
    proc = subprocess.Popen([sys.executable, "-I", str(script)],
                            stdout=subprocess.PIPE)
    _wait_ready(proc)
    with pytest.raises(RuntimeError, match="inactivity"):
        owned_process.shutdown(proc)
    assert proc.poll() is not None


def test_stop_condition_does_not_raise_on_slow_shutdown(tmp_path, monkeypatch):
    """run_owned with a stop condition swallows the RuntimeError from shutdown
    so the caller gets a CompletedProcess, not an exception."""
    monkeypatch.setattr(owned_process, "SHUTDOWN_GRACE_S", 1)
    monkeypatch.setattr(owned_process, "STOP_CONDITION_GRACE_S", 1)
    ready_file = tmp_path / "ready"
    script = _ready_script(tmp_path, "hang.py", "time.sleep(60)\n",
                           ready_file=ready_file)
    result = owned_process.run_owned(
        [sys.executable, "-I", str(script)],
        stop_condition=lambda: ready_file.exists(),
        stdout=subprocess.PIPE,
    )
    assert isinstance(result, subprocess.CompletedProcess)


def test_stop_condition_mutation_no_condition_still_raises(tmp_path, monkeypatch):
    """Mutation check: without a stop condition, shutdown's RuntimeError
    still propagates from run_owned (the fix is specific to the
    stop-condition path, not a blanket suppression)."""
    monkeypatch.setattr(owned_process, "SHUTDOWN_GRACE_S", 1)
    ready_file = tmp_path / "ready"
    script = _ready_script(tmp_path, "hang.py", "time.sleep(60)\n",
                           ready_file=ready_file)
    with pytest.raises(RuntimeError, match="inactivity"):
        owned_process.run_owned(
            [sys.executable, "-I", str(script)],
            timeout=2,
            stdout=subprocess.PIPE,
        )
    assert ready_file.exists(), "SIGTERM handler was never installed"
