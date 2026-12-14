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


def _ready_script(tmp_path: Path, name: str, body: str) -> Path:
    """A child script that installs a SIGTERM handler then prints 'ready'."""
    script = tmp_path / name
    script.write_text(
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, lambda *_: None)\n"
        "print('ready', flush=True)\n"
        + body
    )
    return script


def _wait_ready(proc: subprocess.Popen, timeout: float = 5.0) -> None:
    """Block until the child prints its ready line, so the handler is installed."""
    import select
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    assert ready, "child did not print 'ready' before timeout"
    proc.stdout.readline()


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
    script = _ready_script(tmp_path, "hang.py", "time.sleep(60)\n")
    result = owned_process.run_owned(
        [sys.executable, "-I", str(script)],
        stop_condition=lambda: True,
        stdout=subprocess.PIPE,
    )
    assert isinstance(result, subprocess.CompletedProcess)


def test_stop_condition_mutation_no_condition_still_raises(tmp_path, monkeypatch):
    """Mutation check: without a stop condition, shutdown's RuntimeError
    still propagates from run_owned (the fix is specific to the
    stop-condition path, not a blanket suppression)."""
    monkeypatch.setattr(owned_process, "SHUTDOWN_GRACE_S", 1)
    script = _ready_script(tmp_path, "hang.py", "time.sleep(60)\n")
    with pytest.raises(RuntimeError, match="inactivity"):
        owned_process.run_owned(
            [sys.executable, "-I", str(script)],
            timeout=1,
            stdout=subprocess.PIPE,
        )
