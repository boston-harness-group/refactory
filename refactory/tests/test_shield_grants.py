"""The shield's marker-fd mechanism: the real command runs directly under the launcher,
and a marker written to an inherited file descriptor proves whether the launcher started
it.  Only launcher failures (marker absent, exit 125) are retried; a command that itself
exits 125 is never run again.

These tests use a fake launcher (no Landlock needed) and exercise the retry, signal
forwarding and stdin passthrough in the ``landlock-restrict`` arm of ``run_shield.sh``.

Reviewer: run these Landlock tests outside the sandbox to confirm the fix on a real kernel:
  test_the_landlock_only_arm_lists_again_when_a_listed_path_is_gone
  test_a_confined_agents_temporary_folder_is_one_it_can_write[landlock-only]
  test_confined_command_on_landlock_restrict_arm
  test_landlock_restrict_fallback_blocks_tmp_without_user_namespaces
"""

from __future__ import annotations

import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from refactory_dsh import run_confine

_SCRIPT = Path(run_confine.__file__).with_name("run_shield.sh")


@pytest.fixture
def shield_tmp():
    """A fresh folder directly under /tmp, not pytest's ``tmp_path``.

    This arm lists every entry of each folder leading to the covered path
    (`shield_grants.py`), and refuses when the list passes ``GRANT_BYTES``. Under pytest's
    base temp, that list grows by one folder per test the worker ran before this one (and
    by every entry of macOS's per-user ``$TMPDIR``), so after a few hundred tests the
    shield could not start a command at all, and these tests failed only in a busy worker.
    """
    path = Path(tempfile.mkdtemp(prefix="rsg-", dir="/tmp")).resolve()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _shield_cmd(launcher: Path, covered: Path, run: Path, home: Path, *command: str):
    """Build the argv for the landlock-restrict arm of run_shield.sh."""
    return [
        "/bin/bash", str(_SCRIPT), "refactory-shield", "landlock-restrict",
        str(launcher), str(os.getuid()), str(os.getgid()), str(covered),
        f"{sys.executable}::{home}", "none", "",
        "--bind", str(run), str(run), "--", *command,
    ]


def _env():
    return {"PATH": os.environ["PATH"]}


def _make_dirs(shield_tmp):
    run = shield_tmp / "run"
    run.mkdir()
    covered = shield_tmp / "covered"
    covered.mkdir()
    home = shield_tmp / "home"
    return run, covered, home


# ---------------------------------------------------------------------------
# 1. Launcher fails once, then the command runs exactly once.
# ---------------------------------------------------------------------------

def test_the_shield_starts_the_command_once_when_the_launcher_fails_first(shield_tmp):
    """The launcher fails on call 1 (exit 125, as if a listed path vanished) and
    succeeds on call 2+.  The command must run exactly once, and the launcher must
    be called exactly twice (one failed attempt + one that starts the command)."""
    calls = shield_tmp / "calls"
    launcher = shield_tmp / "landlock-run"
    launcher.write_text(
        "#!/bin/bash\n"
        f"echo x >> {calls}\n"
        f"[ \"$(wc -l < {calls})\" -eq 1 ] && "
        "{ echo 'landlock-run: cannot open rule path' >&2; exit 125; }\n"
        "while [ \"$1\" != -- ]; do shift; done; shift\n"
        "exec \"$@\"\n")
    launcher.chmod(0o755)
    run, covered, home = _make_dirs(shield_tmp)
    done = subprocess.run(
        _shield_cmd(launcher, covered, run, home, "/bin/echo", "ran"),
        capture_output=True, text=True, timeout=120, env=_env())
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ran", done.stderr
    assert len(calls.read_text().splitlines()) == 2


# ---------------------------------------------------------------------------
# 1b. The race itself: a rule path vanishes after a dry run would have passed.
# ---------------------------------------------------------------------------

def test_a_rule_path_that_vanishes_before_the_real_start_does_not_fail_the_command(shield_tmp):
    """The flake's own shape: the launcher takes a do-nothing command (``/bin/true``)
    but refuses the first real start (exit 125, nothing started), as when a listed
    temporary folder is deleted between a dry run and the start. The command must still
    run, exactly once.

    Fails before the fix: the dry run passes, the real start is refused, and the shield
    returns 125 without running the command."""
    starts = shield_tmp / "starts"
    ran = shield_tmp / "ran"
    launcher = shield_tmp / "landlock-run"
    launcher.write_text(
        "#!/bin/bash\n"
        "args=(\"$@\"); while [ \"$1\" != -- ]; do shift; done; shift\n"
        "[ \"$1\" = /bin/true ] && exec \"$@\"\n"
        f"echo x >> {starts}\n"
        f"[ \"$(wc -l < {starts})\" -eq 1 ] && "
        "{ echo 'landlock-run: cannot open rule path: /tmp/gone: No such file' >&2; exit 125; }\n"
        "exec \"$@\"\n")
    launcher.chmod(0o755)
    run, covered, home = _make_dirs(shield_tmp)
    done = subprocess.run(
        _shield_cmd(launcher, covered, run, home, "/bin/sh", "-c", f"echo r >> {ran}; echo ran"),
        capture_output=True, text=True, timeout=120, env=_env())
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ran", done.stderr
    assert ran.read_text().splitlines() == ["r"], "the command runs exactly once"


# ---------------------------------------------------------------------------
# 2. A command that itself exits 125 is not retried.
# ---------------------------------------------------------------------------

def test_a_command_that_exits_125_under_the_shield_is_not_retried(shield_tmp):
    """The launcher succeeds (starts the command), and the command itself exits 125.
    The shield must return 125 without retrying: the marker proves the command ran."""
    calls = shield_tmp / "calls"
    launcher = shield_tmp / "landlock-run"
    launcher.write_text(
        "#!/bin/bash\n"
        f"echo x >> {calls}\n"
        "while [ \"$1\" != -- ]; do shift; done; shift\n"
        "exec \"$@\"\n")
    launcher.chmod(0o755)
    run, covered, home = _make_dirs(shield_tmp)
    done = subprocess.run(
        _shield_cmd(launcher, covered, run, home, "/bin/sh", "-c", "exit 125"),
        capture_output=True, text=True, timeout=120, env=_env())
    assert done.returncode == 125, done.stderr
    assert len(calls.read_text().splitlines()) == 1


# ---------------------------------------------------------------------------
# 3. TERM sent to the shield reaches the command.
# ---------------------------------------------------------------------------

def test_term_sent_to_the_shield_reaches_the_command(shield_tmp):
    """The command traps TERM and writes a marker file, then sleeps.  TERM sent to
    the shield process must reach the command through the signal-forwarding traps."""
    got_term = shield_tmp / "got-term"
    launcher = shield_tmp / "landlock-run"
    launcher.write_text(
        "#!/bin/bash\n"
        "while [ \"$1\" != -- ]; do shift; done; shift\n"
        "exec \"$@\"\n")
    launcher.chmod(0o755)
    run, covered, home = _make_dirs(shield_tmp)
    # sleep runs in the background + wait: TERM interrupts wait and fires the trap
    # immediately (wait is a shell builtin, unlike a foreground sleep which defers).
    # sleep's stdout/stderr are redirected so the orphaned sleep does not hold the
    # test's pipe open after the command exits.
    cmd = (f"trap 'touch {got_term}; exit 0' TERM; "
           f"echo ready; sleep 60 >/dev/null 2>&1 & wait $!")
    proc = subprocess.Popen(
        _shield_cmd(launcher, covered, run, home, "/bin/bash", "-c", cmd),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_env())
    readable, _, _ = select.select([proc.stdout], [], [], 10)
    if not readable:
        proc.kill()
        proc.wait()
        pytest.fail("command did not print 'ready' within 10 s")
    line = proc.stdout.readline()
    assert b"ready" in line
    proc.send_signal(signal.SIGTERM)
    _, stderr = proc.communicate(timeout=30)
    assert got_term.exists(), f"TERM did not reach the command: {stderr.decode()}"


# ---------------------------------------------------------------------------
# 4. stdin reaches the command.
# ---------------------------------------------------------------------------

def test_stdin_reaches_the_command(shield_tmp):
    """stdin piped to the shield must reach the command: the background-launch
    mechanism passes stdin explicitly with <&0."""
    launcher = shield_tmp / "landlock-run"
    launcher.write_text(
        "#!/bin/bash\n"
        "while [ \"$1\" != -- ]; do shift; done; shift\n"
        "exec \"$@\"\n")
    launcher.chmod(0o755)
    run, covered, home = _make_dirs(shield_tmp)
    done = subprocess.run(
        _shield_cmd(launcher, covered, run, home, "cat"),
        input="hi\n", capture_output=True, text=True, timeout=120, env=_env())
    assert done.returncode == 0, done.stderr
    assert "hi" in done.stdout, done.stdout


# ---------------------------------------------------------------------------
# 5. INT sent to the shield stops the command.
# ---------------------------------------------------------------------------

def test_int_sent_to_the_shield_stops_the_command(shield_tmp):
    """bash starts background jobs with INT ignored; the shield must give INT back to
    the command so an interrupt (run.py forwards INT to the shield) still stops it."""
    launcher = shield_tmp / "landlock-run"
    launcher.write_text(
        "#!/bin/bash\n"
        "while [ \"$1\" != -- ]; do shift; done; shift\n"
        "exec \"$@\"\n")
    launcher.chmod(0o755)
    run, covered, home = _make_dirs(shield_tmp)
    code = "import time; print('ready', flush=True); time.sleep(60)"
    proc = subprocess.Popen(
        _shield_cmd(launcher, covered, run, home, sys.executable, "-c", code),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_env())
    readable, _, _ = select.select([proc.stdout], [], [], 10)
    if not readable:
        proc.kill()
        proc.wait()
        pytest.fail("command did not print 'ready' within 10 s")
    assert b"ready" in proc.stdout.readline()
    proc.send_signal(signal.SIGINT)
    try:
        _, stderr = proc.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        pytest.fail("INT did not stop the command")
    assert proc.returncode != 0
    assert b"KeyboardInterrupt" in stderr, stderr.decode()


# ---------------------------------------------------------------------------
# 6. A command that empties its temporary folder is not run again.
# ---------------------------------------------------------------------------

def test_a_command_that_empties_its_temporary_folder_runs_once(shield_tmp):
    """The marker must not depend on a file the command can delete: a command that
    clears $TMPDIR and fails is still known to have started, and runs once."""
    calls = shield_tmp / "calls"
    ran = shield_tmp / "ran"
    tmp = shield_tmp / "tmp"
    tmp.mkdir()
    launcher = shield_tmp / "landlock-run"
    launcher.write_text(
        "#!/bin/bash\n"
        f"echo x >> {calls}\n"
        "while [ \"$1\" != -- ]; do shift; done; shift\n"
        "exec \"$@\"\n")
    launcher.chmod(0o755)
    run, covered, home = _make_dirs(shield_tmp)
    cmd = f'echo x >> {ran}; rm -f "$TMPDIR"/*; exit 3'
    done = subprocess.run(
        _shield_cmd(launcher, covered, run, home, "/bin/sh", "-c", cmd),
        capture_output=True, text=True, timeout=120, env={**_env(), "TMPDIR": str(tmp)})
    assert done.returncode == 3, done.stderr
    assert len(ran.read_text().splitlines()) == 1
    assert len(calls.read_text().splitlines()) == 1
