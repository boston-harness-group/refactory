"""replay_round.prepare must skip special files (sockets, FIFOs, devices) when
copying a run directory, without silently swallowing errors on regular files."""
from __future__ import annotations

import os
import shutil
import socket
import stat
import tempfile
from pathlib import Path

import pytest

from refactory_dsh.tools.replay_round import prepare


@pytest.fixture
def short_tmp():
    """A short /tmp directory, safe for AF_UNIX's 108-char path limit."""
    d = tempfile.mkdtemp(prefix="rr")
    yield Path(d)
    shutil.rmtree(d, ignore_errors=True)


def _make_run(root: Path) -> Path:
    """A minimal run directory with a journal so prepare() doesn't fail on the
    post-copy journal cut."""
    run = root / "run"
    run.mkdir()
    (run / "journal.jsonl").write_text(
        '{"event": "epoch_open", "epoch": 1}\n'
        '{"event": "analyst_findings", "epoch": 1}\n')
    (run / "regular.txt").write_text("hello")
    return run


def _add_socket(run: Path) -> Path:
    """Create a Unix socket inside the run, as LibreOffice's IPC pipe leaves."""
    seal = run / "seal"
    seal.mkdir(parents=True)
    sock_path = seal / "S"
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(str(sock_path))
    return sock_path


def _add_fifo(run: Path) -> Path:
    fifo_path = run / "f.fifo"
    os.mkfifo(fifo_path)
    return fifo_path


def test_copytree_fails_on_socket_before_fix(short_tmp):
    """Proof that plain shutil.copytree raises on a Unix socket."""
    run = _make_run(short_tmp)
    _add_socket(run)
    with pytest.raises(shutil.Error):
        shutil.copytree(run, short_tmp / "cp", symlinks=False,
                        ignore_dangling_symlinks=True)


def test_prepare_copies_run_with_socket_and_fifo(short_tmp):
    """prepare() skips sockets and FIFOs, copies regular files."""
    run = _make_run(short_tmp)
    sock_path = _add_socket(run)
    fifo_path = _add_fifo(run)
    copy = short_tmp / "cp"
    prepare(run, copy, epoch=1)
    assert (copy / "regular.txt").read_text() == "hello"
    assert not (copy / sock_path.relative_to(run)).exists()
    assert not (copy / fifo_path.relative_to(run)).exists()


def test_prepare_still_raises_on_regular_file_errors(short_tmp):
    """A regular file that cannot be read still raises (not silently skipped)."""
    run = _make_run(short_tmp)
    bad = run / "unreadable.txt"
    bad.write_text("secret")
    bad.chmod(0o000)
    copy = short_tmp / "cp"
    try:
        with pytest.raises((PermissionError, shutil.Error)):
            prepare(run, copy, epoch=1)
    finally:
        bad.chmod(0o644)
