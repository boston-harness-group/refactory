"""Shared utilities for sealed interpreter builders.

Both ``discovery_math`` and ``spreadsheetbench`` build a pinned venv once with
``uv``.  This module holds the helpers they share: stale-build cleanup, host
identification, and the build lock with builder/waiter messaging.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def host_tag() -> str:
    """This machine's hostname, safe for a directory name."""
    import socket

    return "".join(c if c.isalnum() else "_" for c in socket.gethostname()) or "host"


def running(pid: int) -> bool:
    """Whether *pid* is alive (or owned by another user)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def remove_dead_builds(home: Path) -> None:
    """Remove ``.partial-`` / ``.stale-`` dirs left by killed builds on this host."""
    host = host_tag()
    for kind in ("partial", "stale"):
        for path in home.parent.glob(f"{home.name}.{kind}-{host}-*"):
            pid = path.name[len(f"{home.name}.{kind}-{host}-"):].split("-", 1)[0]
            if not pid.isdigit() or running(int(pid)):
                continue
            shutil.rmtree(path, ignore_errors=True)


@contextmanager
def build_lock(home: Path, *, prefix: str, label: str = "") -> Iterator[None]:
    """Hold this machine's build lock for *home*.

    If another process already holds the lock the caller is a *waiter*: it
    prints "waiting for …" instead of "building …", and the builder message
    is left to the caller after ``_usable`` confirms no one else finished first.
    """
    try:
        import fcntl
    except ImportError:
        yield
        return
    key = hashlib.sha256(str(home).encode()).hexdigest()[:16]
    lock = Path(tempfile.gettempdir()) / f"refactory-{prefix}-interpreter-{key}.lock"
    with open(lock, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            if label:
                print(f"waiting for the {label} interpreter build…",
                      file=sys.stderr, flush=True)
            try:
                fcntl.flock(handle, fcntl.LOCK_EX)
            except OSError:
                pass
        yield
