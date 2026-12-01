"""The interpreter discovery-math candidate programs run under.

Follows the same provisioning pattern as ``spreadsheetbench/interpreter.py``;
a later change can share them.

A virtual environment with numpy and scipy, built once with ``uv``::

    python -m refactory_packages.discovery_math.interpreter

``DM_PYTHON`` names another interpreter; it is checked against the pins before
any item runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

PYTHON = "3.12"
PINS: dict[str, str] = {
    "numpy": "2.2.6",
    "scipy": "1.15.3",
}
ENV = "DM_PYTHON"
NAMED = ("numpy", "scipy")
SUMMARY = (f"python3 (and python) = Python {PYTHON} with "
           + ", ".join(f"{name} {PINS[name]}" for name in NAMED))

PROBE_TIMEOUT_S = 120


class InterpreterError(RuntimeError):
    pass


class InterpreterMismatch(InterpreterError):
    pass


def default_home() -> Path:
    digest = hashlib.sha256(json.dumps([PYTHON, PINS], sort_keys=True).encode()).hexdigest()[:12]
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").expanduser()
    return cache / "refactory-discovery-math" / f"py{PYTHON.replace('.', '')}-{digest}"


def _venv_python(home: Path) -> Path:
    return home / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def provision(home: Path | None = None) -> Path:
    home = Path(home or default_home())
    python = _venv_python(home)
    if _usable(python):
        return python
    uv = shutil.which("uv")
    if uv is None:
        raise InterpreterError("building the interpreter needs uv")
    home.parent.mkdir(parents=True, exist_ok=True)
    with _build_lock(home):
        if _usable(python):
            return python
        build = f"{_host()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        partial = home.with_name(f"{home.name}.partial-{build}")
        stale = home.with_name(f"{home.name}.stale-{build}")
        try:
            subprocess.run([uv, "venv", "-q", "--python", PYTHON, str(partial)], check=True)
            subprocess.run([uv, "pip", "install", "-q", "--python", str(_venv_python(partial)),
                            *(f"{name}=={version}" for name, version in PINS.items())], check=True)
            if _usable(python):
                return python
            if home.exists():
                home.rename(stale)
            partial.rename(home)
        finally:
            shutil.rmtree(partial, ignore_errors=True)
            shutil.rmtree(stale, ignore_errors=True)
    check.cache_clear()
    check(str(python))
    return python


def _usable(python: Path) -> bool:
    if not python.exists():
        return False
    try:
        check(str(python))
    except InterpreterMismatch:
        return False
    return True


def _host() -> str:
    import socket
    return "".join(c if c.isalnum() else "_" for c in socket.gethostname()) or "host"


@contextmanager
def _build_lock(home: Path) -> Iterator[None]:
    try:
        import fcntl
    except ImportError:
        yield
        return
    key = hashlib.sha256(str(home).encode()).hexdigest()[:16]
    with open(Path(tempfile.gettempdir()) / f"refactory-dm-interpreter-{key}.lock", "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
        except OSError:
            pass
        yield


def interpreter() -> str:
    explicit = os.environ.get(ENV, "").strip()
    python = Path(explicit) if explicit else _venv_python(default_home())
    if not python.exists():
        if explicit:
            raise InterpreterError(
                f"the interpreter for discovery-math is missing ({python}); build it with "
                f"`{Path(sys.executable).name} -m refactory_packages.discovery_math.interpreter`"
                f" or unset {ENV}")
        python = _auto_provision("discovery-math")
    check(str(python))
    return str(python)


def _auto_provision(label: str) -> Path:
    print(f"building the {label} interpreter (one time, about a minute)…",
          file=sys.stderr, flush=True)
    try:
        return provision()
    except (InterpreterError, OSError, subprocess.SubprocessError) as exc:
        raise InterpreterError(
            f"the interpreter for {label} could not be built automatically: {exc}; "
            f"build it with `{Path(sys.executable).name} -m "
            f"refactory_packages.discovery_math.interpreter`") from exc


@lru_cache(maxsize=None)
def check(python: str) -> dict[str, str]:
    probe = ("import importlib, importlib.metadata as m, json, sys\n"
             "def version(n):\n"
             "    try:\n"
             "        v = m.version(n)\n"
             "        if v is not None:\n"
             "            return v\n"
             "    except m.PackageNotFoundError:\n"
             "        pass\n"
             "    try:\n"
             "        mod = importlib.import_module(n)\n"
             "        return getattr(mod, '__version__', None)\n"
             "    except Exception:\n"
             "        return None\n"
             f"print(json.dumps({{'python': sys.version.split()[0], "
             f"**{{n: version(n) for n in {sorted(PINS)!r}}}}}))")
    try:
        out = subprocess.run([python, "-I", "-c", probe], capture_output=True, text=True,
                             timeout=PROBE_TIMEOUT_S, check=True).stdout
        found = json.loads(out)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise InterpreterError(f"{python} cannot report its packages: {exc}") from exc
    wrong = [f"{name} {found.get(name)} (pinned {version})"
             for name, version in PINS.items() if found.get(name) != version]
    if not str(found.get("python", "")).startswith(PYTHON + "."):
        wrong.insert(0, f"Python {found.get('python')} (pinned {PYTHON})")
    if wrong:
        raise InterpreterMismatch(f"{python} does not match the pins: " + ", ".join(wrong))
    return found


def main() -> int:
    print(provision())
    return 0


if __name__ == "__main__":
    sys.exit(main())
