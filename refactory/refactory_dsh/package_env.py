"""A package's own Python libraries: declared, built once, used where its steps run.

A package that needs libraries refactory does not ship (numpy, pandas, scipy, torch, ...)
lists them in ``requirements.txt`` beside its ``__init__.py``, in pip's format, index lines
included (``--index-url`` for a CPU-only torch, say). Nothing changes for a package that
has none.

- **Built once, outside any sandbox** (`ensure`): when the package is loaded (install,
  verify, the start of a run; `registry.load`), its requirements are compiled to a lock,
  constrained to the versions refactory itself runs with (so a clash fails here, naming
  the library, rather than as an odd import error inside a step), and a virtual
  environment is built from the lock with ``uv``, on refactory's own interpreter (the same
  Python, so compiled wheels load). Environments live in a shared cache under refactory's
  home, keyed by the lock and the Python version: two packages that need the same
  libraries share one, and a first build that downloads torch takes minutes (it says so).
- **Used only where a step runs** (`activate_for`): the op's own process (the walker's
  child, `nn/executor/op_child.py`; the spine's ``python -m refactory_dsh.run``) puts the
  environment's ``site-packages`` first on its path before importing the op. It only
  reads: inside a confined run (`run_confine`) nothing is built, and the cache's place is
  handed down from the process that built it (`ROOT_ENV`), never derived from
  ``XDG_CACHE_HOME`` or ``UV_CACHE_DIR``, which a confined run points into its own folder.
  An agent with tools in the package gets the environment's ``bin`` first on its ``PATH``.

Two rules follow from steps sharing refactory's interpreter, and the docs say them:
``mode.py`` and ``__init__.py`` import no declared library (refactory imports them to
read the package; only ops and agents use the libraries), and a package cannot pin a
different version of a library refactory itself uses (the lock refuses it).
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Iterator

#: The file a package declares its libraries in, beside its ``__init__.py``.
REQUIREMENTS = "requirements.txt"
#: A lock a package may carry (written deliberately, by create or a person): when present,
#: it is used as is instead of compiling ``requirements.txt``.
LOCK = "requirements.lock"
#: The cache's absolute path, set by the process that built an environment and inherited
#: by every step process it starts.
ROOT_ENV = "REFACTORY_PACKAGE_ENVS"
#: Written last into a built environment: an environment without it is not used.
MARKER = "refactory-env.json"
#: The prefix of a top-level package refactory loads (`registry.ROOT_PACKAGE`).
ROOT_PACKAGE = "refactory_packages"


class PackageEnvError(RuntimeError):
    """A package's environment cannot be built or is not there to use."""


# ── where things are ─────────────────────────────────────────────────────


def envs_root() -> Path:
    """The cache of built environments: handed down (`ROOT_ENV`), else refactory's home."""
    given = os.environ.get(ROOT_ENV)
    if given:
        return Path(given)
    from refactory_dsh.paths import refactory_home

    return (refactory_home() / "package-envs").resolve()


def requirements_file(package_dir: Path) -> Path | None:
    """``package_dir``'s ``requirements.txt`` when it names at least one library."""
    path = Path(package_dir) / REQUIREMENTS
    if not path.is_file():
        return None
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            return path
    return None


def _python_tag() -> str:
    return f"{sys.implementation.name}-{sys.version_info.major}.{sys.version_info.minor}"


def _digest(*parts: str) -> str:
    return hashlib.sha256("\n\0".join(parts).encode()).hexdigest()[:20]


def _lock_cache(requirements: Path) -> Path:
    """Where the lock compiled from these requirements on this Python is kept."""
    return envs_root() / "locks" / f"{_digest(requirements.read_text(), _python_tag())}.txt"


def lock_text(package_dir: Path) -> str | None:
    """The lock this package's environment is built from, if it has been made: the
    package's own ``requirements.lock``, else the one compiled into the cache. Read only."""
    requirements = requirements_file(package_dir)
    if requirements is None:
        return None
    own = Path(package_dir) / LOCK
    if own.is_file():
        return own.read_text()
    cached = _lock_cache(requirements)
    return cached.read_text() if cached.is_file() else None


def env_dir(lock: str) -> Path:
    return envs_root() / _digest(lock, _python_tag())


def site_packages(env: Path) -> Path:
    found = sorted((Path(env) / "lib").glob("python*/site-packages"))
    if not found:
        raise PackageEnvError(f"the environment {env} has no site-packages")
    return found[0]


# ── building (outside any sandbox) ───────────────────────────────────────


def _uv() -> str:
    found = shutil.which("uv")
    if not found:
        raise PackageEnvError(
            "a package declares libraries (requirements.txt), and building its environment "
            "needs uv, which is not on PATH; install uv (https://docs.astral.sh/uv/)")
    return found


@contextlib.contextmanager
def _locked(name: str) -> Iterator[None]:
    root = envs_root()
    root.mkdir(parents=True, exist_ok=True)
    with open(root / f".{name}.lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _constraints(directory: Path) -> Path:
    """Refactory's own installed versions, as constraints: a package's libraries resolve
    around them, or the build fails naming the clash."""
    pins: dict[str, str] = {}
    for dist in importlib.metadata.distributions():
        name = (dist.metadata.get("Name") or "").strip()
        if name and dist.version:
            pins.setdefault(re.sub(r"[-_.]+", "-", name).lower(), dist.version)
    path = directory / "constraints.txt"
    path.write_text("".join(f"{name}=={version}\n" for name, version in sorted(pins.items())))
    return path


def _run(command: list[str], what: str) -> None:
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        tail = "\n".join((done.stderr or done.stdout or "").strip().splitlines()[-15:])
        raise PackageEnvError(f"{what} failed:\n{tail}")


def _can_build(root: Path, package: str) -> None:
    """Raise `PackageEnvError` unless this process can write the cache: a confined process
    (an agent's shielded command, a sealed step) never builds, and says where to instead,
    rather than failing half way through a compile or an install."""
    try:
        root.mkdir(parents=True, exist_ok=True)
        probe = root / f".write-probe-{os.getpid()}"
        probe.write_text("")
        probe.unlink()
    except OSError as exc:
        raise PackageEnvError(
            f"package {package}'s environment is not built, and this process cannot build it "
            f"(it cannot write {root}: {exc.strerror or exc}); build it outside the sandbox, "
            f"with `refactory package verify {package}` or by starting a run") from exc


def ensure(package_dir: Path, *, say: Callable[[str], None] | None = None) -> Path | None:
    """Build ``package_dir``'s environment if it declares libraries and none is built yet;
    return it (None for a package with no ``requirements.txt``). Call it outside any
    sandbox: it compiles, downloads and writes the cache. Safe to call often: a built
    environment costs a few file reads. Sets `ROOT_ENV` so step processes find it."""
    package_dir = Path(package_dir)
    requirements = requirements_file(package_dir)
    if requirements is None:
        return None
    say = say or (lambda line: print(line, file=sys.stderr, flush=True))
    root = envs_root()
    os.environ[ROOT_ENV] = str(root)
    lock = lock_text(package_dir)
    if lock is not None and (env_dir(lock) / MARKER).is_file():
        return env_dir(lock)  # built: nothing to write, so this works in a sandbox too
    _can_build(root, package_dir.name)
    if lock is None:
        cached = _lock_cache(requirements)
        with _locked("compile"):
            if not cached.is_file():
                work = root / f".compile-{os.getpid()}"
                shutil.rmtree(work, ignore_errors=True)
                work.mkdir(parents=True)
                try:
                    out = work / "lock.txt"
                    _run([_uv(), "pip", "compile", str(requirements), "-o", str(out),
                          "--python", sys.executable, "--constraint", str(_constraints(work)),
                          "--emit-index-url", "--quiet", "--no-header"],
                         f"resolving {package_dir.name}'s libraries ({requirements})")
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(out, cached)
                finally:
                    shutil.rmtree(work, ignore_errors=True)
        lock = cached.read_text()
    env = env_dir(lock)
    if (env / MARKER).is_file():
        return env
    with _locked(env.name):
        if (env / MARKER).is_file():
            return env
        count = sum(1 for line in lock.splitlines() if line and not line.startswith(("#", "-", " ")))
        say(f"refactory: building the environment for package {package_dir.name} "
            f"({count} libraries); a first build can take minutes")
        work = root / f".{env.name}.tmp-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        try:
            (root / ".locks").mkdir(exist_ok=True)
            lock_file = root / ".locks" / f"{env.name}.txt"
            lock_file.write_text(lock)
            _run([_uv(), "venv", str(work), "--python", sys.executable, "--quiet"],
                 f"creating {package_dir.name}'s environment")
            _run([_uv(), "pip", "install", "--python", str(work / "bin" / "python"),
                  "-r", str(lock_file), "--constraint", str(_constraints(root / ".locks")),
                  "--quiet"],
                 f"installing {package_dir.name}'s libraries")
            (work / MARKER).write_text(json.dumps({
                "package": package_dir.name, "python": _python_tag(),
                "requirements": str(requirements)}, indent=1) + "\n")
            if env.exists():
                shutil.rmtree(env)
            os.replace(work, env)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return env


# ── using (where a step runs; read only) ────────────────────────────────


def package_dir_for(target: str) -> Path | None:
    """The folder of the refactory package a ``module:function`` (or dotted) target is in."""
    module = target.partition(":")[0] if ":" in target else target.rpartition(".")[0]
    parts = module.split(".")
    if len(parts) < 2 or parts[0] != ROOT_PACKAGE:
        return None
    try:
        spec = importlib.util.find_spec(".".join(parts[:2]))
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(list(spec.submodule_search_locations)[0])


def environment_for(package_dir: Path) -> Path | None:
    """The built environment of a package that declares libraries; None when it declares
    none. Raises `PackageEnvError` when it declares some and none is built."""
    if requirements_file(package_dir) is None:
        return None
    lock = lock_text(package_dir)
    env = env_dir(lock) if lock is not None else None
    if env is None or not (env / MARKER).is_file():
        raise PackageEnvError(
            f"package {Path(package_dir).name} declares libraries ({REQUIREMENTS}) but its "
            f"environment is not built under {envs_root()}; it is built when the package is "
            "loaded outside a sandbox (`refactory package verify`, or the start of a run)")
    return env


def activate_for(target: str) -> Path | None:
    """Put the environment of the package ``target`` belongs to first on this process's
    path; None (and nothing changed) when that package declares no libraries."""
    package_dir = package_dir_for(target)
    if package_dir is None:
        return None
    env = environment_for(package_dir)
    if env is None:
        return None
    path = str(site_packages(env))
    if path not in sys.path:
        sys.path.insert(0, path)
        importlib.invalidate_caches()
    return env
