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
- **And by the run's agents** (`mark_run`, `for_run`): the run's start records the
  environment of its mode's package in the run (``.refactory/package-env.json``), on both
  runtimes, and each agent's model call reads it from the folder it is given. An agent
  with tools gets the environment's ``bin`` first on its ``PATH`` and ``VIRTUAL_ENV``
  naming it (`agent_environment`), so its shell's ``python`` has the libraries; a sealed
  step whose Task declares no interpreter of its own runs with this one, bound read only
  (`tool_environment`, `seal.step_environment`).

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
from typing import TYPE_CHECKING, Any, Callable, Iterator

if TYPE_CHECKING:
    from refactory_dsh.task import ToolEnvironment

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
#: A run's record of the environment its agents use (`mark_run`), in the run's folder.
RUN_RECORD = Path(".refactory") / "package-env.json"
#: Set to False in a resource-limited subprocess so `ensure` returns a pre-built
#: environment but never starts uv (it panics under RLIMIT_AS).
BUILD_ALLOWED = True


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
    if not BUILD_ALLOWED:
        return None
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


# ── a run's agents (read only) ───────────────────────────────────────────


def _package_dir_for_mode_id(mode_id: str) -> Path | None:
    """The package directory for a chain component's ``mode_id`` (``"pkg/mode"``)."""
    pkg_name = mode_id.split("/", 1)[0] if "/" in mode_id else mode_id
    try:
        spec = importlib.util.find_spec(f"{ROOT_PACKAGE}.{pkg_name}")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(list(spec.submodule_search_locations)[0])


def mark_run(workdir: Path, package_dir: Path | None, *,
             graph: "Any | None" = None) -> Path | None:
    """At a run's start, on either runtime (`run_confine.mark_run`): record in the run the
    environment of the package its mode comes from (``package_dir``), for its agents
    (`for_run`). Every run writes its record, ``"env": null`` when its package declares no
    libraries (or it has no package), so the nearest record above an agent's folder is
    always its own run's: a run nested in another never takes the outer one's environment,
    and a folder that once held such a run does not hand the next one its environment.
    Builds nothing: raises `PackageEnvError` when the package declares libraries and none
    is built.

    When ``graph`` is given and has nodes with provenance (a chain), the record also maps
    each provenance-bearing node to the environment of its source package, so ``for_run``
    with a ``node_id`` returns the right one."""
    path = Path(workdir) / RUN_RECORD
    env = environment_for(package_dir) if package_dir is not None else None
    record: dict[str, Any] = {
        "package": Path(package_dir).name if package_dir else "",
        "env": str(env) if env is not None else None,
    }
    if graph is not None:
        nodes_map = _node_envs_from_graph(graph)
        if nodes_map:
            record["nodes"] = nodes_map
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n")
    return env


def _node_envs_from_graph(graph: "Any") -> dict[str, dict[str, str | None]]:
    """Build a ``{node_id: {"package": ..., "env": ...}}`` map for every node whose
    provenance names a component mode from a package different from the run's own."""
    nodes_record: dict[str, dict[str, str | None]] = {}
    seen_pkgs: dict[str, Path | None] = {}
    for node_id, node in getattr(graph, "nodes", {}).items():
        prov = getattr(node, "provenance", None)
        if not prov or "mode_id" not in prov:
            continue
        mode_id = prov["mode_id"]
        pkg_name = mode_id.split("/", 1)[0] if "/" in mode_id else mode_id
        if pkg_name not in seen_pkgs:
            seen_pkgs[pkg_name] = _package_dir_for_mode_id(mode_id)
        pkg_dir = seen_pkgs[pkg_name]
        if pkg_dir is None:
            continue
        node_env = environment_for(pkg_dir) if requirements_file(pkg_dir) else None
        nodes_record[node_id] = {
            "package": pkg_name,
            "env": str(node_env) if node_env is not None else None,
        }
    return nodes_record


def for_run(workdir: Path | str | None, *, node_id: str = "") -> Path | None:
    """The environment recorded for the run ``workdir`` is (or lies in: an item's pass, a
    workspace), from the nearest record above it; None when that record names none or there
    is none.

    When ``node_id`` is given and the run record has a per-node entry for it (a chain whose
    stages come from different packages), that entry's environment is returned instead of
    the run-level one.

    Raises `PackageEnvError` when the recorded environment is no longer built."""
    if not workdir:
        return None
    here = Path(workdir).expanduser().resolve()
    for folder in (here, *here.parents):
        path = folder / RUN_RECORD
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError, TypeError) as exc:
            raise PackageEnvError(f"the run's record of its package's environment {path} "
                                  f"cannot be read: {exc}") from exc
        recorded = None
        if node_id:
            node_entry = (data.get("nodes") or {}).get(node_id)
            if node_entry is not None:
                recorded = node_entry.get("env")
                if recorded is None:
                    return None
                env = Path(recorded)
                if not (env / MARKER).is_file():
                    raise PackageEnvError(
                        f"node {node_id}'s package environment {env} (recorded in {path}) "
                        "is not built; it is built when the package is loaded outside a "
                        "sandbox (`refactory package verify`, or the start of a run)")
                return env
        try:
            recorded = data["env"]
        except KeyError as exc:
            raise PackageEnvError(f"the run's record of its package's environment {path} "
                                  f"cannot be read: {exc}") from exc
        if recorded is None:
            return None
        env = Path(recorded)
        if not (env / MARKER).is_file():
            raise PackageEnvError(
                f"the run's package environment {env} (recorded in {path}) is not built; it "
                "is built when the package is loaded outside a sandbox (`refactory package "
                "verify`, or the start of a run)")
        return env
    return None


def agent_environment(environ: dict[str, str], env: Path) -> dict[str, str]:
    """``environ`` with ``env``'s ``bin`` first on ``PATH`` (its ``python`` and ``python3``,
    with the package's libraries) and ``VIRTUAL_ENV`` naming it: an agent's shell."""
    bindir = str(Path(env) / "bin")
    rest = [entry for entry in environ.get("PATH", "").split(os.pathsep)
            if entry and entry != bindir]
    return {**environ, "PATH": os.pathsep.join([bindir, *rest]), "VIRTUAL_ENV": str(env)}


def tool_environment(env: Path) -> ToolEnvironment:
    """``env`` as a sealed step's tool environment (`task.ToolEnvironment`): its interpreter
    as ``python3`` and ``python``, with what it has installed named."""
    from refactory_dsh.task import ToolEnvironment

    env = Path(env)
    python = env / "bin" / "python"
    found = sorted({(str(dist.metadata.get("Name") or ""), dist.version)
                    for dist in importlib.metadata.distributions(path=[str(site_packages(env))])
                    if dist.metadata.get("Name")})
    named = ", ".join(f"{name} {version}" for name, version in found) or "no libraries"
    version = f"{sys.version_info.major}.{sys.version_info.minor}"

    def interpreter() -> str:
        if not python.exists():
            raise PackageEnvError(f"the package environment {env} has no bin/python")
        return str(python)

    return ToolEnvironment(
        summary=f"python3 (and python) = Python {version} with {named} (the package's own "
                "libraries)",
        python=interpreter, packages=tuple(found))
