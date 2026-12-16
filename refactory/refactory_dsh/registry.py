"""Discover, list and resolve packages of modes.

Discovery is a scan of the ``refactory_packages`` distribution for subpackages
that declare ``PACKAGE``. Nothing here names a package: the library can enumerate
and import every package without knowing that any particular one exists.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

import structlog

from refactory_dsh.nn.package import Package, PackageError, mode_id, split
from refactory_dsh.paths import person_project, project_for_nodes, project_root

log = structlog.get_logger()

#: The distribution that holds packages, kept separate from the library so the
#: library cannot reach one by accident.
ROOT_PACKAGE = "refactory_packages"

#: Which packages a run may use, and which are switched off.
STATE_FILE = Path(".factory") / "packages.json"

#: What the writer records about where a package came from.
ORIGIN = ".origin.json"

#: Where generated packages land. The installed tree is read-only, so a run never
#: writes into the checkout; this is the writable side, and it is also the boundary
#: a sandbox needs.
WORKSPACE = Path(".factory") / "packages"

#: The ``.origin.json`` key a create or edit run records its smoke in: `SMOKE_PENDING`
#: from registration until the smoke passes, then `SMOKE_PASSED`. A package without the
#: key (installed, added, adopted, or registered before the key existed) is not marked.
SMOKE = "smoke"
SMOKE_PENDING = "pending"
SMOKE_PASSED = "passed"

#: The trust `add` and `import_package` record by default: a package brought in from
#: outside. One with no create provenance is not confined (`run_confine.is_built`): it
#: runs with the person's access, like any code they install. The listing marks it
#: ``imported``.
IMPORTED = "imported"

#: How the listing marks a package whose smoke has not passed (dm-264).
UNVERIFIED = "unverified (smoke not passed)"


class PackageClash(PackageError):
    """A package name exists in both the install and the workspace."""


def workspace_root(project: Path) -> Path:
    """The writable package root for a project."""
    return Path(project) / WORKSPACE


def install_workspace(project: Path, *, project_override: Path | None = None) -> Path | None:
    """Make workspace packages importable under `refactory_packages`.

    Extending the distribution's `__path__` is what lets a package in a writable
    directory be imported by the same ``refactory_packages.<name>`` path the
    installed ones use, so an op written in a generated package needs no special
    case and the op namespace does not depend on where a package happens to live.

    The requested workspace takes priority over previously installed workspaces.
    ``project_override``, when given, takes priority over that workspace too, so a
    worktree's ``.factory/packages/`` is importable alongside the shared one. No workspace
    ever goes before the installed packages: a project's ``default_pack`` cannot replace
    refactory's own (`load` refuses the clash by name).
    """
    import refactory_packages

    root = workspace_root(project)
    if not root.is_dir():
        if project_override is None:
            return None
    else:
        resolved = str(root.resolve())
        if resolved in refactory_packages.__path__:
            refactory_packages.__path__.remove(resolved)
        refactory_packages.__path__.insert(_after_installed(refactory_packages), resolved)
        importlib.invalidate_caches()
    if project_override is not None:
        override_root = workspace_root(project_override)
        if override_root.is_dir():
            override_resolved = str(override_root.resolve())
            if override_resolved in refactory_packages.__path__:
                refactory_packages.__path__.remove(override_resolved)
            refactory_packages.__path__.insert(_after_installed(refactory_packages), override_resolved)
            importlib.invalidate_caches()
            return override_root
    return root


def uninstall_workspace(project: Path, *, project_override: Path | None = None) -> None:
    """Remove workspace paths added by `install_workspace` from `refactory_packages.__path__`.

    A project that extends the distribution's path must undo it when the project
    is closed, so a later import scan of the distribution does not walk into a
    directory that belongs to a finished run.
    """
    import refactory_packages

    for p in (project, project_override):
        if p is None:
            continue
        resolved = str(workspace_root(p).resolve())
        try:
            refactory_packages.__path__.remove(resolved)
        except ValueError:
            pass
    importlib.invalidate_caches()


def _after_installed(distribution: Any) -> int:
    """Where a workspace goes on the distribution's path: first after the installed
    packages, so an installed name always resolves to refactory's own package."""
    installed = str(packages_root())
    paths = list(distribution.__path__)
    return paths.index(installed) + 1 if installed in paths else 0


def packages_root() -> Path:
    """The directory holding every package."""
    module = importlib.import_module(ROOT_PACKAGE)
    if not module.__file__:  # pragma: no cover - a namespace package has no dir
        raise PackageError(f"{ROOT_PACKAGE} is a namespace package; it needs a directory")
    return Path(module.__file__).parent


def _scan(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return [
        entry.name
        for entry in root.iterdir()
        if entry.is_dir() and (entry / "__init__.py").exists() and not entry.name.startswith("_")
    ]


def discover_names(project: Path | None = None) -> list[str]:
    """Every package directory, installed or in the workspace.

    Both roots are scanned, and a name in both is refused rather than resolved:
    silent precedence is how a contributor's package gets shadowed and nobody can
    find out.
    """
    installed = set(_scan(packages_root()))
    if project is None:
        return sorted(installed)
    here = set(_scan(workspace_root(Path(project))))
    clash = sorted(installed & here)
    if clash:
        raise PackageClash(
            f"package(s) {clash} exist in both the install and {workspace_root(Path(project))}; "
            "one must be renamed"
        )
    return sorted(installed | here)


def where(name: str, project: Path | None = None) -> Path | None:
    """Which root a package lives in, or ``None`` if it is not there."""
    for root in ([workspace_root(Path(project))] if project else []) + [packages_root()]:
        if (root / name / "__init__.py").exists():
            return root / name
    return None


#: One `load` at a time in a process: a load evicts the package's modules before it
#: imports them again (`_evict_workspace`), so two threads loading the same package (the
#: package check's runs, `package_check._run_stages`) could each find the other's modules
#: half gone. A caller that builds the loaded package's modes holds it across the build.
LOAD_LOCK = threading.RLock()


def load(name: str, project: Path | None = None) -> Package:
    """Import one package and return its manifest, with its provenance applied.

    A workspace package is evicted from the import cache first, because the workspace
    is mutable: create-mode rewrites it, and a regenerated package must never be
    judged by the module object the previous attempt left behind. Under `LOAD_LOCK`.
    """
    with LOAD_LOCK:
        return _load(name, project)


def _load(name: str, project: Path | None = None) -> Package:
    if project is not None:
        if (packages_root() / name).is_dir() and (workspace_root(Path(project)) / name).is_dir():
            raise PackageClash(
                f"package {name!r} exists in both refactory's installed packages and "
                f"{workspace_root(Path(project))}; a project's package never replaces a "
                "built-in one, so rename it")
        # A workspace package is only importable once the workspace is on the
        # distribution's path, and this is the one entry point that must not assume
        # a caller did it: a subprocess calling `load` directly is a real caller.
        install_workspace(Path(project))
        _evict_workspace(name, Path(project))
    from refactory_dsh import shielded_package

    shielded_package.install_guard()
    built = where(name, project)
    if shielded_package.wanted(built):
        # A package a model wrote is never imported in this process on Linux: its top
        # level, its modes' build() and score() run behind the shield, and what comes back
        # is a manifest of stand-in modes (`shielded_package`). Refused where nothing can
        # shield it, before any of its code runs.
        from refactory_dsh import package_env

        package_env.ensure(built)
        try:
            package = shielded_package.load(name, project, built)
        except PackageError as exc:
            # Behind the shield the same one-line refusal comes back wrapped in the
            # shield's own words; the person reads it once, as it was written.
            text, inner = str(exc), f"PackageError: package {name!r} can't load: "
            if inner not in text:
                raise
            raise PackageError(text[text.index(inner) + len("PackageError: "):]) from None
        if package.name != name:
            raise PackageError(
                f"package {name!r} declares the name {package.name!r}; they must agree"
            )
        return _with_provenance(package, project)
    try:
        module = importlib.import_module(f"{ROOT_PACKAGE}.{name}")
    except ImportError as exc:
        if getattr(exc, "name", None) == f"{ROOT_PACKAGE}.{name}" and where(name, project) is None:
            raise PackageError(f"there is no package {name!r} here; `refactory list` shows "
                               "what's here") from exc
        raise PackageError(f"cannot import package {name!r}: {exc}"
                           f"{_declared_import_hint(name, project, exc)}") from exc
    except Exception as exc:  # noqa: BLE001 -- one broken package must not break the rest
        raise PackageError(_broken_package(name, exc)) from exc
    from refactory_dsh import package_env

    # Its own libraries, built here, outside any sandbox, before a step needs them.
    package_env.ensure(Path(module.__file__).parent)
    package = getattr(module, "PACKAGE", None)
    if not isinstance(package, Package):
        raise PackageError(
            f"package {name!r} does not declare PACKAGE = Package(...) in its __init__.py"
        )
    if package.name != name:
        raise PackageError(
            f"package {name!r} declares the name {package.name!r}; they must agree"
        )
    return _with_provenance(package, project)


def _broken_package(name: str, exc: BaseException) -> str:
    """One line for a package whose own code fails while it is read: what failed, at
    which file and line, and what to do (a syntax error is the usual case)."""
    import traceback

    if isinstance(exc, SyntaxError):
        where_ = f"{exc.filename}:{exc.lineno}" if exc.filename else "its code"
        what = f"SyntaxError at {where_} ({exc.msg})"
    else:
        frames = traceback.extract_tb(exc.__traceback__)
        place = f" at {frames[-1].filename}:{frames[-1].lineno}" if frames else ""
        what = f"{type(exc).__name__}{place} ({exc})"
    return (f"package {name!r} can't load: {what}; fix it, or remove the package "
            f"(`refactory package remove {name}`)")


def _declared_import_hint(name: str, project: Path | None, exc: ImportError) -> str:
    """Why a package whose ``mode.py`` imports one of its declared libraries fails to load:
    refactory reads the package in its own process; only steps use those libraries."""
    from refactory_dsh import package_env

    missing = getattr(exc, "name", None) or ""
    if not isinstance(exc, ModuleNotFoundError) or not missing:
        return ""
    if _is_own_or_stdlib(missing, name):
        return ""
    for root in ([workspace_root(project)] if project is not None else []) + [packages_root()]:
        if package_env.requirements_file(root / name) is not None:
            return (f" (if {missing!r} is one of the package's own libraries, from its "
                    f"{package_env.REQUIREMENTS}: import it in the steps that use it, "
                    "never in mode.py or __init__.py, which refactory reads itself)")
    return (f". {missing!r} is not installed for this package; declare it in "
            f"`{name}/{package_env.REQUIREMENTS}` (pip format, e.g. `numpy>=1.26`). "
            "Refactory builds the package's own environment from that file before the check")


def _is_own_or_stdlib(module: str, package: str) -> bool:
    """True when the missing module is stdlib, refactory itself, or the package."""
    import sys
    top = module.split(".")[0]
    if top in getattr(sys, "stdlib_module_names", ()):
        return True
    return top in (package, ROOT_PACKAGE, "refactory_dsh")


def _evict_workspace(name: str, project: Path) -> None:
    """Drop a workspace package and its submodules from the import cache."""
    import sys

    root = workspace_root(project)
    if not (root / name / "__init__.py").exists():
        return
    module_name = f"{ROOT_PACKAGE}.{name}"
    for cached in [
        cached for cached in sys.modules
        if cached == module_name or cached.startswith(module_name + ".")
    ]:
        del sys.modules[cached]
    importlib.invalidate_caches()


def _origin_file(name: str, project: Path | None = None) -> Path | None:
    """The writer's record for a package, following the project it belongs to."""
    roots = [workspace_root(Path(project) if project is not None else project_for_nodes())]
    roots.append(packages_root())
    for root in roots:
        path = root / name / ORIGIN
        if path.exists():
            return path
    return None


def _with_provenance(package: Package, project: Path | None = None) -> Package:
    """Apply what the writer recorded, which outranks what the manifest claims.

    A manifest is code, and code can say anything. The tier a package is *run* under
    is the system's record of where it came from, so the record wins.
    """
    path = _origin_file(package.name, project)
    if path is None:
        return package
    try:
        recorded = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return package
    if not isinstance(recorded, dict):
        return package
    from dataclasses import replace as _replace

    changes = {}
    if recorded.get("trust") in ("trusted", "generated"):
        changes["trust"] = recorded["trust"]
    elif recorded.get("trust") == IMPORTED:
        # Brought in by hand: not create's, and not trusted until someone says so.
        changes["trust"] = "generated"
    if recorded.get("origin"):
        changes["origin"] = str(recorded["origin"])
    return _replace(package, **changes) if changes else package


def provenance(name: str, project: Path | None = None) -> dict[str, Any]:
    """Where a package came from, as the writer recorded it."""
    path = _origin_file(name, project)
    if path is None:
        return {"package": name, "trust": "trusted", "origin": "installed", "at": ""}
    try:
        recorded = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        recorded = {}
    return {"package": name, **recorded}


def smoke_state(name: str, project: Path | None = None) -> str:
    """What was recorded about a package's smoke (`SMOKE`): by the create or edit run that
    registered it, and by a later passing `package smoke`.

    `SMOKE_PASSED` when nothing was recorded: only a run that registered the package
    writes the key, so a package that never went through one has nothing to verify.
    """
    path = _origin_file(name, project)
    return _smoke_in(path) if path is not None else SMOKE_PASSED


def recorded_smoke(root: Path) -> str:
    """`smoke_state` for the package at ``root``."""
    return _smoke_in(Path(root) / ORIGIN)


def _smoke_in(path: Path) -> str:
    try:
        recorded = json.loads(path.read_text()) if path.is_file() else {}
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        recorded = {}
    return str(recorded.get(SMOKE, SMOKE_PASSED)) if isinstance(recorded, dict) else SMOKE_PASSED


def record_smoke(root: Path, status: str) -> None:
    """Record a smoke of the package at ``root`` (`SMOKE`)."""
    path = Path(root) / ORIGIN
    try:
        recorded = json.loads(path.read_text()) if path.exists() else {}
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        recorded = {}
    if not isinstance(recorded, dict):
        recorded = {}
    recorded[SMOKE] = status
    path.write_text(json.dumps(recorded, indent=2, default=str))


def discover(project: Path | None = None) -> dict[str, Package]:
    """Every package that loads. A package that fails to import is reported."""
    found: dict[str, Package] = {}
    if project is not None:
        install_workspace(Path(project))
    for name in discover_names(project):
        try:
            found[name] = load(name, project)
        except PackageError as exc:
            log.warning("package_unavailable", package=name, reason=str(exc))
    return found


def _contribution_kinds() -> dict[str, tuple[type, Any]]:
    """Each ``Package`` field that contributes selectable pieces, with the class its
    entries must be and the library's own table of names (which a package may not
    reuse)."""
    from refactory_dsh import optim, strategies
    from refactory_dsh.optim import Optimizer
    from refactory_dsh.outerloop import OuterLoop

    from refactory_dsh.optim.ranking import DraftRanker, RANKER_REGISTRY

    return {"strategies": (OuterLoop, strategies.STRATEGIES),
            "optimizers": (Optimizer, optim.REGISTRY),
            "rankers": (DraftRanker, RANKER_REGISTRY)}


def survey(attribute: str, project: Path | None = None
           ) -> tuple[dict[str, tuple[type, Package]], dict[str, str], dict[str, str]]:
    """What the usable packages contribute under ``attribute`` (``strategies`` or
    ``optimizers``): ``(found, refused, refused_names)``.

    ``found`` maps each class-level ``name`` to its class and the package providing
    it. The packages are the ones a mode may come from (:func:`usable_packages`: a
    package switched off for the project contributes nothing). A package that lists,
    under any contributing field, a class of the wrong kind, a name the library
    already has, or a name another package lists too is never resolved silently: the
    whole package is left out, as a package that fails to load is (:func:`discover`),
    logged, and recorded in ``refused`` (package -> why), with each name it lists
    under ``attribute`` in ``refused_names`` (name -> package), so a run that names
    one is refused with the reason and a listing can say why the package is missing."""
    kinds = _contribution_kinds()
    refused: dict[str, str] = {}
    packages = usable_packages(project)
    for package in packages.values():
        for field_name, (base, reserved) in kinds.items():
            for cls in getattr(package, field_name):
                if not (isinstance(cls, type) and issubclass(cls, base)):
                    refused.setdefault(package.name, (
                        f"package {package.name!r} lists {cls!r} under {field_name}, which "
                        f"is not a {base.__name__}"))
                elif str(cls.name) in reserved:  # type: ignore[attr-defined]
                    refused.setdefault(package.name, (
                        f"package {package.name!r} lists {str(cls.name)!r}, a name the "  # type: ignore[attr-defined]
                        "library already has; rename it"))
    for field_name in kinds:
        owners: dict[str, list[str]] = {}
        for package in packages.values():
            if package.name not in refused:
                for cls in getattr(package, field_name):
                    owners.setdefault(str(cls.name), []).append(package.name)
        for name, holders in sorted(owners.items()):
            if len(holders) > 1:
                for holder in holders:
                    refused.setdefault(holder, (
                        f"packages {' and '.join(repr(h) for h in sorted(holders))} both "
                        f"list {name!r}; one must be renamed"))
    found: dict[str, tuple[type, Package]] = {}
    refused_names: dict[str, str] = {}
    for package in packages.values():
        for cls in getattr(package, attribute):
            name = str(getattr(cls, "name", "") or "")
            if package.name in refused:
                refused_names.setdefault(name, package.name)
            else:
                found[name] = (cls, package)
    for package_name, reason in sorted(refused.items()):
        log.warning("package_unavailable", package=package_name, reason=reason)
    refused_names.pop("", None)
    return found, refused, refused_names


def contributions(attribute: str, project: Path | None = None) -> dict[str, tuple[type, Package]]:
    """The pieces the usable packages contribute, each with its package
    (:func:`survey`'s ``found``); a refused package's are left out."""
    return survey(attribute, project)[0]


def contributed(attribute: str, project: Path | None = None) -> dict[str, type]:
    """:func:`contributions` without the providing packages."""
    return {name: cls for name, (cls, _package) in contributions(attribute, project).items()}


def _state(project: Path) -> dict[str, Any]:
    path = Path(project) / STATE_FILE
    if not path.exists():
        return {"packages": {}}
    try:
        loaded = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {"packages": {}}
    return loaded if isinstance(loaded, dict) else {"packages": {}}


def _save_state(project: Path, data: dict[str, Any]) -> None:
    path = Path(project) / STATE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


def is_enabled(project: Path, name: str) -> bool:
    entry = _state(Path(project)).get("packages", {}).get(name)
    return True if entry is None else bool(entry.get("enabled", True))


def set_enabled(project: Path, name: str, enabled: bool) -> None:
    state = _state(Path(project))
    entry = state.setdefault("packages", {}).setdefault(name, {})
    entry["enabled"] = enabled
    _save_state(Path(project), state)


def installed_names(project: Path | None = None) -> list[str]:
    """Package directories on disk, enabled or not."""
    return discover_names(project)


def usable_packages(project: Path | None = None) -> dict[str, Package]:
    """The packages a run may take a mode, strategy or optimizer from: the enabled ones
    of ``project`` (:func:`resolve` refuses a disabled package's mode the same way);
    without a project, the installed ones, which no project has switched off."""
    return enabled_packages(Path(project)) if project is not None else discover(None)


def enabled_packages(project: Path) -> dict[str, Package]:
    return {
        name: package
        for name, package in discover(Path(project)).items()
        if is_enabled(Path(project), name)
    }


def resolve(project: Path, identifier: str) -> tuple[Package, type]:
    """The package and mode class for ``<package>/<name>``."""
    package_name, mode_name = split(identifier)
    install_workspace(Path(project))
    if not is_enabled(Path(project), package_name):
        raise PackageError(f"package {package_name!r} is disabled for this run")
    package = load(package_name, project)
    return package, package.mode(mode_name)


def catalogue(project: Path) -> dict[str, list[dict[str, Any]]]:
    """Modes grouped by package: the only way they are ever listed."""
    project = Path(project)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for name, package in discover(project).items():
        entry = package.describe()
        entry["enabled"] = is_enabled(project, name)
        root = where(name, project)
        entry["where"] = str(root) if root else ""
        grouped[name] = entry["modes"]  # type: ignore[assignment]
        for mode in grouped[name]:
            mode["package_enabled"] = entry["enabled"]
            mode["trust"] = entry["trust"]
            mode["where"] = entry["where"]
    return grouped


def render_catalogue(project: Path) -> str:
    """The grouped listing a user sees.

    For a person: what each mode is, and what stands in its way. How an agent runs a
    mode (the console verb, ``wf_open``, the gates that ask a person) is in the JSON
    catalogue (`refactory list --json`), not here.
    """
    lines: list[str] = []
    for name in installed_names(Path(project)):
        try:
            package = load(name, Path(project))
        except PackageError as exc:
            lines.append(f"{name}/  (unavailable: {exc})")
            continue
        state = "" if is_enabled(Path(project), name) else "  (disabled)"
        recorded_trust = str(provenance(name, Path(project)).get("trust") or package.trust)
        marks = [] if package.trust == "trusted" else [
            IMPORTED if recorded_trust == IMPORTED else package.trust]
        if not is_enabled(Path(project), name):
            marks.append("disabled")
        # A package a create or edit run registered is listed from that moment, because
        # its smoke has to import it; until the smoke passes it is a candidate, not a
        # mode that is known to run (dm-264).
        if smoke_state(name, Path(project)) != SMOKE_PASSED:
            marks.append(UNVERIFIED)
        # A declared tool this machine lacks is the one thing worth saying in a
        # listing: it is why a mode that is otherwise fine will not run here.
        needed = missing_tools(name, Path(project))
        if needed:
            marks.append("needs " + ", ".join(needed))
        suffix = f"  [{', '.join(marks)}]" if marks else ""
        lines.append(f"{name}/  {package.description}{suffix}")
        for mode in sorted(package.modes, key=lambda m: m.name):
            identifier = mode_id(name, mode.name)
            description = getattr(mode, "description", "")
            lines.append(f"  {identifier:<38} {description}")
    return "\n".join(lines) + "\n" if lines else "no packages installed\n"


SMOKE_ITEMS = 3

#: How long a smoke's model call waits for an unreachable endpoint (`DshModelClient.with_network_wait`).
SMOKE_NETWORK_WAIT_S = 60.0


def _smoke_receipt(name: str, project: Path | None = None) -> dict[str, Any]:
    """The internal smoke's receipt from ``.origin.json``, recorded at delivery."""
    path = _origin_file(name, project)
    if path is None:
        return {}
    try:
        origin = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return origin.get("smoke_receipt") or {} if isinstance(origin, dict) else {}


def _mode_smoke_items(mode: Any, receipt: dict[str, Any] | None = None) -> int:
    """The item count the internal smoke used, from the recorded receipt when present,
    else the mode's declared ``smoke_items`` knob, else the module default."""
    if receipt and receipt.get("smoke_items") is not None:
        return int(receipt["smoke_items"])
    knobs = (mode.state_dict().get("knobs") or {})
    entry = knobs.get("smoke_items")
    if isinstance(entry, dict) and "value" in entry:
        return int(entry["value"])
    return SMOKE_ITEMS


class _SandboxedRun:
    """What `smoke` reads of a run, from `sandbox.smoke`'s payload; or the refusal that
    stopped the smoke before it ran (``ran`` None, with the reason)."""

    def __init__(self, ran: Any, *, error: str = "") -> None:
        payload = (ran.payload or {}) if ran is not None and ran.ok else {}
        self.exit_ok = bool(ran is not None and ran.ok and payload.get("exit_ok"))
        self.error = error if ran is None or not ran.ok else ""
        self.error = self.error or str(payload.get("error") or "")
        if ran is not None and not ran.ok and not self.error:
            self.error = ran.problem()
        score = payload.get("score")
        self.score = float(score) if isinstance(score, (int, float)) else 0.0
        iterations = payload.get("iterations")
        self.iterations = iterations if isinstance(iterations, int) else 0
        # The spine writes the run's own ``item_records.json`` (`smoke` reads it then).
        self.item_records: list[dict[str, Any]] = []


def _loads_a_shielded_task(mode: Any, workdir: Path) -> bool:
    """Whether a data node of ``mode`` binds a Task that is code of a package a model
    wrote (`run_confine.task_package`): the walker would load it in this process, where
    the import guard refuses it. A mode that cannot say is left to its run to report."""
    from refactory_dsh import run_confine

    try:
        graph = mode.graph()
    except Exception:  # noqa: BLE001 -- the run itself reports a mode it cannot read
        return False
    for node in graph.nodes.values():
        if node.kind != "data":
            continue
        references = [node.task_ref] if node.task_ref else []
        references += [str(ref) for ref
                       in ((node.provenance or {}).get("component_task_refs") or {}).values()]
        if any(run_confine.task_package(str(ref), workdir) is not None
               for ref in references):
            return True
    return False


def smoke(project: Path, identifier: str, *, model: bool = False, client: Any = None) -> dict[str, Any]:
    """Run one mode once, so a package can be checked rather than merely imported.

    ``model`` supplies a model client to the run: a mode with an `agent` node cannot be
    scored without one, and most modes have one. ``client`` is that client, when the
    caller already settled its route; otherwise one is built on the stored choice.

    When ``model`` is true, :func:`~refactory_dsh.sandbox.smoke_sample` limits each
    data node to the mode's ``smoke_items`` knob value so the smoke checks the
    package works without running the whole dataset.

    When the package's ``.origin.json`` carries a ``smoke_receipt`` (recorded at
    delivery), the external smoke reuses the internal smoke's item count and split
    parameters so the two exercise exactly the same items.
    """
    import sys
    import tempfile

    package, mode_class = resolve(Path(project), identifier)
    mode = mode_class()
    if not model:
        client = None
    elif client is None:
        from refactory_dsh.model import DshModelClient

        # The route a run in this project gets: its refactory.workers.json included.
        client = DshModelClient(project=Path(project))

    if model and callable(getattr(client, "with_network_wait", None)):
        # A smoke is a quick check: an endpoint that cannot be reached is said in a
        # minute, not after the two hours a long run waits out an outage.
        client = client.with_network_wait(SMOKE_NETWORK_WAIT_S)

    receipt = _smoke_receipt(package.name, Path(project))
    split = receipt.get("split") or {}
    holdout = split.get("holdout") if split else None
    parts_manifest = split.get("parts_manifest") if split else None

    on_item = None
    sample: dict[str, Any] = {}
    item_scores: dict[str, float] = {}
    if model:
        route = client.route() if callable(getattr(client, "route", None)) else {}
        provider = route.get("provider", "")
        model_id = route.get("model", "")
        print(f"refactory: smoke {identifier} with {provider}/{model_id}",
              file=sys.stderr, flush=True)

        def on_item(event: str, _node_id: str, item_id: str, index: int, total: int, **kw: Any) -> None:
            if event == "start":
                print(f"  item {index + 1}/{total} ({item_id})…",
                      file=sys.stderr, flush=True)
            elif event == "finish":
                ok = kw.get("ok", True)
                tag = "ok" if ok else "failed"
                score = kw.get("score")
                if score is not None:
                    item_scores[item_id] = score
                print(f"  item {index + 1}/{total} ({item_id}) {tag}"
                      + (f" score={score}" if score is not None else ""),
                      file=sys.stderr, flush=True)

    smoke_items = _mode_smoke_items(mode, receipt)
    no_receipt = not receipt
    with tempfile.TemporaryDirectory(prefix="refactory-smoke-") as tmp:
        # A Task a model wrote is that package's own code. The walker below would load
        # it in this process, which may hold the person's keys; the smoke that can run
        # it is the sandboxed one create's check uses, whose spine runs the Task behind
        # the shield (`items.main`: list, setup and verify each shielded).
        if model and _loads_a_shielded_task(mode, Path(tmp)):
            from refactory_dsh import run_confine, sandbox

            context = client.context() if callable(getattr(client, "context", None)) else None
            net_env: dict[str, str] = {}
            _net = os.environ.get(run_confine.NETWORK_ENV)
            if _net is not None:
                net_env[run_confine.NETWORK_ENV] = _net
            try:
                ran = sandbox.smoke(
                    identifier, Path(tmp), project=Path(project), model=True,
                    model_context=context, smoke_items=smoke_items, holdout=holdout,
                    parts_manifest=parts_manifest, env=net_env)
            except (sandbox.SandboxError, run_confine.ConfinementRefused) as exc:
                result = _SandboxedRun(None, error=str(exc))
            else:
                sample = ran.payload.get("sample") or {}
                result = _SandboxedRun(ran)
        else:
            if model or receipt:
                from refactory_dsh.sandbox import smoke_sample

                sample = smoke_sample(mode, Path(tmp), smoke_items,
                                      holdout=holdout, parts_manifest=parts_manifest)
            result = mode.evaluate(Path(tmp), model=client, on_item=on_item)
        records = [record for record in (getattr(result, "item_records", None) or [])
                   if isinstance(record, dict)]
        if not records:
            records = _item_records_file(Path(tmp))
        crashed = _smoke_crash(records) if model else ""
        if result.exit_ok and not item_scores:
            for record in getattr(result, "item_records", None) or []:
                if isinstance(record, dict) and record.get("id") and record.get("score") is not None:
                    item_scores[str(record["id"])] = record["score"]
            if not item_scores:
                _collect_item_scores(Path(tmp), item_scores)
    # A person who fixed a package whose run's smoke failed clears the listing's mark by
    # smoking it here; a package with nothing recorded is left as it is (dm-264).
    exit_ok, error = result.exit_ok, result.error
    if not exit_ok and error and model:
        # "data: all 3 items failed" says that, not why: the first item's own error does.
        first = next((str(record["error_text"]) for record in records if record.get("error_text")), "")
        line = next((part.strip() for part in first.splitlines() if part.strip()), "")[:400]
        if line:
            error = f"{error}; first error: {line}"
    if exit_ok and crashed:
        # A crashed model step is recorded as a missing answer scored 0, which the run
        # counts as finished; a smoke that never reached a model has not passed.
        exit_ok, error = False, crashed
    if exit_ok and smoke_state(package.name, Path(project)) != SMOKE_PASSED:
        root = where(package.name, Path(project))
        if root is not None and (root / ORIGIN).is_file():
            record_smoke(root, SMOKE_PASSED)
    sampled_ids = sorted({item_id for ids in (sample.get("per_node") or {}).values()
                          for item_id in ids}) if sample else []
    return {
        "mode": identifier,
        "package": package.name,
        "exit_ok": exit_ok,
        "error": error,
        "score": result.score,
        "score_note": (f"{format(round(float(result.score), 6), 'g')} raw: the mode's own score"
                       if isinstance(result.score, (int, float)) and not isinstance(result.score, bool)
                       else "not scored"),
        "iterations": result.iterations,
        **({"smoke_sample": f"{len(sample.get('items', []))} items (limit {sample['item_limit']})"}
           if sample else {}),
        **({"item_ids": sampled_ids} if sample and sampled_ids else {}),
        **({"item_scores": item_scores} if sample and item_scores else {}),
        **({"note": "no smoke receipt on this package; using default split"}
           if no_receipt and model else {}),
    }


#: What a crashed step's error says when the model can never be reached as configured:
#: no key, or no route for the provider. A transport failure or spent retries is not
#: this: a short outage on one item must not fail a smoke the others passed.
_SMOKE_SETUP = re.compile(r"MISSING_CREDENTIAL|NO_ADAPTER|no adapter registered|credential|api key",
                          re.IGNORECASE)
#: Why a step went missing that is the model's own failed answer, not a crash: it ran out
#: of output room, of turns or of time (`items.missing_steps` causes).
_SMOKE_OWN_ANSWER = frozenset({"output_limit", "turn_cap", "timeout", "declared_timeout", "backstop"})


def _smoke_crash(records: list[dict[str, Any]]) -> str:
    """Why a smoke with a model failed although its run finished, or ``""``: every sampled
    item's model step crashed, or any item crashed with a credential or route error.
    An item the Task graded -- a score of 0 from a real answer included -- is no crash, nor
    is one whose missing step ran out of output, turns or time (the model's own answer).
    The answer names the first such error's first line."""
    from refactory_dsh.items import NO_ANSWER

    def crash_texts(record: dict[str, Any]) -> list[str]:
        if record.get("error_text"):
            return [str(record["error_text"])]
        if not str(record.get("fail_reason") or "").startswith(NO_ANSWER):
            return []
        return [str(info.get("error") or info.get("cause") or "crashed")
                for info in (record.get("missing_steps") or {}).values()
                if isinstance(info, dict) and info.get("cause") not in _SMOKE_OWN_ANSWER]

    crashed = [(record, texts) for record in records if (texts := crash_texts(record))]
    setup = [text for _record, texts in crashed for text in texts if _SMOKE_SETUP.search(text)]
    every = bool(records) and len(crashed) == len(records)
    if not setup and not every:
        return ""
    first = (setup or crashed[0][1])[0]
    line = next((part.strip() for part in first.splitlines() if part.strip()), first)[:400]
    if setup:
        return (f"the smoke did not reach a working model: {len(crashed)} of {len(records)} "
                f"sampled items failed before the model answered, with a key or provider "
                f"error; first error: {line}")
    return (f"every sampled item's model step crashed, so the smoke never got an answer; "
            f"first error: {line}")


def _item_records_file(workdir: Path) -> list[dict[str, Any]]:
    """The run's ``item_records.json``, or ``[]``."""
    try:
        found = json.loads((Path(workdir) / "item_records.json").read_text())
    except (OSError, ValueError):
        return []
    return [record for record in found if isinstance(record, dict)] if isinstance(found, list) else []


def _collect_item_scores(workdir: Path, item_scores: dict[str, float]) -> None:
    """Read per-item scores from the run's item_records.json when the on_item callback
    did not capture them (deterministic runs without a model client)."""
    path = workdir / "item_records.json"
    if not path.is_file():
        return
    try:
        records = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(records, list):
        return
    for record in records:
        if isinstance(record, dict) and record.get("id") and record.get("score") is not None:
            item_scores[str(record["id"])] = record["score"]


# ── the lifecycle ──────────────────────────────────────────────────────────
def _write_origin(
    root: Path, *, origin: str, trust: str, ref: str = "", source_name: str = "",
    confined: bool = False,
) -> Path:
    import datetime

    path = root / ORIGIN
    try:
        previous = json.loads(path.read_text()) if path.exists() else None
    except (OSError, json.JSONDecodeError):
        previous = None
    record: dict[str, Any] = {
        **({"source_provenance": previous} if isinstance(previous, dict) else {}),
        "origin": origin,
        "ref": ref,
        **({"source_package": source_name} if source_name else {}),
        "trust": trust,
        "at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    if confined:
        record["confined"] = True
    path.write_text(json.dumps(record, indent=2))
    return path


def add(project: Path, source: Path, *, as_name: str = "", trust: str = "imported") -> str:
    """Copy a package into the workspace, refusing a clash.

    A copy rather than a link, so the added package keeps working if the source is
    moved. The name is refused if it is already taken: the old registry resolved a
    clash by source precedence, silently, which is how a contributor's package gets
    shadowed and nobody can find out.

    A refusal is atomic: the copy is undone, so the workspace is exactly what it was
    before the call. A half-added package would turn the next attempt into a false
    name clash.
    """
    import shutil

    from refactory_dsh import package_rewrite

    project = Path(project)
    source = Path(source).resolve()
    if not (source / "__init__.py").exists():
        raise PackageError(f"{source} is not a package: it has no __init__.py")
    destination_root = workspace_root(project)
    if destination_root.is_dir() and source.is_relative_to(destination_root.resolve()):
        raise PackageError(f"{source} is already in the workspace")
    original = package_rewrite.declared_name(source)
    if as_name and not original:
        raise PackageError(
            "--as needs a direct literal PACKAGE name; dynamic or ambiguous identities "
            "must be prepared under the new name before importing"
        )
    name = as_name or original or source.name
    _check_name(name)
    existing = where(name, project)
    if existing is not None:
        raise PackageClash(
            f"package {name!r} already exists at {existing}; pass --as to rename it"
        )
    target = destination_root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.mkdir()
    except FileExistsError as exc:
        raise PackageClash(f"destination {target} already exists; no files were changed") from exc
    try:
        # The exclusive mkdir establishes ownership before cleanup can remove it.
        shutil.copytree(source, target, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if original and name != original:
            package_rewrite.rename(target, original, name)
        from refactory_dsh import run_confine

        _write_origin(target, origin=str(source), trust=trust, source_name=original,
                       confined=run_confine.is_built(source))
        install_workspace(project)
        # `load` refuses a package whose declared name differs, so it both checks
        # the copy and names the mismatch.
        load(name, project)
    except Exception:
        # The copy is before the check, so a refusal has to undo it: the residue
        # would make the next attempt a false name clash, and the clash message
        # sends the caller to `--as`, which is what they already passed.
        _evict_workspace(name, project)
        shutil.rmtree(target, ignore_errors=True)
        raise
    importlib.invalidate_caches()
    log.info("package_added", package=name, source=str(source), trust=trust)
    return name


def import_package(
    project: Path, source: str, *, ref: str = "", as_name: str = "", trust: str = "imported"
) -> str:
    """Bring a package in from a path or a git URL."""
    candidate = Path(source).expanduser()
    if candidate.exists():
        if ref:
            raise PackageError("--ref only applies to a git URL")
        return add(project, candidate, as_name=as_name, trust=trust)
    if not source.startswith(("http://", "https://", "git@")):
        raise PackageError(
            f"{source!r} is neither a path that exists nor a git URL; a package is a "
            "directory, so an import needs somewhere to copy it from"
        )
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="refactory-import-") as tmp:
        command = ["git", "clone", "--depth", "1"]
        if ref:
            command += ["--branch", ref]
        command += [source, tmp]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise PackageError(f"git clone failed: {result.stderr.strip()[-400:]}")
        name = add(project, Path(tmp), as_name=as_name, trust=trust)
        path = workspace_root(project) / name / ORIGIN
        recorded = json.loads(path.read_text())
        origin = source
        if source.startswith(("http://", "https://")):
            from urllib.parse import urlsplit, urlunsplit

            url = urlsplit(source)
            # Repository identity is useful provenance; transport credentials are not.
            origin = urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", ""))
        recorded.update(origin=origin, ref=ref)
        path.write_text(json.dumps(recorded, indent=2))
        return name


def remove(project: Path, name: str, *, force: bool = False) -> Path:
    """Delete a workspace package, refusing to break a dependent.

    Only the workspace is writable. The installed tree is read-only, so removing a
    shipped package is refused rather than attempted.
    """
    import shutil

    project = Path(project)
    target = where(name, project)
    if target is None:
        raise PackageError(f"no package {name!r}")
    if not target.is_relative_to(workspace_root(project)):
        raise PackageError(
            f"{target} is in the install tree, which is read-only; only workspace "
            "packages can be removed"
        )
    if not force:
        dependents = sorted(
            other
            for other in discover_names(project)
            if other != name and name in load(other, project).requires
        )
        if dependents:
            raise PackageError(
                f"{dependents} require {name!r}; remove them first, or pass --force"
            )
    shutil.rmtree(target)
    state = _state(project)
    state.get("packages", {}).pop(name, None)
    _save_state(project, state)
    importlib.invalidate_caches()
    log.info("package_removed", package=name)
    return target


# ── what a package needs that is not Python ────────────────────────────────
def tools(name: str, project: Path | None = None):
    """The tools a package declares, read without importing it.

    Delegated to :mod:`refactory_dsh.toolchain`, which owns the declaration. The
    registry is the reader here because it is the thing users already ask "what is
    this package?" of, and because the answer has to be available for a package
    that does not import -- the case a missing tool creates.
    """
    from refactory_dsh import toolchain

    return toolchain.read_tools(name, project)


def tool_report(
    project: Path | None = None, name: str | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Every declared tool of every package, with its status on this machine.

    Separate from :func:`verify` on purpose. A missing tool is a fact about the
    machine, not a defect of the package: the package is correct, listable and
    runnable-in-principle, and reporting it as a verification failure would make
    "this checkout has no Lean" indistinguishable from "this package is broken".
    A *malformed declaration* is a package defect, and that one does appear in
    ``verify``.
    """
    from refactory_dsh import toolchain

    project = Path(project) if project is not None else None
    report: dict[str, list[dict[str, Any]]] = {}
    for package_name in ([name] if name else discover_names(project)):
        try:
            report[package_name] = [
                status.to_dict() for status in toolchain.report(package_name, project)
            ]
        except toolchain.ToolDeclError as exc:
            report[package_name] = [{"name": "", "error": str(exc)}]
    return report


def missing_tools(name: str, project: Path | None = None) -> list[str]:
    """The names of required tools this machine does not have, for a listing."""
    from refactory_dsh import toolchain

    try:
        return [
            status.name
            for status in (status for status in toolchain.report(name, project))
            if not status.present and not status.tool.optional
        ]
    except toolchain.ToolchainError:
        return []


def verify(project: Path, name: str | None = None) -> dict[str, list[str]]:
    """Import every mode of a package and say what is wrong with it.

    A tool that is *absent* is not a finding here; see :func:`tool_report`. A
    tool *declaration* that cannot be read is, because that is a defect of the
    package rather than of the machine it landed on.
    """
    import sys

    from refactory_dsh import toolchain
    from refactory_dsh.nn import validate_state

    project = Path(project)
    findings: dict[str, list[str]] = {}
    for package_name in ([name] if name else discover_names(project)):
        problems: list[str] = []
        try:
            toolchain.read_tools(package_name, project)
        except toolchain.ToolDeclError as exc:
            problems.append(str(exc))
        try:
            package = load(package_name, project)
        except PackageError as exc:
            findings[package_name] = problems + [str(exc)]
            continue
        for required in package.requires:
            if where(required, project) is None:
                problems.append(f"requires {required!r}, which is not installed")
        for mode_class in package.modes:
            identifier = f"{package_name}/{mode_class.name}"
            mode_module = sys.modules.get(mode_class.__module__)
            has_pinned = mode_module is not None and hasattr(mode_module, "PINNED")
            has_adopted = getattr(mode_class, "adopted", False) is True
            if has_pinned and has_adopted:
                problems.append(
                    f"WARN: {identifier}: legacy adopted package with a pinned state: "
                    "re-adopt under a new name from the original run "
                    "(`refactory adopt --run <run> --as <new_name>`) to convert it to code"
                )
            try:
                mode = mode_class()
            except Exception as exc:
                problems.append(f"{identifier}: cannot be constructed: {exc}")
                continue
            for issue in validate_state(
                mode.state_dict(), invariants=mode.invariants(), resolve_calls=True,
                **mode.grader_scope(),
            ):
                problems.append(f"{identifier}: {issue}")
        findings[package_name] = problems
    return findings


def _check_name(name: str) -> None:
    from refactory_dsh.nn.package import _check as _validate

    _validate(name, "package")


def describe_mode(project: Path, identifier: str) -> dict[str, Any]:
    """One mode's surface, for a person about to optimize it or read a report."""
    package, mode_class = resolve(Path(project), identifier)
    mode = mode_class()
    described = mode.describe()
    described["package"] = package.name
    described["id"] = identifier
    described["readme"] = package.description
    described["tools"] = tool_report(Path(project), package.name)[package.name]
    return described


def main(argv: list[str] | None = None) -> int:
    """``python -m refactory_dsh.registry list | show <mode>``."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="refactory package",
        description="List packages of modes, or describe one mode.",
    )
    parser.add_argument(
        "verb",
        choices=["list", "show", "verify", "smoke", "tools", "add", "import", "remove",
                 "enable", "disable"],
        nargs="?", default="list",
    )
    parser.add_argument("target", nargs="?", help="a <package>/<name> mode, or a package")
    parser.add_argument("--project", default=str(person_project()))
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--model", action="store_true",
        help="for 'smoke': score a mode that calls a model, by supplying one",
    )
    parser.add_argument("--as", dest="as_name", default="", help="rename on add or import")
    parser.add_argument("--ref", default="", help="a git ref, for import")
    parser.add_argument("--force", action="store_true", help="override a refusal")
    args = parser.parse_args(argv)
    project = Path(args.project)

    def fail(message: str) -> int:
        # JSON only for a caller that asked for it; a person reads the sentence.
        print(json.dumps({"error": message}) if args.json else f"refactory: {message}",
              file=sys.stderr)
        return 2

    try:
        if args.verb == "list":
            print(
                json.dumps(catalogue(project), indent=2, default=str)
                if args.json
                else render_catalogue(project),
                end="\n" if args.json else "",
            )
            return 0
        if args.verb == "show":
            if not args.target:
                return fail("'show' needs a <package>/<name> mode")
            print(json.dumps(describe_mode(project, args.target), indent=2, default=str))
            return 0
        if args.verb == "verify":
            findings = verify(project, args.target or None)
            print(json.dumps(findings, indent=2, default=str))
            has_errors = any(
                msg for msgs in findings.values() for msg in msgs
                if not msg.startswith("WARN: ")
            )
            return 1 if has_errors else 0
        if args.verb == "tools":
            report = tool_report(project, args.target or None)
            print(json.dumps(report, indent=2, default=str))
            unusable = [
                entry
                for entries in report.values()
                for entry in entries
                if entry.get("error") or (entry.get("present") is False and not entry.get("optional"))
            ]
            return 1 if unusable else 0
        if args.verb == "smoke":
            if not args.target:
                return fail("'smoke' needs a <package>/<name> mode")
            client = None
            if args.model:
                from refactory_dsh.model import DshModelClient, ModelChoiceError, require_model_choice

                try:
                    # The smoke's agent nodes call a model: settle its route first (dm-258).
                    # Resolved for the package's project, as `refactory run` resolves it:
                    # the flags-free route, the project's refactory.workers.json, the
                    # environment and the stored choice.
                    client = require_model_choice(DshModelClient(project=project),
                                                  interactive=sys.stdin.isatty())
                except (ModelChoiceError, ValueError) as exc:  # no route, or an invalid workers file
                    print(f"refactory: {exc}", file=sys.stderr)
                    return 1
            result = smoke(project, args.target, model=bool(args.model), client=client)
            print(json.dumps(result, indent=2, default=str))
            if not result["exit_ok"] and result.get("error"):
                print(f"refactory: smoke failed: {result['error']}", file=sys.stderr)
            return 0 if result["exit_ok"] else 1
        if args.verb == "add":
            if not args.target:
                return fail("'add' needs a path to a package directory")
            print(json.dumps({"added": add(project, Path(args.target), as_name=args.as_name)}))
            return 0
        if args.verb == "import":
            if not args.target:
                return fail("'import' needs a path or a git URL")
            imported = import_package(
                project, args.target, ref=args.ref, as_name=args.as_name
            )
            print(json.dumps({"imported": imported}))
            return 0
        if args.verb == "remove":
            if not args.target:
                return fail("'remove' needs a package name")
            removed = remove(project, args.target, force=args.force)
            print(json.dumps({"removed": str(removed)}))
            return 0
        if args.verb in ("enable", "disable"):
            if not args.target:
                return fail(f"'{args.verb}' needs a package name")
            set_enabled(project, args.target, args.verb == "enable")
            print(json.dumps({args.verb + "d": args.target}))
            return 0
    except PackageError as exc:
        return fail(str(exc))
    return 0


if __name__ == "__main__":  # pragma: no cover - the entry point
    raise SystemExit(main())
