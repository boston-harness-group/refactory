"""A built mode's agents work in their run folder and nowhere else.

A mode that create built (or edited) is code a model wrote, and so is what its agents do
with their tools. Graders capped two packages at D for it (d1/d2_m3_1130_0941): an agent
searched folders outside its run, read other runs' saved settings to find input paths,
copied its test into another folder and ran it there, and wrote ``/tmp/fixed_*.py``.

Every agent of such a run is confined to the run, on both runtimes, because both reach a
model through the same call (`model.DshModelClient.complete`, from the spine's
`worker_node` and the walker's `_visit_agent` alike):

- **Writes** only in its folder: DSH's ``workspace-write`` sandbox policy, rooted at the
  folder the agent works in (the run, or its workspace inside the run), enforced for its
  shell by bubblewrap, Landlock or Seatbelt and for its file tools by DSH's own fence
  (`workers.permission_patch`). Approval is ``never``, so a request for wider access is
  refused, and the run fence refuses it too.
- **No reads of other runs** through the file tools: the run fence (``run_fence_plugin.mjs``)
  refuses a ``read``, ``glob`` or ``grep`` of a path inside another run's folder, and a search
  from a folder that holds this run (it would sweep the runs beside it). Its shell can
  still read them: that needs read confinement, which is later work.
- **A temporary folder of its own**: ``TMPDIR`` and the package caches (pip, uv, npm, pnpm,
  ``XDG_CACHE_HOME``) point inside the run, so installs work, from a cold cache. Under
  bubblewrap ``/tmp`` is the command's own; under Landlock and Seatbelt the host's ``/tmp``
  stays writable, and only ``TMPDIR`` steers a tool away from it (`reach_scan` reports a
  ``/tmp`` path an agent names).

Nothing falls back silently: where nothing can confine the agent (no runner on the
machine, or a worker backend that brings its own settings) the run is refused, in one
sentence that names the opt-in (`workspace.UNCONFINED_OPT_IN`). The network is not cut.

Which runs: one whose mode comes from a package with a ``.origin.json`` (create and edit
install one) not promoted to ``trusted`` (`sandbox.promote`), and every run of create's own
smoke of the package it is building (`sandbox.smoke`). Hand-written modes (design,
fix_pack) are untouched. The run start records the answer in the run (`RECORD`), and the
model call reads it, from the folder it is given or the nearest one above it.
"""

from __future__ import annotations

import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The run's record: present only in a run whose agents are confined.
RECORD = Path(".refactory") / "confine.json"
#: The run's own temporary folder and package caches, and the run fence's log.
FOLDER = Path(".refactory") / "confine"
TOOL_LOG = "tool-calls.jsonl"

#: ``by`` for a run create's smoke started: its package has no ``.origin.json`` yet, so a
#: run start that finds none keeps this record rather than clearing it.
SMOKE = "create-smoke"
#: ``by`` for a run of an installed package create or edit built.
ORIGIN = "origin"

#: The files a run keeps in its ``.refactory`` folder, on either runtime: a folder holding
#: one is a run's (the fence and `reach_scan` use the same list).
RUN_MARKERS = ("run-config.json", "spine-status.json", "progress.json", "invocation.json",
               "declarations.json")


class ConfinementRefused(RuntimeError):
    """A built mode's agent cannot be confined here, and nobody opted out of confinement."""


@dataclass(frozen=True)
class Confinement:
    """A confined run: its folder and what its record says."""

    run: Path
    package: str
    by: str

    def tmp(self) -> Path:
        return self.run / FOLDER / "tmp"

    def environment(self) -> dict[str, str]:
        """The agent's environment: a temporary folder and package caches in the run.

        ``HOME`` stays the person's, read only, so their git and pip settings still apply;
        what a tool would write there fails instead. A ``pip install --user`` therefore
        fails: install into a virtual environment in the run.
        """
        tmp, cache = self.tmp(), self.run / FOLDER / "cache"
        for folder in (tmp, cache):
            folder.mkdir(parents=True, exist_ok=True)
        return {"TMPDIR": str(tmp), "TMP": str(tmp), "TEMP": str(tmp),
                "XDG_CACHE_HOME": str(cache), "UV_CACHE_DIR": str(cache / "uv"),
                "PIP_CACHE_DIR": str(cache / "pip"), "npm_config_cache": str(cache / "npm"),
                "npm_config_store_dir": str(cache / "pnpm-store")}


# ── which runs ────────────────────────────────────────────────────────────────

def _origin(root: Path) -> dict[str, Any] | None:
    path = Path(root) / ".origin.json"
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError):
        return None if not path.exists() else {}
    return found if isinstance(found, dict) else {}


def package_root(mode: Any) -> tuple[str, Path | None]:
    """The package a mode (an instance or its class) comes from, and its folder, or
    ``("", None)`` for a mode outside ``refactory_packages`` (a test's)."""
    cls = mode if isinstance(mode, type) else type(mode)
    parts = str(getattr(cls, "__module__", "")).split(".")
    if len(parts) < 2 or parts[0] != "refactory_packages":
        return "", None
    # From the file the class was loaded from, never by importing: a package the registry
    # evicted must not be loaded again from here.
    try:
        found = Path(inspect.getfile(cls)).resolve()
    except (TypeError, OSError):
        return parts[1], None
    # refactory_packages.<pkg>[.<sub>...].<module>: up from the module's folder to <pkg>.
    root = found.parent
    for _ in range(len(parts) - (2 if found.name == "__init__.py" else 3)):
        root = root.parent
    return parts[1], root


def is_built(root: Path | None) -> bool:
    """Whether the package in ``root`` was built by create or edit and not promoted: it has
    a ``.origin.json`` whose ``trust`` is not ``trusted``."""
    if root is None:
        return False
    recorded = _origin(root)
    return recorded is not None and recorded.get("trust") != "trusted"


def mark(workdir: Path, *, package: str, by: str) -> Path:
    """Record that ``workdir``'s agents are confined to it."""
    path = Path(workdir) / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 1, "package": package, "by": by,
                                "run": str(Path(workdir).resolve())}, indent=2) + "\n")
    return path


def mark_run(workdir: Path, mode: Any) -> bool:
    """At a run's start, on either runtime: record whether its agents are confined.

    The record is written for a built package's mode and removed for any other, so a
    folder that once held a built mode's run does not confine the next. A record create's
    smoke wrote (`SMOKE`) is kept: the package it builds has no ``.origin.json`` yet.
    Returns whether the run is confined.
    """
    package, root = package_root(mode)
    path = Path(workdir) / RECORD
    if is_built(root):
        mark(workdir, package=package, by=ORIGIN)
        return True
    if path.is_file() and _read(path).get("by") == SMOKE:
        return True
    path.unlink(missing_ok=True)
    return False


def _read(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def find(workdir: Path | str | None) -> Confinement | None:
    """The confinement of the run ``workdir`` is (or lies in: a data pass's folder), or None."""
    if workdir is None:
        return None
    here = Path(workdir).expanduser().resolve()
    for folder in (here, *here.parents):
        path = folder / RECORD
        if path.is_file():
            found = _read(path)
            return Confinement(run=folder, package=str(found.get("package") or ""),
                               by=str(found.get("by") or ""))
    return None


# ── one model call ────────────────────────────────────────────────────────────

def _opted_out() -> bool:
    from refactory_dsh.workspace import UNCONFINED_OPT_IN

    return os.environ.get(UNCONFINED_OPT_IN[0], "") == UNCONFINED_OPT_IN[1]


def refusal(confinement: Confinement, why: str) -> str:
    from refactory_dsh.workspace import UNCONFINED_OPT_IN

    name = confinement.package or "this mode"
    return (f"{name} was built by create, so its agents may work only in their run folder "
            f"{confinement.run}, and nothing here can confine them ({why}); install bubblewrap "
            "or run where Landlock is enabled, on the dsh worker backend, or set "
            f"{UNCONFINED_OPT_IN[0]}={UNCONFINED_OPT_IN[1]} to let them run with full access")


@dataclass(frozen=True)
class Call:
    """What a confined model call runs with (`apply`)."""

    cwd: Path | None
    confine: bool
    env: dict[str, str | None]
    fence: Path | None
    #: Set when the call works in the run itself, not a workspace: the workspace's own
    #: shell settings (its DSH home, its command timeout) are not the run's.
    in_run: bool


def apply(confinement: Confinement, *, route: dict[str, Any], runtime_root: Path | None,
          workdir: Path, cwd: Path | None, confine: bool,
          env: dict[str, str | None] | None) -> Call:
    """How one model call of a confined run works: in ``workdir`` (the run or a pass of it)
    unless a workspace gives ``cwd``, confined there, with the run's temporary folder and
    caches, behind the run fence.

    Raises `ConfinementRefused` when nothing can confine it, unless the person opted out
    (`workspace.UNCONFINED_OPT_IN`): then it runs with full access, said in a warning.
    """
    from refactory_dsh import target_guard
    from refactory_dsh.workspace import confinement as runner_for

    merged: dict[str, str | None] = {**confinement.environment(), **(env or {})}
    in_run = cwd is None
    where = Path(workdir) if cwd is None else Path(cwd)
    if in_run:
        runner, why = runner_for(route, runtime_root)
        confine = bool(runner)
    else:
        why = "its workspace could not be confined"
    if not confine:
        if not _opted_out():
            raise ConfinementRefused(refusal(confinement, why))
        target_guard.warn(f"{confinement.package or 'a built mode'}'s agent runs with full access "
                          f"in {where}: confinement is turned off ({why})")
        # The run keeps the person's choice beside its record.
        path = confinement.run / RECORD
        path.write_text(json.dumps({**_read(path), "unconfined": why}, indent=2) + "\n")
    return Call(cwd=where, confine=confine, env=merged, fence=confinement.run, in_run=in_run)


# ── the run's inputs (the product's `run_inputs`, through its entry point) ─────

_UNSET: Any = object()
_inputs: Any = _UNSET


def _input_copier() -> Any:
    """The product's input copying (its `run_inputs` module), found once through
    the ``refactory.run_inputs`` entry point; None when nothing provides it."""
    global _inputs
    if _inputs is _UNSET:
        import importlib.metadata

        found = importlib.metadata.entry_points(group="refactory.run_inputs")
        if len(found) > 1:
            raise RuntimeError(f"expected at most one 'refactory.run_inputs' entry point, got "
                               f"{[entry.name for entry in found]}")
        _inputs = next(iter(found)).load() if found else None
    return _inputs


def copy_inputs(workdir: Path, mode: Any, values: dict[str, Any], *,
                project: Path | None = None) -> dict[str, Any]:
    """A confined run's knob values with its inputs copied into the run and the knobs
    pointed at the copies (`run_inputs`); ``values`` as they are when nothing copies them."""
    copier = _input_copier()
    return values if copier is None else copier(Path(workdir), mode, values, project=project)


def copy_inputs_state(workdir: Path, mode: Any, state: dict[str, Any], *,
                      project: Path | None = None) -> dict[str, Any]:
    """`copy_inputs` on a mode state's knob values: the spine lowers a state, not values."""
    knobs = dict(state.get("knobs") or {})
    values = {name: entry.get("value") for name, entry in knobs.items() if isinstance(entry, dict)}
    copied = copy_inputs(workdir, mode, values, project=project)
    changed = {name: value for name, value in copied.items()
               if name in knobs and value != values.get(name)}
    if not changed:
        return state
    return {**state, "knobs": {**knobs, **{name: {**knobs[name], "value": value}
                                           for name, value in changed.items()}}}


def fence_config(run: Path) -> dict[str, Any]:
    """The run fence's settings (`run_fence_plugin.mjs`): the run, and where it logs."""
    return {"run": str(Path(run).resolve()), "markers": list(RUN_MARKERS),
            "log": str(Path(run).resolve() / FOLDER / TOOL_LOG)}
