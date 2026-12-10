"""``refactory graph-op``: one structural operator, applied to a package's mode as code.

A builder (create's or edit's) or a person adds structure to a mode
-- a judge with a send-back, a routing judge, a step, parallel steps, a fallback, a step per
list element -- with the outer loop's own operators instead of writing the wiring itself:

    refactory graph-op <package>/<mode> <operator> --args '<json>' [--dry-run]

The mode's code is the input and the output. Its class is loaded from its source file, a
candidate is made from the state that code builds, and the one operator goes through
`Optimizer.attempt` with the mode's own `invariants()`, `edit_protected()`, `grader_nodes()`
and frozen knobs: the guard set, and so the refusals, the outer loop gives. On success the
result is written into the code as the smallest change that builds it (`writeback`, as
adopt writes a winner), replacing the mode's file atomically; the op is recorded
(`record`), and the diff is printed. On a refusal the
reasons are printed, the command exits non-zero, and nothing is written.

Where the package is: found from the working directory (`locate`), never from a run's
``REFACTORY_PROJECT``, so a builder in its workspace edits its own copy and never the
package installed in the person's project.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import difflib
import inspect
import json
import os
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from refactory_dsh import registry

#: The command, as people type it.
COMMAND = "refactory graph-op"

#: The same command on a package-building workspace's PATH (`install_command`), as a
#: create or edit builder types it.
WORKSPACE_COMMAND = "refactory-graph-op"

#: The build loop's builder node, whose workspace's ops an install carries into the
#: package's ``.origin.json`` (`run_records`). Only this node's workspace counts as the
#: builder's (create-mode owner, 2026-12-04): a builder node with another id would need
#: adding here.
BUILDER_NODE = "emit"

#: How long a graph-op waits for another one on the same package to finish (`_locked`)
#: before it refuses (``E-busy``).
LOCK_WAIT_S = 60.0

#: The key of ``.origin.json`` the applied ops are appended to (`record`).
ORIGIN_KEY = "graph_ops"

#: Where an op applied in a run's workspace is recorded (`record`): under the workspace's
#: own ``.refactory/``, which a workspace's diff leaves out, so the record never becomes a
#: file of the package's attempt.
WORKSPACE_RECORD = Path(".refactory") / "graph-ops.jsonl"


class GraphOpError(ValueError):
    """The command could not be set up (an unknown mode, unreadable --args): exit 2."""


@dataclass(frozen=True)
class Located:
    """A mode of a package found on disk: where its class is written, and how it loads."""

    package: str
    mode: str
    root: Path
    source_file: Path
    class_name: str
    module_package: str


@dataclass
class Outcome:
    """What one graph-op did: ``refused`` reasons, or the patched source and its record."""

    located: Located
    edit: dict[str, Any]
    before: str
    after: str = ""
    candidate: str = ""
    notes: list[str] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    recorded_in: Path | None = None
    #: What the op made (`made`): the nodes and edges it added and removed, and the knobs
    #: it set, with their values; an install keeps the op only while they hold.
    made: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.refused

    def diff(self) -> str:
        name = self.located.source_file.name
        return "".join(difflib.unified_diff(
            self.before.splitlines(keepends=True), self.after.splitlines(keepends=True),
            fromfile=f"a/{name}", tofile=f"b/{name}"))


# ── finding the package ───────────────────────────────────────────────────


def _declares_package(init: Path, name: str) -> bool:
    """Whether ``init`` (a package's ``__init__.py``) makes ``Package(name=<name>)``, read
    without running it."""
    try:
        tree = ast.parse(init.read_text())
    except (OSError, SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if called != "Package":
            continue
        named = [keyword.value for keyword in node.keywords if keyword.arg == "name"]
        for value in (*node.args[:1], *named):
            if isinstance(value, ast.Constant) and value.value == name:
                return True
    return False


def find_package(package: str, start: Path) -> Path | None:
    """The directory of ``package``, found from ``start`` upwards.

    At each directory: the directory itself when its ``__init__.py`` makes
    ``Package(name=<package>)`` (a run's workspace, whose root is the package's root, or a
    person standing in the package), else its ``.factory/packages/<package>`` (a person
    standing in the project). The search stops at the first git repository root, so a
    builder's workspace is never left for the project around it.
    """
    here = Path(start).absolute()
    for directory in (here, *here.parents):
        if _declares_package(directory / "__init__.py", package):
            return directory
        installed = registry.workspace_root(directory) / package
        if (installed / "__init__.py").is_file():
            return installed
        if (directory / ".git").exists():
            return None
    return None


@contextlib.contextmanager
def importable(package: str, root: Path) -> Iterator[None]:
    """``refactory_packages.<package>`` imports from ``root`` for the duration of a block,
    ahead of any other copy, and every module of it imported before is put back after.
    No bytecode is written into the package while it is read: a refused op leaves the
    package's folder exactly as it was."""
    import importlib

    import refactory_packages

    prefix = f"{registry.ROOT_PACKAGE}.{package}"
    saved = {name: module for name, module in sys.modules.items()
             if name == prefix or name.startswith(prefix + ".")}
    for name in saved:
        del sys.modules[name]
    with tempfile.TemporaryDirectory(prefix="graph-op-") as scratch:
        (Path(scratch) / package).symlink_to(Path(root).resolve(), target_is_directory=True)
        refactory_packages.__path__.insert(0, scratch)
        importlib.invalidate_caches()
        bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True
        try:
            yield
        finally:
            sys.dont_write_bytecode = bytecode
            refactory_packages.__path__.remove(scratch)
            for name in [name for name in sys.modules
                         if name == prefix or name.startswith(prefix + ".")]:
                del sys.modules[name]
            sys.modules.update(saved)
            importlib.invalidate_caches()


def locate(identifier: str, *, cwd: Path | None = None) -> Located:
    """``<package>/<mode>``'s class and its source file, from the working directory
    (`find_package`). Call inside `importable` for the package's root."""
    try:
        package, mode = registry.split(identifier)
    except ValueError as exc:
        raise GraphOpError(str(exc)) from exc
    root = find_package(package, Path(cwd or Path.cwd()))
    if root is None:
        raise GraphOpError(
            f"no package named {package!r} here: run it from the package's folder "
            f"(a run's workspace is one), or from the project that has "
            f".factory/packages/{package}")
    return Located(package, mode, root, Path(), "", "")


def _mode_class(located: Located) -> Located:
    """``located`` with its mode class found, by importing the package from its root."""
    import importlib

    try:
        module = importlib.import_module(f"{registry.ROOT_PACKAGE}.{located.package}")
    except Exception as exc:  # noqa: BLE001 - the package's own import error, said as it is
        raise GraphOpError(f"package {located.package!r} at {located.root} does not import: "
                           f"{type(exc).__name__}: {exc}") from exc
    manifest = getattr(module, "PACKAGE", None)
    if manifest is None:
        raise GraphOpError(f"{located.root / '__init__.py'} defines no PACKAGE")
    try:
        cls = manifest.mode(located.mode)
    except ValueError as exc:
        raise GraphOpError(str(exc)) from exc
    source_file = Path(os.path.realpath(inspect.getsourcefile(cls) or ""))
    root = located.root.resolve()
    if root not in source_file.parents:
        raise GraphOpError(
            f"mode {located.package}/{located.mode} is class {cls.__name__} from {source_file}, "
            f"outside the package at {root}; its code can only be changed where it is written")
    module_name = cls.__module__
    return Located(located.package, located.mode, located.root, source_file, cls.__name__,
                   module_name.rsplit(".", 1)[0] if "." in module_name else "")


# ── applying one operator ─────────────────────────────────────────────────


def attempt(located: Located, edit: dict[str, Any]) -> Outcome:
    """Apply ``edit`` to the mode's code through `Optimizer.attempt`, writing nothing.

    The candidate is the mode's code and what loading it builds; the guard set is the mode's
    own (its invariants, edit-protected and grader nodes, and its frozen knobs). Call inside
    `importable` for the package's root, so its relative imports and every ``call`` resolve.
    """
    from refactory_dsh.code_edits import load_mode_from_source
    from refactory_dsh.optim import Candidate, Proposal
    from refactory_dsh.optim.base import Optimizer

    source = located.source_file.read_text()
    outcome = Outcome(located=located, edit=edit, before=source)
    try:
        mode, state = load_mode_from_source(
            source, located.class_name, package=located.module_package,
            source_file=str(located.source_file))
    except Exception as exc:  # noqa: BLE001 - the mode's code does not load as it is
        outcome.refused = [f"E-load: {located.source_file} does not load as it is: "
                           f"{type(exc).__name__}: {exc}"]
        return outcome
    parent = Candidate.from_state(state)
    # Frozen knobs need no list here: `Optimizer.attempt` holds every knob its spec freezes.
    result = Optimizer().attempt(
        Proposal(edit=edit), parent, tuple(mode.invariants()), True, (), (parent.id,),
        seed_state=state, protected=tuple(mode.edit_protected()),
        graders=tuple(mode.grader_nodes()), record=False)
    if isinstance(result, list):
        outcome.refused = [str(reason) for reason in result] or ["E-internal: refused, no reason given"]
        return outcome
    # The op ran on graph data under the loop's guards; the mode's code is written as the
    # smallest change that builds the result (`writeback`, as adopt writes a winner).
    from refactory_dsh.writeback import verify_round_trip, write_back

    try:
        after = write_back(source, located.class_name, state, result.state,
                           package=located.module_package).source
    except Exception as exc:  # noqa: BLE001 - any writer failure is a refusal, not a crash
        reason: str | None = f"{type(exc).__name__}: {exc}"
    else:
        reason = verify_round_trip(after, located.class_name, result.state,
                                   package=located.module_package)
    if reason is not None:
        outcome.refused = [f"E-write-back: the result cannot be written into "
                           f"{located.source_file.name}: {reason}"]
        return outcome
    outcome.after = after
    outcome.candidate = result.id
    outcome.notes = [str(note) for note in (*result.repairs, *result.notes)]
    outcome.notes += beside_same_kind(state, result.state, str(edit.get("op")))
    outcome.made = made(state, result.state)
    return outcome


def _plain(value: Any) -> Any:
    """``value`` as JSON gives it back (tuples as lists), so a record and a state compare."""
    return json.loads(json.dumps(value, default=str))


def _structure(state: dict[str, Any]) -> tuple[set[str], set[tuple[Any, ...]], dict[str, Any]]:
    graph = state.get("graph") or {}
    return (set(graph.get("nodes") or {}),
            {(edge["source"], edge["target"], edge.get("condition"))
             for edge in graph.get("edges") or ()},
            {name: entry.get("value") for name, entry in (state.get("knobs") or {}).items()})


def made(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """What an op made of ``before`` to reach ``after``: the node ids and edges
    ``[source, target, condition]`` it added and removed, the knobs it added (by name: a
    new step's prompt is the builder's to write afterwards) and removed, each knob it set
    (one already there given another value) with its value, and each field it changed on
    a step that was there before (``fields``: what a rewire changes) with its value."""
    old_nodes, old_edges, old_knobs = _structure(before)
    new_nodes, new_edges, new_knobs = _structure(after)
    old_steps = (before.get("graph") or {}).get("nodes") or {}
    new_steps = (after.get("graph") or {}).get("nodes") or {}
    fields = {node: {name: value for name, value in _plain(new_steps[node]).items()
                     if _plain(old_steps[node]).get(name) != value}
              for node in sorted(old_nodes & new_nodes)}
    return _plain({"nodes": sorted(new_nodes - old_nodes),
                   "edges": sorted([list(edge) for edge in new_edges - old_edges], key=str),
                   "new_knobs": sorted(set(new_knobs) - set(old_knobs)),
                   "knobs": {name: value for name, value in sorted(new_knobs.items())
                             if name in old_knobs and old_knobs[name] != value},
                   "fields": {node: changed for node, changed in fields.items() if changed},
                   "removed_nodes": sorted(old_nodes - new_nodes),
                   "removed_knobs": sorted(set(old_knobs) - set(new_knobs)),
                   "removed_edges": sorted([list(edge) for edge in old_edges - new_edges],
                                           key=str)})


#: The parts of `made`, by the shape each must have: ids, edges or values by name.
_IDS = ("nodes", "new_knobs", "removed_nodes", "removed_knobs")
_EDGES = ("edges", "removed_edges")
_BY_NAME = ("knobs", "fields")


def well_formed(entry: Any) -> bool:
    """Whether a record entry has the shape `record` writes: a ``mode`` and a `made` whose
    parts are lists of ids, lists of ``[source, target, condition]`` edges, and objects."""
    if not isinstance(entry, dict) or not isinstance(entry.get("mode"), str):
        return False
    made_by = entry.get("made")
    if not isinstance(made_by, dict) or set(made_by) - {*_IDS, *_EDGES, *_BY_NAME}:
        return False
    return (all(isinstance(made_by.get(key, []), list)
                and all(isinstance(item, str) for item in made_by.get(key, [])) for key in _IDS)
            and all(isinstance(made_by.get(key, []), list)
                    and all(isinstance(edge, list) and len(edge) == 3
                            and all(isinstance(end, str) for end in edge[:2])
                            and (edge[2] is None or isinstance(edge[2], str))
                            for edge in made_by.get(key, [])) for key in _EDGES)
            and all(isinstance(made_by.get(key, {}), dict) for key in _BY_NAME)
            and all(isinstance(changed, dict) for changed in made_by.get("fields", {}).values()))


def checkable(made_by: dict[str, Any]) -> bool:
    """Whether a `made` holds anything to check: an op that changed nothing a record shows
    cannot be told to be in the delivered code, so it is not carried."""
    return any(made_by.get(key) for key in (*_IDS, *_EDGES, *_BY_NAME))


def holds(made_by: dict[str, Any], state: dict[str, Any]) -> bool:
    """Whether everything an op made (`made`, `well_formed`) is in ``state``: its nodes,
    edges and knobs there, the values and fields it set held, and what it removed still
    gone."""
    nodes, edges, knobs = _structure(state)
    steps = (state.get("graph") or {}).get("nodes") or {}
    return (set(made_by.get("nodes") or ()) <= nodes
            and {tuple(edge) for edge in made_by.get("edges") or ()} <= edges
            and set(made_by.get("new_knobs") or ()) <= set(knobs)
            and all(name in knobs and _plain(knobs[name]) == value
                    for name, value in (made_by.get("knobs") or {}).items())
            and all(node in steps and all(_plain(steps[node]).get(name) == value
                                          for name, value in changed.items())
                    for node, changed in (made_by.get("fields") or {}).items())
            and not set(made_by.get("removed_nodes") or ()) & nodes
            and not set(made_by.get("removed_knobs") or ()) & set(knobs)
            and not {tuple(edge) for edge in made_by.get("removed_edges") or ()} & edges)


#: The kinds of step a second one of beside the first is worth a note (`beside_same_kind`):
#: the structure a judge, a fork or a data pass adds. Agent and op steps beside each other
#: are the ordinary case.
STRUCTURE_KINDS = ("gate", "fork", "join", "data")


def beside_same_kind(before: dict[str, Any], after: dict[str, Any], operator: str) -> list[str]:
    """One note for each structural step (`STRUCTURE_KINDS`) ``operator`` added within two
    steps of one of the same kind that was already there (a second ``loop`` on a step
    stacks a second judge's gate beside the first, both sending it back): said, never
    refused."""
    old = (before.get("graph") or {}).get("nodes") or {}
    new = (after.get("graph") or {}).get("nodes") or {}
    near: dict[str, set[str]] = {}
    for edge in (after.get("graph") or {}).get("edges") or ():
        near.setdefault(edge["source"], set()).add(edge["target"])
        near.setdefault(edge["target"], set()).add(edge["source"])
    notes = []
    for added in sorted(set(new) - set(old)):
        kind = new[added].get("kind")
        if kind not in STRUCTURE_KINDS:
            continue
        reach = set(near.get(added, ())) | {far for step in near.get(added, ())
                                             for far in near.get(step, ())}
        beside = sorted(name for name in reach if name in old and old[name].get("kind") == kind)
        if beside:
            notes.append(f"{operator} added {kind} step {added!r} beside the {kind} "
                         f"step(s) {', '.join(repr(name) for name in beside)} already there; "
                         "check that both are meant")
    return notes


def _atomic_write(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` in one rename, keeping its permissions."""
    path = Path(path)
    mode = path.stat().st_mode & 0o7777 if path.exists() else 0o644
    handle, temp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w") as stream:
            stream.write(text)
        os.chmod(temp, mode)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def record_path(root: Path) -> Path:
    """Where an op on the package at ``root`` is recorded: in a run's workspace (a node's
    clone, `clones.is_workspace_clone`), the workspace's `WORKSPACE_RECORD`; anywhere else
    (a project's package, a person's own package repository), its ``.origin.json``."""
    from refactory_dsh.clones import is_workspace_clone

    root = Path(root)
    return root / WORKSPACE_RECORD if is_workspace_clone(root) else root / registry.ORIGIN


def record(outcome: Outcome, at: str) -> Path:
    """Record the applied op (``op``, ``args``, ``ts``, and the ``mode`` and resulting
    ``candidate`` id) beside the package and return where. ``.origin.json`` keeps every key
    it had, ``graph_ops`` gains one entry; a workspace's record gains one JSON line, which
    the install carries into the installed package's ``.origin.json`` (`run_records`)."""
    entry = {"op": outcome.edit.get("op"),
             "args": {key: value for key, value in outcome.edit.items() if key != "op"},
             "ts": at, "mode": f"{outcome.located.package}/{outcome.located.mode}",
             "candidate": outcome.candidate, "made": outcome.made}
    path = record_path(outcome.located.root)
    if path.name == registry.ORIGIN:
        origin: dict[str, Any] = {}
        if path.exists():
            loaded = json.loads(path.read_text())
            if not isinstance(loaded, dict):
                raise GraphOpError(f"{path} does not hold a JSON object")
            origin = loaded
        origin[ORIGIN_KEY] = [*(origin.get(ORIGIN_KEY) or []), entry]
        _atomic_write(path, json.dumps(origin, indent=2, default=str))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        previous = path.read_text() if path.exists() else ""
        _atomic_write(path, previous + json.dumps(entry, default=str) + "\n")
    return path


def apply(identifier: str, operator: str, args: dict[str, Any], *, dry_run: bool = False,
          cwd: Path | None = None) -> Outcome:
    """Apply ``operator`` with ``args`` to ``<package>/<mode>`` found from ``cwd``.

    Refused (``Outcome.refused``) with nothing written, applied and written (the mode's
    file replaced, the op recorded), or with ``dry_run`` applied and nothing written.
    Raises `GraphOpError` when there is nothing to apply it to.
    """
    if "op" in args and args["op"] != operator:
        raise GraphOpError(f"--args names op {args['op']!r}, but the operator is {operator!r}")
    edit = {"op": operator, **{key: value for key, value in args.items() if key != "op"}}
    found = locate(identifier, cwd=cwd)
    _require_own_workspace(found.root)
    _require_trust(found.root)
    # One graph-op at a time on a package, from reading its code to writing it back.
    with _locked(found.root) as free:
        if not free:
            return Outcome(located=found, edit=edit, before="", refused=[
                f"E-busy: another graph-op has been changing package {found.package!r} for "
                f"over {LOCK_WAIT_S:.0f} seconds; nothing was changed, so run it again once "
                "that one is done"])
        from refactory_dsh import shielded_package

        # A package a model wrote is read and tried behind the shield, as every other
        # load of it is (`shielded_package`); what it made comes back as data, and the
        # code and the record are written here.
        if shielded_package.wanted(found.root):
            outcome = _attempt_shielded(found, edit)
        else:
            outcome = attempt_at(found, edit)
        if outcome.ok and not dry_run:
            _write(outcome)
    return outcome


def attempt_at(found: Located, edit: dict[str, Any]) -> Outcome:
    """`attempt` on the package at ``found.root``, imported from there in this process."""
    with importable(found.package, found.root):
        located = _mode_class(found)
        import importlib as _il
        _mod = _il.import_module(f"{registry.ROOT_PACKAGE}.{located.package}")
        _cls = getattr(_mod, "PACKAGE").mode(located.mode)
        from refactory_dsh.nn.chain import chain_stages, chain_stages_from_class, refuse_chain
        identifier = f"{found.package}/{found.mode}"
        try:
            _graph = _cls().graph()
        except Exception:
            _stages = chain_stages_from_class(_cls)
            if _stages is not None:
                raise GraphOpError(refuse_chain(identifier, _stages)) from None
        else:
            _stages = chain_stages(_graph)
            if _stages:
                raise GraphOpError(refuse_chain(identifier, _stages))
        return attempt(located, edit)


#: An `Outcome`'s fields that cross from the shielded child as they are.
_OUTCOME_DATA = ("edit", "before", "after", "candidate", "notes", "refused", "made")


def answer(request: dict[str, Any]) -> dict[str, Any]:
    """The shielded child's side of `_attempt_shielded` (``answer_with``, `shielded_package.ask`): try
    the edit on the package at ``request["root"]`` and say what came of it, as data."""
    import dataclasses

    found = Located(request["name"], request["mode"], Path(request["root"]), Path(), "", "")
    try:
        outcome = attempt_at(found, request["edit"])
    except GraphOpError as exc:
        return {"nothing_to_apply": str(exc)}
    return {"located": {key: str(value) for key, value in dataclasses.asdict(outcome.located).items()},
            **{key: _plain(getattr(outcome, key)) for key in _OUTCOME_DATA}}


def _attempt_shielded(found: Located, edit: dict[str, Any]) -> Outcome:
    """`attempt_at` in a child process behind the shield: the package's code (its import,
    its mode's ``build()``, its invariants) never runs in this one. Raises
    `run_confine.ConfinementRefused` where nothing can shield the child."""
    from refactory_dsh import shielded_package

    root = Path(found.root).resolve()
    packages = registry.workspace_root(root.parent.parent.parent)
    project = packages.parent.parent if root.parent == packages.resolve() else None
    try:
        said = shielded_package.ask(found.package, project, root, {
            "answer_with": f"{__name__}:answer", "root": str(root), "mode": found.mode,
            "edit": edit})
    except shielded_package._Failed as exc:
        raise GraphOpError(f"package {found.package!r} at {root} could not be read behind "
                           f"the shield: {exc}") from exc
    if "nothing_to_apply" in said:
        raise GraphOpError(str(said["nothing_to_apply"]))
    where = said["located"]
    located = Located(where["package"], where["mode"], Path(where["root"]),
                      Path(where["source_file"]), where["class_name"], where["module_package"])
    return Outcome(located=located, **{key: said[key] for key in _OUTCOME_DATA})


def _require_own_workspace(root: Path) -> None:
    """Inside a run's workspace, edit only that workspace's clone. The runtime names the
    clone to the agent on every backend (`clones.BUILDER_CLONE`); a package outside it (the
    one installed in the person's project) is refused. Fail closed: a process that is in a
    workspace (its package is a node's clone, or its HOME is a clone's
    ``.refactory/home``) without that variable is refused too."""
    from refactory_dsh.clones import BUILDER_CLONE, is_workspace_clone

    named = os.environ.get(BUILDER_CLONE, "").strip()
    root = Path(root).resolve()
    if named:
        if root != Path(named).resolve():
            raise GraphOpError(
                f"E-workspace: this runs in the workspace {named}, and the package found is at "
                f"{root}, outside it; run it from the workspace, where the package's copy is")
        return
    home = Path(os.environ.get("HOME") or "/").absolute()
    in_home = (home.name == "home" and home.parent.name == ".refactory"
               and is_workspace_clone(home.parent.parent))
    if in_home or is_workspace_clone(root):
        raise GraphOpError(
            f"E-workspace: this runs in a run's workspace, but {BUILDER_CLONE} does not name "
            "its clone, so graph-op cannot tell which package it may change; it changes "
            "nothing here")


def _require_trust(root: Path) -> None:
    """Refuse a package found in a project's ``.factory/packages`` unless the person trusts
    that project (`trust.is_trusted`), as `refactory list` and `ceo` do: graph-op imports
    and runs the package's code. A run's workspace, or a package folder outside any
    project's ``.factory/packages``, is the caller's own."""
    from refactory_dsh import trust

    root = Path(root).absolute()
    packages = registry.workspace_root(root.parent.parent.parent)
    if root.parent != packages:
        return
    project = packages.parent.parent
    if not trust.is_trusted(project):
        raise GraphOpError(
            f"the project {project} is not trusted, so its package code does not run here; "
            f"`refactory trust {project}` trusts it")


@contextlib.contextmanager
def _locked(root: Path) -> Iterator[bool]:
    """An exclusive lock on the package's folder (on the folder itself, so no file is
    added to the package), held until the block ends: a second graph-op on the package
    waits, then reads the code the first one wrote. Yields False, holding nothing, when
    the lock is not free within `LOCK_WAIT_S`."""
    import fcntl
    import time

    handle = os.open(str(root), os.O_RDONLY)
    held = False
    try:
        deadline = time.monotonic() + LOCK_WAIT_S
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = True
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.1)
        yield held
    finally:
        if held:
            fcntl.flock(handle, fcntl.LOCK_UN)
        os.close(handle)


def _write(outcome: Outcome) -> None:
    """Record the op and write the patched code; refused (and nothing written) when the
    mode's file changed since it was read."""
    located = outcome.located
    if located.source_file.read_text() != outcome.before:
        outcome.refused = [f"E-changed: {located.source_file} changed after graph-op read it "
                           "(another edit of it); nothing was written, so run it again"]
        return
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    # The record first: a record that cannot be written leaves the code as it was.
    origin = record_path(located.root)
    saved = origin.read_bytes() if origin.exists() else None
    outcome.recorded_in = record(outcome, at)
    try:
        _atomic_write(located.source_file, outcome.after)
    except BaseException:
        if saved is None:
            origin.unlink(missing_ok=True)
        else:
            origin.write_bytes(saved)
        raise


def read_delivered(delivered: Path, package: str, modes: list[str]) -> dict[str, Any]:
    """Each named mode's graph and knob values as the package at ``delivered`` builds them,
    or why it could not be read. Runs in the sandbox (`delivered_states`): it imports the
    package, which is model-written code, and the driver never does."""
    from refactory_dsh.code_edits import load_mode_from_source

    found: dict[str, Any] = {}
    with importable(package, Path(delivered)):
        for mode in modes:
            try:
                located = _mode_class(Located(package, mode, Path(delivered), Path(), "", ""))
                state = load_mode_from_source(
                    located.source_file.read_text(), located.class_name,
                    package=located.module_package, source_file=str(located.source_file))[1]
                found[mode] = {"state": _plain({
                    "graph": state["graph"],
                    "knobs": {name: {"value": entry.get("value")}
                              for name, entry in (state.get("knobs") or {}).items()}})}
            except BaseException as exc:  # noqa: BLE001 - the package's own exit, said back
                found[mode] = {"error": f"{type(exc).__name__}: {exc}"}
    return found


def delivered_states(workdir: Path, delivered: Path, package: str,
                     modes: list[str]) -> tuple[dict[str, Any], dict[str, str]]:
    """The delivered modes' states, and why each one that could not be read was not, read
    in the sandbox as `sandbox.describe_package` reads a package: only data comes back."""
    import uuid

    from refactory_dsh.sandbox import run_sandboxed

    nonce = uuid.uuid4().hex
    code = ("import json\nfrom pathlib import Path\n"
            "from refactory_dsh.graph_op import read_delivered\n"
            f"found = read_delivered(Path({str(delivered)!r}), {package!r}, {list(modes)!r})\n"
            f"print(json.dumps({{'nonce': {nonce!r}, 'modes': found}}, default=str))\n")
    result = run_sandboxed(code, workdir=Path(workdir) / "graph-op-check", env=dict(os.environ))
    found = result.payload.get("modes") if result.payload.get("nonce") == nonce else None
    if not result.ok or not isinstance(found, dict):
        why = (result.stderr.strip().splitlines() or [f"exit status {result.returncode}"])[-1]
        return {}, {mode: f"the check of the delivered code did not finish: {why}"
                    for mode in modes}
    states = {mode: value["state"] for mode, value in found.items()
              if isinstance(value, dict) and isinstance(value.get("state"), dict)}
    return states, {mode: str((found.get(mode) or {}).get("error") or "not read")
                    for mode in modes if mode not in states}


def run_records(workdir: Path, delivered: Path, package: str,
                inherited: Any = ()) -> tuple[list[dict[str, Any]], str]:
    """The ops to record in the installed package's ``graph_ops``: those an earlier create
    or revision recorded (``inherited``) and those this run's builder applied
    (`WORKSPACE_RECORD` in the `BUILDER_NODE`'s clone), in that order, each kept only while
    everything it made (`made`) is in its mode as the delivered code at ``delivered``
    builds it (`holds`); and a one-line note of those not kept, and why (empty when none).

    Of several kept ops that added the same step only the last is kept (a judge removed by
    hand and added again is one judge). An op whose record is malformed (`well_formed`) or
    holds nothing to check (`checkable`), or whose mode the delivered code does not have or
    cannot load (a renamed mode), is not kept. The delivered code is read in the sandbox
    (`delivered_states`); the record never stops an install."""
    from refactory_dsh.workspace import ROOT

    entries: list[Any] = list(inherited) if isinstance(inherited, list) else []
    for path in sorted((Path(workdir) / ROOT / BUILDER_NODE).glob(f"*/{WORKSPACE_RECORD}")):
        for line in path.read_text().splitlines():
            try:
                entry = json.loads(line) if line.strip() else None
            except ValueError:
                entry = line
            if entry is not None and entry not in entries:
                entries.append(entry)
    if not entries:
        return [], ""
    counts = {"malformed": 0, "nothing to check": 0, "not in the delivered code": 0}
    checked = []
    for entry in entries:
        if not well_formed(entry):
            counts["malformed"] += 1
        elif not checkable(entry["made"]):
            counts["nothing to check"] += 1
        else:
            checked.append(entry)

    def mode_of(entry: dict[str, Any]) -> str:
        return entry["mode"].split("/", 1)[-1]

    modes = sorted({mode_of(entry) for entry in checked})
    states, unread = delivered_states(workdir, delivered, package, modes) if modes else ({}, {})
    kept = []
    for entry in checked:
        if mode_of(entry) in states:
            if holds(entry["made"], states[mode_of(entry)]):
                kept.append(entry)
            else:
                counts["not in the delivered code"] += 1
    kept = [entry for index, entry in enumerate(kept)
            if not any(mode_of(later) == mode_of(entry)
                       and set(later["made"].get("nodes") or ()) & set(entry["made"].get("nodes") or ())
                       for later in kept[index + 1:])]
    parts = [f"{count} {why}" for why, count in counts.items() if count]
    unread_count = sum(mode_of(entry) in unread for entry in checked)
    if unread_count:
        parts.append(f"{unread_count} whose mode(s) {', '.join(sorted(unread))} could not be "
                     f"read in the installed package "
                     f"({'; '.join(unread[mode] for mode in sorted(unread))})")
    return kept, ("graph-op records not carried: " + ", ".join(parts)) if parts else ""


# ── the command ───────────────────────────────────────────────────────────


def install_command(directory: Path) -> Path:
    """Write `WORKSPACE_COMMAND` into ``directory`` (a builder workspace's PATH entry,
    `package_check.install`): this command on refactory's own interpreter and code,
    isolated (``-I``), so nothing in the workspace it runs in shadows a module."""
    import shlex

    import refactory_dsh

    root = str(Path(refactory_dsh.__file__).resolve().parent.parent)
    code = (f"import sys; sys.path.insert(0, {root!r}); from refactory_dsh.graph_op import main; "
            f"raise SystemExit(main(prog={WORKSPACE_COMMAND!r}))")
    script = Path(directory) / WORKSPACE_COMMAND
    script.write_text(
        "#!/bin/sh\n"
        "# Written by refactory (graph_op.py): one of the outer loop's operators, applied to\n"
        "# a mode of the package in this workspace as a change to its code.\n"
        f"exec {shlex.quote(sys.executable)} -I -B -c "
        f"{shlex.quote(code)} \"$@\"\n")
    script.chmod(0o755)
    return script


def operators_help() -> str:
    """Each operator the catalogue has, with its fields: read from the catalogue, so the
    help never describes an operator the code does not have."""
    from refactory_dsh.nn import edits as nn_edits

    lines = []
    for entry in nn_edits.catalogue():
        fields = ", ".join(entry["fields"])
        lines.append(f"  {entry['op']} ({fields})")
        lines.append(textwrap.fill(entry["description"], width=88, initial_indent="      ",
                                   subsequent_indent="      "))
    return "\n".join(lines)


def build_parser(prog: str = COMMAND) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Add structure to a mode with one of the outer loop's operators: a judge with a\n"
            "send-back (loop), a routing judge (route), a step (insert), parallel steps\n"
            "(parallelize), a fallback (fallback), a step per list element (map), and the\n"
            "rest below. The operator changes the mode's code (its build() and declare()),\n"
            "with the same checks the outer loop makes. When it is refused, the reasons are\n"
            "printed and nothing changes. Run it from the package's folder (a run's\n"
            "workspace is one) or from the project folder."),
        epilog=(
            "operators (fields for --args):\n" + operators_help() + "\n\n"
            "example:\n"
            f"  {prog} my_pkg/my_mode loop --args "
            "'{\"step\": \"draft\", \"judge\": \"agent\", \"text\": \"Is the draft complete?\"}'"),
    )
    parser.add_argument("mode", help="the mode to change, as <package>/<mode>")
    parser.add_argument("operator", help="the operator to apply (listed below)")
    parser.add_argument("--args", default="{}", dest="op_args", metavar="JSON",
                        help="the operator's fields, as one JSON object")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the change it would make, and change nothing")
    return parser


def main(argv: list[str] | None = None, prog: str = COMMAND) -> int:
    """Apply one operator; 0 when applied (or a dry run passed), 1 when refused, 2 when
    there was nothing to apply it to. ``prog`` is the name it was called by."""
    args = build_parser(prog).parse_args(argv)
    try:
        op_args = json.loads(args.op_args)
    except json.JSONDecodeError as exc:
        print(f"{prog}: --args is not JSON: {exc}", file=sys.stderr)
        return 2
    if not isinstance(op_args, dict):
        print(f"{prog}: --args must be one JSON object, got {type(op_args).__name__}",
              file=sys.stderr)
        return 2
    from refactory_dsh.run_confine import ConfinementRefused

    try:
        outcome = apply(args.mode, args.operator, op_args, dry_run=args.dry_run)
    except (GraphOpError, ConfinementRefused) as exc:
        # Nothing to apply it to, or a package a model wrote on a machine where nothing
        # can shield it: said in its own words, nothing changed.
        print(f"{prog}: {exc}", file=sys.stderr)
        return 2
    if not outcome.ok:
        print(f"{prog}: {args.operator} on {args.mode} was refused; nothing was changed:",
              file=sys.stderr)
        for reason in outcome.refused:
            print(f"- {reason}", file=sys.stderr)
        return 1
    file = outcome.located.source_file
    if args.dry_run:
        print(f"{prog}: {args.operator} on {args.mode} passes every check (candidate "
              f"{outcome.candidate}); dry run, so {file} is unchanged. The change:")
    else:
        print(f"{prog}: applied {args.operator} to {args.mode} (candidate "
              f"{outcome.candidate}); wrote {file}, recorded in {outcome.recorded_in}.")
    for note in outcome.notes:
        print(f"note: {note}")
    print(outcome.diff(), end="")
    return 0


if __name__ == "__main__":  # pragma: no cover - the command's entry point
    raise SystemExit(main())
