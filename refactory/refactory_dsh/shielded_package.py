"""A built package's own Python runs behind the shield, never in the driver's process.

A package create or edit built is code a model wrote: not only its steps (`run_confine.
code_runner`) but the module itself (whatever its top level does on import), its mode's
``build()`` and its ``score()``. Loaded in the driver's process, any of them reads what
the person can read: their keys. So on Linux the driver never imports such a package.
`registry.load` asks here instead, and gets a manifest whose mode classes are stand-ins:

- :func:`load` runs a child process behind the shield (`run_confine.code_shield`, the
  one the package's steps get) that imports the package, builds each mode, and answers
  with plain data: each mode's names and its state (`Mode.state_dict`: the graph, the
  knobs, the ports, the memory), as JSON.
- A stand-in mode (`_stand_in`) is an ordinary `Mode` built from that state. Its
  ``score()`` asks a shielded child again, handing it the run's result and getting a
  number back.

Only JSON crosses back, so nothing the child answers can make the driver import the
package (a pickle could). Where nothing can shield the child the load is refused
(`run_confine.ConfinementRefused`) before any of the package's code has run. Not on
another platform, not behind the shield already, not with the person's opt-out, and not
for a hand-written, shipped, hand-imported or trusted package: those load in process, as
before.

A mode's hooks cross too: the ones that answer plain data (`HOOKS`), ``insertable()``
(nodes, as their states) and ``invariants()``: an invariant's name and description
cross as data, and its ``check`` asks a shielded child, which runs the real one on the
graph and state it is handed and answers with the violation or nothing.

What does not cross: a built package's own strategies, optimizers and rankers (the outer
loop's, which load a package in process).
"""

from __future__ import annotations

import contextlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterator

#: The hooks of a mode whose answers are plain data: asked once behind the shield and
#: answered by the stand-in from then on.
HOOKS = ("protected_nodes", "grader_nodes", "claude_code_versions", "edit_protected",
         "grader_scope", "edit_policy", "guidance", "preferred_edits")
#: The class attribute a stand-in carries: its package's folder (`run_confine.package_root`
#: cannot ask the import system where a class it never imported came from).
ROOT_ATTRIBUTE = "__refactory_package_root__"
#: The class attribute through which a stand-in answers its contract card's item fields
#: (`nn.contract._derive_item`): the Task a mode binds may be the package's own code, so
#: it is read behind the shield, never imported by the driver.
CARD_ITEM_ATTRIBUTE = "__refactory_card_item__"
#: The most item fields a card takes from a shielded child, and the longest one.
CARD_FIELDS, CARD_FIELD_CHARS = 64, 120
#: Seconds a shielded child gets to import a package and answer.
TIMEOUT_S = 300

_REQUEST = "request.pickle"
_ANSWER = "answer.json"
#: What each package's child last answered, by its folder and its files' state.
_described: dict[tuple[str, tuple[Any, ...]], dict[str, Any]] = {}
_lock = threading.Lock()


def wanted(package_dir: Path | None) -> bool:
    """Whether the package in ``package_dir`` loads behind the shield here: one a model
    wrote -- a built one (`run_confine.is_built`), or one create is still building
    (`_under_construction`) -- on Linux, in a process
    the shield does not already hold, unless the person opted out
    (``workspace.UNCONFINED_OPT_IN``)."""
    from refactory_dsh import run_confine

    if package_dir is None or not run_confine._linux():
        return False
    if os.environ.get(run_confine.SHIELDED_ENV) == "1" or run_confine._opted_out():
        return False
    if Path(package_dir).name in _in_process:
        return False
    return run_confine.is_built(Path(package_dir)) or _under_construction(Path(package_dir))


def _under_construction(package_dir: Path) -> bool:
    """Whether ``package_dir`` is create's view of a package it is building: a project's
    package (in a ``.factory/packages`` folder) inside a run's folder. Not a package in
    an agent's workspace there (the agent's own sandbox holds whatever its shell runs),
    and never a shipped package, wherever a clone of the checkout lies."""
    from refactory_dsh import run_confine
    from refactory_dsh.paths import PROJECT_MARKER

    here = package_dir.resolve()
    parts = here.parts
    if parts[-len(PROJECT_MARKER.parts) - 1:-1] != PROJECT_MARKER.parts:
        return False
    if any(parts[i:i + 2] == (".refactory", "workspaces") for i in range(len(parts) - 1)):
        return False
    return run_confine.in_a_run(here)


#: The packages this process loads itself after all (`in_process`).
_in_process: set[str] = set()


def in_process(mode_class: type) -> type:
    """The real class behind a stand-in, imported in this process, for the outer loop: it
    edits a mode's source and runs each candidate's code where it runs itself, so it
    cannot work from a stand-in. Said in one line, once per package; the package's steps
    are shielded all the same (`run_confine.code_runner`). Any other class comes back as
    it is."""
    import importlib

    root = getattr(mode_class, ROOT_ATTRIBUTE, None)
    if not root:
        return mode_class
    name = Path(root).name
    if name not in _in_process:
        from refactory_dsh import target_guard

        _in_process.add(name)
        target_guard.warn(f"the outer loop edits and loads {name}'s own code in its process, "
                          "outside the shield its steps run behind")
    module = importlib.import_module(mode_class.__module__)
    return getattr(module, mode_class.__qualname__)


#: What a person is told when the outer loop is asked to search a package a model wrote.
OUTER_LOOP_REFUSAL = (
    "optimize runs this package's code (its mode, score and Task) in its own process, "
    "outside the sandbox, with access to your keys. Review the package, then rerun with "
    "REFACTORY_WORKSPACE_SANDBOX=unconfined to proceed.")


class OuterLoopRefused(RuntimeError):
    """The outer loop may not load this package's code in its process (`for_outer_loop`)."""


#: Under the person's opt-out, the model-written packages the outer loop's process may
#: import while a search of one runs: one entry per search under way (`searching`), each the
#: searched package and the packages it was adopted from. Empty when no such search runs,
#: and then `_Guard` limits nothing.
_searches: list[tuple[str, ...]] = []


def model_wrote(package_dir: Path | None) -> bool:
    """Whether the package in ``package_dir`` is code a model wrote: a built one
    (`run_confine.is_built`) or one create is still building (`_under_construction`),
    on any platform and whatever the person opted out of."""
    from refactory_dsh import run_confine

    if package_dir is None:
        return False
    return run_confine.is_built(Path(package_dir)) or _under_construction(Path(package_dir))


def for_outer_loop(package_dir: Path | None) -> None:
    """Before the outer loop loads the package in ``package_dir``: the loop edits a mode's
    source and runs each candidate's mode, score and Task in its own process, so it cannot
    work from a stand-in, and nothing shields that process from the package.

    A package a model wrote is therefore refused (`OuterLoopRefused`) unless the person
    opted out (``workspace.UNCONFINED_OPT_IN``). With the opt-out, the loop's process may
    import that package and the ones its record says it was adopted from (an adopted mode
    subclasses the mode it came from), and no other model-written package. Nothing for
    any other package, on another platform, or in a process the shield already holds."""
    from refactory_dsh import run_confine

    if package_dir is None or not model_wrote(package_dir):
        return
    if wanted(package_dir):
        raise OuterLoopRefused(OUTER_LOOP_REFUSAL)


def hold(package_dir: Path | None) -> tuple[str, ...] | None:
    """`for_outer_loop`, and from here until `release` the limit on what this process
    imports while it searches the package (the person opted out): what to hand `release`,
    or None when there is nothing to limit. The limit lasts as long as the search and no
    longer: any other command in this process (another verb, a later test) imports a
    model-written package as it always did."""
    from refactory_dsh import run_confine

    for_outer_loop(package_dir)
    if (package_dir is None or not model_wrote(package_dir)
            or not (run_confine._linux() and run_confine._opted_out())):
        return None
    held = tuple(_lineage(Path(package_dir)))
    with _lock:
        _searches.append(held)
    return held


def release(held: tuple[str, ...] | None) -> None:
    """End the limit `hold` began (nothing for None, or one already ended)."""
    with _lock:
        for index, entry in enumerate(_searches):
            if entry is held:
                del _searches[index]
                return


@contextlib.contextmanager
def searching(package_dir: Path | None) -> Any:
    """`hold` for the length of a block."""
    held = hold(package_dir)
    try:
        yield
    finally:
        release(held)


def _lineage(package_dir: Path) -> list[str]:
    """The package's name and the names its record, and theirs, give as the package it
    was adopted or copied from (``source_package``), as far as those lie beside it."""
    names = [package_dir.name]
    here = package_dir
    while len(names) < 16:
        try:
            recorded = json.loads((here / ".origin.json").read_text())
        except (OSError, ValueError):
            break
        source = recorded.get("source_package") if isinstance(recorded, dict) else None
        if not isinstance(source, str) or not source.isidentifier() or source in names:
            break
        names.append(source)
        here = package_dir.parent / source
    return names


def source_file(mode_class: type) -> Path:
    """The file a mode class was written in. A stand-in was never imported here, so
    ``inspect.getfile`` has nothing to say about it: its file is found in its package's
    folder, by its module's name, without importing anything."""
    import inspect

    root = getattr(mode_class, ROOT_ATTRIBUTE, None)
    if not root:
        return Path(inspect.getfile(mode_class))
    found = _module_file(Path(root), str(mode_class.__module__))
    if found is None:
        raise FileNotFoundError(f"{mode_class.__module__} has no source file in {root}")
    return found


def module_file(module: str) -> Path | None:
    """The source file of ``module`` when it belongs to a package that loads behind the
    shield here (`wanted`), read from the package's folder; None for any other module
    (the caller imports those as before) or when the folder holds no such file."""
    parts = module.split(".")
    if len(parts) < 2 or parts[0] != "refactory_packages":
        return None
    for root in getattr(sys.modules.get("refactory_packages"), "__path__", ()):
        folder = Path(root) / parts[1]
        if (folder / "__init__.py").exists():
            return _module_file(folder, module) if wanted(folder) else None
    return None


def _module_file(package_dir: Path, module: str) -> Path | None:
    """``refactory_packages.<pkg>[.<sub>...]`` as a file under ``package_dir``."""
    inner = Path(package_dir).joinpath(*module.split(".")[2:])
    for candidate in (inner.with_suffix(".py"), inner / "__init__.py") if module.count(".") > 1 \
            else (inner / "__init__.py",):
        if candidate.is_file():
            return candidate
    return None


def resolves(target: str, package_dir: Path) -> str | None:
    """Why a step's ``module:function`` in a package that loads behind the shield does not
    resolve, asked there; None when it does (`nn.validate`'s V8, which must not import the
    package here)."""
    key = (str(Path(package_dir).resolve()), _fingerprint(package_dir), target)
    with _lock:
        if key in _resolved:
            return _resolved[key]
    from refactory_dsh.paths import project_for_nodes

    project = None
    try:
        project = Path(os.environ.get("REFACTORY_PROJECT") or project_for_nodes())
    except (OSError, ValueError, RuntimeError):
        pass
    answer = ask(Path(package_dir).name, project, Path(package_dir), {"do": "resolve", "target": target})
    with _lock:
        _resolved[key] = answer["problem"]
    return answer["problem"]


_resolved: dict[tuple[Any, ...], str | None] = {}
#: Each mode's card item fields as its child last answered, by its folder and files' state.
_card_items: dict[tuple[Any, ...], dict[str, Any]] = {}
#: Folders a shielded child also finds packages in (`also_from`), never this process.
_also_from: list[str] = []


@contextlib.contextmanager
def also_from(folder: Path | str) -> Iterator[None]:
    """While held, the children asked here also find packages in ``folder`` (a package's
    folder that is no installed package, and the ones beside it). This process's own
    package path is left as it is, so nothing here can import from that folder."""
    found = str(folder)
    _also_from.append(found)
    try:
        yield
    finally:
        _also_from.remove(found)


def _checked_card_item(answer: Any) -> dict[str, Any]:
    """A child's answer to ``card_item`` as the card takes it: ``{"fields": ...,
    "objective": ...}`` and nothing else. The fields are none, undeclared, or a short
    list of short one-line names; the objective is none or what the mode's Tasks declare
    (`objective.Declaration.to_dict`), held to a declaration's own bounds (names that are
    identifiers, one-line texts, known directions: `objective.from_dict`) and to at most
    ``CARD_FIELDS`` names in all. The answer is the package's to forge, so anything else
    is refused."""
    item = answer.get("item") if isinstance(answer, dict) else None
    fields = item.get("fields") if isinstance(item, dict) and "fields" in item else ...
    declared = _checked_card_objective(answer.get("objective") if isinstance(answer, dict)
                                       else None)
    if fields is None or (isinstance(fields, str) and fields == "undeclared"):
        return {"fields": fields, "objective": declared}
    if (isinstance(fields, list) and len(fields) <= CARD_FIELDS
            and all(isinstance(name, str) and 0 < len(name) <= CARD_FIELD_CHARS
                    and name.isprintable() for name in fields)):
        return {"fields": list(fields), "objective": declared}
    raise RuntimeError("the package did not answer its card's item fields as a card takes "
                       f"them (none, undeclared, or at most {CARD_FIELDS} one-line names "
                       f"of at most {CARD_FIELD_CHARS} characters)")


def _checked_card_objective(answer: Any) -> dict[str, Any] | None:
    """A child's answer for what its mode's score measures, as the card and the outer loop
    take it: none, or a declaration that reads back whole (`objective.from_dict`) and names
    at most ``CARD_FIELDS`` metrics, components, constraints and limits. Refused otherwise."""
    from refactory_dsh import objective

    if answer is None:
        return None
    try:
        declared = objective.from_dict(answer)
        if declared is None:
            raise objective.ObjectiveError("it is empty")
        names = (len(declared.metrics) + len(declared.components())
                 + len(declared.constraints) + len(declared.objective.limits))
        if names > CARD_FIELDS:
            raise objective.ObjectiveError(f"it names {names} metrics, components, "
                                           f"constraints and limits (at most {CARD_FIELDS})")
    except (objective.ObjectiveError, TypeError, AttributeError, ValueError) as exc:
        raise RuntimeError("the package did not answer what its score measures as a card "
                           f"takes it: {exc}").with_traceback(None) from None
    return declared.to_dict()


# ── nothing imports it here by another road ───────────────────────────────────

class _Refusing:
    """The loader of a module that loads only behind the shield: found, never run."""

    def __init__(self, name: str, why: str = "") -> None:
        self.name = name
        self.why = why

    def create_module(self, spec: Any) -> None:
        return None

    def exec_module(self, module: Any) -> None:
        raise ImportError(self.why or (
            f"{self.name} is code a model wrote, which runs only behind the shield "
            "(refactory_dsh.shielded_package): this process may ask its package for a mode "
            "through the registry, and may not import it"), name=self.name)


class _Guard:
    """An import finder, ahead of the others: a module of a package that loads behind the
    shield (`wanted`) is found with a loader that refuses to run it, so no other road
    (a Task reference, a fingerprint, a check that resolves a callable) imports a
    model-written module into this process unnoticed."""

    @staticmethod
    def find_spec(fullname: str, path: Any = None, target: Any = None) -> Any:
        import importlib.machinery

        parts = fullname.split(".")
        if len(parts) < 2 or parts[0] != "refactory_packages":
            return None
        packages = sys.modules.get("refactory_packages")
        for root in getattr(packages, "__path__", ()):
            folder = Path(root) / parts[1]
            if not (folder / "__init__.py").exists():
                continue
            why = ""
            if not wanted(folder):
                from refactory_dsh import run_confine

                # The person opted out, and a search of a model-written package runs in
                # this process (`searching`): it imports that package and the ones
                # it was adopted from, and no other model-written package.
                with _lock:
                    admitted = {name for held in _searches for name in held}
                if not (admitted and parts[1] not in admitted and run_confine._linux()
                        and os.environ.get(run_confine.SHIELDED_ENV) != "1"
                        and model_wrote(folder)):
                    return None
                why = (f"{fullname} is code a model wrote that the package being searched was "
                       f"not adopted from ({', '.join(sorted(admitted))}): the outer loop's "
                       "process does not import it")
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is not None:
                spec.loader = _Refusing(fullname, why)
            return spec
        return None


def install_guard() -> None:
    """Put `_Guard` first among this process's import finders, once."""
    if not any(finder is _Guard for finder in sys.meta_path):
        sys.meta_path.insert(0, _Guard)


# ── the driver's side ─────────────────────────────────────────────────────────

def _fingerprint(package_dir: Path) -> tuple[Any, ...]:
    """The package's Python files as they are now: a changed package is asked again."""
    found = []
    for path in sorted(Path(package_dir).rglob("*.py")):
        try:
            status = path.stat()
        except OSError:
            continue
        found.append((str(path), status.st_mtime_ns, status.st_size))
    return tuple(found)


def ask(name: str, project: Path | None, package_dir: Path, request: dict[str, Any], *,
        reads: tuple[Path | str, ...] = (), writes: tuple[Path | str, ...] = (),
        timeout_s: float | None = None,
        answer_cap: int | None = None) -> dict[str, Any]:
    """One question to the package ``name``, answered by a child process behind the
    shield that imports it; the answer is JSON. Raises `ConfinementRefused` when nothing
    here can shield the child, and `RuntimeError` with the child's own words when it
    fails.

    ``timeout_s`` bounds the child's wait (``TIMEOUT_S`` when unset). ``answer_cap``, when
    given, is the most bytes its answer file may hold: a larger one is refused unread, so
    a question whose answer must stay small is not paid for in memory here."""
    from refactory_dsh import run_confine
    from refactory_dsh.sandbox import drop_credentials

    with tempfile.TemporaryDirectory(prefix="refactory-shielded-") as scratch:
        folder = Path(scratch).resolve()
        try:
            _net = run_confine.approved_network(package_dir)
        except RuntimeError as exc:
            from refactory_dsh.nn.package import PackageError
            raise PackageError(
                f"package {name!r} needs approval: {exc}") from None
        confinement = run_confine.Confinement(
            run=folder, package=name, by=run_confine.ORIGIN,
            network=_net)
        runner, why = run_confine.code_shield(
            confinement, reads=(package_dir, *([project] if project else []), *reads),
            writes=writes)
        if runner is None:
            raise _refused_type()(refusal(name, why))
        packages = sys.modules.get("refactory_packages")
        (folder / _REQUEST).write_bytes(pickle.dumps({
            **request, "name": name, "project": str(project) if project else None,
            "sys_path": list(sys.path),
            "package_paths": _package_paths(getattr(packages, "__path__", ()))}))
        here = str(Path(__file__).resolve().parents[1])
        code = (f"import sys; sys.path.insert(0, {here!r}); "
                f"from refactory_dsh.shielded_package import child_main; child_main({str(folder)!r})")
        env = drop_credentials(dict(os.environ))
        env.update({key: value for key, value in confinement.environment().items() if value is not None})
        if runner[runner.index("refactory-shield") + 1] != "landlock-restrict":
            env.update(dict.fromkeys(("TMPDIR", "TMP", "TEMP"), "/tmp"))
        env[run_confine.SHIELDED_ENV] = "1"
        wait_s = float(timeout_s) if timeout_s and timeout_s > 0 else TIMEOUT_S
        try:
            done = subprocess.run([*runner, sys.executable, "-c", code], env=env, cwd=str(folder),
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                  timeout=wait_s)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"package {name!r} did not answer behind the shield within "
                               f"{wait_s:g}s") from None
        try:
            answer_file = folder / _ANSWER
            size = answer_file.stat().st_size
            if answer_cap is not None and size > answer_cap:
                raise _AnswerTooBig(
                    f"package {name!r} answered {size} bytes behind the shield, over the "
                    f"{answer_cap} byte cap for this answer")
            answer = json.loads(answer_file.read_text())
        except (OSError, ValueError):
            answer = None
    if not isinstance(answer, dict):
        said = (done.stderr or done.stdout or "").strip()[-2000:]
        raise RuntimeError(f"package {name!r} could not be loaded behind the shield "
                           f"(exit {done.returncode}): {said or 'it said nothing'}")
    if "error" in answer:
        raise _Failed(str(answer.get("kind") or "RuntimeError"), str(answer["error"]))
    return answer


def _package_paths(here: Any) -> list[str]:
    """Where a child finds packages: where this process does, after the folders held
    for it alone (`also_from`)."""
    paths = [str(path) for path in here]
    return [*(folder for folder in _also_from if folder not in paths), *paths] if paths else []


def _refused_type() -> type:
    """`run_confine.ConfinementRefused` that is also a `PackageError`: a listing leaves
    the package out as one it cannot load, and a run is refused as any other."""
    from refactory_dsh import run_confine
    from refactory_dsh.nn.package import PackageError

    global _REFUSED
    if _REFUSED is None:
        _REFUSED = type("PackageRefused", (PackageError, run_confine.ConfinementRefused), {})
    return _REFUSED


_REFUSED: Any = None


def refusal(name: str, why: str) -> str:
    """What a person is told when a model-written package cannot be loaded here: what
    happened, why, what to install, and how to load it anyway."""
    from refactory_dsh.workspace import UNCONFINED_OPT_IN

    return (f"refactory did not load {name}: a model wrote its code, and nothing on this machine "
            f"can keep that code away from your keys ({why}). Install bubblewrap (`apt install "
            "bubblewrap` or `dnf install bubblewrap`) and try again; or set "
            f"{UNCONFINED_OPT_IN[0]}={UNCONFINED_OPT_IN[1]} to load and run it with your "
            "account's full access")


class _AnswerTooBig(RuntimeError):
    """An answer file larger than the caller allowed (`ask`, ``answer_cap``)."""


class _Failed(RuntimeError):
    """The package's own code raised behind the shield: its type's name and message."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.message = message


def load(name: str, project: Path | None, package_dir: Path) -> Any:
    """The manifest of the built package ``name``, its modes stand-ins (module docstring)."""
    from refactory_dsh.nn import Package
    from refactory_dsh.nn.package import PackageError

    key = (str(Path(package_dir).resolve()), _fingerprint(package_dir))
    with _lock:
        described = _described.get(key)
    if described is None:
        try:
            described = ask(name, project, package_dir, {"do": "describe"})
        except _Failed as exc:
            raise PackageError(f"cannot import package {name!r}: {exc}") from None
        with _lock:
            _described[key] = described
    modes = tuple(_stand_in(name, project, Path(package_dir), entry) for entry in described["modes"])
    manifest = described["package"]
    return Package(name=manifest["name"], description=manifest["description"],
                   version=manifest["version"], modes=modes, ops=tuple(manifest["ops"]),
                   extends=manifest["extends"], requires=tuple(manifest["requires"]))


def _stand_in(package: str, project: Path | None, package_dir: Path, entry: dict[str, Any]) -> type:
    """A `Mode` class that stands in the driver's process for one a model wrote: built
    from the state its real class built behind the shield, scored by asking there."""
    from refactory_dsh.nn import Graph, Knob, Memory, Port
    from refactory_dsh.nn.mode import Mode

    state = entry["state"]
    hooks = entry["hooks"]

    def declare(cls: type) -> dict[str, Any]:
        return {name: Knob.from_spec(dict(knob["spec"])) for name, knob in state["knobs"].items()}

    def build(self: Any) -> Any:
        return Graph.from_state(state["graph"])

    def ports(self: Any) -> tuple[Any, ...]:
        return tuple(Port.from_state(port) for port in state.get("ports") or ())

    def memory(self: Any) -> tuple[Any, ...]:
        return tuple(Memory.from_state(declared) for declared in state.get("memory") or ())

    def score(self: Any, run: Any) -> float:
        # The run's folder stays the score's to write, as it was in process (a score that
        # leaves a report there); the keys it could have copied in are what it cannot read.
        folder = (run.workdir,) if getattr(run, "workdir", None) else ()
        try:
            answer = ask(package, project, package_dir,
                         {"do": "score", "mode": entry["mode"], "state": self.state_dict(),
                          "result": run}, writes=folder)
        except _Failed as exc:
            # As the mode's own score() raising would read (`Mode.evaluate`).
            raise RuntimeError(exc.message).with_traceback(None) from None
        return float(answer["score"])

    def card_item(cls: type) -> dict[str, Any]:
        key = (str(Path(package_dir).resolve()), _fingerprint(package_dir), entry["mode"])
        with _lock:
            if key in _card_items:
                return dict(_card_items[key])
        try:
            item = _checked_card_item(ask(package, project, package_dir,
                                          {"do": "card_item", "mode": entry["mode"]}))
        except _Failed as exc:
            # As importing the Task in process would read.
            raise RuntimeError(exc.message).with_traceback(None) from None
        with _lock:
            _card_items[key] = item
        return dict(item)

    def upgrade_state(cls: type, state_: Any) -> tuple[dict[str, Any], list[str]]:
        answer = ask(package, project, package_dir,
                     {"do": "upgrade_state", "mode": entry["mode"], "state": dict(state_)})
        return dict(answer["state"]), [str(note) for note in answer["notes"]]

    def insertable(self: Any) -> tuple[Any, ...]:
        from refactory_dsh.nn.graph import Node

        return tuple(Node.from_state(dict(node)) for node in entry["insertable"])

    def invariants(self: Any) -> tuple[Any, ...]:
        from refactory_dsh.nn.validate import Invariant

        def checking(name: str) -> Any:
            def check(graph: Any, state_: Any) -> str | None:
                answer = ask(package, project, package_dir,
                             {"do": "invariant", "mode": entry["mode"], "invariant": name,
                              "mode_state": self.state_dict(), "graph": graph.to_state(),
                              "state": json.loads(json.dumps(dict(state_), default=str))})
                return answer["violation"]
            return check

        return tuple(Invariant(name=found["name"], description=found["description"],
                               check=checking(found["name"]))
                     for found in entry["invariants"])

    body: dict[str, Any] = {
        "__module__": entry["module"], "__qualname__": entry["class"], "__doc__": entry.get("doc"),
        "name": entry["mode"], "description": entry["description"],
        "unscored_reason": entry["unscored_reason"], "output_scope": tuple(entry["output_scope"]),
        ROOT_ATTRIBUTE: str(package_dir), CARD_ITEM_ATTRIBUTE: classmethod(card_item),
        "declare": classmethod(declare), "build": build, "ports": ports, "memory": memory,
    }
    if entry["insertable"]:
        body["insertable"] = insertable
    if entry["invariants"]:
        body["invariants"] = invariants
    if entry["scored"]:
        body["score"] = score
    if entry["upgrades"]:
        body["upgrade_state"] = classmethod(upgrade_state)
    for hook in HOOKS:
        if hook in hooks:
            body[hook] = _answering(hooks[hook])
    return type(entry["class"], (Mode,), body)


def _answering(value: Any) -> Any:
    """A hook that answers what the real one answered behind the shield (JSON has no
    tuples: a list comes back as the tuple a hook returns, a dict's lists likewise)."""
    def frozen(found: Any) -> Any:
        if isinstance(found, list):
            return tuple(frozen(item) for item in found)
        if isinstance(found, dict):
            return {key: frozen(item) for key, item in found.items()}
        return found

    answer = frozen(value)
    return lambda self: answer


# ── the child's side, behind the shield ───────────────────────────────────────

def child_main(folder: str) -> None:
    """The shielded child: read the request, import the package for real (this process is
    behind the shield, `run_confine.SHIELDED_ENV`), do what was asked, and leave the
    answer as JSON. Whatever the package prints goes nowhere near the answer."""
    scratch = Path(folder)
    request = pickle.loads((scratch / _REQUEST).read_bytes())
    sys.path[:] = request["sys_path"]
    try:
        answer = _answer(request)
    except BaseException as exc:  # noqa: BLE001 - the package's own failure, reported as data
        answer = {"error": str(exc), "kind": type(exc).__name__}
    (scratch / _ANSWER).write_text(json.dumps(answer, default=str))


def _answer(request: dict[str, Any]) -> dict[str, Any]:
    import importlib

    from refactory_dsh import registry
    from refactory_dsh.nn.mode import Mode

    if request["package_paths"]:
        packages = importlib.import_module("refactory_packages")
        packages.__path__ = list(request["package_paths"])
        importlib.invalidate_caches()
    project = Path(request["project"]) if request["project"] else None
    if request.get("answer_with"):
        # A caller's own question (`refactory graph-op` reads the package from its folder,
        # not through the registry): one of refactory's functions, named by the caller,
        # answers it here.
        module, _, function = str(request["answer_with"]).partition(":")
        if not module.startswith("refactory_dsh."):
            raise ValueError(f"{request['answer_with']!r} is not one of refactory's own functions")
        return getattr(importlib.import_module(module), function)(request)
    if request["do"] == "read_tools":
        from refactory_dsh.toolchain import DECLARATION, _load_declaration

        path = registry.where(request["name"], project)
        if path is None:
            return {"tools": None}
        decl_path = path / DECLARATION
        if not decl_path.exists():
            return {"tools": None}
        module = _load_declaration(request["name"], decl_path)
        declared = getattr(module, "TOOLS", None)
        if declared is None:
            return {"tools": None}
        tools = tuple(declared)
        return {"tools": [
            {"name": t.name, "kind": t.kind, "probe": t.probe, "install": t.install,
             "why": t.why, "version_args": list(t.version_args), "optional": t.optional,
             "env": list(t.env)}
            for t in tools
        ]}
    package = registry.load(request["name"], project)
    if request["do"] == "resolve":
        from refactory_dsh.nn.resolve import ResolutionError, resolve

        try:
            resolve(request["target"])
        except ResolutionError as exc:
            return {"problem": str(exc)}
        return {"problem": None}
    if request["do"] == "describe":
        modes = []
        for cls in package.modes:
            mode = cls()
            hooks = {}
            for hook in HOOKS:
                if getattr(cls, hook) is not getattr(Mode, hook):
                    hooks[hook] = getattr(mode, hook)()
            modes.append({
                "mode": cls.name, "class": cls.__name__, "module": cls.__module__,
                "doc": cls.__doc__, "description": cls.description,
                "unscored_reason": cls.unscored_reason, "output_scope": list(cls.output_scope),
                "state": mode.state_dict(), "scored": mode.is_scored(),
                "upgrades": cls.upgrade_state.__func__ is not Mode.upgrade_state.__func__,
                "insertable": [node.to_state() for node in mode.insertable()],
                "invariants": [{"name": found.name, "description": found.description}
                               for found in mode.invariants()],
                "hooks": hooks})
        return {"package": {"name": package.name, "description": package.description,
                            "version": package.version, "ops": list(package.ops),
                            "extends": package.extends, "requires": list(package.requires)},
                "modes": modes}
    cls = package.mode(request["mode"])
    if request["do"] == "card_item":
        from refactory_dsh import objective
        from refactory_dsh.nn.contract import _derive_item

        mode = cls()
        declared = objective.of_mode(cls, mode.state_dict())
        return {"item": _derive_item(mode.graph(), cls),
                "objective": declared.to_dict() if declared is not None else None}
    if request["do"] == "score":
        return {"score": float(cls(state=request["state"]).score(request["result"]))}
    if request["do"] == "invariant":
        from refactory_dsh.nn import Graph

        mode = cls(state=request["mode_state"])
        found = next(one for one in mode.invariants() if one.name == request["invariant"])
        violation = found.check(Graph.from_state(request["graph"]), request["state"])
        return {"violation": None if violation is None else str(violation)}
    if request["do"] == "upgrade_state":
        state, notes = cls.upgrade_state(request["state"])
        return {"state": state, "notes": list(notes)}
    raise ValueError(f"unknown request {request['do']!r}")
