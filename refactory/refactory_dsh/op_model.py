"""An op that calls the run's own model: how it says so, and the model context the runtime
hands it.

An op's code that asks a model builds its own client (`model.DshModelClient`), which takes
the run's route, route maps, DSH home and budget ledger from the worker context in its
environment (``REFACTORY_WORKER_CONTEXT``, `workers.environment`): the run's resolved
model context, nonsecret, and the one variable that carries the run's DSH home past the
credential drop a package's op runs under (`op_child.package_environment`,
`sandbox.drop_credentials`, which drops ``DSH_HOME`` and ``REFACTORY_MODEL_DSH_HOME`` on
purpose). Without it the client resolves its home to ``~/.dsh``: the person's default
home, not the run's, with its model choice and its DSH provisioning.

The spine hands the context to every node command (``commandEnv`` in the graph startup).
The walker hands it only to an op that declares, in its code, that it calls the run's
model (`uses_run_model`), so every other op's environment is what it was: the run's
client's own context (``context()``) when the run's model is a DSH client, and otherwise
the DSH home the walker's own environment names, resolved before the drop
(`handed_context`). An op that needs the run's home refuses to run without one
(`require_home`) rather than read the person's default.

The declaration is also what the dollar limit reads: a node whose op declares it can spend,
so the limit refuses it at the work line as it refuses an agent node (`nn.graph.Node
.calls_model`). A graph is checked where its package's code is never imported (the walker's
own process, the outer loop's), so the declaration is read from the op's source
(`declared_at`), never by importing it.
"""

from __future__ import annotations

import ast
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.machinery import PathFinder
import sys
from pathlib import Path
from typing import Any, Callable, TypeVar

#: The attribute `uses_run_model` sets on an op.
ATTRIBUTE = "__refactory_run_model__"
#: The variable the run's model context travels in (`workers.environment`).
ENV = "REFACTORY_WORKER_CONTEXT"

Op = TypeVar("Op", bound=Callable[..., Any])


def uses_run_model(op: Op) -> Op:
    """Declare that ``op`` calls the run's own model, so the walker hands it the run's
    model context as the spine does (see the module docstring)."""
    setattr(op, ATTRIBUTE, True)
    return op


def declared(op: Any) -> bool:
    """Whether ``op`` declared it calls the run's model (`uses_run_model`)."""
    return getattr(op, ATTRIBUTE, False) is True


def declared_at(target: str) -> bool:
    """Whether the op ``target`` names (``"module.path:function"`` or ``"module.path.function"``,
    as a node's ``call``) declares it calls the run's model: its definition decorated with
    `uses_run_model` (under that name or an alias imported from this module), or its name
    bound to ``uses_run_model(...)``. Read from the module's source, found on the import path
    without importing it or its packages; ``False`` when the source cannot be found or
    read, or names no such definition."""
    if not isinstance(target, str) or not target:
        return False
    module, _, name = target.partition(":") if ":" in target else target.rpartition(".")
    origin = _source(module) if module and name else None
    if origin is None:
        return False
    try:
        stamp = origin.stat().st_mtime_ns
    except OSError:
        return False
    key = (str(origin), stamp, name)
    if key not in _DECLARED:
        _DECLARED[key] = _declares(origin, name)
    return _DECLARED[key]


#: ``declared_at``'s answers, by source file, its modification time and the name.
_DECLARED: dict[tuple[str, int, str], bool] = {}


def _source(module: str) -> Path | None:
    """The source file of ``module``, found as the import system would find it, with no
    module or package of it imported: an imported package's own search path, else the
    path finder's."""
    parts = module.split(".")
    path: list[str] | None = None
    origin: str | None = None
    for index in range(len(parts)):
        name = ".".join(parts[:index + 1])
        loaded = sys.modules.get(name)
        if loaded is not None and getattr(loaded, "__spec__", None) is not None:
            # A package extends its search path as it runs (a workspace's packages).
            origin = getattr(loaded, "__file__", None) or loaded.__spec__.origin
            path = list(getattr(loaded, "__path__", None) or []) or None
            continue
        try:
            spec = PathFinder.find_spec(name, path)
        except (ImportError, ValueError):
            return None
        if spec is None:
            return None
        origin = spec.origin
        path = list(spec.submodule_search_locations or []) or None
    return Path(origin) if origin and origin.endswith(".py") else None


def _declares(origin: Path, name: str) -> bool:
    """Whether ``name`` (dotted for a class's method) is declared in ``origin``'s source."""
    try:
        tree = ast.parse(origin.read_text())
    except (OSError, SyntaxError, ValueError):
        return False
    marks = {uses_run_model.__name__}
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == __name__:
            marks |= {alias.asname or alias.name for alias in node.names
                      if alias.name == uses_run_model.__name__}
        elif isinstance(node, ast.ImportFrom) and node.module == __name__.rpartition(".")[0]:
            modules |= {alias.asname or alias.name for alias in node.names
                        if alias.name == __name__.rpartition(".")[2]}
        elif isinstance(node, ast.Import):
            modules |= {alias.asname for alias in node.names
                        if alias.name == __name__ and alias.asname}

    def mark(expression: ast.expr) -> bool:
        if isinstance(expression, ast.Call):
            expression = expression.func
        if isinstance(expression, ast.Name):
            return expression.id in marks
        return (isinstance(expression, ast.Attribute) and expression.attr == uses_run_model.__name__
                and (not isinstance(expression.value, ast.Name) or expression.value.id in modules))

    body: list[ast.stmt] = tree.body
    *owners, last = name.split(".")
    for owner in owners:
        found = next((node for node in body if isinstance(node, ast.ClassDef) and node.name == owner), None)
        if found is None:
            return False
        body = found.body
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == last:
            return any(mark(decorator) for decorator in node.decorator_list)
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and mark(node.value.func)
                and any(isinstance(t, ast.Name) and t.id == last for t in node.targets)):
            return True
    return False


def handed_context(model: Any) -> dict[str, Any]:
    """What the walker hands an op that calls the run's model: ``model``'s own context when
    it has one (a DSH client's ``context()``, which names its DSH home), else the run's DSH
    home as this process's environment names it (``REFACTORY_MODEL_DSH_HOME``, then
    ``DSH_HOME``, then ``~/.dsh``), resolved here, before the op's credential drop."""
    from refactory_dsh.dsh_profile import dsh_home

    context = model.context() if callable(getattr(model, "context", None)) else None
    if isinstance(context, dict) and context.get("dsh_home"):
        return context
    named = (os.environ.get("REFACTORY_MODEL_DSH_HOME") or "").strip()
    return {"dsh_home": str(dsh_home(named or None))}


#: The run's model context a walk binds in this process (`running`), for a model client
#: the run's own code builds here with no context in its environment (`bound`).
_RUNNING: ContextVar[dict[str, Any] | None] = ContextVar("op_model_running", default=None)


@contextmanager
def running(model: Any) -> Iterator[None]:
    """Inside it, a model client built in this process with no context in its environment
    (``ENV``) takes the run's: ``model``'s, as the walker hands an op (`handed_context`).
    The walker walks a graph inside it, so code of the run that builds its own client in
    the walker's process (a Task scorer that asks a judge, `pairwise_judge.judge_scorer`)
    calls on the run's route and DSH home, as a node command does on the spine. A thread
    the walk starts runs in a copy of the walk's context; each walk binds its own."""
    token = _RUNNING.set(handed_context(model))
    try:
        yield
    finally:
        _RUNNING.reset(token)


def bound() -> dict[str, Any]:
    """The run's model context the walk this runs in binds (`running`); empty outside one."""
    return dict(_RUNNING.get() or {})


def given() -> dict[str, Any]:
    """The run's model context this process was handed (``ENV``); empty when none or when
    it cannot be read."""
    try:
        context = json.loads(os.environ.get(ENV) or "{}")
    except ValueError:
        return {}
    return context if isinstance(context, dict) else {}


def require_home(op: str) -> Path:
    """The run's DSH home this op was handed; a ``ValueError`` naming ``op`` when it was
    handed none, rather than a client that falls back to the person's default home."""
    home = str(given().get("dsh_home") or "").strip()
    if not home:
        raise ValueError(f"{op}: the runtime handed this step no model context naming the run's "
                         f"DSH home ({ENV}), so its model calls would take their model choice "
                         "and DSH provisioning from the person's default home instead of the "
                         "run's; it refuses rather than guess")
    return Path(home)
