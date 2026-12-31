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
"""

from __future__ import annotations

import json
import os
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
