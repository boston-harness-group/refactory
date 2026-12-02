"""Apply a validated structural operator to a package's graph state.

The builder writes step contents (prompts, op functions) by hand; this module
adds structure (judges, loops, send-backs, parallel steps, fallbacks) through
the outer loop's own operators, with the outer loop's full validation.

Every operator goes through ``Optimizer.attempt`` — the same single-proposal
path the loop uses — which covers ``proposal_refusal``, ``E-frozen``,
``E-protected``, grader-side knob guards, ``validate_state``, ``E-unread``,
and every other check the outer loop enforces.
"""

from __future__ import annotations

import copy
import json
import pprint
from pathlib import Path
from typing import Any

from refactory_dsh import registry
from refactory_dsh.nn.core_ops._common import CORE_OPS
from refactory_dsh.optim.base import Optimizer
from refactory_dsh.optim.types import Candidate, Proposal


class GraphOpError(ValueError):
    """An operator could not be applied. The message says why."""


def _frozen_knobs(state: dict[str, Any]) -> list[str]:
    """Knob names whose spec declares them frozen."""
    return [name for name, entry in (state.get("knobs") or {}).items()
            if (entry.get("spec") or {}).get("frozen")]


def attempt_op(
    state: dict[str, Any],
    edit: dict[str, Any],
    *,
    invariants: tuple = (),
    frozen: list[str] | None = None,
    protected: tuple[str, ...] = (),
    graders: tuple[str, ...] = (),
) -> Candidate | list[str]:
    """Apply one operator edit to a state dict and return the result.

    Returns a ``Candidate`` on success, or a list of refusal reasons on failure.
    Does not touch the registry or disk — suitable for building a skeleton from
    a sequence of operators.
    """
    if frozen is None:
        frozen = _frozen_knobs(state)
    parent = Candidate.from_state(state)
    proposal = Proposal(edit=edit)
    optimizer = Optimizer()
    optimizer.answered_gates = True
    return optimizer.attempt(
        proposal, parent, invariants, True, frozen, [parent.id],
        seed_state=state, protected=protected, graders=graders, record=False,
    )


def apply_graph_op(
    mode_id: str,
    op_name: str,
    op_args: dict[str, Any],
    *,
    dry_run: bool = False,
    project: Path | None = None,
) -> dict[str, Any]:
    """Apply one structural operator to a package's mode and return the result.

    ``mode_id`` is ``<package>/<mode>``. ``op_name`` is a core operator name
    (insert, loop, route, parallelize, fallback, map, etc). ``op_args`` are the
    operator's fields as a dict.

    With ``dry_run``, the resulting state is returned but nothing is saved.
    Otherwise the package is updated in place with the new state pinned, and
    ``.origin.json`` records the applied op.

    Returns a dict with ``state`` (the new state dict), ``candidate_id``,
    ``edit`` (the applied edit), and ``dry_run``.
    """
    from refactory_dsh.paths import project_for_nodes

    project = Path(project) if project is not None else project_for_nodes()

    if op_name not in CORE_OPS:
        raise GraphOpError(
            f"{op_name!r} is not a core operator; known: {', '.join(CORE_OPS)}"
        )

    _package, mode_class = registry.resolve(project, mode_id)
    mode = mode_class()
    parent_state = mode.state_dict()
    parent = Candidate.from_state(parent_state)

    edit: dict[str, Any] = {"op": op_name, **op_args}
    proposal = Proposal(edit=edit)

    frozen = _frozen_knobs(parent_state)
    invariants = mode.invariants()
    protected = mode.protected_nodes()
    graders = mode.grader_nodes()

    optimizer = Optimizer()
    optimizer.answered_gates = True

    outcome = optimizer.attempt(
        proposal,
        parent,
        invariants,
        True,
        frozen,
        [parent.id],
        seed_state=parent_state,
        protected=protected,
        graders=graders,
        record=False,
    )

    if isinstance(outcome, list):
        raise GraphOpError("\n".join(outcome))

    new_state = outcome.state

    result: dict[str, Any] = {
        "state": new_state,
        "candidate_id": outcome.id,
        "edit": edit,
        "dry_run": dry_run,
    }

    if dry_run:
        return result

    package_name = mode_id.split("/", 1)[0]
    _write_state(package_name, mode_id, parent_state, new_state, edit, project)

    return result


def _write_state(
    package_name: str,
    mode_id: str,
    parent_state: dict[str, Any],
    new_state: dict[str, Any],
    edit: dict[str, Any],
    project: Path,
) -> None:
    """Write the operator-edited state back into the package.

    Uses the adopt-style pinned-state pattern: a ``mode.py`` that subclasses the
    original mode and pins the new state as a ``PINNED`` dict literal. The
    package's other files stay untouched.
    """
    package_root = registry.workspace_root(project) / package_name
    if not package_root.is_dir():
        raise GraphOpError(f"package directory {package_root} does not exist")

    _package, mode_class = registry.resolve(project, mode_id)
    mode_name = mode_id.split("/", 1)[1]
    class_name = mode_class.__name__

    source = (
        '"""An operator-edited mode: a structural operator applied to an existing mode.\n\n'
        f"Edited from `{mode_id}` via `graph-op`. The class is the one the operator\n"
        "was applied to, so its ops, its knobs and its `score()` are the same code;\n"
        "only the state differs. Written by `refactory_dsh.graph_op`; edit it like\n"
        "any other mode.\n"
        '"""\n\n'
        "from __future__ import annotations\n\n"
        "from typing import Any\n\n"
        f"from {mode_class.__module__} import {class_name}\n\n"
        "#: The operator-edited state.\n"
        f"PINNED: dict[str, Any] = {pprint.pformat(new_state, width=88, sort_dicts=True)}\n\n\n"
        f"class Edited({class_name}):\n"
        '    """The mode after a structural operator, pinned."""\n\n'
        f"    name = {mode_name!r}\n\n"
        "    def __init__(self, state: dict[str, Any] | None = None) -> None:\n"
        "        super().__init__(state=state if state is not None else PINNED)\n"
    )

    (package_root / "mode.py").write_text(source)

    origin_path = package_root / registry.ORIGIN
    origin: dict[str, Any] = {}
    if origin_path.exists():
        try:
            origin = json.loads(origin_path.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    if "revision_of" not in origin:
        origin["revision_of"] = mode_id
    ops_log = origin.get("graph_ops", [])
    ops_log.append(copy.deepcopy(edit))
    origin["graph_ops"] = ops_log
    origin_path.write_text(json.dumps(origin, indent=2, default=str))

    registry.install_workspace(project)


def main(argv: list[str] | None = None) -> int:
    """``refactory graph-op <pkg>/<mode> <operator> --args '<json>' [--dry-run]``."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="refactory graph-op",
        description="Apply a validated structural operator to a package's graph.",
    )
    parser.add_argument("mode", help="the mode to edit, as <package>/<name>")
    parser.add_argument("operator", help=f"the operator to apply; one of: {', '.join(CORE_OPS)}")
    parser.add_argument("--args", required=True, dest="op_args",
                        help="the operator's fields as a JSON object")
    parser.add_argument("--dry-run", action="store_true",
                        help="show the resulting graph without saving")

    args = parser.parse_args(argv)

    try:
        op_args = json.loads(args.op_args)
    except json.JSONDecodeError as exc:
        print(f"error: --args is not valid JSON: {exc}", file=sys.stderr)
        return 1

    if not isinstance(op_args, dict):
        print("error: --args must be a JSON object", file=sys.stderr)
        return 1

    try:
        result = apply_graph_op(args.mode, args.operator, op_args, dry_run=args.dry_run)
    except GraphOpError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        from refactory_dsh.nn import Graph

        graph = Graph.from_state(result["state"]["graph"])
        print("--- dry run: resulting graph ---")
        print(json.dumps(result["state"]["graph"], indent=2))
        print(f"\ncandidate id: {result['candidate_id']}")
    else:
        print(json.dumps({
            "candidate_id": result["candidate_id"],
            "edit": result["edit"],
            "dry_run": False,
        }, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
