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

import ast
import copy
import importlib
import json
import sys
from pathlib import Path
from typing import Any

from refactory_dsh import registry
from refactory_dsh.nn.core_ops._common import CORE_OPS
from refactory_dsh.optim.base import Optimizer
from refactory_dsh.optim.types import Candidate, Proposal
from refactory_dsh.render_mode import render_build, render_declare, replace_build, replace_declare


class GraphOpError(ValueError):
    """An operator could not be applied. The message says why."""


def _frozen_knobs(state: dict[str, Any]) -> list[str]:
    """Knob names whose spec declares them frozen."""
    return [name for name, entry in (state.get("knobs") or {}).items()
            if (entry.get("spec") or {}).get("frozen")]


_CODEGEN_NAMES = ("Graph", "Node", "Knob")


def _ensure_codegen_imports(source: str) -> str:
    """Ensure ``Graph``, ``Node``, and ``Knob`` are importable as bare names.

    ``render_build`` and ``render_declare`` emit bare ``Graph(...)``,
    ``Node(...)``, ``Knob(...)`` calls.  Packages that import only the
    ``nn`` namespace (``from refactory_dsh import nn``) or miss one of
    the three names need an explicit import line added.
    """
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = alias.asname or alias.name
                if name in _CODEGEN_NAMES:
                    imported.add(name)
                if name == "*":
                    imported.update(_CODEGEN_NAMES)
    missing = [n for n in _CODEGEN_NAMES if n not in imported]
    if not missing:
        return source
    import_line = f"from refactory_dsh.nn import {', '.join(missing)}\n"
    lines = source.splitlines(keepends=True)
    last_import = -1
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            last_import = max(last_import, node.end_lineno - 1)
    if last_import >= 0:
        lines.insert(last_import + 1, import_line)
    else:
        lines.insert(0, import_line)
    return "".join(lines)


def _class_name_for_mode(mode_py: Path, mode_name: str) -> str | None:
    """Find the Python class name in *mode_py* whose ``name`` attribute equals *mode_name*."""
    source = mode_py.read_text()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if not isinstance(item, ast.Assign):
                continue
            for target in item.targets:
                if (isinstance(target, ast.Name) and target.id == "name"
                        and isinstance(item.value, ast.Constant)
                        and item.value.value == mode_name):
                    return node.name
    return None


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

    package_name = mode_id.split("/", 1)[0]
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

    _write_to_mode(package_name, mode_id, new_state, edit, project)

    return result


def _write_to_mode(
    package_name: str,
    mode_id: str,
    new_state: dict[str, Any],
    edit: dict[str, Any],
    project: Path,
) -> None:
    """Render the operator-edited state into ``mode.py`` as code.

    Replaces the target mode's ``build()`` and ``declare()`` methods in place,
    preserving every other class and method byte-for-byte. Subsequent
    ``apply_graph_op`` calls import the updated module to chain edits.
    """
    package_root = registry.workspace_root(project) / package_name
    if not package_root.is_dir():
        raise GraphOpError(f"package directory {package_root} does not exist")

    mode_name = mode_id.split("/", 1)[1]
    mode_py = package_root / "mode.py"
    if not mode_py.is_file():
        raise GraphOpError(f"{mode_py} does not exist")

    class_name = _class_name_for_mode(mode_py, mode_name)
    if class_name is None:
        raise GraphOpError(
            f"no mode class with name={mode_name!r} found in {mode_py}"
        )

    source = mode_py.read_text()
    source = _ensure_codegen_imports(source)
    source = replace_build(source, class_name, render_build(new_state))
    source = replace_declare(source, class_name, render_declare(new_state))
    mode_py.write_text(source)

    # Invalidate Python's module cache so chained calls get the updated code.
    importlib.invalidate_caches()
    pkg_prefix = f"refactory_packages.{package_name}"
    for key in list(sys.modules):
        if key == pkg_prefix or key.startswith(pkg_prefix + "."):
            del sys.modules[key]

    origin_path = package_root / registry.ORIGIN
    origin: dict[str, Any] = {}
    if origin_path.exists():
        try:
            origin = json.loads(origin_path.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    origin["revision_of"] = mode_id
    ops_log = origin.get("graph_ops", [])
    ops_log.append(copy.deepcopy(edit))
    origin["graph_ops"] = ops_log
    origin_path.write_text(json.dumps(origin, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    """``refactory graph-op <pkg>/<mode> <operator> --args '<json>' [--dry-run]``."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="refactory graph-op",
        description=(
            "Apply a validated structural operator to a package's graph. "
            "After adding an agent judge (loop/route with judge='agent'), "
            "run `refactory package smoke` with --model to supply the judge's "
            "model client; without --model, smoke refuses agent nodes. "
            "A code judge (judge='code') needs no model."
        ),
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
