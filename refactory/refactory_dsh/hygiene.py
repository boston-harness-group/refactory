"""The package check's hygiene findings (C59): a score that measures nothing, knobs nothing
reads, loop limits bound to no knob, and a change outside the mode's declared scope.

- **Constant score** (`check_smoke`): the smoke reports what ``score()`` gives on its run
  and on an empty one (no facts, an empty folder; `sandbox.smoke`'s ``degraded_score``).
  The same number on both means the score measures nothing: refused, unless the mode
  declares itself unscored (``Mode.unscored_reason``).
- **Output scope** (`check_smoke`): a run that made a change (repo_change's ``files``)
  must declare where its changes may go (``Mode.output_scope``, globs) and stay there: a
  stray ``explanation.txt`` committed beside the fix is refused.
- **Unused knobs and unbound loop limits** (`knob_problems`, the structural check): a
  declared knob nothing reads (no op's ``ctx.knob``, field binding, or prompt slot), and a
  gate that sends work back comparing a retry counter with a number in its code while
  reading no knob, are named; a gate counts its own visits with ``ctx.attempt`` (from 1)
  against a knob.
"""
from __future__ import annotations

import ast
import fnmatch
from pathlib import Path
from typing import Any

#: The smoke receipt's fields this module reads (`create_ops.smoke`).
SMOKE_FIELDS = ("degraded_score", "scored", "changed", "output_scope")


class Finding(ValueError):
    """A hygiene finding on the smoke: a repairable code finding, typed."""

    def __init__(self, receipt: dict[str, Any]):
        self.receipt = receipt
        super().__init__(f"package hygiene check: {receipt.get('reason')}")


def check_smoke(ctx: Any) -> dict[str, Any]:
    """After a passing smoke: the score measures something, and the run's change stays in
    the mode's declared output scope. Raises `Finding`."""
    smoke = ctx.read_json("smoke.json", {}) or {}
    reasons: list[str] = []
    score, degraded = smoke.get("score"), smoke.get("degraded_score")
    if (smoke.get("scored") and isinstance(score, (int, float))
            and isinstance(degraded, (int, float)) and not isinstance(degraded, bool)
            and float(score) == float(degraded)):
        reasons.append(
            f"score() gives {score} on the smoke's output and the same on an empty run (no "
            "facts, an empty folder), so it measures nothing: make it read what the run "
            "produced, or declare the mode unscored (`unscored_reason`)")
    changed = smoke.get("changed")
    if changed:
        scope = [str(glob) for glob in smoke.get("output_scope") or ()]
        if not scope:
            reasons.append(
                f"the run changed {', '.join(changed[:5])} but the mode declares no "
                "`output_scope` (globs for the paths its change may touch)")
        else:
            outside = [path for path in changed if not in_scope(path, scope)]
            if outside:
                reasons.append(
                    f"the run's change touches {', '.join(outside[:5])}, outside the mode's "
                    f"output_scope {scope}: commit only what the brief asks for")
    receipt = {"status": "finding" if reasons else "pass",
               **({"reason": "; ".join(reasons)} if reasons else {})}
    if reasons:
        raise Finding(receipt)
    return receipt


def in_scope(path: str, scope: list[str]) -> bool:
    """Whether ``path`` matches one of the ``scope`` globs (``dir/`` covers what is under it)."""
    path = path.replace("\\", "/").lstrip("./")
    for glob in scope:
        glob = glob.replace("\\", "/").lstrip("./")
        if glob.endswith("/") and path.startswith(glob):
            return True
        if fnmatch.fnmatchcase(path, glob):
            return True
    return False


def knob_problems(root: Path, knob_use: dict[str, Any]) -> list[str]:
    """Declared knobs nothing reads, and gates that send work back reading no knob, for
    each mode the sandboxed check described (``knob_use``: its knobs, the ones a field
    binding or a prompt slot reads, its looping gates)."""
    sources = {path: _parse(path) for path in sorted(Path(root).rglob("*.py"))}
    mentioned = set().union(*(_knob_mentions(tree) for tree in sources.values() if tree)) \
        if sources else set()
    problems: list[str] = []
    for identifier, use in sorted((knob_use or {}).items()):
        bound = set(use.get("bound") or ())
        unread = [knob for knob in use.get("knobs") or ()
                  if "__" not in knob and knob not in bound and knob not in mentioned]
        if unread:
            problems.append(
                f"{identifier}: knob(s) {', '.join(unread)} are declared but nothing reads "
                "them (no ctx.knob, field binding or prompt slot): read each, or drop it")
        for node_id, evaluator in use.get("gates") or ():
            body = _function(root, sources, str(evaluator))
            if body is not None and _literal_limit(body) and not _reads_knob(body):
                problems.append(
                    f"{identifier}: gate {node_id!r} sends work back, but its limit is bound "
                    "to no knob: read it with ctx.knob(...) and compare ctx.attempt (this "
                    "visit, from 1)")
    return problems


def _parse(path: Path) -> ast.AST | None:
    try:
        return ast.parse(path.read_text())
    except (OSError, SyntaxError, ValueError):
        return None


def _knob_mentions(tree: ast.AST) -> set[str]:
    """The strings a package's code names outside the knobs' declarations: a string
    constant anywhere but in a ``declare`` method or a node's ``knobs=(...)``, and an
    attribute read off ``.k`` (``mode.k.name``)."""
    skipped: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "declare":
            skipped.update(id(sub) for sub in ast.walk(node))
        if isinstance(node, ast.keyword) and node.arg == "knobs":
            skipped.update(id(sub) for sub in ast.walk(node.value))
    found: set[str] = set()
    for node in ast.walk(tree):
        if id(node) in skipped:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.add(node.value)
        elif (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)
              and node.value.attr == "k"):
            found.add(node.attr)
    return found


def _function(root: Path, sources: dict[Path, ast.AST | None], ref: str) -> ast.AST | None:
    """The package's function ``ref`` (``<module>:<name>``) names, or None (a platform op)."""
    module, _, name = ref.partition(":")
    parts = module.split(".")
    if Path(root).name not in parts:
        return None
    relative = parts[parts.index(Path(root).name) + 1:]
    candidates = [Path(root).joinpath(*relative).with_suffix(".py"),
                  Path(root).joinpath(*relative, "__init__.py")]
    for path in candidates:
        tree = sources.get(path)
        for node in ast.walk(tree) if tree else ():
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                return node
    return None


#: Words a retry counter is named with; a literal compared with one is a loop limit.
_COUNTERS = ("attempt", "tries", "try", "retr", "round", "iteration", "visit", "loop", "pass",
             "used", "count")


def _literal_limit(body: ast.AST) -> bool:
    """Whether a function compares a retry counter (a name or key with one of `_COUNTERS`)
    with a number written in the code: a loop limit bound to no knob."""
    for node in ast.walk(body):
        if not isinstance(node, ast.Compare):
            continue
        sides = [node.left, *node.comparators]
        literal = any(isinstance(side, ast.Constant) and isinstance(side.value, int)
                      and not isinstance(side.value, bool) for side in sides)
        named = {sub.id.lower() for side in sides for sub in ast.walk(side)
                 if isinstance(sub, ast.Name)}
        named |= {sub.attr.lower() for side in sides for sub in ast.walk(side)
                  if isinstance(sub, ast.Attribute)}
        named |= {str(sub.value).lower() for side in sides for sub in ast.walk(side)
                  if isinstance(sub, ast.Constant) and isinstance(sub.value, str)}
        if literal and any(word in name for name in named for word in _COUNTERS):
            return True
    return False


def _reads_knob(body: ast.AST) -> bool:
    """Whether a function reads a knob (``.knob(...)``, ``.knobs``): its limit's source. A
    visit count alone (``ctx.attempt``) against a literal is not one."""
    for node in ast.walk(body):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "knob":
            return True
        if isinstance(node, ast.Attribute) and node.attr == "knobs":
            return True
    return False
