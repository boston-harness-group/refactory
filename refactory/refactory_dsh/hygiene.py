"""The package check's hygiene (C59): a score that measures nothing, knobs nothing reads,
loop limits bound to no knob, and a change outside the mode's declared scope.

A hard check must never refuse a correct tool: what these checks cannot be sure of is
**advice**, kept for the reviewers in `ADVICE` (and a run warning), not a refusal.

- **Constant score** (`check_smoke`, advice): the smoke reports what ``score()`` gives on
  its run and on an empty one (no facts, an empty folder). The same number on both may
  mean the score measures nothing, or an honest zero (a report with no findings).
- **Output scope** (`check_smoke`): a change outside the globs the mode declares
  (``Mode.output_scope``) is refused when the change is a real diff (a worktree run's
  branch, which says ``commit``); a directory run's ``files`` lists every copied file, so
  there it is advice. A change with no declared scope, or a scope of ``*``, is advice.
- **Unused knobs and unbound loop limits** (`knob_advice`, advice): a declared knob that
  no op, field binding, prompt slot or platform helper the package calls reads (a dynamic
  read, ``f"{step}_task"``, counts), and a gate that compares a retry counter with a
  number of 2 or more (written in the code, or a module constant) while reading no knob.
"""
from __future__ import annotations

import ast
import fnmatch
from pathlib import Path
from typing import Any

#: Where the package check keeps its advice for the reviewers, in the run directory.
ADVICE = "package-advice.md"


class Finding(ValueError):
    """A hygiene finding on the smoke: a repairable code finding, typed."""

    def __init__(self, receipt: dict[str, Any]):
        self.receipt = receipt
        super().__init__(f"package hygiene check: {receipt.get('reason')}")


def advise(ctx: Any, lines: list[str]) -> None:
    """Add ``lines`` to the reviewers' advice (`ADVICE`) and warn of each once."""
    if not lines:
        return
    from refactory_dsh import target_guard

    kept = ctx.read_text(ADVICE).splitlines() if ctx.exists(ADVICE) else []
    new = [f"- {line}" for line in lines if f"- {line}" not in kept]
    if not new:
        return
    head = [] if kept else ["# The package check's advice", "",
                            "What it could not be sure of: check each, and say in your review "
                            "whether it holds.", ""]
    ctx.write_text(ADVICE, "\n".join([*head, *kept, *new]) + "\n")
    for line in new:
        target_guard.warn(f"package check (advice): {line[2:]}")


def check_smoke(ctx: Any) -> list[str]:
    """After a passing smoke: refuse a real change outside the declared output scope
    (`Finding`); return the rest as advice (a constant score, a missing or trivial scope,
    a directory run's files outside it)."""
    smoke = ctx.read_json("smoke.json", {}) or {}
    advice: list[str] = []
    score, degraded = smoke.get("score"), smoke.get("degraded_score")
    if (smoke.get("scored") and isinstance(score, (int, float))
            and isinstance(degraded, (int, float)) and not isinstance(degraded, bool)
            and float(score) == float(degraded)):
        advice.append(
            f"score() gives {score} on the smoke's output and the same on an empty run (no "
            "facts, an empty folder): it may measure nothing, or the sample's honest result "
            "may equal an empty one; check that it reads what the run produced")
    changed = smoke.get("changed")
    reason = ""
    if changed:
        scope = [str(glob) for glob in smoke.get("output_scope") or ()]
        if not scope:
            advice.append(f"the run changed {', '.join(changed[:5])} and the mode declares no "
                          "`output_scope`: check that it commits only what the brief asks for")
        elif any(glob.strip() in ("*", "**", "**/*", "./") for glob in scope):
            advice.append(f"the mode's output_scope {scope} allows any path, so it limits "
                          "nothing")
        else:
            outside = [path for path in changed if not in_scope(path, scope)]
            if outside and smoke.get("changed_is_diff"):
                reason = (f"the run's change touches {', '.join(outside[:5])}, outside the "
                          f"mode's output_scope {scope}: commit only what the brief asks for")
            elif outside:
                advice.append(f"the run's files {', '.join(outside[:5])} lie outside the "
                              f"mode's output_scope {scope} (a directory run lists every file "
                              "it copied, so this may be no change)")
    advise(ctx, advice)
    if reason:
        raise Finding({"status": "finding", "reason": reason})
    return advice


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


def platform_reads(sources: dict[Path, ast.AST | None]) -> set[str]:
    """The knobs the platform helpers a package calls read for it: `repo_change.locate`
    reads `repo_change.knob_names`."""
    from refactory_dsh import repo_change

    for tree in sources.values():
        for node in ast.walk(tree) if tree else ():
            name = (node.attr if isinstance(node, ast.Attribute) else
                    node.id if isinstance(node, ast.Name) else "")
            if name == "locate":
                return set(repo_change.knob_names())
    return set()


def knob_advice(root: Path, knob_use: dict[str, Any]) -> list[str]:
    """Declared knobs nothing reads, and gates whose retry limit is bound to no knob, for
    each mode the sandboxed check described (``knob_use``: its knobs, the ones a field
    binding or a prompt slot reads, its looping gates). Advice, never a refusal."""
    sources = {path: _parse(path) for path in sorted(Path(root).rglob("*.py"))}
    trees = [tree for tree in sources.values() if tree]
    mentioned = set().union(*(_knob_mentions(tree) for tree in trees)) if trees else set()
    patterns = set().union(*(_dynamic_parts(tree) for tree in trees)) if trees else set()
    helpers = platform_reads(sources)
    advice: list[str] = []
    for identifier, use in sorted((knob_use or {}).items()):
        bound = set(use.get("bound") or ())
        unread = [knob for knob in use.get("knobs") or ()
                  if "__" not in knob and knob not in bound | mentioned | helpers
                  and not any(knob.startswith(part) or knob.endswith(part) for part in patterns)]
        if unread:
            advice.append(
                f"{identifier}: no code was found reading knob(s) {', '.join(unread)} (no "
                "ctx.knob, field binding, prompt slot or platform helper): check each is read")
        for node_id, evaluator in use.get("gates") or ():
            found = _function(root, sources, str(evaluator))
            if found is None:
                continue
            body, module = found
            if _literal_limit(body, _module_ints(module)) and not _reads_knob(body):
                advice.append(
                    f"{identifier}: gate {node_id!r} compares a retry counter with a number in "
                    "its code and reads no knob: check its limit is a knob (ctx.knob(...), "
                    "with ctx.attempt counting this visit from 1)")
    return advice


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


def _dynamic_parts(tree: ast.AST) -> set[str]:
    """The literal parts of f-strings (``f"{step}_task"`` gives ``_task``): a knob read
    by a name built at run time ends or starts with one."""
    parts: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr) and any(
                isinstance(value, ast.FormattedValue) for value in node.values):
            parts |= {value.value for value in node.values
                      if isinstance(value, ast.Constant) and isinstance(value.value, str)
                      and len(value.value.strip("_ ")) >= 3}
    return parts


def _module_ints(module: ast.AST | None) -> dict[str, int]:
    """A module's top-level integer constants (``MAX_ATTEMPTS = 3``)."""
    found: dict[str, int] = {}
    for node in getattr(module, "body", ()):
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, int) and not isinstance(node.value.value, bool)):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    found[target.id] = node.value.value
    return found


def _function(root: Path, sources: dict[Path, ast.AST | None],
              ref: str) -> tuple[ast.AST, ast.AST] | None:
    """The package's function ``ref`` (``<module>:<name>``) names and its module, or None
    (a platform op)."""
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
                return node, tree
    return None


#: Words a retry counter is named with; a limit of 2 or more compared with one is a
#: retry limit (a data count compared with 0 or 1 is not).
_COUNTERS = ("attempt", "tries", "retr", "round", "iteration", "visit", "used")


def _literal_limit(body: ast.AST, constants: dict[str, int] | None = None) -> bool:
    """Whether a function compares a retry counter (a name, attribute or key with one of
    `_COUNTERS`) with a number of 2 or more written in the code or held by a module
    constant: a retry limit bound to no knob."""
    constants = constants or {}

    def number(side: ast.AST) -> int | None:
        if isinstance(side, ast.Constant) and isinstance(side.value, int) \
                and not isinstance(side.value, bool):
            return side.value
        if isinstance(side, ast.Name) and side.id in constants:
            return constants[side.id]
        return None

    for node in ast.walk(body):
        if not isinstance(node, ast.Compare):
            continue
        sides = [node.left, *node.comparators]
        limits = [value for value in (number(side) for side in sides) if value is not None]
        if not any(value >= 2 for value in limits):
            continue
        names = {(sub.id if isinstance(sub, ast.Name) else sub.attr
                  if isinstance(sub, ast.Attribute) else str(sub.value)).lower()
                 for side in sides for sub in ast.walk(side)
                 if isinstance(sub, (ast.Name, ast.Attribute))
                 or (isinstance(sub, ast.Constant) and isinstance(sub.value, str))}
        names -= {name.lower() for name in constants}
        if any(word in name for name in names for word in _COUNTERS):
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
