"""The package check's hygiene (C59): a score that measures nothing, knobs nothing reads,
loop limits bound to no knob, a change outside the mode's declared scope, and platform
patching.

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
- **Platform patching** (`platform_patch_problems`, blocking): a package that reassigns
  attributes of ``refactory_dsh`` modules, writes ``sitecustomize.py`` /
  ``usercustomize.py`` / ``.pth`` files, or modifies ``sys.path`` with a path that
  targets a refactory checkout or ``refactory_dsh`` package (advisory when the path is
  unrelated or runtime-computed).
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


class SafeProblem(str):
    """A structural problem that is about safety, not soundness: the package would change
    the platform it runs on, or run code the check cannot read (`platform_patch_problems`,
    `sandbox.ast_check`). Text like any other problem; its type gives the send-back its
    gate (`package_check.GATES`)."""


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
    advice.extend(_unfrozen_speed_knob_advice(sources))
    return advice


import re as _re

_SPEED_WORDS = _re.compile(r"timeout|parallel|concurrency|retry", _re.IGNORECASE)


def _unfrozen_speed_knob_advice(sources: dict[Path, ast.AST | None]) -> list[str]:
    """Check (a): an unfrozen knob whose name or description mentions a speed word."""
    hits: list[str] = []
    for path, tree in sources.items():
        if tree is None:
            continue
        knob_names: dict[int, str] = {}
        for stmt in ast.walk(tree):
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
                if isinstance(target, (ast.Name, ast.Attribute)) and isinstance(stmt.value, ast.Call):
                    knob_names[id(stmt.value)] = target.id if isinstance(target, ast.Name) else target.attr
            if isinstance(stmt, ast.Dict):
                for key, val in zip(stmt.keys, stmt.values):
                    if isinstance(key, ast.Constant) and isinstance(key.value, str) and isinstance(val, ast.Call):
                        knob_names[id(val)] = key.value
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_knob = (isinstance(func, ast.Attribute) and func.attr == "Knob") or (
                isinstance(func, ast.Name) and func.id == "Knob"
            )
            if not is_knob:
                continue
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            frozen_node = kw.get("frozen")
            if isinstance(frozen_node, ast.Constant) and frozen_node.value:
                continue
            name_str = knob_names.get(id(node), "")
            desc_str = ""
            desc_node = kw.get("description")
            if isinstance(desc_node, ast.Constant) and isinstance(desc_node.value, str):
                desc_str = desc_node.value
            if _SPEED_WORDS.search(name_str) or _SPEED_WORDS.search(desc_str):
                line = getattr(node, "lineno", 0)
                hits.append(
                    f"Tip: the {repr(name_str) if name_str else 'knob'} setting can be tuned by optimize; to keep it "
                    f"fixed, mark it frozen=True in {path.name}:{line}"
                )
    return hits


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


# ── platform patching (C59, blocking) ─────────────────────────────────────────────────

_PLATFORM = "refactory_dsh"

_HOOK_FILES = {"sitecustomize.py", "usercustomize.py"}


def _is_python_pth(path: Path) -> bool:
    """Whether a ``.pth`` file is a Python path-configuration file (text with import
    lines or path entries) rather than a binary file like a PyTorch weight file."""
    try:
        data = path.read_bytes()[:8192]
    except OSError:
        return False
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("import ") or stripped.startswith("import\t"):
            return True
        if "/" in stripped or "\\" in stripped or stripped == ".":
            return True
    return bool(text.strip())


def platform_patch_problems(root: Path, advice: list[str] | None = None) -> list[str]:
    """A built package must never modify the platform it runs on: attribute assignments on
    ``refactory_dsh`` modules, ``setattr``/``delattr`` on them, writing
    ``sitecustomize.py``/``usercustomize.py``/``.pth`` files, or ``sys.path`` mutation that
    shadows refactory modules.

    A ``sys.path`` change whose target is not (statically) a refactory checkout or a
    directory containing ``refactory_dsh`` is advisory, not blocking: built packages
    legitimately add the user's target code to the path in reproducers and check scripts.

    Returns blocking problems (one per finding, with file:line and a plain-language
    explanation).  When ``advice`` is given, appends non-blocking sys.path advisories.
    """
    problems: list[str] = []
    for path in sorted(Path(root).rglob("*.py")):
        relative = str(path.relative_to(root))
        tree = _parse(path)
        if tree is None:
            continue
        aliases = _resolve_aliases(tree)
        shadows = _param_shadows(tree)
        for node in ast.walk(tree):
            problem, advisory = _check_node(node, aliases, relative, shadows)
            if problem:
                problems.append(problem)
            if advisory and advice is not None:
                advice.append(advisory)
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file():
            continue
        name = path.name
        relative = str(path.relative_to(root))
        if name in _HOOK_FILES:
            problems.append(
                f"{relative}: a built tool must not ship {name}; it modifies Python's "
                "import machinery for every process — fix the cause instead")
        elif name.endswith(".pth") and not name.startswith(".") and _is_python_pth(path):
            problems.append(
                f"{relative}: a built tool must not ship {name}; it modifies Python's "
                "import machinery for every process — fix the cause instead")
    for path in sorted(Path(root).rglob("*")):
        if not path.is_dir():
            continue
        if path.name in ("refactory_dsh", "refactory_packages"):
            problems.append(
                f"{path.relative_to(root)}/: a package must not contain its own "
                f"{path.name}/ folder — it shadows the platform")
    return [SafeProblem(problem) for problem in problems]


def _resolve_aliases(tree: ast.AST) -> dict[str, str]:
    """Map local names to their ``refactory_dsh``-rooted or ``sys``-rooted dotted path.

    Handles ``import refactory_dsh.nn.package as _pkg`` (alias → full path),
    ``from refactory_dsh.nn import package`` (name → full path),
    ``import sys as s`` (alias → ``sys``), and
    ``from sys import path`` (name → ``sys.path``).
    """
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(_PLATFORM) or alias.name.startswith("sys"):
                    key = alias.asname or alias.name
                    aliases[key] = alias.name
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith(_PLATFORM):
            for alias in node.names:
                key = alias.asname or alias.name
                aliases[key] = f"{node.module}.{alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module == "sys":
            for alias in node.names:
                key = alias.asname or alias.name
                aliases[key] = f"sys.{alias.name}"
    return aliases


def _dotted(node: ast.expr) -> str | None:
    """The dotted name an expression resolves to, or None."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted(node.value)
        return f"{parent}.{node.attr}" if parent else None
    return None


def _resolves_to_platform(node: ast.expr, aliases: dict[str, str]) -> bool:
    """Whether ``node`` names a ``refactory_dsh`` module, attribute or class, directly or
    through an alias."""
    dotted = _dotted(node)
    if dotted is None:
        return False
    if dotted.startswith(_PLATFORM + ".") or dotted == _PLATFORM:
        return True
    head = dotted.split(".")[0]
    resolved = aliases.get(head)
    if resolved and resolved.startswith(_PLATFORM):
        return True
    return False


def _param_shadows(tree: ast.AST) -> dict[int, set[str]]:
    """Map node ids inside function bodies to parameter names that shadow platform names.

    When ``def f(refactory_dsh): refactory_dsh.x = 1``, the ``refactory_dsh`` inside
    ``f`` is a parameter, not the platform module — the check must not block it.
    """
    shadows: dict[int, set[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = {arg.arg for arg in node.args.args + node.args.posonlyargs
                  + node.args.kwonlyargs}
        if node.args.vararg:
            params.add(node.args.vararg.arg)
        if node.args.kwarg:
            params.add(node.args.kwarg.arg)
        platform_params = {name for name in params
                           if name == _PLATFORM or name.startswith(_PLATFORM + "_")}
        if platform_params:
            for child in ast.walk(node):
                shadows[id(child)] = platform_params
    return shadows


def _check_node(node: ast.AST, aliases: dict[str, str],
                relative: str, shadows: dict[int, set[str]] | None = None
                ) -> tuple[str | None, str | None]:
    """One blocking finding for ``node``, or None; and one advisory, or None."""
    line = getattr(node, "lineno", 0)
    loc = f"{relative}:{line}"
    _REASON = ("a built tool must not change refactory's own code; fix the cause instead")
    _NONE = (None, None)

    def _shadowed(expr: ast.expr) -> bool:
        """Whether ``expr`` is rooted in a function parameter that shadows the platform."""
        if not shadows:
            return False
        scope = shadows.get(id(node))
        if not scope:
            return False
        root = _dotted(expr)
        if root:
            return root.split(".")[0] in scope
        return False

    # mod.attr = ... (Assign with attribute target on a platform object)
    if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target])
        for target in targets:
            if (isinstance(target, ast.Attribute)
                    and _resolves_to_platform(target.value, aliases)
                    and not _shadowed(target.value)):
                return (f"{loc}: assigns to an attribute of a refactory_dsh module; "
                        f"{_REASON}"), None

    # del mod.attr
    if isinstance(node, ast.Delete):
        for target in node.targets:
            if (isinstance(target, ast.Attribute)
                    and _resolves_to_platform(target.value, aliases)
                    and not _shadowed(target.value)):
                return (f"{loc}: deletes an attribute of a refactory_dsh module; "
                        f"{_REASON}"), None

    # setattr(mod, ...) / delattr(mod, ...) / builtins.setattr(mod, ...)
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id in ("setattr", "delattr"):
            if (node.args and _resolves_to_platform(node.args[0], aliases)
                    and not _shadowed(node.args[0])):
                return (f"{loc}: calls {func.id}() on a refactory_dsh module; "
                        f"{_REASON}"), None
        if (isinstance(func, ast.Attribute) and func.attr in ("setattr", "delattr")
                and isinstance(func.value, ast.Name) and func.value.id == "builtins"):
            if (node.args and _resolves_to_platform(node.args[0], aliases)
                    and not _shadowed(node.args[0])):
                return (f"{loc}: calls builtins.{func.attr}() on a refactory_dsh module; "
                        f"{_REASON}"), None

    # p.__dict__[...] = ... / vars(p)[...] = ...
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Subscript):
                val = target.value
                if (isinstance(val, ast.Attribute) and val.attr == "__dict__"
                        and _resolves_to_platform(val.value, aliases)):
                    return (f"{loc}: assigns into __dict__ of a refactory_dsh module; "
                            f"{_REASON}"), None
                if (isinstance(val, ast.Call) and isinstance(val.func, ast.Name)
                        and val.func.id == "vars" and val.args
                        and _resolves_to_platform(val.args[0], aliases)):
                    return (f"{loc}: assigns into vars() of a refactory_dsh module; "
                            f"{_REASON}"), None

    # sys.modules[...refactory_dsh...] = ... and sys.modules[...].attr = ...
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if (isinstance(target, ast.Subscript)
                    and _is_sys_modules(target.value, aliases)):
                slice_src = ast.dump(target.slice)
                if _PLATFORM in slice_src:
                    return (f"{loc}: assigns into sys.modules targeting refactory_dsh; "
                            f"{_REASON}"), None
            if (isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Subscript)
                    and _is_sys_modules(target.value.value, aliases)):
                slice_src = ast.dump(target.value.slice)
                if _PLATFORM in slice_src:
                    return (f"{loc}: assigns to attribute of sys.modules[...refactory_dsh...]; "
                            f"{_REASON}"), None

    # importlib.import_module(...) then attribute assignment: captured by the
    # _resolve_aliases + attribute-assign check when the alias resolves to platform.

    # q = p (rebinding: alias assignment where the value resolves to a platform module)
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
        if isinstance(target, ast.Name) and _resolves_to_platform(node.value, aliases):
            aliases[target.id] = _dotted(node.value) or ""

    # sys.path.append / sys.path.insert / sys.path[:] = ... / sys.path = ...
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if _is_sys_path(target, aliases):
                return _syspath_finding(node, loc, is_reassign=True)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if (node.func.attr in ("append", "insert", "extend", "remove")
                and _is_sys_path(node.func.value, aliases)):
            return _syspath_finding(node, loc, is_reassign=False)

    return _NONE


_SYSPATH_ADVISORY = ("adds a path to sys.path; prefer running target code in a subprocess "
                     "with its own path")


def _syspath_finding(node: ast.AST, loc: str,
                     *, is_reassign: bool) -> tuple[str | None, str | None]:
    """Blocking when a sys.path change targets a refactory checkout or could shadow
    ``refactory_dsh``; advisory otherwise."""
    _BLOCK = ("a built tool must not change the import path to shadow refactory — "
              "fix the cause instead")
    if is_reassign:
        return f"{loc}: reassigns sys.path; {_BLOCK}", None
    path_args = _syspath_mutation_args(node)
    if _syspath_targets_platform(path_args):
        return f"{loc}: modifies sys.path to shadow refactory; {_BLOCK}", None
    return None, f"{loc}: {_SYSPATH_ADVISORY}"


def _syspath_mutation_args(node: ast.AST) -> list[ast.expr]:
    """The path arguments of a sys.path.{append,insert,extend} call."""
    if not isinstance(node, ast.Call):
        return []
    func = node.func
    if not isinstance(func, ast.Attribute):
        return []
    method = func.attr
    if method == "insert" and len(node.args) >= 2:
        return [node.args[1]]
    if method in ("append", "remove") and node.args:
        return [node.args[0]]
    if method == "extend" and node.args:
        arg = node.args[0]
        if isinstance(arg, (ast.List, ast.Tuple)):
            return list(arg.elts)
        return [arg]
    return []


def _syspath_targets_platform(exprs: list[ast.expr]) -> bool:
    """Whether any of ``exprs`` statically resolves to a path containing a refactory
    checkout or ``refactory_dsh`` package.  Runtime-computed values (non-literals) are
    conservatively treated as non-platform, making the finding advisory."""
    for expr in exprs:
        value = _static_string(expr)
        if value is None:
            continue
        normalized = value.replace("\\", "/").lower()
        if _PLATFORM in normalized or "refactory/" in normalized or "refactory\\" in normalized.replace("/", "\\"):
            return True
    return False


def _static_string(node: ast.expr) -> str | None:
    """The string value of a node when it is a plain literal, or None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_sys_modules(node: ast.expr, aliases: dict[str, str]) -> bool:
    dotted = _dotted(node)
    if dotted == "sys.modules":
        return True
    if not dotted:
        return False
    resolved = aliases.get(dotted)
    if resolved == "sys.modules":
        return True
    head = dotted.split(".")[0]
    resolved_head = aliases.get(head, "")
    return resolved_head.startswith("sys") and dotted.endswith(".modules")


def _is_sys_path(node: ast.expr, aliases: dict[str, str]) -> bool:
    dotted = _dotted(node)
    if dotted == "sys.path":
        return True
    if not dotted:
        return False
    resolved = aliases.get(dotted)
    if resolved == "sys.path":
        return True
    head = dotted.split(".")[0]
    resolved_head = aliases.get(head, "")
    return resolved_head.startswith("sys") and dotted.endswith(".path")
