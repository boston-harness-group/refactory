"""The operations `write_test` calls: check a given fix first, judge the test, report.
Borrowed from remote-factory's contributed workflows (`swebench`, `featurebench`): a
deterministic study of the repository before the model works, "do not guess, read the
source", and the last run's output fed back on a reloop. Not borrowed: their gates grep
pytest output and trust the builder's account; this one reads `outcomes` and the test's
own code.

What ties the test to the bug, not just to some failure (`assert 1 == 2` fails too):
- every assertion in a judged test is about a value the repository's code produced (the
  test imports it; `tied_tests` follows the names it assigns), and only those tests are
  judged;
- no float is compared with `==` (`0.1 + 0.2 == 0.3` fails on correct code);
- with a fix patch, the test must also pass once the fix is applied: the only check that
  it fails *because of this bug*. Without one, the run says so (`reproduced`, not
  `resolved`), and the README's limits say what that leaves unchecked.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
from pathlib import Path, PurePosixPath
from typing import Any

from refactory_dsh import outcomes, repo_change, worktree
from refactory_dsh.nn import Verdict
from refactory_dsh.outcomes import run_tests

FEEDBACK = "feedback.txt"
QUIET = ["-p", "no:cacheprovider"]
ENV = {"PYTHONDONTWRITEBYTECODE": "1"}
CONFIG = frozenset({"conftest.py", "pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml"})


def prepare(ctx: Any) -> dict[str, Any]:
    """Refuse empty input; with a fix patch, check before any model call that the bug's
    code is there (the patch applies) and not already fixed (it applies in reverse)."""
    task = dict(getattr(ctx, "task", {}) or {})
    target = str(task.get("target") or ctx.knob("target", "") or "").strip()
    from refactory_dsh import run_inputs
    check_target = run_inputs.original(ctx.workdir, run_inputs.TARGET) or target
    folder = Path(check_target).expanduser() if check_target else None
    if folder is None or not folder.is_dir() or not any(
            path.is_file() for path in folder.rglob("*") if ".git" not in path.parts):
        raise ValueError(f"write_test needs a repository with code in it; target {check_target!r} "
                         "is missing or empty")
    bug = str(ctx.knob("bug", "") or "").strip()
    if not bug:
        raise ValueError("write_test needs the bug to reproduce (the `bug` knob)")
    test_file = str(ctx.knob("test_file", "tests/test_repro.py")).strip()
    name = PurePosixPath(test_file).name
    if not (name.startswith("test_") and name.endswith(".py")) or name in CONFIG:
        raise ValueError(f"test_file {test_file!r} must be a new test_*.py file")
    located = repo_change.locate(ctx, "repro_test", {**task, "target": check_target})
    copy = Path(worktree.recorded(ctx.workdir).path)
    files = sorted(str(p.relative_to(copy)) for p in copy.rglob("*") if p.is_file() and ".git" not in p.parts)
    ctx.write_text("study.md", "# The repository's files\n\n" + "\n".join(f"- {f}" for f in files) + "\n")
    ctx.write_text(FEEDBACK, "(no test has run yet)\n")
    holds = True
    patch = str(ctx.knob("fix_patch", "") or "").strip()
    ctx.write_text("fix.patch", Path(patch).expanduser().read_text() if patch else "")
    if patch:
        forward, backward = (_applies(copy, ctx.workdir / "fix.patch", reverse) for reverse in (False, True))
        if not forward and not backward:
            raise ValueError(f"the fix patch {patch!r} does not apply to the repository")
        holds = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, outcomes.ClaimRun(
            holds=forward, detail="the fix patch applies: the code it fixes is there" if forward
            else "the fix patch is already applied: the bug is not in this code",
            output=f"git apply --check: {forward}; git apply --check --reverse: {backward}")).holds
    return {"name": "repro_test", "bug": bug, "test_file": test_file, "claim_holds": holds,
            "feedback": "(no test has run yet)", **located}


def _applies(repo: Path, patch: Path, reverse: bool) -> bool:
    try:
        worktree.git(repo, "apply", "--check", *(["--reverse"] if reverse else []), str(patch))
        return True
    except ValueError:
        return False


def reproduced(ctx: Any) -> str:
    return "proceed" if ctx.facts.get("claim_holds") else "honest"


def honest(ctx: Any) -> dict[str, Any]:
    """The bug is not in this code: report "not reproducible", change nothing."""
    verdict = outcomes.not_reproducible(ctx.workdir, outcomes.read_claim(ctx.workdir, outcomes.BEFORE))
    ctx.write_json("result.json", {"bug": ctx.facts["bug"], **verdict})
    return {"claim_verdict": verdict["verdict"]}


def judge(ctx: Any) -> Any:
    """Proceed only when the new test file is the only change, its judged tests assert on
    the repository's code and fail by assertion now, and pass with the fix when given."""
    refused = repo_change.refused(ctx)
    if refused:
        return _again(ctx, f"emit.txt could not be applied ({refused}); before that: "
                           f"{ctx.facts.get('feedback')}")
    found = worktree.recorded(ctx.workdir)
    copy, test_file = Path(found.path), str(ctx.facts["test_file"])
    changes = worktree.git(copy, "diff", "--name-status", "--no-renames", found.base, "HEAD").splitlines()
    if changes != [f"A\t{test_file}"]:
        return _again(ctx, f"only the new file {test_file} may change; this attempt changed {changes or 'nothing'}")
    try:
        tree = ast.parse((copy / test_file).read_text())
    except SyntaxError as exc:
        return _again(ctx, f"{test_file} is not valid Python: {exc}")
    stubbed = import_stubbing(tree, copy)
    if stubbed:
        return _again(ctx, "the test sets up an import of its own instead of importing the "
                           f"repository's real module ({'; '.join(stubbed)}); a stub for a "
                           "dependency the code's import cannot find reproduces nothing")
    tied, floats = tied_tests(tree, copy)
    if floats:
        return _again(ctx, "floats compared with == (" + "; ".join(floats) + "): use pytest.approx, "
                           "or decimal.Decimal for money and other decimal amounts")
    if not tied:
        return _again(ctx, "no test asserts only on values the repository's code produced; a "
                           "failure that does not come from the code reproduces nothing")
    judged = [f"{test_file}::{name}" for name in tied]
    now = run_tests([*QUIET, test_file], cwd=copy, env=ENV, judge=judged)
    ctx.write_json("verdict.json", {"judged": judged, "today": now.summary})
    ctx.set_fact("verdict", now.summary)
    if now.crashed:
        return _again(ctx, f"the test crashed, which reproduces nothing: {now.summary}")
    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, outcomes.claim_from_tests(now))
    if not before.holds:
        # The test that ran does not fail on today's code: the claim cannot be reproduced
        # here, so end honestly at once rather than retry until the attempts run out (a
        # retry only hides the honest result behind an eventual error).
        return "honest"
    if not ctx.read_text("fix.patch").strip():
        ctx.set_fact("claim_verdict", "reproduced")
        return "proceed"
    fixed = Path(ctx.workdir) / "fixed-copy"
    shutil.rmtree(fixed, ignore_errors=True)
    shutil.copytree(copy, fixed, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    # A plain folder, not a repository: git must not find the run's enclosing one.
    worktree.git(fixed, "apply", str(Path(ctx.workdir) / "fix.patch"),
                 env={**os.environ, "GIT_CEILING_DIRECTORIES": str(fixed.parent)})
    then = run_tests([*QUIET, test_file], cwd=fixed, env=ENV, judge=judged)
    after = outcomes.record_claim(ctx.workdir, outcomes.AFTER, outcomes.claim_from_tests(then))
    ctx.write_json("verdict.json", {"judged": judged, "today": now.summary, "fixed": then.summary})
    if then.all_passed and not after.holds:
        ctx.set_fact("claim_verdict", outcomes.RESOLVED)
        return "proceed"
    return _again(ctx, f"the test does not pass once the fix is applied, so it does not test this "
                       f"bug: {then.summary}")


#: sys attributes a test can write into: `path` may legitimately point at the
#: repository's own layout; the rest fake an import the repository's code does not have.
_MACHINERY = ("modules", "path", "meta_path", "path_hooks")
_HOOKS = ("meta_path", "path_hooks")
#: Calls that write into a list they are given (`sys.path.insert(0, ...)` and its kin).
_MUTATORS = frozenset({"insert", "append", "extend", "pop", "remove", "clear", "update",
                       "setdefault"})
#: importlib's loader machinery: a module made here is not the repository's own.
_LOADERS = frozenset({"reload", "invalidate_caches", "find_spec", "module_from_spec",
                      "spec_from_file_location", "spec_from_loader"})
#: Calls that only turn a `__file__`-based path into a string or a parent.
_FILE_FUNCS = frozenset({"str", "dirname", "abspath", "realpath", "normpath", "join",
                         "Path", "PurePath", "fspath"})
_FILE_METHODS = frozenset({"resolve", "absolute", "expanduser"})


def import_stubbing(tree: ast.Module, repo: Path | None = None) -> list[str]:
    """How a test makes an import of its own instead of importing the repository's real
    module: an entry written into ``sys.modules``, a ``patch.dict``/``setitem``/``setattr``
    of it, an import hook, ``importlib``'s loader, a ``*.py`` stub it writes, a fallback
    copy of the code hidden behind ``except``, or a ``sys.path`` entry that does not point
    inside the repository. A ``sys.path`` entry built from the test file's own location
    (``__file__``) or a relative literal (``"src"``, ``"."``) is the repository's own
    layout and is allowed; an opaque one is refused with a reason saying to import
    through that layout. Each way as ``line N: what``; empty for a plain import."""

    def aliases(module: str, attr: str = "") -> set[str]:
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found |= {a.asname or a.name.split(".")[0] for a in node.names
                          if a.name == module}
            elif isinstance(node, ast.ImportFrom) and node.module == module and not node.level:
                found |= {a.asname or a.name for a in node.names if not attr or a.name == attr}
        return found

    sys_names = aliases("sys")
    from_sys = {name: aliases("sys", name) for name in _MACHINERY}
    importlib = aliases("importlib") | aliases("importlib", "util") | \
        aliases("importlib", "machinery") | aliases("importlib.util") | aliases("importlib.machinery")
    from_importlib = set().union(*(aliases("importlib", name) for name in _LOADERS)) | \
        set().union(*(aliases("importlib.util", name) for name in _LOADERS)) | \
        set().union(*(aliases("importlib.machinery", name) for name in _LOADERS))

    def machinery(node: ast.AST, attr: str) -> bool:
        """Whether ``node`` denotes ``sys.<attr>`` or a name bound to it."""
        if isinstance(node, ast.Subscript):
            return machinery(node.value, attr)
        if isinstance(node, ast.Name):
            return node.id in from_sys[attr]
        return (isinstance(node, ast.Attribute) and node.attr == attr
                and isinstance(node.value, ast.Name) and node.value.id in sys_names)

    #: Names bound to ``sys.modules`` (`mods = sys.modules`), followed through each other.
    module_names: set[str] = set()
    grew = True
    while grew:
        before = len(module_names)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None \
                    and (machinery(node.value, "modules") or (
                        isinstance(node.value, ast.Name) and node.value.id in module_names)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                module_names |= {t.id for t in targets if isinstance(t, ast.Name)}
        grew = len(module_names) > before

    def modules_value(node: ast.AST | None) -> bool:
        """Whether ``node`` denotes ``sys.modules`` (directly, by a bound name, or the
        ``"sys.modules"`` string a patch helper is given)."""
        if node is None:
            return False
        if machinery(node, "modules"):
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value == "sys.modules"
        return isinstance(node, ast.Name) and node.id in module_names

    def written(call: ast.Call, attr: str) -> tuple[str, ast.AST | None]:
        """The sys attribute a ``monkeypatch.setitem``/``setattr`` writes, and its value."""
        first, second = call.args[0], call.args[1] if len(call.args) > 1 else None
        if modules_value(first):
            return "modules", call.args[2] if len(call.args) > 2 else None
        for name in _MACHINERY:
            if machinery(first, name):
                return name, call.args[2] if len(call.args) > 2 else None
        if isinstance(first, ast.Constant) and isinstance(first.value, str) \
                and first.value.startswith("sys."):
            return first.value.split(".")[-1], second
        if isinstance(first, ast.Name) and first.id in sys_names and isinstance(second, ast.Constant):
            return str(second.value), call.args[2] if len(call.args) > 2 else None
        return "", None

    def relative(node: ast.AST) -> bool:
        return (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and not os.path.isabs(node.value) and not node.value.startswith(".."))

    #: Names bound to a `__file__`-based path (`repo_root = os.path.dirname(...)`).
    file_names: set[str] = set()

    def inside_repo(node: ast.AST) -> bool:
        """Whether a `sys.path` entry is the repository's own layout: `__file__`-based,
        a relative literal, or an absolute path under ``repo``."""
        if isinstance(node, ast.Name):
            return node.id == "__file__" or node.id in file_names
        if relative(node):
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return bool(repo) and Path(node.value).is_absolute() and \
                Path(node.value).resolve().is_relative_to(Path(repo).resolve())
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return inside_repo(node.left) and (inside_repo(node.right) or relative(node.right))
        if isinstance(node, ast.Attribute):
            return node.attr in ("parent", "parents") and inside_repo(node.value)
        if isinstance(node, ast.Subscript):
            return inside_repo(node.value)
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in _FILE_METHODS:
                return inside_repo(func.value)
            name = func.id if isinstance(func, ast.Name) else (
                func.attr if isinstance(func, ast.Attribute) else "")
            return name in _FILE_FUNCS and any(inside_repo(arg) for arg in node.args)
        return False

    grew = True
    while grew:
        before = len(file_names)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None \
                    and inside_repo(node.value):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                file_names |= {t.id for t in targets if isinstance(t, ast.Name)}
        grew = len(file_names) > before

    def path_problem(value: ast.AST, lineno: int) -> str:
        if inside_repo(value):
            return ""
        return (f"line {lineno}: sets sys.path from {ast.unparse(value)!r}, which is not "
                "the repository's own layout; import through the repository's own layout")

    def path_entries(value: ast.AST) -> list[ast.AST]:
        return list(value.elts) if isinstance(value, (ast.List, ast.Tuple)) else [value]

    def is_importlib(node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in importlib
        return (isinstance(node, ast.Attribute) and node.attr in ("util", "machinery")
                and isinstance(node.value, ast.Name) and node.value.id in importlib)

    def mentions_py(node: ast.AST | None, names: set[str]) -> bool:
        """Whether a path expression is, or cannot be shown not to be, a ``.py`` file: a
        ``.py`` literal or suffix appears anywhere in it, or it uses a name bound to one."""
        if node is None:
            return False
        return any(
            (isinstance(value, ast.Name) and value.id in names)
            or (isinstance(value, ast.Constant) and isinstance(value.value, str)
                and value.value.endswith(".py"))
            for value in ast.walk(node))

    #: Names a test binds to a path ending in ``.py`` (directly or through another such
    #: name), to write it a line or two later.
    py_names: set[str] = set()
    grew = True
    while grew:
        before = len(py_names)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None \
                    and mentions_py(node.value, py_names):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                py_names |= {t.id for t in targets if isinstance(t, ast.Name)}
        grew = len(py_names) > before

    def mode_of(call: ast.Call, index: int) -> str:
        """The open mode: the positional ``index`` or the ``mode=`` keyword."""
        mode = str(call.args[index].value) if len(call.args) > index and \
            isinstance(call.args[index], ast.Constant) else ""
        return next((str(kw.value.value) for kw in call.keywords if kw.arg == "mode"
                     and isinstance(kw.value, ast.Constant)), mode)

    def write_target(call: ast.Call) -> tuple[ast.AST | None, str]:
        """The path a write call writes, whatever its spelling (``Path.write_text``, a
        builtin ``open``, ``io.open`` or ``Path.open``), and its mode."""
        func = call.func
        if not isinstance(func, ast.Attribute):
            return (call.args[0] if call.args else None), mode_of(call, 1)
        if func.attr in ("write_text", "write_bytes"):
            return func.value, "w"
        if isinstance(func.value, ast.Name) and func.value.id in ("io", "builtins"):
            return (call.args[0] if call.args else None), mode_of(call, 1)
        return func.value, mode_of(call, 0)

    def writes_py(call: ast.Call, attr: str) -> bool:
        if attr not in ("write_text", "write_bytes", "open"):
            return False
        target, mode = write_target(call)
        return any(char in mode for char in "wax+") and mentions_py(target, py_names)

    reasons: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if machinery(target, "modules") or any(machinery(target, h) for h in _HOOKS):
                    reasons.append(f"line {node.lineno}: writes into the import machinery")
                    break
                if machinery(target, "path"):
                    problems = [path_problem(v, node.lineno)
                                for v in path_entries(node.value) if not inside_repo(v)]
                    if problems:
                        reasons.append(problems[0])
                    break
        elif isinstance(node, ast.Call):
            func = node.func
            attr = func.attr if isinstance(func, ast.Attribute) else ""
            base = func.value if isinstance(func, ast.Attribute) else func
            name = func.id if isinstance(func, ast.Name) else attr
            if attr == "syspath_prepend":
                problem = path_problem(node.args[0], node.lineno) if node.args else ""
                if problem:
                    reasons.append(problem)
            elif attr in ("setitem", "setattr"):
                target, value = written(node, attr)
                if target == "modules" or target in _HOOKS:
                    reasons.append(f"line {node.lineno}: monkeypatch.{attr} of sys.{target}")
                elif target == "path":
                    problems = [path_problem(v, node.lineno) for v in path_entries(value)
                                if not inside_repo(v)] if value is not None else [
                        f"line {node.lineno}: opaque sys.path value; import through the "
                        "repository's own layout"]
                    if problems:
                        reasons.append(problems[0])
            elif attr == "dict" and (
                    (node.args and modules_value(node.args[0]))
                    or any(kw.arg == "in_dict" and modules_value(kw.value)
                           for kw in node.keywords)):
                # `patch.dict(sys.modules, ...)`, `mock.patch.dict(...)`, as a decorator,
                # a context manager or a call: all are this one call node.
                reasons.append(f"line {node.lineno}: patches sys.modules via {ast.unparse(func)}")
            elif attr in _MUTATORS and (machinery(base, "modules") or (
                    isinstance(base, ast.Name) and base.id in module_names)):
                reasons.append(f"line {node.lineno}: changes sys.modules")
            elif attr in _MUTATORS and any(machinery(base, h) for h in _HOOKS):
                reasons.append(f"line {node.lineno}: changes {ast.unparse(base)}")
            elif attr in ("insert", "append") and machinery(base, "path") and node.args:
                problem = path_problem(node.args[-1], node.lineno)
                if problem:
                    reasons.append(problem)
            elif attr == "extend" and machinery(base, "path") and node.args:
                problems = [path_problem(v, node.lineno)
                            for v in path_entries(node.args[0]) if not inside_repo(v)]
                if problems:
                    reasons.append(problems[0])
            elif name in _LOADERS and (is_importlib(base) or name in from_importlib):
                reasons.append(f"line {node.lineno}: {ast.unparse(func)}")
            elif writes_py(node, name):
                reasons.append(f"line {node.lineno}: writes a .py stub")

    # A fallback copy of the code under test: the test imports the repository's real
    # module inside a try, and the except defines the same name itself, so a crash in the
    # real code (or its absence) is hidden and the test exercises its own copy instead.
    def repo_import(node: ast.AST) -> bool:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return _from_repo(node, repo) if repo is not None else bool(
                isinstance(node, ast.ImportFrom) and node.level)
        return False

    def bound_names(node: ast.AST) -> list[str]:
        if isinstance(node, ast.ImportFrom):
            return [alias.asname or alias.name for alias in node.names]
        if isinstance(node, ast.Import):
            return [alias.asname or alias.name.split(".")[0] for alias in node.names]
        return []

    def binds(container: ast.AST, wanted: str) -> bool:
        """Whether ``container`` defines or assigns ``wanted`` (a def, class or assignment)."""
        for node in ast.walk(container):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) \
                    and node.name == wanted:
                return True
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(isinstance(value, ast.Name) and value.id == wanted
                       for target in targets for value in ast.walk(target)):
                    return True
        return False

    try_types = tuple(kind for kind in (ast.Try, getattr(ast, "TryStar", None)) if kind)
    for node in ast.walk(tree):
        if not isinstance(node, try_types):
            continue
        imported = {name for statement in node.body for child in ast.walk(statement)
                    if isinstance(child, (ast.Import, ast.ImportFrom)) and repo_import(child)
                    for name in bound_names(child)}
        for handler in node.handlers:
            fallback = sorted(name for name in imported if binds(handler, name))
            if fallback:
                reasons.append(
                    f"line {handler.lineno}: a fallback copy of {', '.join(fallback)} "
                    "behind an except hides the repository's real code; the test must "
                    "exercise the repository's real code, and a fallback copy hides a crash")
    top_level = {node.name for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    imported_top = {name for node in ast.walk(tree) if repo_import(node)
                    for name in bound_names(node)}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) \
                and node.name in imported_top and node.name in top_level:
            reasons.append(
                f"line {node.lineno}: the test defines its own {node.name}, which it imports "
                "from the repository; the test must exercise the repository's real code, and "
                "a fallback copy hides a crash")
    return reasons


def tied_tests(tree: ast.Module, copy: Path) -> tuple[list[str], list[str]]:
    """The test functions whose every assertion (or `pytest.raises` body) uses a value the
    repository's code produced, and every `==` that has a float literal on one side."""
    code = {alias.asname or alias.name.split(".")[0] for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom)) and _from_repo(node, copy)
            for alias in node.names}
    floats = [f"line {node.lineno}" for node in ast.walk(tree) if isinstance(node, ast.Compare)
              and any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops)
              and any(isinstance(side, ast.Constant) and isinstance(side.value, float)
                      for side in (node.left, *node.comparators))]
    tests = [node for node in ast.walk(tree)
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test")]
    tied = []
    for test in tests:
        tainted, grew = set(code), True
        while grew:  # names assigned from the code's values carry them
            before = len(tainted)
            for node in ast.walk(test):
                if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and node.value is not None \
                        and _uses(node.value, tainted):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    tainted |= {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
            grew = len(tainted) > before
        checks = [node.test for node in ast.walk(test) if isinstance(node, ast.Assert)]
        raises = [item for node in ast.walk(test) if isinstance(node, ast.With) for item in node.items
                  if "raises" in ast.unparse(item.context_expr) and _uses(node, tainted)]
        if (checks or raises) and all(_uses(check, tainted) for check in checks):
            tied.append(test.name)
    return tied, floats


def _from_repo(node: ast.Import | ast.ImportFrom, copy: Path) -> bool:
    """An import of a module that is the repository's own source, not a test or a library."""
    if isinstance(node, ast.ImportFrom) and node.level:
        return True
    modules = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
    for module in filter(None, modules):
        parts = Path(*module.split("."))
        for base in (copy, copy / "src"):
            for found in (base / f"{parts}.py", base / parts / "__init__.py"):
                if found.is_file() and not found.name.startswith("test_") and "tests" not in found.parts:
                    return True
    return False


def _uses(node: ast.AST, names: set[str]) -> bool:
    return any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(node))


def _again(ctx: Any, feedback: str) -> Verdict:
    """Another attempt with what went wrong, until this gate's visits (`ctx.attempt`, from
    1) reach the `attempts` knob; then an error."""
    if ctx.attempt >= int(ctx.knob("attempts", 2)):
        raise ValueError(f"no reproducing test after {ctx.attempt} attempt(s): {feedback}")
    ctx.write_text(FEEDBACK, feedback + "\n")
    ctx.set_fact("feedback", feedback)
    return Verdict("reloop", feedback)


def report(ctx: Any) -> dict[str, Any]:
    """The test as `result/changes.patch` and `result/files/`, and how it ran."""
    payload = repo_change.report(ctx, "result.json", {
        "test_file": ctx.facts["test_file"], "verdict": ctx.facts.get("verdict"),
        "claim": ctx.facts.get("claim_verdict")})
    return {"result": json.dumps(payload, default=str)}
