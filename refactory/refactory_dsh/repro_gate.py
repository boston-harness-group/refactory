"""The gate a written reproduction test must pass: it imports the repository's real code.

A test that builds its own import (a ``*.py`` stub it writes, an entry patched into
``sys.modules``, an import hook or loader) or hides a copy of the code behind ``except``
reproduces nothing: it exercises what the test made, not the repository. This is the
platform's check on a test a mode wrote (`repro_test.ops.judge` calls it); the worked
example imports it rather than carrying the gate itself, so the example stays small.

A ``sys.path`` entry built from the test file's own location (``__file__``) or a relative
literal (``"src"``, ``"."``) is the repository's own layout and is allowed; an opaque one
is refused with a reason saying to import through that layout.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path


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


def _inside(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:
        return False


#: Loader classes and ``importlib`` machinery: a made module, never the repository's.
_LOADER_CLASSES = frozenset({"SourceFileLoader", "SourcelessFileLoader", "ExtensionFileLoader",
                             "FileLoader", "Loader", "Finder", "PathFinder"})
#: Mutating a ``sys`` list through its dunder method (`sys.path.__setitem__(...)`).
_DUNDER_MUTATORS = frozenset({"__setitem__", "__delitem__", "__iadd__", "__imul__",
                              "__ior__", "__iand__", "__isub__", "__ixor__"})


def import_stubbing(tree: ast.Module, repo: Path | None = None,
                    source: Path | None = None) -> list[str]:
    """How a test makes an import of its own instead of importing the repository's real
    module: an entry written into or deleted from ``sys.modules``, a ``patch.dict``/
    ``setitem``/``setattr`` of it, an import hook, ``importlib``'s loader or machinery,
    ANY ``exec``/``compile``/``eval``, ``runpy``, ``__import__``, a non-attribute use of
    ``sys``, a ``*.py`` stub it writes, a fallback copy of the code hidden behind
    ``except``, or a ``sys.path`` entry that does not point inside the repository. A
    ``sys.path`` entry built from the file's own location (``__file__``), the folder it
    runs in (``os.getcwd()``), its own argument (``sys.argv[1]``), or a relative literal
    (``"src"``, ``"."``) is the repository's own layout and is allowed; an opaque one is
    refused with a reason saying to import through that layout. ``source`` is the file
    the tree came from, when known, so a ``__file__`` path that climbs out of ``repo`` is
    refused. Each way as ``line N: what``; empty for a plain import."""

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
    site_addsitedir = aliases("site", "addsitedir")
    runpy_names = aliases("runpy") | aliases("runpy", "run_module") | \
        aliases("runpy", "run_path")
    builtins_names = aliases("builtins") | {"__builtins__"}
    sys_module_names = {alias.asname or alias.name for node in ast.walk(tree)
                        if isinstance(node, ast.Import) for alias in node.names
                        if alias.name == "sys"}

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

    #: Names bound to a `__file__`-based path (`repo_root = os.path.dirname(...)`), and the
    #: script's own argument (`repo = sys.argv[1]`), which a check script is handed.
    file_names: set[str] = set()
    argv_names = aliases("sys", "argv")

    def is_argv(node: ast.AST) -> bool:
        """Whether ``node`` is ``sys.argv[<n>]`` (or ``argv`` imported from ``sys``)."""
        if isinstance(node, ast.Subscript):
            return is_argv(node.value)
        if isinstance(node, ast.Name):
            return node.id in argv_names
        return (isinstance(node, ast.Attribute) and node.attr == "argv"
                and isinstance(node.value, ast.Name) and node.value.id in sys_names)

    def is_cwd(node: ast.AST) -> bool:
        """Whether ``node`` is the folder the script runs in (the copy it was given):
        ``os.getcwd()``, ``getcwd()``, or ``Path.cwd()``."""
        if not isinstance(node, ast.Call):
            return False
        func = node.func
        return ((isinstance(func, ast.Attribute) and func.attr in ("getcwd", "cwd"))
                or (isinstance(func, ast.Name) and func.id == "getcwd"))

    def file_value(node: ast.AST) -> Path | None:
        """The path a ``__file__``-derived expression names, when it is a plain chain of
        parents and joins; None when it cannot be told."""
        if isinstance(node, ast.Name):
            return source if node.id == "__file__" else None
        if isinstance(node, ast.Attribute):
            base = file_value(node.value)
            return base.parent if base is not None and node.attr == "parent" else None
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) \
                and node.value.attr == "parents":
            base, index = file_value(node.value.value), node.slice
            if base is not None and isinstance(index, ast.Constant) \
                    and isinstance(index.value, int):
                try:
                    return base.parents[index.value]
                except IndexError:
                    return None
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            left = file_value(node.left)
            if left is not None and isinstance(node.right, ast.Constant) \
                    and isinstance(node.right.value, str):
                return left / node.right.value
            return None
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else (
                func.attr if isinstance(func, ast.Attribute) else "")
            if name == "dirname":
                base = file_value(node.args[0]) if node.args else None
                return base.parent if base is not None else None
            if name in ("str", "Path", "PurePath", "fspath", "abspath", "realpath", "normpath"):
                return file_value(node.args[0]) if node.args else None
            if name in _FILE_METHODS and isinstance(func, ast.Attribute):
                return file_value(func.value)
        return None

    def inside_repo(node: ast.AST) -> bool:
        """Whether a `sys.path` entry is the repository's own layout: `__file__`-based,
        the folder the script runs in, the script's own argument, a relative literal, or
        an absolute path under ``repo``."""
        if repo is not None and source is not None:
            evaluated = file_value(node)
            if evaluated is not None:
                # `Path(__file__).parents[3]` can climb past the repository to /tmp.
                return _inside(evaluated, repo)
        if isinstance(node, ast.Name):
            return node.id == "__file__" or node.id in file_names
        if relative(node) or is_cwd(node) or is_argv(node):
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
            if name == "join":
                # The base decides: `join(repo, "pkg")` is the repo's, `join(tmp, "x")` is
                # not, however relative the later parts are.
                return bool(node.args) and inside_repo(node.args[0])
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
        if isinstance(node, ast.Delete):
            # `del sys.modules["calc"]`: dropping the real module so a stub can replace it.
            for target in node.targets:
                if modules_value(target) or any(machinery(target, h) for h in _HOOKS):
                    reasons.append(f"line {node.lineno}: removes an entry from sys.modules")
                    break
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if machinery(target, "modules") or any(machinery(target, h) for h in _HOOKS):
                    reasons.append(f"line {node.lineno}: writes into the import machinery")
                    break
                if isinstance(target, ast.Attribute) and target.attr == "__import__" \
                        and isinstance(target.value, ast.Name) \
                        and target.value.id in builtins_names:
                    reasons.append(f"line {node.lineno}: replaces builtins.__import__")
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
            elif isinstance(func, ast.Name) and func.id == "setattr" \
                    and len(node.args) > 1 and isinstance(node.args[0], ast.Name) \
                    and node.args[0].id in builtins_names \
                    and isinstance(node.args[1], ast.Constant) \
                    and node.args[1].value == "__import__":
                reasons.append(f"line {node.lineno}: replaces builtins.__import__")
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
            elif isinstance(func, ast.Name) and func.id in ("exec", "compile", "eval"):
                # Any `exec`/`compile`/`eval` runs code the check brings itself, not the
                # repository's module; it must import the real code instead.
                reasons.append(
                    f"line {node.lineno}: {func.id} of code the check brings itself; "
                    "import the repository's real module instead")
            elif isinstance(func, ast.Name) and func.id == "__import__":
                reasons.append(f"line {node.lineno}: __import__ makes its own import")
            elif attr == "addsitedir" or (
                    isinstance(func, ast.Name) and func.id in site_addsitedir):
                reasons.append(f"line {node.lineno}: {ast.unparse(func)} adds a search site")
            elif attr in _DUNDER_MUTATORS and any(
                    machinery(base, name) for name in ("path", "modules", *_HOOKS)):
                reasons.append(f"line {node.lineno}: {ast.unparse(func)} mutates the import machinery")
            elif isinstance(base, ast.Name) and base.id in runpy_names:
                reasons.append(f"line {node.lineno}: {ast.unparse(func)} runs code through runpy")
            elif attr == "machinery" and isinstance(func.value, ast.Name) \
                    and func.value.id in importlib:
                reasons.append(f"line {node.lineno}: {ast.unparse(func)} uses importlib machinery")
            elif writes_py(node, name):
                reasons.append(f"line {node.lineno}: writes a .py stub")

    # Imports that build an import path of their own: runpy, importlib's machinery and
    # loader classes, and an aliased sys (whose value is then not a plain attribute).
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "runpy" or alias.name.startswith("runpy."):
                    reasons.append(f"line {node.lineno}: imports {alias.name}")
                if alias.name == "importlib.machinery":
                    reasons.append(f"line {node.lineno}: imports importlib.machinery")
                if alias.name == "sys" and alias.asname:
                    reasons.append(f"line {node.lineno}: aliases sys; call sys.<name> directly")
        elif isinstance(node, ast.ImportFrom) and not node.level:
            module = node.module or ""
            if module == "runpy" or module.startswith("runpy."):
                reasons.append(f"line {node.lineno}: imports {module}")
            if module == "importlib.machinery" or (
                    module in ("importlib", "importlib.util")
                    and any(alias.name == "machinery" or alias.name in _LOADER_CLASSES
                            for alias in node.names)):
                reasons.append(f"line {node.lineno}: imports importlib machinery/loader")
    # `sys` is used as a value, not as `sys.<name>`: aliased, passed to getattr/vars, or
    # its `__dict__` read.
    allowed_sys = {id(node.value) for node in ast.walk(tree)
                   if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                   and node.value.id in sys_module_names}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in sys_module_names \
                and id(node) not in allowed_sys:
            reasons.append(f"line {node.lineno}: uses sys as a value, not an attribute; "
                           "call sys.<name> directly")
        elif isinstance(node, ast.Attribute) and node.attr == "__dict__" \
                and isinstance(node.value, ast.Name) and node.value.id in sys_module_names:
            reasons.append(f"line {node.lineno}: reads sys.__dict__")

    # A fallback copy of the code under test: the test imports the repository's real
    # module inside a try, and the except defines the same name itself, so a crash in the
    # real code (or its absence) is hidden and the test exercises its own copy instead.
    def repo_import(node: ast.AST) -> bool:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return from_repo(node, repo) if repo is not None else bool(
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


def from_repo(node: ast.Import | ast.ImportFrom, copy: Path) -> bool:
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


