"""The tests an approved new test file declares, read from its source before it runs.

The team's grader (``grader.py``) scores every candidate, the seed included, on one fixed
set of tests: those the seed's own run names, and the approved new ones
(``approved_tests.py``). An approved test module the seed cannot load -- it imports what
the brief's change has not written yet -- is one failed import in the seed's run, not its
tests, so its tests are read here, from the file, named as its runner names them once it
loads. This module has one job: that reading (``declared``), and which approved file a
module a run names is (``file_of``).

**What it reads** is the file's top-level ``class`` and ``def`` statements, collected as
the runner collects them by default:

- unittest (a ``unittest`` report): each class that derives from unittest's ``TestCase``
  or ``IsolatedAsyncioTestCase``, directly or through classes the file defines, and each of
  its methods named ``test*``, its own or inherited from those classes:
  ``<Class>.<method>``. A ``subTest`` stays its one test (the op's runner names a test by
  its method).
- pytest (a JUnit report): each function named ``test*``: ``<function>``; and each method
  named ``test*``, its own or inherited from classes the file defines, of a ``TestCase``
  class as above, or of a class named ``Test*`` with no ``__init__`` and of the ``Test*``
  classes nested in it or in a class it inherits from: ``<Class>.<method>``,
  ``<Class>.<Inner>.<method>``.

Each is the test's id after its module's name.

**What it refuses** (``Undeclared``, naming the file, the line and the construct): a test
whose ids only its run makes -- a parametrizing decorator (``@pytest.mark.parametrize``,
``@parameterized.expand``, ``ddt``'s ``@data``), a fixture with ``params``, a
``pytest_generate_tests`` hook or a ``subTest`` under pytest, a ``load_tests`` function
under unittest; a test class or function defined under an ``if``, ``try``, ``with`` or
loop, or made by an assignment or by ``type()``; a class named like a test (``Test`` in its
name) or with ``test*`` methods that derives from a class the file does not define, or has
a metaclass (either may carry tests the file does not show); and a file that does not
parse. pytest's default naming is the one read, never a ``python_functions`` or
``python_classes`` setting.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Iterable, NoReturn

#: unittest's test case classes, by name.
TESTCASE = frozenset({"TestCase", "IsolatedAsyncioTestCase"})
#: Decorators that make a test's ids as it runs, by the last part of their name.
PARAMETRIZING = frozenset({"parametrize", "parameterize", "parameterized", "expand",
                           "parameterized_class", "ddt", "data", "idata", "file_data"})
#: Statements whose bodies run once, never or many times as the module loads.
_BRANCHING = (ast.If, ast.Try, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While,
              ast.Match, *((ast.TryStar,) if hasattr(ast, "TryStar") else ()))
#: Values an assignment makes that are never a test.
_DATA = (ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.JoinedStr, ast.ListComp,
         ast.SetComp, ast.DictComp, ast.GeneratorExp)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


class Undeclared(ValueError):
    """An approved test file whose tests cannot be named from its source."""


def declared(path: str, text: str, kind: str) -> frozenset[str]:
    """The tests ``text`` -- the approved file at ``path`` -- declares, each as its id
    after its module's name, for a run whose report is ``kind`` (``unittest``, or
    ``junit`` for pytest's); ``Undeclared`` when they cannot be named from it (see the
    module docstring)."""
    try:
        tree = ast.parse(text, filename=path)
    except (SyntaxError, ValueError) as exc:
        raise Undeclared(f"{path} does not parse ({type(exc).__name__}: {exc})") from exc
    return frozenset(_Reading(path, pytest=kind == "junit").module(tree))


def file_of(module: str, paths: Iterable[str]) -> str | None:
    """The approved Python file among ``paths`` that a run's module ``module`` is: the one
    whose dotted path (``tests/test_calc.py``: ``tests.test_calc``; a package's
    ``__init__.py``: the package) is ``module``, or else the one whose dotted path ends
    with it or that it ends with (a run that names modules from a folder below or above the
    repository's root); ``None`` when none is, ``Undeclared`` when more than one is."""
    dotted = {path: _dotted(path) for path in paths if path.endswith(".py")}
    exact = [path for path, name in dotted.items() if name == module]
    near = exact or [path for path, name in dotted.items()
                     if name.endswith("." + module) or module.endswith("." + name)]
    if len(near) > 1:
        raise Undeclared(f"the module {module} the seed's run could not load could be any of "
                         f"the approved tests {', '.join(sorted(near))}")
    return near[0] if near else None


def _dotted(path: str) -> str:
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


@dataclass(frozen=True)
class _Class:
    """What a class the file defines carries: its ``test*`` methods, own and inherited
    from the file's classes, the tests of the ``Test*`` classes nested in it or in those it
    inherits from (``nested``, as ``<Inner>.<method>``: pytest collects them), whether it is
    a ``TestCase``, and a base the file does not define (``unknown``), as written."""

    methods: tuple[str, ...]
    nested: tuple[str, ...]
    testcase: bool
    unknown: str


class _Reading:
    """One file's reading (see the module docstring)."""

    def __init__(self, path: str, *, pytest: bool) -> None:
        self.path = path
        self.pytest = pytest
        #: Names the file binds to the ``unittest`` module, and to its test case classes.
        self.modules: set[str] = set()
        self.testcases: set[str] = set()
        #: The file's top-level classes so far.
        self.classes: dict[str, _Class] = {}

    def refuse(self, node: ast.AST, construct: str) -> NoReturn:
        raise Undeclared(f"{self.path} line {getattr(node, 'lineno', '?')}: {construct}")

    def module(self, tree: ast.Module) -> list[str]:
        found: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                self.modules |= {alias.asname or alias.name for alias in node.names
                                 if alias.name == "unittest"}
            elif isinstance(node, ast.ImportFrom) and node.module == "unittest" and not node.level:
                self.testcases |= {alias.asname or alias.name for alias in node.names
                                   if alias.name in TESTCASE}
            elif isinstance(node, _FUNCTIONS):
                found += self.function(node)
            elif isinstance(node, ast.ClassDef):
                found += self.top_class(node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                self.assignment(node)
            elif isinstance(node, _BRANCHING):
                self.branching(node)
        return found

    # ── what the runner collects ──────────────────────────────────────────

    def function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
        if node.name == "load_tests" and not self.pytest:
            self.refuse(node, "a load_tests function, which makes unittest's tests as it runs")
        if node.name == "pytest_generate_tests" and self.pytest:
            self.refuse(node, "a pytest_generate_tests hook, which parametrizes tests as "
                              "pytest collects them")
        self.parametrized(node)
        if self.pytest and node.name.startswith("test"):
            self.subtests(node)
            return [node.name]
        return []

    def top_class(self, node: ast.ClassDef) -> list[str]:
        found = self.klass(node)
        self.classes[node.name] = found
        if not (found.testcase or (self.pytest and self.plain_test(node))):
            return []
        nested = found.nested if self.pytest and not found.testcase else ()
        return [f"{node.name}.{test}" for test in (*found.methods, *nested)]

    def klass(self, node: ast.ClassDef) -> _Class:
        """What ``node`` carries, refused when it may carry tests its file does not show."""
        methods: list[str] = []
        nested: list[str] = []
        testcase, unknown = False, ""
        for base in node.bases:
            if isinstance(base, ast.Name) and base.id in self.classes:
                inherited = self.classes[base.id]
                methods += [m for m in inherited.methods if m not in methods]
                nested += [n for n in inherited.nested if n not in nested]
                testcase, unknown = testcase or inherited.testcase, unknown or inherited.unknown
            elif self.is_testcase(base):
                testcase = True
            elif not (isinstance(base, ast.Name) and base.id == "object"):
                unknown = unknown or ast.unparse(base)
        for item in node.body:
            if isinstance(item, _FUNCTIONS):
                if item.name == "pytest_generate_tests" and self.pytest:
                    self.refuse(item, f"a pytest_generate_tests hook in class {node.name}, "
                                      "which parametrizes tests as pytest collects them")
                self.parametrized(item)
                if item.name.startswith("test"):
                    if self.pytest:
                        self.subtests(item)
                    if item.name not in methods:
                        methods.append(item.name)
            elif isinstance(item, ast.ClassDef) and self.pytest and self.plain_test(item):
                inner = self.klass(item)
                nested += [f"{item.name}.{test}" for test in (*inner.methods, *inner.nested)
                           if f"{item.name}.{test}" not in nested]
        self.parametrized(node)
        maybe = bool(methods) or "Test" in node.name
        if maybe and unknown:
            self.refuse(node, f"class {node.name} derives from {unknown}, which the file "
                              "does not define, so the tests it carries cannot be read")
        if maybe and node.keywords:
            self.refuse(node, f"class {node.name} has a metaclass, which may make its tests")
        return _Class(tuple(methods), tuple(nested), testcase, unknown)

    def is_testcase(self, base: ast.expr) -> bool:
        if isinstance(base, ast.Name):
            return base.id in self.testcases
        return (isinstance(base, ast.Attribute) and base.attr in TESTCASE
                and isinstance(base.value, ast.Name) and base.value.id in self.modules)

    @staticmethod
    def plain_test(node: ast.ClassDef) -> bool:
        """Whether pytest collects ``node`` by its name: ``Test*``, no ``__init__``, and no
        ``__test__ = False``."""
        if not node.name.startswith("Test"):
            return False
        for item in node.body:
            if isinstance(item, _FUNCTIONS) and item.name == "__init__":
                return False
            if (isinstance(item, ast.Assign) and isinstance(item.value, ast.Constant)
                    and item.value.value is False
                    and any(isinstance(t, ast.Name) and t.id == "__test__"
                            for t in item.targets)):
                return False
        return True

    # ── what makes ids at run time ────────────────────────────────────────

    def parametrized(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        for decorator in node.decorator_list:
            call = decorator.func if isinstance(decorator, ast.Call) else decorator
            name = (call.attr if isinstance(call, ast.Attribute) else
                    call.id if isinstance(call, ast.Name) else "")
            if name.lower() in PARAMETRIZING:
                self.refuse(decorator, f"@{ast.unparse(decorator)} on {node.name}, which "
                                       "makes its tests' ids as they run")
            if (self.pytest and name == "fixture" and isinstance(decorator, ast.Call)
                    and any(keyword.arg == "params" for keyword in decorator.keywords)):
                self.refuse(decorator, f"the fixture {node.name} has params, which "
                                       "parametrize the tests that use it as they run")

    def subtests(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for inner in ast.walk(node):
            if (isinstance(inner, ast.Attribute) and inner.attr == "subTest") or (
                    isinstance(inner, ast.arg) and inner.arg == "subtests"):
                self.refuse(inner, f"a subTest in {node.name}, which pytest may report as "
                                   "tests of their own")

    def assignment(self, node: ast.Assign | ast.AnnAssign) -> None:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value = node.value
        if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                and value.func.id == "type"):
            self.refuse(node, "a class made by type(), whose tests cannot be read")
        if value is None or isinstance(value, _DATA):
            return
        for target in targets:
            for name in ast.walk(target):
                if isinstance(name, ast.Name) and self.test_like(name.id):
                    self.refuse(node, f"{name.id} is made by an assignment, so its tests "
                                      "cannot be read")

    def branching(self, node: ast.stmt) -> None:
        for inner in ast.walk(node):
            if isinstance(inner, ast.ClassDef) and (
                    "Test" in inner.name
                    or any(isinstance(item, _FUNCTIONS) and item.name.startswith("test")
                           for item in inner.body)):
                self.refuse(inner, f"class {inner.name} is defined under a "
                                   f"{type(node).__name__.lower()} statement, so whether and "
                                   "how it is defined is known only as the module loads")
            if isinstance(inner, _FUNCTIONS) and (
                    (self.pytest and inner.name.startswith("test"))
                    or inner.name in ("load_tests", "pytest_generate_tests")):
                self.refuse(inner, f"{inner.name} is defined under a "
                                   f"{type(node).__name__.lower()} statement, so whether and "
                                   "how it is defined is known only as the module loads")

    def test_like(self, name: str) -> bool:
        return name.startswith("Test") or (self.pytest and name.startswith("test"))
