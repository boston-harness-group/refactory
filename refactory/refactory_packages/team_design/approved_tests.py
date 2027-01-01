"""The team grader's tests: the files of a repository no build changes, and the new tests
the person approved, which every graded tree holds.

The team's grader (``grader.py``) scores every candidate by the seed's own tests with the
approved new tests laid over them. A build's changes to the tests and to the test runner's
configuration are set aside when its clone is read back (``GitWorkspace.read_back``), so
every candidate holds the seed's: a build cannot raise its score by deleting, editing or
adding a test, or by telling the runner to collect fewer, and its candidate carries no
change to one. This module has one job: which those files are, and which new ones every
graded tree holds.

**The rule** (``in``). Always: a file named like a test -- ``test*.py`` (unittest's own
pattern, so ``tests.py`` too), ``*_test.py``, ``*_test.go``, ``*.test.<ext>``,
``*.spec.<ext>``, ``*_spec.rb`` or ``spec_helper.rb`` -- any file under a folder named
``test``, ``tests``, ``__tests__``, ``spec`` or ``testdata``, any ``conftest.py`` (pytest
runs it before any test), and what a test runner reads or a test command runs, wherever it
is (``RUNNER``): ``pytest.ini``, ``.pytest.ini``, ``pytest.toml``, ``.pytest.toml``,
``tox.ini``, ``setup.cfg``, ``.coveragerc``, ``noxfile.py``, a ``Makefile``, and the whole of
``pyproject.toml`` and ``package.json``, whose test settings and scripts are not split from
the rest; and ``jest.config.*``, ``vitest.config.*``, ``.mocharc*`` and ``karma.conf.*``;
and any file under a folder of a package's installed metadata (``*.dist-info``,
``*.egg-info``, ``METADATA``), whose entry points name the plugins a runner loads from the
import path -- ``python -m pytest`` puts the working folder there, and loads every
``pytest11`` plugin they name.
And every path the grader names (``tests`` in ``team/grader.json``), from the repository's
root: a file, or a folder and everything under it. Names are matched whatever their case,
as a case-insensitive file system holds one file under ``Tests/Test_Calc.py`` and
``tests/test_calc.py``. Code the tests import is not covered, nor any other runner's
configuration: a build may change those, and the tests run on what it left.

**The approved new tests** (``added``): the files the design step wrote under
``team/tests/`` (``ops.NEW_TESTS``), which the strategy gate binds the person's verdict to
as it binds the brief and the grader. Each one's path under that folder is its path in the
repository, and it must be a test file by the rule above, so no build changes it and it
replaces no code a build changes. ``overlay`` writes them into a tree: the grader's clone
of every candidate (the seed's too), a build's clone (so a builder can run them) and the
winner's clone the emission is taken from (so design's check sees a tested change). A tree
with no place for one -- a file where its folder goes, a folder where it goes, a symbolic
link on its path -- is ``Unplaced``, found before anything is made in the tree; a build
that leaves such a file is refused when it is read back (``in_the_way``).

**What would be imported in place of a test module** (``shadowing``). A test module the
rule covers -- a ``.py`` file of the seed's, or an approved new test -- keeps its text, but
Python imports a module by name: a package of that name beside it (``test_calc/`` beside
``test_calc.py``), another kind of module of that name (``test_calc.<ext>``) or its cached
bytecode (``__pycache__/test_calc.*``), none of which the rule covers, would be imported in
its place, and its tests run under the module's names. So would a module named as a folder
above it (``pkg.py`` beside the folder ``pkg/`` holding ``pkg/test_calc.py``). The grader
refuses a build that adds one (``seams.Unfit``), before its run.

**What would stand in for a module a test imports** (``standing_in``). An approved new test
imports modules by name (``imported``), and one from outside the repository -- the
library's, or one the machine has installed -- is found on the import path after the
folders a test command puts first: the repository's root, and the test's own folder. A
module of that name a build adds there (``fractions.py``, ``numpy/__init__.py``) would be
imported in its place, and could make the test pass whatever the code does. The grader
refuses a build that adds one too, for the modules the seed's run found from outside the
repository (a module it could not find may be one the brief's change writes).
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

#: Folders whose files are tests, wherever they are (all names in lower case: the rule
#: matches whatever the case).
FOLDERS = frozenset({"test", "tests", "__tests__", "spec", "testdata"})
#: File names that are tests, wherever they are.
NAMES = ("test*.py", "*_test.py", "*_test.go", "*.test.*", "*.spec.*", "*_spec.rb",
         "spec_helper.rb")
#: The files a test runner runs or reads before any test, wherever they are.
ALWAYS = frozenset({"conftest.py"})
RUNNER = frozenset({"pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "tox.ini",
                    "setup.cfg", ".coveragerc", "noxfile.py", "makefile", "gnumakefile",
                    "pyproject.toml", "package.json"})
RUNNER_NAMES = ("jest.config.*", "vitest.config.*", ".mocharc*", "karma.conf.*")
#: Folders of a package's installed metadata, wherever they are: their entry points name
#: the plugins a runner loads from the import path (pytest's ``pytest11``), which
#: ``python -m pytest`` puts the working folder on.
METADATA = (".dist-info", ".egg-info")
#: How the rule reads, to a person or a builder.
DEFAULT = ("files named test*.py, *_test.py, *_test.go, *.test.*, *.spec.*, *_spec.rb or "
           "spec_helper.rb, files under a folder named test, tests, __tests__, spec or "
           "testdata, any conftest.py, and what a test runner reads or a test command runs "
           "(pytest.ini, .pytest.ini, pytest.toml, .pytest.toml, tox.ini, setup.cfg, "
           ".coveragerc, noxfile.py, Makefile, pyproject.toml, package.json, jest.config.*, "
           "vitest.config.*, .mocharc*, karma.conf.*, and the plugins a runner loads: files "
           "under a folder named *.dist-info or *.egg-info), whatever their case")
#: How many patterns the rule has (``FOLDERS``, ``NAMES``, ``ALWAYS``, ``RUNNER``,
#: ``RUNNER_NAMES``, ``METADATA``), as the card counts them (``ApprovedTests.summary``).
PATTERNS = (len(FOLDERS) + len(NAMES) + len(ALWAYS) + len(RUNNER) + len(RUNNER_NAMES)
            + len(METADATA))
#: Where the rule's patterns are defined, as the card points at them (``DEFAULT``, the
#: phrase a builder's request carries, spells out all but GNUmakefile).
WHERE = ("FOLDERS, NAMES, ALWAYS, RUNNER, RUNNER_NAMES and METADATA in "
         "refactory/refactory_packages/team_design/approved_tests.py")


class Unplaced(OSError):
    """A tree with no place for an approved new test (see the module docstring)."""


class ApprovedTests:
    """The grader's tests (see the module docstring): the rule, with the ``named`` paths,
    and the approved new tests ``added`` (each one's path in the repository to its text)."""

    def __init__(self, named: Sequence[str] = (), added: Mapping[str, str] | None = None
                 ) -> None:
        self.named = tuple(clean(path) for path in named)
        self.added = {clean(path): text for path, text in sorted((added or {}).items())}
        for path in self.added:
            if not self._ruled(path):
                raise ValueError(
                    f"an approved new test is a test file, and {path} is not one ({DEFAULT}"
                    f"{', or a path the grader names' if self.named else ''}): laid over "
                    "every build, it would replace what the builds change")

    def __contains__(self, path: object) -> bool:
        return self._ruled(str(path)) or str(path).lower() in {p.lower() for p in self.added}

    def _ruled(self, path: str) -> bool:
        path = path.lower()
        parts = PurePosixPath(path).parts
        if not parts:
            return False
        if parts[-1] in ALWAYS or parts[-1] in RUNNER:
            return True
        if any(path == named.lower() or path.startswith(named.lower() + "/")
               for named in self.named):
            return True
        return (any(part in FOLDERS or part.endswith(METADATA) for part in parts[:-1])
                or any(fnmatchcase(parts[-1], pattern) for pattern in (*NAMES, *RUNNER_NAMES)))

    def describe(self) -> str:
        """The rule, in a phrase a request can carry."""
        return DEFAULT + self._named()

    def summary(self) -> str:
        """The rule in a line, as the card says it: what it covers, how many patterns, and
        where they are defined (``WHERE``), then any paths the grader names."""
        return (f"test files, test-runner configuration and plugin metadata ({PATTERNS} "
                f"patterns, whatever their case; the full list is {WHERE})" + self._named())

    def _named(self) -> str:
        """The paths the grader names, as the rule's phrases end with them."""
        return f", and everything under {', '.join(self.named)}" if self.named else ""

    def overlay(self, tree: Path) -> None:
        """The approved new tests written into ``tree`` (a clone's folder), each at its
        path, over whatever file is there; ``Unplaced``, before anything is made, when one
        has no place there (see the module docstring)."""
        root = Path(tree).resolve()
        for path in self.added:
            folder = root
            for part in PurePosixPath(path).parts[:-1]:
                folder = folder / part
                if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
                    raise Unplaced(f"the approved new test {path} has no place here: "
                                   f"{folder.relative_to(root)} is "
                                   f"{'a symbolic link' if folder.is_symlink() else 'a file'}")
            target = root / path
            if target.is_symlink() or target.is_dir():
                raise Unplaced(f"the approved new test {path} has no place here: {path} is a "
                               "symbolic link or a folder")
        for path, text in self.added.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text)

    def in_the_way(self, paths: Sequence[str]) -> list[str]:
        """Each of ``paths`` -- files a build left -- where an approved new test goes: at
        the folder it goes in, or under it as a folder, whatever the case of the names; as
        ``<path> is where the approved new test <test> goes``."""
        found = []
        for name in paths:
            low = name.lower()
            test = next((test for test in self.added
                         if test.lower().startswith(low + "/")
                         or low.startswith(test.lower() + "/")), None)
            if test is not None:
                found.append(f"{name} is where the approved new test {test} goes")
        return found


def shadowing(added: Sequence[str], modules: Sequence[str]) -> list[str]:
    """Each of ``added`` -- files a build added -- that Python would import in place of one
    of ``modules`` (test modules, by path; see the module docstring), whatever the case; as
    ``<path> would be imported in place of the test module <module>``."""
    found = []
    for path in added:
        module = next((module for module in modules if _shadows(path, module)), None)
        if module is not None:
            found.append(f"{path} would be imported in place of the test module {module}")
    return found


#: The suffixes of a file Python imports as a module.
MODULE_SUFFIXES = frozenset({"py", "pyc", "pyd", "so"})


def imported(text: str) -> list[str]:
    """The top-level modules a Python file's ``text`` imports by absolute name (``import
    x.y``, ``from x import y``: ``x``), once each, in order; none when it does not parse."""
    import ast

    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            names.append(node.module.split(".")[0])
    return [name for name in dict.fromkeys(names) if name != "__future__"]


def standing_in(added: Sequence[str], modules: frozenset[str] | set[str],
                roots: set[str]) -> list[str]:
    """Each of ``added`` -- files a build added -- that Python would import in place of one
    of ``modules`` (imported from outside the repository; see the module docstring) from
    one of ``roots`` (folders, ``""`` the repository's root), whatever the case: a module
    file of that name there, or a package's ``__init__``; as ``<path> would be imported in
    place of <module>, which an approved test imports from outside the repository``."""
    wanted = {module.lower(): module for module in modules}
    found = []
    for path in added:
        pure = PurePosixPath(path.lower())
        for root in roots:
            base = PurePosixPath(root.lower()) if root else None
            if base is not None and base not in pure.parents:
                continue
            rest = pure.relative_to(base).parts if base is not None else pure.parts
            file = rest[0] if len(rest) == 1 else rest[1] if len(rest) == 2 else ""
            stem, _, suffix = file.partition(".")
            name = stem if len(rest) == 1 else rest[0] if stem == "__init__" else ""
            if name in wanted and suffix.rsplit(".", 1)[-1] in MODULE_SUFFIXES:
                found.append(f"{path} would be imported in place of {wanted[name]}, which an "
                             "approved test imports from outside the repository")
                break
    return found


def _shadows(path: str, module: str) -> bool:
    """Whether the file ``path`` would be imported in place of the module file ``module``,
    or of a folder above it: beside it, of its name, and not it."""
    have, want = PurePosixPath(path.lower()).parts, PurePosixPath(module.lower()).parts
    last = len(want) - 1
    for depth, part in enumerate(want):
        if len(have) <= depth:
            return False
        name = have[depth]
        if name == part:
            if depth == last:
                return False
            continue
        stem = part.removesuffix(".py") if depth == last else part
        return (name.split(".", 1)[0] == stem
                or (name == "__pycache__" and len(have) > depth + 1
                    and have[depth + 1].startswith(stem + ".")))
    return False


def clean(path: str) -> str:
    """``path`` as the rule compares it: from the repository's root, with no leading
    ``./`` and no trailing ``/``; a ``ValueError`` for one that leaves the repository."""
    text = str(path).strip()
    while text.startswith("./"):
        text = text[2:]
    text = text.rstrip("/")
    pure = PurePosixPath(text)
    if not text or pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"a test path is a path inside the repository, from its root, not "
                         f"{path!r}")
    return str(pure)
