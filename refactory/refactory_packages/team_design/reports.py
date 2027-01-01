"""The report the team's grader asks a test command for, and the tests it counts.

The grader (``grader.py``) reads a candidate's test results from a report the command
writes to a path the op chose for that one grading, never from what the command prints,
which a candidate's own code can print too. A report names every test it ran and how each
ended (``ids``, ``passing``, ``idle``), so the grader can score every candidate on one
fixed set of tests. This module has one job: asking a command for that report (``asked``)
and reading it (``read``).

- ``python -m unittest ...`` (``python``, ``python3`` or ``python3.N``, by name or path,
  with nothing between it and ``-m``) runs as the same interpreter's ``-c`` with the op's
  runner (``UNITTEST``): unittest's own ``main`` on the same arguments, which writes its
  result's counts and how each test it started ended -- passed, failed (a failed
  ``subTest`` fails its test) or skipped or expected to fail (``idle``) -- as JSON to the
  report and exits as ``python -m unittest`` exits. A module it could not load is the one
  test unittest makes of it (``unittest.loader._FailedTest.<module>``), named by the
  module's own name.
- ``pytest ...`` or ``py.test ...`` gets ``--continue-on-collection-errors`` and
  ``--junitxml=<report>`` last, so pytest runs every test it can collect and writes its
  JUnit XML there; ``python -m pytest ...`` runs as the same interpreter's ``-c`` with the
  op's runner (``PYTEST``), pytest's own ``main`` on those arguments. A test case is named
  ``<classname>.<name>``, as the report has it; one with a failure or an error failed, one
  skipped (an expected failure too) is idle; a module pytest could not collect is the case
  with no class name and a collection failure, named by the module.
- Any other command -- another runner, or a shell line with more than one command, a
  redirection or an expansion in it -- runs as it is, with no report (``kind`` empty); the
  grader then counts its output's final summary (``pass_fraction.counted``).

**What the repository cannot replace.** ``python -c`` and ``python -m`` put the working
folder -- the candidate's tree -- first on the import path, where a ``json.py``,
``unittest.py`` or ``pytest.py`` of the candidate's would be imported in place of the
library's. The op's runners take it off the path first, import from the library alone
everything that runs the tests and writes the report (and pytest's JUnit writer and the
XML library it writes with), keep their own references to what writes it, and only then
put the folder back where ``python -m`` has it, so the tests import the project as they
would. What this cannot stop is the code under test changing those objects while it runs
(``grader.py`` says what bounds that).

A report is read up to ``REPORT_BYTES``. One that is missing, larger or unreadable counts
nothing (``None``): the command did not finish its tests.
"""

from __future__ import annotations

import json
import re
import shlex
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

from refactory_packages.team_design.pass_fraction import Counted

#: The largest report read (bytes).
REPORT_BYTES = 20_000_000
#: The op's unittest runner, run as ``python -c UNITTEST <report> <arguments>``: the
#: working folder off the import path until the runner and its report writer are the
#: library's and bound (see the module docstring).
UNITTEST = """\
import sys
sys.path[:] = [entry for entry in sys.path if entry not in ("", ".")]
import json, os, unittest
dumps, write, outcomes = json.dumps, open, {}
rank = {"started": 0, "passed": 1, "idle": 2, "failed": 3}
def said(test, outcome):
    name = getattr(test, "test_case", test).id()
    if name in outcomes and rank[outcome] > rank[outcomes[name]]:
        outcomes[name] = outcome
class Result(unittest.TextTestResult):
    def startTest(self, test):
        outcomes.setdefault(test.id(), "started")
        super().startTest(test)
    def addSuccess(self, test):
        said(test, "passed")
        super().addSuccess(test)
    def addFailure(self, test, err):
        said(test, "failed")
        super().addFailure(test, err)
    def addError(self, test, err):
        said(test, "failed")
        super().addError(test, err)
    def addSkip(self, test, reason):
        said(test, "idle")
        super().addSkip(test, reason)
    def addExpectedFailure(self, test, err):
        said(test, "idle")
        super().addExpectedFailure(test, err)
    def addUnexpectedSuccess(self, test):
        said(test, "failed")
        super().addUnexpectedSuccess(test)
    def addSubTest(self, test, subtest, err):
        if err is not None:
            said(test, "failed")
        super().addSubTest(test, subtest, err)
class Runner(unittest.TextTestRunner):
    resultclass = Result
report = sys.argv.pop(1)
sys.argv[0] = "python -m unittest"
sys.path.insert(0, os.getcwd())
result = unittest.main(module=None, exit=False, testRunner=Runner).result
counts = {"ran": result.testsRun, "failures": len(result.failures),
          "errors": len(result.errors), "skipped": len(result.skipped),
          "expected_failures": len(result.expectedFailures),
          "outcomes": {name: "failed" if outcome == "started" else outcome
                       for name, outcome in outcomes.items()}}
with write(report, "w") as out:
    out.write(dumps(counts))
sys.exit(5 if not result.testsRun else 0 if result.wasSuccessful() else 1)
"""
#: The op's pytest runner, run as ``python -c PYTEST <arguments>``, likewise.
PYTEST = """\
import sys
sys.path[:] = [entry for entry in sys.path if entry not in ("", ".")]
import os, pytest, _pytest.junitxml, xml.etree.ElementTree
sys.path.insert(0, os.getcwd())
sys.exit(pytest.main(sys.argv[1:]))
"""
#: How a report's test can end, the strongest last: a test said to end two ways ended the
#: stronger (a ``subTest`` that failed fails its test).
OUTCOMES = ("passed", "idle", "failed")
#: How unittest names a test module it could not load.
FAILED_LOAD = "unittest.loader._FailedTest."
#: What pytest's JUnit report says of a test module it could not collect.
COLLECTION_FAILURE = "collection failure"
_PYTHON = re.compile(r"(?:.*/)?python(?:3(?:\.\d+)?)?")
_PYTEST = re.compile(r"(?:.*/)?(?:pytest|py\.test)")
#: Characters that make a shell line more than one plain command.
_SHELL = re.compile(r"[;&|<>()`$\n]")


@dataclass(frozen=True)
class Asked:
    """A command as the grader runs it (``command``), the ``kind`` of report it writes
    (``unittest``, ``junit``, or empty for none) and where (``path``)."""

    command: str
    kind: str
    path: Path


def asked(command: str, stem: Path) -> Asked:
    """``command`` asked for its report at ``stem`` plus the kind's suffix (see the
    module docstring)."""
    argv = _plain(command)
    if argv and _PYTHON.fullmatch(argv[0]) and argv[1:3] == ["-m", "unittest"]:
        path = stem.with_suffix(".json")
        return Asked(shlex.join([argv[0], "-c", UNITTEST, str(path), *argv[3:]]), "unittest",
                     path)
    if argv and _PYTEST.fullmatch(argv[0]):
        path = stem.with_suffix(".xml")
        return Asked(shlex.join([*argv, "--continue-on-collection-errors",
                                 f"--junitxml={path}"]), "junit", path)
    if argv and _PYTHON.fullmatch(argv[0]) and argv[1:3] == ["-m", "pytest"]:
        path = stem.with_suffix(".xml")
        return Asked(shlex.join([argv[0], "-c", PYTEST, *argv[3:],
                                 "--continue-on-collection-errors", f"--junitxml={path}"]),
                     "junit", path)
    return Asked(command, "", stem)


def read(found: Asked) -> Counted | None:
    """The tests ``found``'s report counts; ``None`` without one, or when it cannot be
    read."""
    if not found.kind:
        return None
    try:
        if not found.path.is_file() or found.path.stat().st_size > REPORT_BYTES:
            return None
        data = found.path.read_bytes()
        return _unittest(json.loads(data)) if found.kind == "unittest" else _junit(data)
    except (OSError, ValueError, TypeError, ElementTree.ParseError):
        return None


def _plain(command: str) -> list[str]:
    """``command``'s words when it is one plain command; empty otherwise."""
    if _SHELL.search(command):
        return []
    try:
        argv = shlex.split(command)
    except ValueError:
        return []
    return [] if not argv or "=" in argv[0] else argv


def _unittest(data: object) -> Counted:
    if not isinstance(data, dict):
        raise ValueError("a unittest report is an object")
    counts = {key: data.get(key) for key in ("ran", "failures", "errors", "skipped",
                                             "expected_failures")}
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0
               for v in counts.values()):
        raise ValueError("a unittest report counts in whole numbers")
    failed = counts["failures"] + counts["errors"]
    idle = counts["skipped"] + counts["expected_failures"]
    outcomes = data.get("outcomes")
    if not isinstance(outcomes, dict) or not all(
            isinstance(name, str) and outcome in OUTCOMES for name, outcome in outcomes.items()):
        raise ValueError("a unittest report names each test it ran, and how it ended")
    named = {name.removeprefix(FAILED_LOAD): outcome for name, outcome in outcomes.items()}
    return Counted(max(0, counts["ran"] - failed - idle), failed, ("unittest",),
                   frozenset(named),
                   frozenset(name for name, outcome in named.items() if outcome == "passed"),
                   frozenset(name for name, outcome in named.items() if outcome == "idle"),
                   frozenset(name.removeprefix(FAILED_LOAD) for name in outcomes
                             if name.startswith(FAILED_LOAD)))


def _junit(data: bytes) -> Counted:
    root = ElementTree.fromstring(data)
    passed = failed = 0
    for suite in root.iter("testsuite"):
        tests, failures, errors, skipped = (int(suite.get(key, "0") or 0) for key in
                                            ("tests", "failures", "errors", "skipped"))
        failed += failures + errors
        passed += max(0, tests - failures - errors - skipped)
    outcomes: dict[str, str] = {}
    broken: set[str] = set()
    for case in root.iter("testcase"):
        classname, name = case.get("classname") or "", case.get("name") or ""
        test = f"{classname}.{name}" if classname else name
        error = case.find("error")
        outcome = ("failed" if error is not None or case.find("failure") is not None else
                   "idle" if case.find("skipped") is not None else "passed")
        earlier = outcomes.get(test, outcome)
        outcomes[test] = max(outcome, earlier, key=OUTCOMES.index)
        if not classname and error is not None and error.get("message") == COLLECTION_FAILURE:
            broken.add(name)
    return Counted(passed, failed, ("pytest",), frozenset(outcomes),
                   frozenset(test for test, outcome in outcomes.items() if outcome == "passed"),
                   frozenset(test for test, outcome in outcomes.items() if outcome == "idle"),
                   frozenset(broken))
