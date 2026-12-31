"""The report the team's grader asks a test command for, and the tests it counts.

The grader (``grader.py``) reads a candidate's test results from a report the command
writes to a path the op chose for that one grading, never from what the command prints,
which a candidate's own code can print too. The runner writes the report in the process
that runs the code under test, so that code could still rewrite it: a report is the
runner's count, not proof against the code it counts (``grader.py`` says what bounds that).
This module has one job: asking a command for that report (``asked``) and reading it
(``read``).

- ``python -m unittest ...`` (``python``, ``python3`` or ``python3.N``, by name or path,
  with nothing between it and ``-m``) runs as the same interpreter's ``-c`` with the op's
  runner (``UNITTEST``): unittest's own ``main`` on the same arguments, which writes its
  result's counts as JSON to the report and exits as ``python -m unittest`` exits.
- ``pytest ...``, ``py.test ...`` or ``python -m pytest ...`` gets ``--junitxml=<report>``
  last, so pytest writes its JUnit XML there.
- Any other command -- another runner, or a shell line with more than one command, a
  redirection or an expansion in it -- runs as it is, with no report (``kind`` empty); the
  grader then counts its output's final summary (``pass_fraction.counted``).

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
#: The op's unittest runner, run as ``python -c UNITTEST <report> <arguments>``.
UNITTEST = """\
import json, sys, unittest
report = sys.argv.pop(1)
sys.argv[0] = "python -m unittest"
result = unittest.main(module=None, exit=False).result
with open(report, "w") as out:
    json.dump({"ran": result.testsRun, "failures": len(result.failures),
               "errors": len(result.errors), "skipped": len(result.skipped),
               "expected_failures": len(result.expectedFailures)}, out)
sys.exit(5 if not result.testsRun else 0 if result.wasSuccessful() else 1)
"""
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
    if argv and (_PYTEST.fullmatch(argv[0])
                 or (_PYTHON.fullmatch(argv[0]) and argv[1:3] == ["-m", "pytest"])):
        path = stem.with_suffix(".xml")
        return Asked(f"{command.strip()} {shlex.quote(f'--junitxml={path}')}", "junit", path)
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
    return Counted(max(0, counts["ran"] - failed - idle), failed, ("unittest",))


def _junit(data: bytes) -> Counted:
    root = ElementTree.fromstring(data)
    passed = failed = 0
    for suite in root.iter("testsuite"):
        tests, failures, errors, skipped = (int(suite.get(key, "0") or 0) for key in
                                            ("tests", "failures", "errors", "skipped"))
        failed += failures + errors
        passed += max(0, tests - failures - errors - skipped)
    return Counted(passed, failed, ("pytest",))
