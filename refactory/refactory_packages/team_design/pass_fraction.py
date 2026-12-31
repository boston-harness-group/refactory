"""A test command's score: the fraction of the seed's tests that passed.

The team's grader (``grader.py``) runs a design run's test command on each candidate and
scores it here, from the tests counted -- the command's report (``reports.py``), or for a
command that writes none the final summary its output ends with -- and its exit status.
This module has one job: that rule.

**The final summary** (``counted``), for a command with no report, is the last of these
the output holds, alone (so a summary printed earlier, by anything, counts nothing):

- pytest's last line (``3 failed, 5 passed, 1 error in 0.42s``): passed, and failed plus
  errors (skipped, xfailed, xpassed and deselected count as neither; ``no tests ran``
  counts none);
- unittest's ``Ran N tests`` and its ``OK`` or ``FAILED (failures=a, errors=b,
  skipped=c, ...)``: failures and errors failed, the rest but skipped and expected
  failures passed;
- vitest's ``Tests  2 failed | 5 passed (7)``, jest's ``Tests: 1 failed, 3 passed, 4
  total``, node's test runner's ``# pass 5`` / ``# fail 1`` (TAP, or ``ℹ`` in its spec
  reporter), and cargo's ``test result: ... 3 passed; 1 failed;``.

**The score** (``score``) is passed over passed plus failed, and never over fewer tests
than the seed's (``floor``: a seed's test the candidate's run did not count -- skipped, or
never collected -- counts as failed). A command that exits non-zero though every counted
test passed (a coverage floor, a second suite that crashed before its summary) counts one
more failure, so it never scores 1. A command asked for a report that wrote none did not
finish its tests: 0.0. With no test counted otherwise, a candidate's score is 0.0 when the
seed's run counted tests, and for the seed the exit status decides: 0 scores 1.0, anything
else 0.0. A command that ran over its time scores 0.0. So a score is in [0, 1], and 1.0
means the command passed.

Check failures themselves -- which tests failed, and why -- are ``check_digest``'s, which
reads the command's output for the build's train records.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from refactory_dsh.base_check import strip_ansi

_PYTEST = re.compile(r"^=*\s*((?:\d+ [a-z]+(?:, )?)+|no tests ran) in [\d.]+s\b.*$",
                     re.MULTILINE)
_UNITTEST_RAN = re.compile(r"^Ran (\d+) tests? in ", re.MULTILINE)
_UNITTEST_END = re.compile(r"^(OK|FAILED)(?: \(([^)]*)\))?\s*$", re.MULTILINE)
_VITEST = re.compile(r"^\s*Tests\s+((?:\d+ [a-z]+(?: \| )?)+)\s*\(\d+\)\s*$", re.MULTILINE)
_JEST = re.compile(r"^Tests:\s+((?:\d+ [a-z]+, )+)\d+ total\s*$", re.MULTILINE)
_NODE = re.compile(r"^(?:#|ℹ) (pass|fail) (\d+)\s*$", re.MULTILINE)
_CARGO = re.compile(r"^test result: \w+\. (\d+) passed; (\d+) failed;", re.MULTILINE)
_COUNT = re.compile(r"(\d+) ([a-z]+)")


@dataclass(frozen=True)
class Counted:
    """The tests a command's output counts: ``passed`` and ``failed``, and the ``runners``
    whose summaries said so."""

    passed: int
    failed: int
    runners: tuple[str, ...]


def counted(output: str) -> Counted | None:
    """The final test summary in ``output`` (see the module docstring); ``None`` when it
    holds none."""
    text = strip_ansi(output)
    found: list[tuple[int, Counted]] = []
    for match in _PYTEST.finditer(text):
        words = _words(match.group(1))
        found.append((match.end(), Counted(
            words.get("passed", 0),
            words.get("failed", 0) + words.get("error", 0) + words.get("errors", 0),
            ("pytest",))))
    ends = list(_UNITTEST_END.finditer(text))
    for ran in _UNITTEST_RAN.finditer(text):
        end = next((m for m in ends if m.start() > ran.start()), None)
        if end is None:
            continue
        said = {key.strip(): int(value) for key, _, value in
                (part.partition("=") for part in (end.group(2) or "").split(","))
                if value.strip().isdigit()}
        bad = said.get("failures", 0) + said.get("errors", 0)
        idle = said.get("skipped", 0) + said.get("expected failures", 0)
        found.append((end.end(), Counted(max(0, int(ran.group(1)) - bad - idle), bad,
                                         ("unittest",))))
    for pattern, runner in ((_VITEST, "vitest"), (_JEST, "jest")):
        for match in pattern.finditer(text):
            words = _words(match.group(1))
            found.append((match.end(), Counted(words.get("passed", 0),
                                               words.get("failed", 0), (runner,))))
    node = {match.group(1): (match.end(), int(match.group(2)))
            for match in _NODE.finditer(text)}
    if node:
        found.append((max(at for at, _ in node.values()),
                      Counted(node.get("pass", (0, 0))[1], node.get("fail", (0, 0))[1],
                              ("node",))))
    for match in _CARGO.finditer(text):
        found.append((match.end(), Counted(int(match.group(1)), int(match.group(2)),
                                           ("cargo",))))
    return max(found, key=lambda pair: pair[0])[1] if found else None


def score(found: Counted | None, exit_code: int | None, *, timed_out: bool = False,
          floor: int = 0, reported: bool = False) -> tuple[float, str]:
    """The score of a run that counted ``found`` and exited ``exit_code``, never over
    fewer than ``floor`` tests (the seed's; 0 for the seed itself), by the rule (see the
    module docstring), and how it was found, in a phrase. ``reported``: the command was
    asked for a report, so ``found`` is its report's."""
    if timed_out or exit_code is None:
        return 0.0, "the command ran over its time"
    if found is None and reported:
        return 0.0, f"the command wrote no test report; it exited {exit_code}"
    if found is not None and found.passed + found.failed > 0:
        failed = found.failed + (1 if exit_code != 0 and found.failed == 0 else 0)
        how = f"{', '.join(found.runners)}: {found.passed} passed, {found.failed} failed"
        if failed != found.failed:
            how += f", and the command exited {exit_code}"
        missing = max(0, floor - found.passed - found.failed)
        if missing:
            how += f", and {missing} of the seed's tests not counted"
        return found.passed / (found.passed + failed + missing), how
    if floor:
        return 0.0, f"no test counted (the seed's run counted {floor}); the command exited {exit_code}"
    return (1.0 if exit_code == 0 else 0.0), f"no test counted; the command exited {exit_code}"


def _words(summary: str) -> dict[str, int]:
    """``3 failed, 5 passed`` (or ``2 failed | 5 passed``) as counts by word."""
    counts: dict[str, int] = {}
    for number, word in _COUNT.findall(summary):
        counts[word] = counts.get(word, 0) + int(number)
    return counts
