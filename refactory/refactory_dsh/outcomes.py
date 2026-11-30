"""Telling a test or script that failed from one that crashed, for built packages (C41).

A tool a create run builds often decides something from whether tests or a script fail:
a reproducer "catches" a bug when its test fails, a checker "passes" a fix when the
suite passes. Builders wrote that verdict themselves from pytest's exit code or output,
and got it wrong the same way each time: a test that crashed (a ``NameError`` on fixed
code, an import that failed, no tests at all) exits 1 just as one that failed its
assertion, so a crash was counted as a caught defect (c1_m4, d2_m3, d1_m5).

Built packages import these instead::

    from refactory_dsh.outcomes import run_tests
    outcome = run_tests(["tests/test_repro.py"], cwd=repo)
    caught = outcome.failed_for_the_right_reason  # an assertion failed, nothing crashed

- `run_tests` runs pytest with a JUnit XML report it owns and sorts every test into
  ``passed``, ``failed`` (an ``AssertionError`` or ``pytest.fail``: failed for the right
  reason), ``crashed`` (any other exception in the test, a collection, import, syntax or
  fixture error, no tests collected, pytest's own exit 2-5, a missing or unreadable
  report, a run stopped for inactivity), ``skipped`` or ``xfailed``.
- `run_script` runs a command and says whether a non-zero exit came with an uncaught
  Python traceback (``crashed``), so "exit 1 from a crash" is told from "exit 1 on purpose".

Neither raises when what it runs crashes. Both stop what they run as the platform stops
a command (`sandbox.run_command`): after ``inactivity_s`` seconds with no output
(`sandbox.DEFAULT_TIMEOUT_S` unless given), at the platform's backstop
(`sandbox.COMMAND_BACKSTOP_S`), or past its output limit; there is no other wall-clock
limit. While what they run writes output, a watched run around them sees work
(`activity.mark`).
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

#: What a test can end as.
PASSED, FAILED, CRASHED, SKIPPED, XFAILED = "passed", "failed", "crashed", "skipped", "xfailed"
#: The exceptions that are a test failing for the right reason: its own assertion, or
#: ``pytest.fail``. A subclass of either is not recognised by name and counts as a crash.
RIGHT_REASON = frozenset({"AssertionError", "Failed"})
#: How much of each output stream an outcome keeps (its end).
TAIL_BYTES = 64 * 1024
#: pytest's own exit codes beyond pass (0) and test failures (1).
PYTEST_EXITS = {2: "pytest was interrupted (a collection error, or stopped)",
                3: "pytest hit an internal error", 4: "pytest was called wrongly",
                5: "pytest collected no tests"}


@dataclass
class _Ran:
    returncode: int | None
    stdout: str
    stderr: str
    stopped: str  # "", or what stopped it: inactivity, backstop, output_limit
    elapsed_s: float


@dataclass
class TestCase:
    """One test's result: ``outcome`` is one of passed, failed, crashed, skipped, xfailed;
    ``error_type`` and ``message`` say what ended a test that did not pass."""

    __test__ = False  # not a pytest test class

    name: str
    outcome: str
    error_type: str = ""
    message: str = ""


@dataclass
class TestOutcome:
    """What a pytest run found (`run_tests`)."""

    __test__ = False

    tests: list[TestCase] = field(default_factory=list)
    #: Crashes that belong to no test: pytest's exit 2-5, a missing report, a stop.
    run_crashes: list[dict[str, str]] = field(default_factory=list)
    returncode: int | None = None
    stopped: str = ""
    tail: str = ""

    def _of(self, outcome: str) -> list[TestCase]:
        return [test for test in self.tests if test.outcome == outcome]

    @property
    def passed(self) -> list[TestCase]:
        return self._of(PASSED)

    @property
    def failed(self) -> list[TestCase]:
        """Tests that failed for the right reason: an assertion, or ``pytest.fail``."""
        return self._of(FAILED)

    @property
    def crashed(self) -> list[dict[str, str]]:
        """Every crash, a test's or the run's: ``{"test", "type", "message"}``."""
        return ([{"test": t.name, "type": t.error_type, "message": t.message}
                 for t in self._of(CRASHED)] + list(self.run_crashes))

    @property
    def failed_for_the_right_reason(self) -> bool:
        """At least one test failed its assertion, and nothing crashed."""
        return bool(self.failed) and not self.crashed

    @property
    def all_passed(self) -> bool:
        """At least one test passed, none failed, nothing crashed."""
        return bool(self.passed) and not self.failed and not self.crashed

    @property
    def summary(self) -> str:
        """The run in plain words."""
        counts = ", ".join(f"{len(self._of(kind))} {kind}"
                           for kind in (PASSED, FAILED, CRASHED, SKIPPED, XFAILED)
                           if self._of(kind))
        verdict = ("every test passed" if self.all_passed else
                   "failed for the right reason (an assertion), nothing crashed"
                   if self.failed_for_the_right_reason else
                   "crashed: " + "; ".join(f"{c['test'] or 'the run'}: {c['type']}: "
                                           f"{c['message']}".rstrip(": ")
                                           for c in self.crashed[:3])
                   if self.crashed else "no test passed or failed")
        return f"{counts or 'no tests'}; {verdict}"


@dataclass
class ScriptOutcome:
    """What a script run found (`run_script`)."""

    returncode: int | None
    stdout: str
    stderr: str
    #: An uncaught Python exception ended it (a traceback on stderr), or it was stopped.
    crashed: bool
    error_type: str = ""
    message: str = ""
    stopped: str = ""

    @property
    def failed_on_purpose(self) -> bool:
        """It exited non-zero, and not from a crash."""
        return self.returncode not in (0, None) and not self.crashed

    @property
    def summary(self) -> str:
        if self.stopped:
            return f"stopped ({self.stopped}) before it ended"
        if self.crashed:
            return f"crashed (exit {self.returncode}): {self.error_type}: {self.message}"
        return f"exited {self.returncode}" + (" on purpose" if self.failed_on_purpose else "")


def run_tests(args: Sequence[str], cwd: str | os.PathLike[str], env: dict[str, str] | None = None,
              *, python: str | None = None, inactivity_s: int | None = None) -> TestOutcome:
    """Run ``python -m pytest <args>`` in ``cwd`` and classify every test (module docstring).

    ``python`` is the interpreter that has pytest (this one unless given); ``env`` is added
    to this process's environment. Never raises on what the tests do."""
    report_dir = Path(tempfile.mkdtemp(prefix="refactory-outcomes-"))
    report = report_dir / "report.xml"
    try:
        ran = _run([python or sys.executable, "-m", "pytest", *args, f"--junitxml={report}"],
                   cwd, env, inactivity_s)
        outcome = TestOutcome(returncode=ran.returncode, stopped=ran.stopped,
                              tail=_tail(ran.stdout + ran.stderr))
        outcome.tests = _read_report(report)
        if ran.stopped:
            outcome.run_crashes.append({"test": "", "type": "Stopped",
                                        "message": f"stopped for {ran.stopped} before it ended"})
        elif ran.returncode in PYTEST_EXITS:
            outcome.run_crashes.append({"test": "", "type": f"PytestExit{ran.returncode}",
                                        "message": PYTEST_EXITS[ran.returncode]})
        elif ran.returncode not in (0, 1):
            outcome.run_crashes.append({"test": "", "type": f"Exit{ran.returncode}",
                                        "message": "pytest ended abnormally"})
        if not report.is_file() and not ran.stopped:
            outcome.run_crashes.append({"test": "", "type": "NoReport",
                                        "message": "pytest wrote no report: "
                                                   + _last_line(ran.stderr or ran.stdout)})
        elif report.is_file() and outcome.tests is None:
            outcome.run_crashes.append({"test": "", "type": "BadReport",
                                        "message": "pytest's report could not be read"})
        outcome.tests = outcome.tests or []
        if ran.returncode == 1 and not outcome.tests and not outcome.run_crashes:
            outcome.run_crashes.append({"test": "", "type": "Exit1",
                                        "message": "pytest exited 1 with no test in its report"})
        return outcome
    finally:
        shutil.rmtree(report_dir, ignore_errors=True)


def run_script(cmd: str | Sequence[str], cwd: str | os.PathLike[str],
               env: dict[str, str] | None = None, *,
               inactivity_s: int | None = None) -> ScriptOutcome:
    """Run ``cmd`` (a shell string, or an argument list) in ``cwd`` and say how it ended.
    Never raises on what it does."""
    ran = _run(cmd, cwd, env, inactivity_s)
    error_type, message = _traceback(ran.stderr)
    if ran.returncode is None and not ran.stopped:
        # It never started: `_run` says why on stderr.
        error_type, _, message = ran.stderr.partition(": ")
    return ScriptOutcome(returncode=ran.returncode, stdout=_tail(ran.stdout),
                         stderr=_tail(ran.stderr),
                         crashed=bool(ran.stopped) or ran.returncode is None
                         or (ran.returncode != 0 and bool(error_type)),
                         error_type=error_type, message=message, stopped=ran.stopped)


# ── reading pytest's report ───────────────────────────────────────────────────────────


def _read_report(report: Path) -> list[TestCase] | None:
    """Every test in a JUnit XML report, classified; None when it cannot be read, [] when
    there is none."""
    if not report.is_file():
        return []
    try:
        root = ET.parse(report).getroot()
    except (ET.ParseError, OSError):
        return None
    tests = []
    for case in root.iter("testcase"):
        name = "::".join(part for part in (case.get("classname"), case.get("name")) if part)
        tests.append(_classify(name, list(case)))
    return tests


def _classify(name: str, children: list[ET.Element]) -> TestCase:
    for child in children:
        message = (child.get("message") or "").strip()
        if child.tag == "error":
            # A fixture's setup or teardown, or collection: never the test's assertion.
            return TestCase(name, CRASHED, _error_type(message, child.text) or "Error",
                            _first_line(message))
        if child.tag == "failure":
            kind = _error_type(message, child.text)
            if kind in RIGHT_REASON:
                return TestCase(name, FAILED, kind, _first_line(message))
            return TestCase(name, CRASHED, kind or "Unknown", _first_line(message))
        if child.tag == "skipped":
            xfail = child.get("type") == "pytest.xfail"
            return TestCase(name, XFAILED if xfail else SKIPPED, "", _first_line(message))
    return TestCase(name, PASSED)


def _error_type(message: str, text: str | None) -> str:
    """The exception that ended a test, by name: from the report's message (``assert …``
    is pytest's rewritten assertion), else from its traceback's last line."""
    if re.match(r"assert\b", message):
        return "AssertionError"
    found = re.match(r"(?:failed on \w+ with \")?([A-Za-z_][\w.]*)(?::|\"|$)", message)
    if found and found.group(1) not in ("collection", "failed"):
        return found.group(1).rsplit(".", 1)[-1]
    for line in reversed((text or "").strip().splitlines()):
        tail = re.search(r":\d+: ([A-Za-z_][\w.]*)$", line.strip())
        if tail:
            return tail.group(1).rsplit(".", 1)[-1]
        typed = re.match(r"E\s+([A-Za-z_][\w.]*)(?::|$)", line.strip())
        if typed:
            return typed.group(1).rsplit(".", 1)[-1]
    return ""


def _traceback(stderr: str) -> tuple[str, str]:
    """The type and message of the last uncaught Python exception on ``stderr``, or ``("",
    "")``. ``sys.exit("message")`` prints no traceback, so it is never one."""
    if "Traceback (most recent call last):" not in stderr:
        return "", ""
    after = stderr.rsplit("Traceback (most recent call last):", 1)[1]
    for line in after.splitlines():
        found = re.match(r"([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning)?)(?::\s*(.*))?$",
                         line)
        if found and not line.startswith((" ", "\t")):
            return found.group(1).rsplit(".", 1)[-1], (found.group(2) or "").strip()
    return "", ""


def _first_line(text: str) -> str:
    return text.strip().splitlines()[0] if text.strip() else ""


def _last_line(text: str) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1].strip() if lines else "(no output)"


def _tail(text: str) -> str:
    return text[-TAIL_BYTES:]


# ── running, as the platform runs a command ──────────────────────────────────────────


def _run(cmd: str | Sequence[str], cwd: str | os.PathLike[str], env: dict[str, str] | None,
         inactivity_s: int | None) -> _Ran:
    """Run ``cmd``, stopping it after ``inactivity_s`` seconds of no output, at the
    platform's backstop, or past its output limit (`sandbox.run_command`'s rules)."""
    from refactory_dsh import activity, sandbox

    limit = float(inactivity_s or sandbox.DEFAULT_TIMEOUT_S)
    child_env = {**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})}
    shell = isinstance(cmd, str)
    started = time.monotonic()
    try:
        proc = subprocess.Popen(cmd, shell=shell, cwd=str(cwd), env=child_env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, start_new_session=True)
    except OSError as exc:
        return _Ran(None, "", f"{type(exc).__name__}: {exc}", "", 0.0)
    chunks: dict[str, list[bytes]] = {"out": [], "err": []}
    state = {"last": time.monotonic(), "bytes": 0}

    def drain(stream: Any, key: str) -> None:
        for chunk in iter(lambda: stream.read1(65536), b""):
            chunks[key].append(chunk)
            state["last"] = time.monotonic()
            state["bytes"] += len(chunk)
            activity.mark()

    readers = [threading.Thread(target=drain, args=(proc.stdout, "out"), daemon=True),
               threading.Thread(target=drain, args=(proc.stderr, "err"), daemon=True)]
    for reader in readers:
        reader.start()
    stopped = ""
    while proc.poll() is None:
        now = time.monotonic()
        if now - state["last"] > limit:
            stopped = "inactivity"
        elif now - started > sandbox.COMMAND_BACKSTOP_S:
            stopped = "backstop"
        elif state["bytes"] > sandbox.OUTPUT_LIMIT_BYTES:
            stopped = "output_limit"
        if stopped:
            _stop(proc)
            break
        time.sleep(min(0.2, limit / 10))
    for reader in readers:
        reader.join(timeout=sandbox.EXIT_GRACE_S)
    if any(reader.is_alive() for reader in readers):
        _stop(proc)  # what it left in the background still holds its output
    return _Ran(proc.returncode, _decode(chunks["out"]), _decode(chunks["err"]), stopped,
                round(time.monotonic() - started, 3))


def _stop(proc: subprocess.Popen[bytes]) -> None:
    """Stop the command and everything it started (its own session)."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=2)
            return
        except subprocess.TimeoutExpired:
            continue


def _decode(chunks: list[bytes]) -> str:
    data = b"".join(chunks)
    return data[-(4 * TAIL_BYTES):].decode("utf-8", errors="replace")
