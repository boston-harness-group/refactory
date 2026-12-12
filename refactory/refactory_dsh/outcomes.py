"""Telling a test or script that failed from one that crashed, for built packages (C41).

A tool a create run builds often decides something from whether tests or a script fail:
a reproducer "catches" a bug when its new test fails, a checker "passes" a fix when the
suite passes. Builders wrote that verdict themselves from pytest's exit code or output,
and got it wrong the same way each time: a test that crashed (a ``NameError`` on fixed
code, an import that failed) exits 1 just as one that failed its assertion, so a crash
was counted as a caught defect (c1_m4, d2_m3, d1_m5).

Built packages import these instead::

    from refactory_dsh.outcomes import run_tests
    outcome = run_tests(["tests"], cwd=repo, python=target_python,
                        judge=["tests/test_repro.py::test_bug"])
    caught = outcome.failed_for_the_right_reason  # its assertion failed, nothing crashed

- `run_tests` runs pytest with a JUnit XML report it owns and sorts every test, by its
  pytest node id, into ``passed``, ``failed`` (an ``AssertionError``, ``pytest.fail``, or
  a strict ``xfail`` that passed: failed for the right reason), ``crashed`` (any other
  exception in the test, a fixture error, a collection, import or syntax error),
  ``skipped`` or ``xfailed``. ``judge`` names the tests the verdict is about (node ids, or
  files and folders holding them): the others are reported but do not count, and a
  judged one that was not collected is a crash. The run itself is a crash when pytest
  exits 2 to 5 (no tests collected is 5), exits 1 with no test in its report, ends by a
  signal, writes no report (pytest missing) or an unreadable one, or is stopped. A
  collection error in another file does not stop the run (``--continue-on-collection-
  errors``): it is reported, and counts only when judged.
- `run_script` runs a command and says whether it crashed rather than exiting on
  purpose: an uncaught Python exception (a traceback, an exception group, a
  ``SyntaxError``), Python unable to start it ("can't open file", "No module named"), a
  command that could not run (exit 126 or 127, or not started), or a signal (a negative
  exit). A signal is never "on purpose".

**A target in another language (Java).** The verdicts are not Python's alone. `read_report`
reads a Maven Surefire or Gradle JUnit XML report as it reads pytest's: such a report
names the exception's class (``type``), and a test ended by one of `_JAVA_RIGHT_REASON`
(JUnit's and the JVM's assertion errors) ``failed``; one ended by any other exception
``crashed``. `run_script` knows a JVM's uncaught exception (``Exception in thread "main"
…``) as a crash, unless it is one of those assertion errors, and a JVM that could not
start the program ("Could not find or load main class"). A build tool that exits 1
(``mvn test``) says nothing by its exit code: read its reports, and count a missing one
(the code did not compile) as a crash.

`python` is the interpreter that runs pytest: the target's own (its virtual
environment), so its dependencies are there, or ``sys.executable`` for the package's
own environment, the default.

**Import-vs-detection (d2_m9, d2_m11).** When a check script imports from the target
repository, it must run with the same interpreter, ``cwd`` and ``sys.path`` the
target's own tests use. Otherwise a ``ModuleNotFoundError`` is a crash about *setup*,
not a detection about the code, and ``outcomes`` correctly counts it as a crash — but
the builder may read the import-error traceback as a "caught defect". The fix is always
the same: ``cwd=<repo root>``, ``python=<repo's venv interpreter>`` (or the one that
has the target's dependencies installed); never ``sys.executable`` when the target's
dependencies live elsewhere, never a bare ``python`` that resolves to a different
environment. ``run_tests`` and ``run_script`` pass ``cwd`` through to ``subprocess``,
so the check script's ``import <target>`` finds the package only when ``cwd`` is the
repo root (or the target is installed, editably or not, in the ``python`` environment).

Neither function raises when what it runs crashes. Both
stop what they run as the platform stops a command (`sandbox.run_command`): after
``inactivity_s`` seconds with no output (`sandbox.DEFAULT_TIMEOUT_S` unless given), at
the platform's backstop (`sandbox.COMMAND_BACKSTOP_S`), or past its output limit, with
no other wall-clock limit; it is asked to stop (SIGTERM) and then killed (SIGKILL),
everything it started with it, as is anything it left running in the background that
still holds its output after it exits. Each output stream keeps its last ``TAIL_BYTES``.
While it writes output, a watched run around it sees work (`activity.mark`).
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
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

#: What a test can end as.
PASSED, FAILED, CRASHED, SKIPPED, XFAILED = "passed", "failed", "crashed", "skipped", "xfailed"
#: The exceptions that are a test failing for the right reason: its own assertion, or
#: ``pytest.fail``. A subclass of either is not recognised by name and counts as a crash.
RIGHT_REASON = frozenset({"AssertionError", "Failed"})
#: The same for a JVM test or program, by the full class name its report or its stack
#: trace gives: the JVM's own assertion error and JUnit's (JUnit 5's through opentest4j,
#: JUnit 3 and 4's own, and their comparison and grouped failures, which are those
#: assertion errors' subclasses). Any other class, an unknown subclass too, is a crash.
_JAVA_RIGHT_REASON = frozenset({
    "java.lang.AssertionError", "org.opentest4j.AssertionFailedError",
    "junit.framework.AssertionFailedError", "org.opentest4j.MultipleFailuresError",
    "org.junit.ComparisonFailure", "junit.framework.ComparisonFailure"})
#: How much of each output stream an outcome keeps (its end).
TAIL_BYTES = 64 * 1024
#: pytest's own exit codes beyond pass (0) and test failures (1).
PYTEST_EXITS = {2: "pytest was interrupted", 3: "pytest hit an internal error",
                4: "pytest was called wrongly", 5: "pytest collected no tests"}
#: Exit codes a shell gives a command it could not run (not executable, not found).
CANNOT_RUN = {126: "the command is not executable", 127: "the command was not found"}
#: Python failing to start a script or module, as the interpreter says it on stderr's
#: first line, before any output of the program's own (which never ran): ``python: can't
#: open file '…': [Errno 2] …``, ``python: No module named …``.
_PYTHON_START = re.compile(
    r"(?:\S*/)?python[\w.]*: (?:can't open file '.*': \[Errno \d+\]|No module named \S+"
    r"|Error while finding module specification for )")
#: A Python syntax error in the script itself is printed without a "Traceback" line, as
#: the whole of stderr: ``File "…", line N``, the code, a caret, then the error.
_SYNTAX_START = re.compile(r'\s*File ".*", line \d+')
_SYNTAX = re.compile(r"^((?:Syntax|Indentation|Tab)Error): ?(.*)$", re.M)
_TRACEBACK = "Traceback (most recent call last):"
#: A JVM ending on an exception nothing caught, as its default handler prints it on
#: stderr: ``Exception in thread "main" java.lang.IllegalStateException: message``, then
#: the stack. Only the main thread's: another thread's does not end the program.
_JAVA_UNCAUGHT = re.compile(
    r'^Exception in thread "main" ([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)(?:: (.*))?$', re.M)
#: A JVM that could not start the program, as its launcher says it first on stderr.
_JAVA_START = re.compile(
    r"Error: (?:Could not find or load main class |Unable to access jarfile "
    r"|Invalid or corrupt jarfile |Main method not found in class "
    r"|LinkageError occurred while loading main class )")
#: A JVM that could not start at all (no memory for it under a limit): its first line.
_JAVA_VM_START = "Error occurred during initialization of VM"
#: What a JVM prints on stderr before anything else when its options come from the
#: environment (a confined run sets ``JAVA_TOOL_OPTIONS``, `run_confine`).
_JAVA_NOTICE = re.compile(r"Picked up _?JAVA_\w*OPTIONS: ")


@dataclass
class _Ran:
    returncode: int | None
    stdout: str
    stderr: str
    stopped: str  # "", or what stopped it: inactivity, backstop, output_limit
    elapsed_s: float
    start_error: str = ""


@dataclass
class TestCase:
    """One test's result, by its pytest node id: ``outcome`` is one of passed, failed,
    crashed, skipped, xfailed; ``error_type`` and ``message`` say what ended a test that
    did not pass; ``judged`` is whether the verdict counts it."""

    __test__ = False  # not a pytest test class

    nodeid: str
    outcome: str
    error_type: str = ""
    message: str = ""
    judged: bool = True
    #: The report's traceback for a test that did not pass (its frames say where it broke).
    details: str = ""


@dataclass
class TestOutcome:
    """What a pytest run found (`run_tests`). Every verdict counts only the judged tests."""

    __test__ = False

    tests: list[TestCase] = field(default_factory=list)
    #: Crashes that belong to no test: pytest's exit 2-5, a missing report, a stop, a
    #: judged test that was not collected.
    run_crashes: list[dict[str, str]] = field(default_factory=list)
    returncode: int | None = None
    stopped: str = ""
    tail: str = ""
    #: How it was run, so the package check can run it again (C56): kind, args, cwd, ...
    invocation: dict[str, Any] = field(default_factory=dict)

    def _of(self, outcome: str, *, judged: bool = True) -> list[TestCase]:
        return [test for test in self.tests if test.outcome == outcome and test.judged == judged]

    @property
    def passed(self) -> list[TestCase]:
        return self._of(PASSED)

    @property
    def failed(self) -> list[TestCase]:
        """Judged tests that failed for the right reason."""
        return self._of(FAILED)

    @property
    def crashed(self) -> list[dict[str, str]]:
        """Every crash that counts, a judged test's or the run's: ``{"test", "type",
        "message"}``."""
        return ([{"test": t.nodeid, "type": t.error_type, "message": t.message}
                 for t in self._of(CRASHED)] + list(self.run_crashes))

    @property
    def not_judged(self) -> list[TestCase]:
        """The tests that ran but do not count, whatever they did."""
        return [test for test in self.tests if not test.judged]

    @property
    def failed_for_the_right_reason(self) -> bool:
        """At least one judged test failed its assertion, and nothing that counts crashed."""
        return bool(self.failed) and not self.crashed

    @property
    def all_passed(self) -> bool:
        """At least one judged test passed, none failed, nothing that counts crashed."""
        return bool(self.passed) and not self.failed and not self.crashed

    @property
    def summary(self) -> str:
        """The run in plain words."""
        counts = ", ".join(f"{len(self._of(kind))} {kind}"
                           for kind in (PASSED, FAILED, CRASHED, SKIPPED, XFAILED)
                           if self._of(kind))
        if self.all_passed:
            verdict = "every judged test passed"
        elif self.failed_for_the_right_reason:
            verdict = "failed for the right reason (an assertion), nothing crashed"
        elif self.crashed:
            verdict = "crashed: " + "; ".join(
                f"{c['test'] or 'the run'}: {c['type']}" + (f": {c['message']}" if c["message"]
                                                           else "")
                for c in self.crashed[:3])
        else:
            verdict = "no judged test passed or failed"
        other = (f"; {len(self.not_judged)} other test(s) not judged" if self.not_judged
                 else "")
        return f"{counts or 'no tests'}; {verdict}{other}"


class Unreachable(RuntimeError):
    """A step that declares a secret could not reach the service (network off).

    Raised by an op under dummy secrets when the external call fails because
    the network is unavailable.  The platform treats this as "not reachable,
    expected" rather than a failure, so create's self-check accepts it.
    """

    def __init__(self, name: str, message: str = "") -> None:
        self.secret_name = name
        super().__init__(message or f"{name}: service not reachable (network off)")


@dataclass
class ScriptOutcome:
    """What a script run found (`run_script`)."""

    returncode: int | None
    stdout: str
    stderr: str
    #: It ended without exiting on its own terms: an uncaught Python exception, Python
    #: unable to start it, a JVM's uncaught exception that is not an assertion error
    #: (`_JAVA_RIGHT_REASON`), a JVM unable to start it, a command that could not run, a
    #: signal, or a stop.
    crashed: bool
    error_type: str = ""
    message: str = ""
    stopped: str = ""
    #: How it was run, so the package check can run it again (C56).
    invocation: dict[str, Any] = field(default_factory=dict)

    @property
    def failed_on_purpose(self) -> bool:
        """It exited non-zero by itself, not from a crash."""
        return self.returncode not in (0, None) and not self.crashed

    @property
    def summary(self) -> str:
        if self.stopped:
            return f"stopped ({self.stopped}) before it ended"
        if self.crashed:
            return f"crashed (exit {self.returncode}): {self.error_type}: {self.message}"
        return f"exited {self.returncode}" + (" on purpose" if self.failed_on_purpose else "")


def _strip_pytest_prefix(args: Sequence[str]) -> list[str]:
    """Strip a pytest invocation prefix from *args* wherever it appears.

    Recognised forms (may be preceded by flags such as ``-q``):

    * ``python[X] -m pytest …`` — a three-token triple
    * ``pytest …`` or ``py.test …`` — a bare command token

    ``run_tests`` already prepends ``python -m pytest``, so passing the person's
    full test command (e.g. ``[*QUIET, *shlex.split("python -m pytest tests/ -v")]``)
    would double-wrap it. This function removes exactly the first matching prefix."""
    cleaned = [str(a) for a in args]
    for i, tok in enumerate(cleaned):
        base = os.path.basename(tok)
        if (re.match(r"python[\w.]*$", base)
                and i + 2 < len(cleaned)
                and cleaned[i + 1] == "-m"
                and cleaned[i + 2] == "pytest"):
            return cleaned[:i] + cleaned[i + 3:]
        if base in ("pytest", "py.test") or re.match(r"pytest[\w.]*$", base):
            return cleaned[:i] + cleaned[i + 1:]
    return cleaned


def run_tests(args: Sequence[str], cwd: str | os.PathLike[str], env: dict[str, str] | None = None,
              *, python: str | None = None, judge: Sequence[str] | None = None,
              inactivity_s: int | None = None) -> TestOutcome:
    """Run ``python -m pytest <args>`` in ``cwd`` and sort every test into passed, failed (an
    assertion), crashed (any other error), skipped or xfailed. The module docstring has
    the rules.

    ``args`` are pytest arguments (paths, flags, node ids), not a full command: this
    function already prepends ``python -m pytest``. A ``python ... -m pytest`` prefix in
    ``args`` is stripped so a caller that passes the person's whole test command still works.

    ``judge`` lists the node ids, files or folders (relative to ``cwd``) the verdict is
    about; every test counts when it is None. ``python`` is the interpreter that has
    pytest and the target's dependencies (this one unless given); ``env`` is added to this
    process's environment. Never raises on what the tests do."""
    args = _strip_pytest_prefix(args)
    report_dir = Path(tempfile.mkdtemp(prefix="refactory-outcomes-"))
    report = report_dir / "report.xml"
    try:
        ran = _run([python or sys.executable, "-m", "pytest", *args, f"--junitxml={report}",
                    "-o", "junit_family=xunit1", f"--rootdir={Path(cwd).resolve()}",
                    "--continue-on-collection-errors"], cwd, env, inactivity_s)
        outcome = TestOutcome(returncode=ran.returncode, stopped=ran.stopped,
                              tail=ran.stdout + ran.stderr, invocation={
                                  "kind": "tests", "args": [str(a) for a in args],
                                  "cwd": str(Path(cwd).resolve()), "python": python or "",
                                  "judge": None if judge is None else [str(j) for j in judge]})
        tests = _read_report(report)
        outcome.tests = tests or []
        crash = outcome.run_crashes.append
        if ran.stopped:
            crash({"test": "", "type": "Stopped", "message": f"stopped ({ran.stopped}) "
                                                               "before it ended"})
        elif ran.returncode is None:
            crash({"test": "", "type": "NotStarted", "message": ran.start_error})
        elif ran.returncode < 0:
            crash({"test": "", "type": "Signal", "message": f"pytest was killed by signal "
                                                             f"{-ran.returncode}"})
        elif ran.returncode in PYTEST_EXITS:
            crash({"test": "", "type": f"PytestExit{ran.returncode}",
                   "message": PYTEST_EXITS[ran.returncode]})
        elif ran.returncode not in (0, 1):
            crash({"test": "", "type": f"Exit{ran.returncode}",
                   "message": "pytest ended abnormally"})
        if tests is None:
            crash({"test": "", "type": "BadReport", "message": "pytest's report could not be read"})
        elif not report.is_file() and not ran.stopped:
            crash({"test": "", "type": "NoReport",
                   "message": "pytest wrote no report: " + _last_line(ran.stderr or ran.stdout)})
        elif ran.returncode == 1 and not outcome.tests:
            crash({"test": "", "type": "Exit1",
                   "message": "pytest exited 1 with no test in its report"})
        if judge is not None:
            _judge(outcome, cwd, judge)
        return outcome
    finally:
        shutil.rmtree(report_dir, ignore_errors=True)


def run_script(cmd: str | Sequence[str], cwd: str | os.PathLike[str],
               env: dict[str, str] | None = None, *,
               inactivity_s: int | None = None) -> ScriptOutcome:
    """Run ``cmd`` (a shell string, or an argument list) in ``cwd`` and say how it ended.
    Never raises on what it does."""
    ran = _run(cmd, cwd, env, inactivity_s)
    error_type, message = _crash_of(ran)
    invocation: dict[str, Any] = {
        "kind": "script", "cmd": cmd if isinstance(cmd, str) else [str(c) for c in cmd],
        "cwd": str(Path(cwd).resolve())}
    files = _script_files(cmd, cwd)
    if files:
        invocation["files"] = files
    # Which input the folder was copied from, for a re-run once it is gone (`claim_check`).
    try:
        invocation["listing"] = sorted(entry.name for entry in Path(cwd).iterdir())[:200]
    except OSError:
        pass
    return ScriptOutcome(returncode=ran.returncode, stdout=ran.stdout, stderr=ran.stderr,
                         crashed=bool(error_type), error_type=error_type, message=message,
                         stopped=ran.stopped, invocation=invocation)


#: A script file `run_script` keeps with its invocation, and all of them together.
_SCRIPT_FILE_MAX = 256 * 1024
_SCRIPT_FILES_MAX = 512 * 1024


def _script_files(cmd: str | Sequence[str], cwd: str | os.PathLike[str]) -> dict[str, str]:
    """The files a command names by a path relative to ``cwd`` (its script), as text.

    A claim's check is re-run on the person's original input (`claim_check`), where a
    script the mode wrote in its own folder does not exist; and a mode that works on a
    throwaway copy, as a brief can ask, removes that copy once done. Kept here, while the
    script is still there, the re-run can put it beside the original files. Only paths
    inside ``cwd`` (one named in full is kept by its path there), only text, within
    `_SCRIPT_FILES_MAX`."""
    import shlex

    try:
        parts = shlex.split(cmd) if isinstance(cmd, str) else [str(c) for c in cmd]
    except ValueError:
        return {}
    root = Path(cwd).resolve()
    files: dict[str, str] = {}
    total = 0
    for part in parts[1:]:
        if not part or part.startswith("-"):
            continue
        if os.path.isabs(part):
            # A path inside ``cwd`` named in full is kept by its path there.
            try:
                rel = Path(part).resolve().relative_to(root)
            except (OSError, ValueError, RuntimeError):
                continue
        elif ".." in Path(part).parts:
            continue
        else:
            rel = Path(part)
        path = root / rel
        try:
            if not path.is_file() or root not in path.resolve().parents:
                continue
            size = path.stat().st_size
            if size > _SCRIPT_FILE_MAX or total + size > _SCRIPT_FILES_MAX:
                continue
            files[rel.as_posix()] = path.read_text(encoding="utf-8")
            total += size
        except (OSError, UnicodeDecodeError):
            continue
    return files


def script_crash(returncode: int | None, output: str) -> tuple[str, str]:
    """How a script that exited ``returncode``, printing ``output`` on stderr, crashed, as
    ``(type, message)``, or ``("", "")`` when it ended on its own terms (`run_script`'s
    rules), for a caller that ran it itself (`probe_rerun`)."""
    return _crash_of(_Ran(returncode, "", output, "", 0.0))


def read_report(report: Path) -> list[TestCase] | None:
    """Every test in a JUnit XML report (pytest's, or a Maven or Gradle build's), classified.
    As `run_tests` classifies them; None when it cannot be read, [] when there is none.
    In a JVM build's report (Maven Surefire's ``TEST-*.xml``, Gradle's) a test is named
    ``Class::method`` by its full class name, and `_JAVA_RIGHT_REASON` says which
    exceptions are a failure."""
    return _read_report(Path(report))


def _crash_of(ran: _Ran) -> tuple[str, str]:
    """How a script's run crashed, as ``(type, message)``, or ``("", "")`` when it ended
    on its own terms (an exit of 0, or a non-zero exit it chose)."""
    if ran.stopped:
        return "Stopped", f"stopped ({ran.stopped}) before it ended"
    if ran.returncode is None:
        kind, _, message = ran.start_error.partition(": ")
        return kind or "NotStarted", message
    if ran.returncode < 0:
        return "Signal", f"killed by signal {-ran.returncode}"
    if ran.returncode in CANNOT_RUN:
        return f"Exit{ran.returncode}", CANNOT_RUN[ran.returncode]
    if ran.returncode == 0:
        return "", ""
    found = _traceback(ran.stderr)
    if found[0]:
        return found
    # Only Python's own failure to start, as the first thing on stderr: a program that
    # logs these words and exits on purpose is not one.
    syntax = list(_SYNTAX.finditer(ran.stderr))
    if syntax and _SYNTAX_START.match(ran.stderr):
        return syntax[-1].group(1), syntax[-1].group(2).strip()
    first = ran.stderr.lstrip("\n").split("\n", 1)[0]
    if _PYTHON_START.match(first):
        return "CannotStart", first.strip()
    return _java_crash(ran.stderr, ran.stdout)


def _java_crash(stderr: str, stdout: str = "") -> tuple[str, str]:
    """How a JVM's run crashed, as ``(type, message)``: the last exception its main thread
    did not catch, unless that is an assertion error (`_JAVA_RIGHT_REASON`: the program
    failed for the right reason, on its own terms), or the launcher unable to start the
    program, as the first thing on stderr after the JVM's own notice of its options; or
    the JVM itself unable to start (out of memory under a limit), which it says first on
    stdout."""
    if stdout.lstrip("\n").startswith(_JAVA_VM_START) or _JAVA_VM_START in stderr.split("\n", 3)[:3]:
        failed = stdout if _JAVA_VM_START in stdout else stderr
        after = failed.split(_JAVA_VM_START, 1)[1].strip().splitlines()
        return "CannotStart", f"{_JAVA_VM_START}: {after[0].strip()}" if after else _JAVA_VM_START
    uncaught = list(_JAVA_UNCAUGHT.finditer(stderr))
    if uncaught:
        kind, message = uncaught[-1].group(1), (uncaught[-1].group(2) or "").strip()
        if kind in _JAVA_RIGHT_REASON:
            return "", ""
        return kind.rsplit(".", 1)[-1], message
    first = next((line for line in stderr.splitlines()
                  if line.strip() and not _JAVA_NOTICE.match(line)), "")
    if _JAVA_START.match(first):
        return "CannotStart", first.strip()
    return "", ""


# ── reading pytest's report ───────────────────────────────────────────────────────────


def _read_report(report: Path) -> list[TestCase] | None:
    """Every test in a JUnit XML report (xunit1, with file names), classified; None when it
    cannot be read, [] when there is none."""
    if not report.is_file():
        return []
    try:
        root = ET.parse(report).getroot()
    except (ET.ParseError, OSError):
        return None
    return [_classify(_nodeid(case), list(case)) for case in root.iter("testcase")]


def _nodeid(case: ET.Element) -> str:
    """The pytest node id of a report's test case: ``path::Class::name``, or the path alone
    for a file that failed to collect."""
    path, classname, name = (case.get("file") or "", case.get("classname") or "",
                             case.get("name") or "")
    if not path:
        return "::".join(part for part in (classname, name) if part)
    if not classname:
        return path  # a collection error: the report names the module, not a test
    parts = classname.split(".")
    stem = Path(path).stem
    classes = parts[len(parts) - parts[::-1].index(stem):] if stem in parts else []
    return "::".join([path, *classes, name])


def _classify(nodeid: str, children: list[ET.Element]) -> TestCase:
    for child in children:
        message = (child.get("message") or "").strip()
        details = child.text or ""
        # A JVM report (Maven Surefire, Gradle) names the exception's class; pytest's
        # names none on a failure or an error, and its message is read instead.
        java = _java_class(child.get("type"))
        if child.tag == "error":
            # A fixture's setup or teardown, or collection: never the test's assertion.
            return TestCase(nodeid, CRASHED, java.rsplit(".", 1)[-1]
                            or _error_type(message, child.text) or "Error",
                            _first_line(message), details=details)
        if child.tag == "failure":
            if message.startswith("[XPASS(strict)]"):
                return TestCase(nodeid, FAILED, "UnexpectedPass",
                                "a strict xfail passed unexpectedly")
            if java:
                # Gradle reports every exception as a failure, so the class decides.
                return TestCase(nodeid, FAILED if java in _JAVA_RIGHT_REASON else CRASHED,
                                java.rsplit(".", 1)[-1], _first_line(message), details=details)
            kind = _error_type(message, child.text)
            if kind in RIGHT_REASON:
                return TestCase(nodeid, FAILED, kind, _first_line(message), details=details)
            return TestCase(nodeid, CRASHED, kind or "Unknown", _first_line(message),
                            details=details)
        if child.tag == "skipped":
            xfail = child.get("type") == "pytest.xfail"
            return TestCase(nodeid, XFAILED if xfail else SKIPPED, "", _first_line(message))
    return TestCase(nodeid, PASSED)


def _java_class(declared: str | None) -> str:
    """The exception class a JVM report's ``type`` names (``java.lang.AssertionError``), or
    '' when it names none: a dotted class name, which no pytest failure or error has."""
    declared = (declared or "").strip()
    return declared if re.fullmatch(r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)+", declared) else ""


def _judge(outcome: TestOutcome, cwd: str | os.PathLike[str], judge: Sequence[str]) -> None:
    """Count only the tests ``judge`` names; a name no collected test matches is a crash."""
    root = Path(cwd).resolve()
    wanted = [_relative(str(entry), root) for entry in judge]
    for test in outcome.tests:
        test.judged = any(_names(entry, test.nodeid) for entry in wanted)
    for entry in wanted:
        if not any(_names(entry, test.nodeid) for test in outcome.tests):
            outcome.run_crashes.append({"test": entry, "type": "NotCollected",
                                        "message": "no test by this name was collected"})


def _relative(entry: str, root: Path) -> str:
    """A judged entry as pytest names it: its path relative to ``root``, normalised
    (``./tests/x.py``, ``tests//x.py``, ``tests/../tests/x.py`` and an absolute path all
    read ``tests/x.py``)."""
    path, sep, rest = entry.partition("::")
    full = Path(os.path.normpath(root / path))
    for candidate in (full, full.resolve()):
        try:
            path = candidate.relative_to(root).as_posix()
            break
        except ValueError:
            continue
    return ("" if path == "." else path) + sep + rest


def _names(entry: str, nodeid: str) -> bool:
    """A judged entry names a test, as pytest's own selection does: its node id, every
    case of a parametrized test (``test_new`` names ``test_new[1]``), its file, or a
    folder above it; an empty entry (``.``) names every test."""
    return (not entry or nodeid == entry or nodeid.startswith(entry + "::")
            or nodeid.startswith(entry + "/") or nodeid.startswith(entry + "["))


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
    "")``: the line after the last traceback that names an exception, an exception
    group's included (its lines are drawn inside ``|`` bars). ``sys.exit("message")``
    prints no traceback, so it is never one."""
    if _TRACEBACK not in stderr:
        return "", ""
    after = stderr.rsplit(_TRACEBACK, 1)[1]
    for raw in after.splitlines():
        line = re.sub(r"^[ |+\-]*\| ?", "", raw) if "|" in raw[:12] else raw
        if line.startswith((" ", "\t")):
            continue
        found = re.match(r"([A-Za-z_][\w.]*)(?::\s*(.*))?$", line.strip())
        if found and (found.group(2) is not None or found.group(1)[0].isupper()):
            return found.group(1).rsplit(".", 1)[-1], (found.group(2) or "").strip()
    return "Exception", "an uncaught exception (its type was not printed)"


def _first_line(text: str) -> str:
    return text.strip().splitlines()[0] if text.strip() else ""


def _last_line(text: str) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1].strip() if lines else "(no output)"


# ── running, as the platform runs a command ──────────────────────────────────────────


class _Tail:
    """The last ``limit`` bytes of a stream, and how many it carried in all."""

    def __init__(self, limit: int) -> None:
        self.limit, self.size, self.total = limit, 0, 0
        self.chunks: deque[bytes] = deque()

    def add(self, chunk: bytes) -> None:
        self.chunks.append(chunk)
        self.size += len(chunk)
        self.total += len(chunk)
        while self.size - len(self.chunks[0]) >= self.limit:
            self.size -= len(self.chunks.popleft())

    def text(self) -> str:
        return b"".join(self.chunks)[-self.limit:].decode("utf-8", errors="replace")


def _run(cmd: str | Sequence[str], cwd: str | os.PathLike[str], env: dict[str, str] | None,
         inactivity_s: int | None) -> _Ran:
    """Run ``cmd``, stopping it after ``inactivity_s`` seconds of no output, at the
    platform's backstop, or past its output limit (`sandbox.run_command`'s rules)."""
    from refactory_dsh import activity, sandbox

    limit = float(inactivity_s or sandbox.DEFAULT_TIMEOUT_S)
    child_env = {**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})}
    started = time.monotonic()
    try:
        proc = subprocess.Popen(cmd, shell=isinstance(cmd, str), cwd=str(cwd), env=child_env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, start_new_session=True)
    except OSError as exc:
        return _Ran(None, "", "", "", 0.0, start_error=f"{type(exc).__name__}: {exc}")
    tails = {"out": _Tail(TAIL_BYTES), "err": _Tail(TAIL_BYTES)}
    last = [time.monotonic()]

    def drain(stream: Any, key: str) -> None:
        for chunk in iter(lambda: stream.read1(65536), b""):
            tails[key].add(chunk)
            last[0] = time.monotonic()
            activity.mark()

    readers = [threading.Thread(target=drain, args=(proc.stdout, "out"), daemon=True),
               threading.Thread(target=drain, args=(proc.stderr, "err"), daemon=True)]
    for reader in readers:
        reader.start()
    stopped = ""
    try:
        while proc.poll() is None:
            now = time.monotonic()
            if now - last[0] > limit:
                stopped = "inactivity"
            elif now - started > sandbox.COMMAND_BACKSTOP_S:
                stopped = "backstop"
            elif tails["out"].total + tails["err"].total > sandbox.OUTPUT_LIMIT_BYTES:
                stopped = "output_limit"
            if stopped:
                _stop(proc)
                break
            time.sleep(min(0.2, limit / 10))
        for reader in readers:
            reader.join(timeout=sandbox.EXIT_GRACE_S)
        if any(reader.is_alive() for reader in readers):
            # What it left running in the background still holds its output.
            _stop(proc)
            for reader in readers:
                reader.join(timeout=5)
    except BaseException:
        _stop(proc)
        raise
    return _Ran(proc.returncode, tails["out"].text(), tails["err"].text(), stopped,
                round(time.monotonic() - started, 3))


def _stop(proc: subprocess.Popen[bytes]) -> None:
    """Stop the command and everything it started (its own session): ask (SIGTERM), give
    it a moment, then kill (SIGKILL) whatever of the group is left, as
    `sandbox.run_command` does."""
    for sig, wait in ((signal.SIGTERM, 2.0), (signal.SIGKILL, 2.0)):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            pass


# ── before and after: the evidence a claim-driven tool keeps (C56) ─────────────────────
#
# A tool driven by a claim (a bug report, a defect, a feature request) checks the claim
# on the original before it changes anything, and again on its result. Both checks are
# kept in the run's ``result/`` folder; a claim that does not hold on the original is a
# result of its own ("not reproducible", "already satisfied"), with no change made and no
# paid agent call spent on it::
#
#     from refactory_dsh import outcomes
#     before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE,
#                                    outcomes.claim_from_tests(run_tests(..., cwd=original)))
#     if not before.holds:   # checked before any agent runs; the platform tries this branch
#         return outcomes.not_reproducible(ctx.workdir, before)
#     ...make the change...
#     outcomes.record_claim(ctx.workdir, outcomes.AFTER,
#                           outcomes.claim_from_tests(run_tests(..., cwd=result)))
#
# When the reproduction is the agent's own (no reproducer or fix patch is given), record
# BEFORE on its first version and act on the return the same way.
#
# The package check refuses a claim-driven mode whose smoke keeps no before-run, and runs
# it once more with the claim already satisfied (`PROBE_ENV`), which must end
# "not reproducible" and change nothing, calling no model when the reproduction was given.

#: The folder, in a run's directory, that keeps the evidence.
RESULT_DIR = "result"
#: The two checks of the claim, and the verdict they give.
BEFORE, AFTER = "before", "after"
VERDICT_FILE = "claim.json"
#: The verdicts (`claim_verdict`).
RESOLVED, NOT_REPRODUCIBLE, STILL_HOLDS, UNCHECKED = (
    "resolved", "not_reproducible", "still_holds", "unchecked")
#: The keys of the dict `not_reproducible` returns (api.md names them; a test pins them to
#: what it returns).
NOT_REPRODUCIBLE_KEYS = ("verdict", "detail")
#: Set by the package check for its "claim already satisfied" run: the before-check then
#: finds the claim not holding, whatever the tool's own check found, so the tool's
#: not-reproducible path is the one that runs (`record_claim`).
PROBE_ENV = "REFACTORY_CLAIM_PROBE"
PROBE_SATISFIED = "satisfied"


#: Set by the package check for its runs of the mode: the key `record_claim` signs the
#: claim files with, so a file written by hand, not by `outcomes`, is told apart.
KEY_ENV = "REFACTORY_CLAIM_SEAL"


@dataclass
class ClaimRun:
    """One check of the claim. ``holds``: the claim was seen (the bug shows, the requested
    behaviour is missing). ``crashed``: the check itself crashed, so it tells nothing.
    ``detail`` and ``output`` are what it found, kept as evidence. ``deterministic``: the
    check is code that runs the same way again (a test or a script, `claim_from_tests`,
    `claim_from_script`), not a model's judgement; ``invocation`` is how to run it again."""

    holds: bool
    crashed: bool = False
    detail: str = ""
    output: str = ""
    deterministic: bool = False
    invocation: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {"holds": self.holds, "crashed": self.crashed, "detail": self.detail,
                "output": self.output[-TAIL_BYTES:], "deterministic": self.deterministic,
                "invocation": self.invocation}


def claim_from_tests(outcome: TestOutcome) -> ClaimRun:
    """The claim holds when its tests fail for the right reason (an assertion), and the
    check crashed when anything judged crashed."""
    crashed = bool(outcome.crashed)
    return ClaimRun(holds=outcome.failed_for_the_right_reason, crashed=crashed,
                    detail=outcome.summary, output=outcome.tail, deterministic=True,
                    invocation=dict(outcome.invocation))


def claim_from_script(outcome: ScriptOutcome, *, holds_when_exit: str = "nonzero") -> ClaimRun:
    """A script's verdict on the claim: by default it holds when the script exits non-zero
    on purpose (a reproducer that fails while the bug is there); ``holds_when_exit="zero"``
    for a script that succeeds while the claim holds. A crash never counts as holding."""
    holds = (outcome.returncode == 0 if holds_when_exit == "zero"
             else outcome.failed_on_purpose)
    return ClaimRun(holds=holds and not outcome.crashed, crashed=outcome.crashed,
                    detail=outcome.summary, output=outcome.stdout + outcome.stderr,
                    deterministic=True,
                    invocation={**outcome.invocation, "holds_when_exit": holds_when_exit})


def _signed(payload: dict[str, Any]) -> dict[str, Any]:
    """``payload`` with the package check's signature (`KEY_ENV`), when it set a key."""
    import hashlib
    import hmac
    import json

    key = os.environ.get(KEY_ENV, "")
    if not key:
        return payload
    body = json.dumps(payload, sort_keys=True, default=str).encode()
    return {**payload, "signature": hmac.new(key.encode(), body, hashlib.sha256).hexdigest()}


def signed_by(data: dict[str, Any], key: str) -> bool:
    """Whether ``data`` (a claim file) carries `record_claim`'s signature under ``key``."""
    import hashlib
    import hmac
    import json

    signature = str(data.get("signature") or "")
    body = json.dumps({k: v for k, v in data.items() if k != "signature"}, sort_keys=True,
                      default=str).encode()
    return bool(signature) and hmac.compare_digest(
        signature, hmac.new(key.encode(), body, hashlib.sha256).hexdigest())


def _in_worktrees(cwd: str | os.PathLike[str]) -> bool:
    """Whether ``cwd`` is in a run's worktree: under refactory's home, wherever
    ``REFACTORY_HOME`` puts it (the default is ``~/.refactory``)."""
    if "/.refactory/worktrees/" in str(cwd):
        return True
    home = os.environ.get("REFACTORY_HOME")
    if not home:
        return False
    try:
        return Path(cwd).resolve().is_relative_to((Path(home).expanduser() / "worktrees").resolve())
    except (OSError, RuntimeError, ValueError):
        return False


def _snapshot_worktree_cwd(workdir: Path, invocation: dict[str, Any]) -> None:
    """At claim time, snapshot a worktree cwd so the re-run has an immutable copy even
    when ``input-copies/`` was not created."""
    import shutil

    cwd = str(invocation.get("cwd") or "")
    if not _in_worktrees(cwd) or not Path(cwd).is_dir():
        return
    baseline = workdir / "claim-baseline"
    if baseline.exists():
        return
    try:
        shutil.copytree(cwd, str(baseline),
                        ignore=shutil.ignore_patterns("__pycache__", ".git"))
    except OSError:
        pass


def record_claim(workdir: str | os.PathLike[str], stage: str, run: ClaimRun) -> ClaimRun:
    """Keep one check of the claim as ``result/claim-<stage>.json`` and return it; after
    the second, write the verdict (`claim_verdict`) to ``result/claim.json``. In the
    platform's "already satisfied" run (`PROBE_ENV`), the before-check is recorded, and
    returned, as not holding: act on the return, never on what the check found. Only this module writes these files: under the package
    check they are signed (`KEY_ENV`), so one written by hand is told apart."""
    import json

    if stage not in (BEFORE, AFTER):
        raise ValueError(f"a claim check is {BEFORE!r} or {AFTER!r}, not {stage!r}")
    found = run.holds
    if stage == BEFORE and os.environ.get(PROBE_ENV) == PROBE_SATISFIED:
        run = ClaimRun(holds=False, detail="the platform's case: the claim is already "
                       "satisfied on this input", output=run.output,
                       deterministic=run.deterministic, invocation=run.invocation)
    if stage == BEFORE and run.deterministic and run.invocation:
        _snapshot_worktree_cwd(Path(workdir), run.invocation)
    folder = Path(workdir) / RESULT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    # Under the probe, what the tool's own check found too (`claim_check`: a check that
    # said "holds" having run nothing is a placebo).
    payload = {"stage": stage, **run.to_json(),
               **({"probe": PROBE_SATISFIED, "found": found}
                  if os.environ.get(PROBE_ENV) else {})}
    (folder / f"claim-{stage}.json").write_text(json.dumps(_signed(payload), indent=2) + "\n")
    if stage == AFTER:
        before = read_claim(workdir, BEFORE)
        (folder / VERDICT_FILE).write_text(json.dumps(
            _signed({"verdict": claim_verdict(before, run)}), indent=2) + "\n")
    return run


def not_reproducible(workdir: str | os.PathLike[str], before: ClaimRun | None) -> dict[str, Any]:
    """The tool's honest result when the claim did not hold on the original (``before``,
    as `record_claim` returned it): written to ``result/claim.json``, and returned for the
    op to report. No change is made. Raises `ValueError` for a before-check that held,
    crashed or is missing: that is not a claim that does not reproduce."""
    import json

    if before is None or before.holds or before.crashed:
        raise ValueError("not_reproducible needs the before-check that found the claim not "
                         "holding (record_claim's return), not one that held, crashed or "
                         "was not made")
    verdict = {"verdict": NOT_REPRODUCIBLE, "detail": before.detail}
    folder = Path(workdir) / RESULT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / VERDICT_FILE).write_text(json.dumps(_signed(verdict), indent=2) + "\n")
    return verdict


def read_claim(workdir: str | os.PathLike[str], stage: str) -> ClaimRun | None:
    """The kept check of the claim at ``stage``, or None."""
    import json

    path = Path(workdir) / RESULT_DIR / f"claim-{stage}.json"
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return ClaimRun(holds=bool(data.get("holds")), crashed=bool(data.get("crashed")),
                    detail=str(data.get("detail") or ""), output=str(data.get("output") or ""),
                    deterministic=bool(data.get("deterministic")),
                    invocation=dict(data.get("invocation") or {}))


def rerun(invocation: dict[str, Any], *, inactivity_s: int | None = None) -> ClaimRun | None:
    """Run a kept check of the claim again (its ``invocation``), as the tool ran it; None
    when it cannot be run again (no invocation, or its folder is gone)."""
    kind = invocation.get("kind")
    cwd = Path(str(invocation.get("cwd") or ""))
    if kind not in ("tests", "script") or not cwd.is_dir():
        return None
    if kind == "tests":
        return claim_from_tests(run_tests(invocation.get("args") or [], cwd,
                                          python=invocation.get("python") or None,
                                          judge=invocation.get("judge"),
                                          inactivity_s=inactivity_s))
    return claim_from_script(run_script(invocation.get("cmd") or "", cwd,
                                        inactivity_s=inactivity_s),
                             holds_when_exit=str(invocation.get("holds_when_exit") or "nonzero"))


def claim_verdict(before: ClaimRun | None, after: ClaimRun | None) -> str:
    """What the two checks say: `UNCHECKED` without a before-check, or when a check crashed;
    `NOT_REPRODUCIBLE` when the claim did not hold on the original; `STILL_HOLDS` when it
    holds on the result too (or the result was not checked); else `RESOLVED`."""
    if before is None or before.crashed:
        return UNCHECKED
    if not before.holds:
        return NOT_REPRODUCIBLE
    if after is None or after.crashed:
        return UNCHECKED if after is not None else STILL_HOLDS
    return STILL_HOLDS if after.holds else RESOLVED
