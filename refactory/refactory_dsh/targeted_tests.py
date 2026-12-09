"""``refactory-targeted-tests``: the builder runs the tests the self-check will run.

A builder that stops without running the tests its change breaks is sent back by the
self-check (`design_ops.prepare_check`) into a new, cold session. This command lets it find
those failures in the session it is in. It is put on the PATH of a clone workspace
(`clones.prepare` calls `install`), and does three things:

1. It reads the workspace's current change the way the run will take it: the emission
   (`workspace.derive_emission`), which is the diff from the clone's base that
   materialise commits and the self-check then sees.
2. It selects tests with the self-check's own selection (`design_ops.self_check_selection`,
   which `design_ops._fixup_self_check` calls too), not a selector of its own.
3. It runs that selection with the check command's own options kept (`-n 4` and so on),
   as `design_ops.targeted_command` builds it, and prints what it selected and the result.

With ``--failed`` it reruns only the tests that failed in its last run in this workspace,
so a builder can iterate on a failure without rerunning what passed. A failure is recorded
the moment it happens (``FAILURES``: a small pytest plugin appends each failing id as the
test fails, and the output's ``FAILED``/``ERROR`` lines are appended as they stream, for a
command that is not pytest), so a run that is killed before it finishes still leaves a
record: ``--failed`` then reruns what failed so far and says the last run did not finish.
Each run starts its record afresh, unfinished, so a run killed before its first failure
leaves none of the last run's. ``--failed`` runs the full selection only when nothing was
recorded. Before it runs, it prints the size of the selection and how long the last
finished run took, when that is known. The record, the stream, the plugin and the run's
output log (``LOG_FILE``) live in the workspace's own ``.refactory/``, which never reaches
the change or ``git status``. The builder runs the plain command once before it stops.

It runs the whole selection in one command. The self-check cuts the selection into chunks
only to bound its time, so a builder may run more than the self-check reaches, never less.
It sets no limit of its own, and a builder must not add one: the workspace already bounds
every command.

The command's inputs are what the run knew when the dispatch began, written to the node's
workspace root (`CONTEXT`): the check command, the last check's record and the earlier
self-checks. Nothing here writes to the run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

#: The command's name on the builder's PATH.
COMMAND = "refactory-targeted-tests"

#: The node's workspace root, under which the command and its inputs are written.
BIN = "bin"
CONTEXT = "targeted-tests.json"

#: What the last run in this workspace failed on, inside the workspace's own `.refactory/`:
#: ``finished``, the ``failed`` ids and the ``seconds`` the last finished run took. Written
#: when a run starts (unfinished) and again when it ends.
LAST_RUN = "targeted-tests-last.json"

#: The failing ids of the run in progress, one per line, appended as each test fails, so a
#: killed run leaves them. Beside `LAST_RUN`.
FAILURES = "targeted-tests-failures.txt"

#: Where the pytest plugin is written (beside `LAST_RUN`), and its module name.
PLUGINS = "plugins"
PLUGIN = "refactory_failure_log"
FAILURE_LOG_ENV = "REFACTORY_FAILURE_LOG"

#: The pytest plugin: it appends each failing test's id to the file named by
#: ``REFACTORY_FAILURE_LOG`` as the test fails. The pytest it loads into takes the variable,
#: its own ``-p`` from ``PYTEST_ADDOPTS`` and its folder from ``PYTHONPATH`` out of the
#: environment when it starts, before xdist starts its workers: a worker, or a pytest a
#: test runs, neither loads nor writes it, and so cannot fail to import it. xdist reports
#: every worker's result to the controller, which is the one that writes.
_PLUGIN_SOURCE = '''"""Written by refactory (targeted_tests.py): record each failing test as it fails."""
import os

_log = None
_OPTION = "-p refactory_failure_log"


def pytest_configure(config):
    global _log
    _log = os.environ.pop("REFACTORY_FAILURE_LOG", None)
    addopts = os.environ.get("PYTEST_ADDOPTS", "")
    if addopts.startswith(_OPTION):
        rest = addopts[len(_OPTION):].strip()
        if rest:
            os.environ["PYTEST_ADDOPTS"] = rest
        else:
            os.environ.pop("PYTEST_ADDOPTS")
    here = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))
    parts = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    kept = [part for part in parts if part and os.path.realpath(part) != here]
    if kept:
        os.environ["PYTHONPATH"] = os.pathsep.join(kept)
    else:
        os.environ.pop("PYTHONPATH", None)


def _record(report):
    if _log and report.failed:
        with open(_log, "a") as handle:
            handle.write(report.nodeid + "\\n")
            handle.flush()


def pytest_runtest_logreport(report):
    _record(report)


def pytest_collectreport(report):
    _record(report)
'''

#: The full output of each run, beside the record, so the builder can read it instead of
#: rerunning to review results.
LOG_FILE = "targeted-tests-output.log"

#: A failing test as pytest's short summary names it: ``FAILED tests/x.py::test_y - why``.
_FAILED = re.compile(r"^(?:FAILED|ERROR) (\S+)", re.MULTILINE)

_BLOCK = re.compile(r"^===(?:FILE|DELETE): (.*)===$", re.MULTILINE)


def install(workdir: Path, root: Path, prepared: dict[str, Any], facts: dict[str, Any]) -> None:
    """Put the command on the PATH of the clone that ``prepared`` describes.

    ``prepared`` is what `clones.prepare` returns; its ``env`` gains the directory the
    command is in. The inputs are written afresh on every dispatch, so the command always
    reflects the run's last check and self-checks.
    """
    from refactory_dsh.invocations import SELF_CHECK_RECORD

    root = Path(root)
    context = {
        "check": str(facts.get("check") or ""),
        "path": str(prepared["path"]), "base": str(prepared["base"]),
        "conflicts": list(prepared.get("conflicts") or ()),
        "deletes": bool(prepared.get("deletes", True)),
        "skip": dict(prepared.get("skip") or {}),
        "generate_owned": dict(prepared.get("generate_owned") or {}),
        "prev_record": _json(Path(workdir) / "check-record.json"),
        "earlier": _lines(Path(workdir) / SELF_CHECK_RECORD),
    }
    (root / CONTEXT).write_text(json.dumps(context, default=str))
    directory = root / BIN
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / COMMAND
    # refactory's own interpreter, isolated (-I) so the workspace's directory and variables
    # cannot shadow refactory_dsh, and no bytecode written into refactory's source.
    script.write_text(
        "#!/bin/sh\n"
        "# Written by refactory (targeted_tests.py): runs the tests the self-check will run.\n"
        f"PYTHONDONTWRITEBYTECODE=1 exec {shlex.quote(sys.executable)} -I -m "
        f"refactory_dsh.targeted_tests {shlex.quote(str(root / CONTEXT))} \"$@\"\n")
    script.chmod(0o755)
    env = prepared.setdefault("env", {})
    ambient = env.get("PATH") or ""
    env["PATH"] = f"{directory}:{ambient}" if ambient else str(directory)


def selection(context: dict[str, Any]) -> tuple[list[str], Any]:
    """The files the workspace's change touches, and the tests the self-check selects for them."""
    from refactory_dsh import design_ops, workspace
    from refactory_dsh.test_selection import repository_files

    root = Path(context["path"])
    emission, _refused, _approximate = workspace.derive_emission(
        root, context["base"], conflicts=tuple(context.get("conflicts") or ()),
        deletes=bool(context.get("deletes", True)), skip=dict(context.get("skip") or {}),
        generate_owned=dict(context.get("generate_owned") or {}))
    touched = [match.group(1) for match in _BLOCK.finditer(emission)]
    # The self-check sees the attempt committed: a file the builder has only created counts.
    untracked = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z"],
        capture_output=True, timeout=60, check=False).stdout.decode(errors="replace").split("\0")
    files = sorted({name for name in [*repository_files(root), *untracked]
                    if name and (root / name).is_file() and not workspace._excluded(Path(name))})
    chosen = design_ops.self_check_selection(
        root, context["check"], touched, context.get("prev_record") or {},
        list(context.get("earlier") or ()), files=files, base=str(context["base"]))
    return touched, chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=COMMAND, description="Run the tests the self-check will run for your change.")
    parser.add_argument("context", help="the node's workspace inputs (written by refactory)")
    parser.add_argument("--failed", action="store_true",
                        help="rerun only the tests that failed in the last run here "
                             "(the full selection when none is recorded)")
    parser.add_argument("--list", action="store_true",
                        help="print the selection and the command as JSON; run nothing")
    args = parser.parse_args(argv)
    context = json.loads(Path(args.context).read_text())
    check = str(context.get("check") or "")
    if not check:
        print(f"{COMMAND}: this run has no check command, so there is no self-check to mirror.")
        return 2
    from refactory_dsh import design_ops

    touched, chosen = selection(context)
    root = Path(context["path"])
    record_dir = root / ".refactory"
    record = record_dir / LAST_RUN
    tests = list(chosen.tests)
    last = _last_run(record)
    rerun = last["failed"] if args.failed else []
    if rerun:
        tests = rerun
    line, refusal = (design_ops.targeted_command(check, tests, root) if tests else ("", None))
    if args.list:
        print(json.dumps({"touched": touched, "selection": tests, "command": line,
                          "refusal": refusal, "rerun_failed": bool(rerun)}))
        return 0
    if args.failed and last["finished"] is False:
        print(f"{COMMAND}: the last run here did not finish (it was stopped or timed out); "
              + (f"{len(rerun)} test(s) had failed by then, and only those are rerun."
                 if rerun else "no failure had been recorded, so the full selection runs."))
    elif args.failed and not rerun:
        print(f"{COMMAND}: no failures are recorded from a last run here; running the full "
              "selection.")
    print(f"{COMMAND}: {len(touched)} changed file(s) in your workspace; the self-check will "
          f"run {len(chosen.tests)} test file(s) or id(s) for them"
          + (f"; rerunning the {len(rerun)} that failed last time:" if rerun else ":"))
    print(f"{COMMAND}: this run: {_size(tests)}; {_took(last['seconds'])}.", flush=True)
    for name in tests[:40]:
        print(f"  {name}")
    if len(tests) > 40:
        print(f"  ... and {len(tests) - 40} more")
    if not chosen.tests:
        print(f"{COMMAND}: nothing is selected: no test the self-check runs depends on this change.")
        return 0
    if refusal or not line:
        print(f"{COMMAND}: the check command cannot be targeted ({refusal}); the full check "
              "runs after you finish.")
        return 2
    print(f"{COMMAND}: running: {line}", flush=True)
    try:
        record_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _warn(f"could not make {record_dir} for the last-run record and output log", exc)
    stream = record.with_name(FAILURES)
    plugins = record.with_name(PLUGINS)
    _begin(record, stream, plugins, last["seconds"])
    started = time.monotonic()
    code, failed, log_path = _run_and_collect(line, root, stream, plugins,
                                              log_path=record.with_name(LOG_FILE))
    _remember(record, failed, time.monotonic() - started)
    if log_path is not None:
        print(f"{COMMAND}: full output saved to {log_path}")
    if code:
        print(f"{COMMAND}: FAILED (exit {code}): these are what the self-check would send you "
              "back for. Fix them and run this again.", flush=True)
    else:
        print(f"{COMMAND}: PASSED: every test the self-check will run for this change passes.",
              flush=True)
    return code


def _size(tests: list[str]) -> str:
    """How much a run covers: its test files, and the ids named inside them."""
    files = {name.split("::")[0].split(" > ")[0] for name in tests}
    ids = sum(1 for name in tests if "::" in name or " > " in name)
    return f"{len(files)} test file(s), {ids} test id(s) named"


def _took(seconds: Any) -> str:
    """What the last finished run took, as the builder should plan around it."""
    if not isinstance(seconds, (int, float)) or seconds <= 0:
        return "no earlier run here has been timed"
    if seconds < 90:
        return f"the last finished run here took about {max(1, round(seconds))} s"
    return f"the last finished run here took about {round(seconds / 60)} min"


def _run_and_collect(line: str, root: Path, stream: Path, plugins: Path, *,
                     log_path: Path | None = None) -> tuple[int, list[str], Path | None]:
    """Run ``line`` with its output passed through as it arrives; the exit code, the tests
    it reported failing, and the log its output was saved to (None when it could not be).

    Each failing test is appended to ``stream`` as it fails: by the pytest plugin the run
    loads, and, for what the plugin does not see, by the output's own ``FAILED``/``ERROR``
    lines as they arrive. A run that is killed leaves what it had found. With ``log_path``,
    the full output is written there line by line so the builder can read it afterwards.
    """
    # A command run from inside another pytest worker is not itself an xdist worker.
    env = {name: value for name, value in os.environ.items()
           if not name.startswith(("PYTEST_XDIST_", "PYTEST_CURRENT_TEST"))}
    env[FAILURE_LOG_ENV] = str(stream)
    if (plugins / f"{PLUGIN}.py").is_file():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(plugins), env.get("PYTHONPATH")]))
        env["PYTEST_ADDOPTS"] = " ".join(filter(None, [f"-p {PLUGIN}", env.get("PYTEST_ADDOPTS")]))
    log_fh = None
    if log_path is not None:
        try:
            log_fh = open(log_path, "w")  # noqa: SIM115
        except OSError as exc:
            _warn(f"could not open the output log {log_path}", exc)
            log_path = None
    proc = subprocess.Popen(line, shell=True, cwd=root, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace")
    seen: list[str] = []
    try:
        assert proc.stdout is not None
        for text in proc.stdout:
            print(text, end="", flush=True)
            seen.append(text)
            if log_fh is not None:
                log_fh.write(text)
                log_fh.flush()
            found = _FAILED.findall(text)
            if found:
                known = set(_read(stream))
                _append(stream, [name for name in dict.fromkeys(found) if name not in known])
    finally:
        if log_fh is not None:
            log_fh.close()
    code = proc.wait()
    failed = list(dict.fromkeys([*_read(stream), *_FAILED.findall("".join(seen))]))
    return code, failed, log_path


def _warn(what: str, exc: OSError) -> None:
    print(f"{COMMAND}: warning: {what}: {exc}", file=sys.stderr)


def _append(path: Path, names: list[str]) -> None:
    if not names:
        return
    try:
        with path.open("a") as handle:
            handle.write("".join(f"{name}\n" for name in names))
    except OSError as exc:
        _warn(f"could not record failures in {path}", exc)


def _read(path: Path) -> list[str]:
    """The ids recorded so far in a run's stream, once each, in the order they failed."""
    try:
        return list(dict.fromkeys(line for line in path.read_text().splitlines() if line))
    except OSError:
        return []


def _begin(record: Path, stream: Path, plugins: Path, seconds: Any) -> None:
    """Mark a run as started and unfinished, with an empty stream, so a run killed before
    its first failure leaves none of the last run's; it is marked finished only when it
    ends. The last finished run's time is kept. The plugin is written afresh beside them."""
    try:
        stream.write_text("")
        record.write_text(json.dumps({"finished": False, "failed": [], "seconds": seconds}))
    except OSError as exc:
        _warn(f"could not start the last-run record {record}", exc)
    try:
        plugins.mkdir(parents=True, exist_ok=True)
        (plugins / f"{PLUGIN}.py").write_text(_PLUGIN_SOURCE)
    except OSError as exc:
        _warn(f"could not write the failure-recording plugin to {plugins}", exc)


def _remember(path: Path, failed: list[str], seconds: float) -> None:
    """Record what the run failed on (empty when it passed), and how long it took."""
    try:
        path.write_text(json.dumps({"finished": True, "failed": failed, "seconds": seconds}))
    except OSError as exc:
        _warn(f"could not write the last-run record to {path}", exc)


def _last_run(path: Path) -> dict[str, Any]:
    """What the last run here left: ``finished`` (``None`` when nothing is recorded), the
    ``failed`` ids and the ``seconds`` of the last finished run.

    A finished run's ids are in its record; an unfinished run's are whatever its stream
    holds, which is what it had found when it stopped.
    """
    data = _json(path)
    seconds = data.get("seconds")
    if not data:
        return {"finished": None, "failed": [], "seconds": None}
    if data.get("finished") is False:
        return {"finished": False, "failed": _read(path.with_name(FAILURES)), "seconds": seconds}
    failed = data.get("failed")
    return {"finished": True, "seconds": seconds,
            "failed": [str(name) for name in failed] if isinstance(failed, list) else []}


def _last_failures(path: Path) -> list[str]:
    """The tests the last run failed on, finished or not; empty when none are recorded."""
    return _last_run(path)["failed"]


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _lines(path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    try:
        text = path.read_text()
    except OSError:
        return entries
    for line in text.splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    return entries


if __name__ == "__main__":
    sys.exit(main())
