"""A `refactory` command from an agent's shell runs in the run's own process.

An agent's tool shell (a builder, a code reviewer, QA) has its own empty DSH home
(`workspace.tool_dsh_home`, `workers.write_patch`): no profile, no model choice, no
provider credentials. A command there that needs a model failed ("the DSH profile
'graph' does not exist"), and the error's setup hints sent agents into the machine's DSH
homes -- in wave 18 builders read the lab's credential store into their transcripts.

So while an agent works (`model.DshModelClient.complete`), the run's process watches a
folder beside the agent's tool home (`serve`). A served command in that shell
(`delegate`) leaves the command there and prints what the run's process prints while it
runs it with its own environment -- the DSH home and model route the run itself uses.
The shell needs no profile, model or key, and what comes back names none of the run's
DSH homes (`_redactions`).

Only `SERVED` verbs are run, and only ones whose package code already runs contained:
`self-check`, the builder's full package check (`self_check_command`), runs the package
in the package check's sandbox. The service never creates anything in the agent's
folder: the shell makes the request folder when it asks, so an agent that never asks (a
solver in its empty scratch folder) finds its folder as it was.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

#: The folder beside an agent's tool home where its shell leaves commands.
REQUESTS = "run-requests"
#: How long one served command may run.
COMMAND_TIMEOUT_S = 4 * 3600
#: How long the shell waits for the run's process to pick a command up (no agent session
#: is serving this shell otherwise).
PICKUP_TIMEOUT_S = 5.0
#: The `refactory` verbs run for an agent's shell.
SERVED = frozenset({"self-check"})
#: What a redacted DSH home reads as in the output the shell gets back.
REDACTED = "<the run's DSH home>"


def requests_dir(tool_home: str | os.PathLike[str]) -> Path:
    return Path(tool_home).parent / REQUESTS


def is_agent_tool_home(home: str | os.PathLike[str]) -> bool:
    """Whether ``home`` is an agent's tool home (`workspace.tool_dsh_home`)."""
    path = Path(home)
    return path.name == "dsh-home" and path.parent.name == ".refactory"


def _command(argv: list[str]) -> list[str]:
    """The run's own `refactory` command: the one installed beside its Python."""
    import shutil

    beside = Path(sys.executable).with_name("refactory")
    return [str(beside) if beside.is_file() else (shutil.which("refactory") or "refactory"), *argv]


def _redactions() -> list[str]:
    """The run's DSH homes as paths and as resolved paths (a home can be a symlink chain),
    longest first: the output the shell gets back names none of them."""
    from refactory_dsh import dsh_profile

    candidates: list[str] = [os.environ.get("DSH_HOME") or "",
                             os.environ.get("REFACTORY_MODEL_DSH_HOME") or ""]
    with contextlib.suppress(Exception):
        candidates.append(str(dsh_profile.dsh_home()))
    with contextlib.suppress(Exception):
        candidates.append(str(dsh_profile.model_home()))
    found: set[str] = set()
    for value in candidates:
        value = value.strip().rstrip("/")
        if len(value) < 2:
            continue
        found.add(value)
        with contextlib.suppress(OSError):
            found.add(os.path.realpath(value))
    return sorted(found, key=len, reverse=True)


def _redact(text: str, secrets: list[str]) -> str:
    for value in secrets:
        text = text.replace(value, REDACTED)
    return text


@contextlib.contextmanager
def serve(tool_home: str | os.PathLike[str] | None) -> Iterator[None]:
    """Answer the agent shell's served commands while the agent works."""
    if tool_home is None:
        yield
        return
    folder = requests_dir(tool_home)
    stop = threading.Event()
    running: dict[str, subprocess.Popen[str]] = {}

    def loop() -> None:
        while not stop.is_set():
            for request in (sorted(folder.glob("*.request")) if folder.is_dir() else ()):
                if stop.is_set():
                    break
                try:
                    _answer(folder, request, running)
                except Exception:  # noqa: BLE001 - one bad request must not stop the service
                    continue
            stop.wait(0.5)

    thread = threading.Thread(target=loop, name="agent-command-service", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        # A command still running when the agent's session ends ends with it: it holds the
        # run's environment and must not outlive the session.
        proc = running.get("proc")
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        thread.join(timeout=10)


def _valid(request: Any) -> str:
    if not isinstance(request, dict):
        return "the command was not readable"
    argv = request.get("argv")
    if not (isinstance(argv, list) and argv and all(isinstance(a, str) for a in argv)):
        return "the command was not readable"
    if argv[0] not in SERVED:
        return (f"only `refactory {'`, `refactory '.join(sorted(SERVED))}` is run for an "
                f"agent's shell, not `refactory {argv[0]}`")
    if not Path(str(request.get("cwd") or "")).is_dir():
        return "its working folder does not exist"
    return ""


def _answer(folder: Path, request: Path, running: dict[str, subprocess.Popen[str]]) -> None:
    name = request.name[: -len(".request")]
    claimed = folder / f"{name}.running"
    try:
        request.rename(claimed)
    except OSError:
        return
    try:
        body: Any = json.loads(claimed.read_text())
    except (OSError, ValueError):
        body = None
    log, done = folder / f"{name}.log", folder / f"{name}.result"
    secrets = _redactions()
    code = 2
    with open(log, "a", encoding="utf-8") as out:
        problem = _valid(body)
        if problem:
            out.write(f"refactory: {problem}.\n")
        else:
            try:
                proc = subprocess.Popen(
                    _command(list(body["argv"])), cwd=str(body["cwd"]), env=dict(os.environ),
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, errors="replace", bufsize=1, start_new_session=True)
                running["proc"] = proc
                timer = threading.Timer(COMMAND_TIMEOUT_S, proc.terminate)
                timer.daemon = True
                timer.start()
                try:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        out.write(_redact(line, secrets))
                        out.flush()
                    code = proc.wait()
                finally:
                    timer.cancel()
                    running.pop("proc", None)
            except Exception as exc:  # noqa: BLE001 - always answer the shell, never hang it
                out.write(_redact(f"refactory: the run's process could not run the command: "
                                  f"{type(exc).__name__}: {exc}\n", secrets))
    partial = folder / f"{name}.partial"
    partial.write_text(json.dumps({"code": code}))
    partial.replace(done)
    claimed.unlink(missing_ok=True)


def delegate(argv: list[str]) -> int | None:
    """From an agent's shell: have the run's process run ``refactory <argv>``.

    None when this is not an agent's shell, or no agent session is serving it."""
    if not argv or argv[0] not in SERVED:
        return None
    home = (os.environ.get("DSH_HOME") or "").strip()
    if not home or not is_agent_tool_home(home):
        return None
    folder = requests_dir(home)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    name = uuid.uuid4().hex
    request, done, log = (folder / f"{name}{suffix}" for suffix in (".request", ".result", ".log"))
    partial = folder / f"{name}.partial-request"
    partial.write_text(json.dumps({"argv": list(argv), "cwd": os.getcwd()}))
    partial.replace(request)
    started = time.monotonic()
    while request.exists() and time.monotonic() - started < PICKUP_TIMEOUT_S:
        time.sleep(0.1)
    if request.exists():
        request.unlink(missing_ok=True)
        return None
    offset = 0
    while True:
        finished = done.exists()
        try:
            with open(log, encoding="utf-8", errors="replace") as handle:
                handle.seek(offset)
                text = handle.read()
                offset = handle.tell()
        except OSError:
            text = ""
        if text:
            sys.stdout.write(text)
            sys.stdout.flush()
        if finished:
            break
        if time.monotonic() - started > COMMAND_TIMEOUT_S + 300:
            print("refactory: no result from the build's own process.", file=sys.stderr)
            return 2
        time.sleep(0.3)
    try:
        code = int(json.loads(done.read_text()).get("code", 2))
    except (OSError, ValueError):
        code = 2
    for leftover in (done, log):
        leftover.unlink(missing_ok=True)
    return code
