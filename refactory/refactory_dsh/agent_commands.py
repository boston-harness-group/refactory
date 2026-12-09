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

Each command runs on its own thread, so a long one never keeps the next from being
picked up. The shell keeps a heartbeat file fresh while it waits (`delegate`); a command
whose shell has gone (the agent's tool call timed out and was killed) is stopped
(`_watch`), so it neither runs on with the run's environment nor holds the agent's next
command back (wave 19: a builder's 300 s tool timeout killed its shell mid-check, the
orphaned check kept the service busy, and its next two checks were not picked up).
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
#: How often the waiting shell refreshes its heartbeat file.
HEARTBEAT_S = 1.0
#: A command whose shell's heartbeat is older than this is stopped: nobody is waiting.
ORPHAN_AFTER_S = 15.0
#: How many commands one agent's shell may have running at once.
MAX_RUNNING = 2
#: How often the waiting shell says the command is still running. A command that prints
#: nothing for the quiet window is stopped (`quiet_guard`); a full check's stages can be
#: silent for longer than that while they run.
PROGRESS_S = 120.0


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
    lock = threading.Lock()
    running: dict[str, subprocess.Popen[str]] = {}
    answering: list[threading.Thread] = []

    def loop() -> None:
        while not stop.is_set():
            for request in (sorted(folder.glob("*.request")) if folder.is_dir() else ()):
                if stop.is_set():
                    break
                claimed = _claim(request)
                if claimed is None:
                    continue
                # Its own thread: a command that runs for minutes never keeps the next
                # one from being picked up.
                thread = threading.Thread(target=_answer, args=(folder, claimed, running, lock, stop),
                                          name="agent-command", daemon=True)
                answering.append(thread)
                thread.start()
            stop.wait(0.5)

    thread = threading.Thread(target=loop, name="agent-command-service", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=10)
        # A command still running when the agent's session ends ends with it: it holds the
        # run's environment and must not outlive the session.
        with lock:
            procs = list(running.values())
        for proc in procs:
            _end(proc)
        for answer in answering:
            answer.join(timeout=10)


def _claim(request: Path) -> Path | None:
    claimed = request.with_name(request.name[: -len(".request")] + ".running")
    try:
        request.rename(claimed)
    except OSError:
        return None
    return claimed


def _end(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def _shell_gone(alive: Path) -> bool:
    """Whether the shell that asked has stopped waiting (its heartbeat went stale)."""
    try:
        return time.time() - alive.stat().st_mtime > ORPHAN_AFTER_S
    except OSError:
        return True


def _watch(proc: subprocess.Popen[str], alive: Path, orphaned: threading.Event) -> None:
    """Stop ``proc`` once the shell that asked for it is gone."""
    while proc.poll() is None:
        if _shell_gone(alive):
            orphaned.set()
            _end(proc)
            return
        time.sleep(1.0)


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


def _answer(folder: Path, claimed: Path, running: dict[str, subprocess.Popen[str]],
            lock: threading.Lock, stop: threading.Event) -> None:
    name = claimed.name[: -len(".running")]
    log, done = folder / f"{name}.log", folder / f"{name}.result"
    alive = folder / f"{name}.alive"
    orphaned = threading.Event()
    code = 2
    try:
        try:
            body: Any = json.loads(claimed.read_text())
        except (OSError, ValueError):
            body = None
        secrets = _redactions()
        with open(log, "a", encoding="utf-8") as out:
            problem = _valid(body)
            with lock:
                busy = sum(1 for proc in running.values() if proc.poll() is None)
            if not problem and busy >= MAX_RUNNING:
                problem = (f"{busy} commands from this shell are still running; wait for "
                           "one to finish, then ask again")
            if problem:
                out.write(f"refactory: {problem}.\n")
            else:
                try:
                    proc = subprocess.Popen(
                        _command(list(body["argv"])), cwd=str(body["cwd"]), env=dict(os.environ),
                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, errors="replace", bufsize=1, start_new_session=True)
                    with lock:
                        running[name] = proc
                    if stop.is_set():
                        # The session ended while this one was starting (`serve`'s
                        # teardown sets `stop` before it collects what is running).
                        _end(proc)
                    timer = threading.Timer(COMMAND_TIMEOUT_S, proc.terminate)
                    timer.daemon = True
                    timer.start()
                    if body.get("heartbeat"):
                        threading.Thread(target=_watch, args=(proc, alive, orphaned),
                                         name="agent-command-watch", daemon=True).start()
                    try:
                        assert proc.stdout is not None
                        for line in proc.stdout:
                            out.write(_redact(line, secrets))
                            out.flush()
                        code = proc.wait()
                    finally:
                        timer.cancel()
                        with lock:
                            running.pop(name, None)
                except Exception as exc:  # noqa: BLE001 - always answer the shell, never hang it
                    out.write(_redact(f"refactory: the run's process could not run the command: "
                                      f"{type(exc).__name__}: {exc}\n", secrets))
    except Exception:  # noqa: BLE001 - one bad request must not stop the service
        code = 2
    finally:
        if orphaned.is_set():
            # Nobody is waiting for it: leave nothing behind.
            for leftover in (log, alive):
                leftover.unlink(missing_ok=True)
        else:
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
    request, done, log, alive = (folder / f"{name}{suffix}"
                                 for suffix in (".request", ".result", ".log", ".alive"))
    # The heartbeat: fresh while this shell waits. If the shell is killed (its tool call
    # timed out), it goes stale and the run's process stops the command (`_watch`).
    alive.touch()
    beat = time.monotonic()
    partial = folder / f"{name}.partial-request"
    partial.write_text(json.dumps({"argv": list(argv), "cwd": os.getcwd(), "heartbeat": True}))
    partial.replace(request)
    started = time.monotonic()
    while request.exists() and time.monotonic() - started < PICKUP_TIMEOUT_S:
        time.sleep(0.1)
    if request.exists():
        request.unlink(missing_ok=True)
        alive.unlink(missing_ok=True)
        return None
    offset = 0
    said = time.monotonic()
    while True:
        if time.monotonic() - said >= PROGRESS_S:
            minutes = int((time.monotonic() - started) // 60)
            print(f"refactory: `refactory {argv[0]}` is still running in the build's own "
                  f"process ({minutes} min so far)...", flush=True)
            said = time.monotonic()
        if time.monotonic() - beat >= HEARTBEAT_S:
            with contextlib.suppress(OSError):
                alive.touch()
            beat = time.monotonic()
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
            said = time.monotonic()
        if finished:
            break
        if time.monotonic() - started > COMMAND_TIMEOUT_S + 300:
            print("refactory: no result from the build's own process.", file=sys.stderr)
            alive.unlink(missing_ok=True)
            return 2
        time.sleep(0.3)
    try:
        code = int(json.loads(done.read_text()).get("code", 2))
    except (OSError, ValueError):
        code = 2
    for leftover in (done, log, alive):
        leftover.unlink(missing_ok=True)
    return code
