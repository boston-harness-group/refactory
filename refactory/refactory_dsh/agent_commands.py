"""`refactory run` from an agent's shell runs in the run's own process.

An agent's tool shell (a builder, a code reviewer, QA) has its own empty DSH home
(`workspace.tool_dsh_home`, `workers.write_patch`): no profile, no model choice, no
provider credentials. A `refactory run` there failed ("the DSH profile 'graph' does not
exist"), and the error's setup hints sent agents into the machine's DSH homes -- in
wave 18 they read the lab's credential store into their transcripts.

So while an agent works (`model.DshModelClient.complete`), the run's process serves a
folder beside the agent's tool home (`serve`). `refactory run` in the shell sees it
(`delegate`), leaves the command there, and prints what the run's process prints while
it runs the command with its own environment -- the same DSH home and model route the
run itself uses. The shell needs no profile, model or key. Only `run` is served.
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
#: Refreshed by `serve` while it answers; `delegate` trusts a service seen this recently.
ALIVE = "alive"
ALIVE_S = 10.0
#: How long one served command may run.
COMMAND_TIMEOUT_S = 4 * 3600
#: How long the shell waits for the run's process to pick a command up.
PICKUP_TIMEOUT_S = 30.0


def requests_dir(tool_home: str | os.PathLike[str]) -> Path:
    return Path(tool_home).parent / REQUESTS


def _command(argv: list[str]) -> list[str]:
    """The run's own `refactory` command: the one installed beside its Python."""
    import shutil

    beside = Path(sys.executable).with_name("refactory")
    return [str(beside) if beside.is_file() else (shutil.which("refactory") or "refactory"), *argv]


@contextlib.contextmanager
def serve(tool_home: str | os.PathLike[str] | None) -> Iterator[None]:
    """Answer the agent shell's `refactory run` commands while the agent works."""
    if tool_home is None:
        yield
        return
    folder = requests_dir(tool_home)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / ALIVE).touch()
    except OSError:
        yield
        return
    stop = threading.Event()

    def loop() -> None:
        while not stop.is_set():
            with contextlib.suppress(OSError):
                (folder / ALIVE).touch()
            for request in sorted(folder.glob("*.request")):
                if stop.is_set():
                    break
                _answer(folder, request, stop)
            stop.wait(0.5)

    thread = threading.Thread(target=loop, name="agent-run-service", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)
        with contextlib.suppress(OSError):
            (folder / ALIVE).unlink()


def _valid(request: dict[str, Any]) -> str:
    argv = request.get("argv")
    if not (isinstance(argv, list) and argv and all(isinstance(a, str) for a in argv)):
        return "the command was not readable"
    if argv[0] != "run":
        return f"only `refactory run` is run for an agent's shell, not `refactory {argv[0]}`"
    if not Path(str(request.get("cwd") or "")).is_dir():
        return "its working folder does not exist"
    project = str(request.get("project") or "")
    if project and not Path(project).is_dir():
        return f"its project folder {project} does not exist"
    return ""


def _answer(folder: Path, request: Path, stop: threading.Event) -> None:
    name = request.name[: -len(".request")]
    running = folder / f"{name}.running"
    try:
        request.rename(running)
        body = json.loads(running.read_text())
    except (OSError, ValueError):
        body = {}
    log, done = folder / f"{name}.log", folder / f"{name}.result"
    problem = _valid(body) if isinstance(body, dict) else "the command was not readable"
    code = 2
    with open(log, "a", encoding="utf-8") as out:
        if problem:
            out.write(f"refactory: {problem}.\n")
        else:
            env = dict(os.environ)
            if body.get("project"):
                env["REFACTORY_PROJECT"] = str(body["project"])
            try:
                proc = subprocess.Popen(_command(list(body["argv"])), cwd=str(body["cwd"]), env=env,
                                        stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                deadline = time.monotonic() + COMMAND_TIMEOUT_S
                while proc.poll() is None:
                    if stop.is_set() or time.monotonic() > deadline:
                        proc.terminate()
                        with contextlib.suppress(subprocess.TimeoutExpired):
                            proc.wait(timeout=30)
                        if proc.poll() is None:
                            proc.kill()
                        out.write("refactory: the command was stopped before it finished.\n")
                        break
                    time.sleep(0.5)
                code = proc.returncode if proc.returncode is not None else 1
            except OSError as exc:
                out.write(f"refactory: the run's process could not start the command: {exc}\n")
    partial = folder / f"{name}.partial"
    partial.write_text(json.dumps({"code": code}))
    partial.replace(done)
    running.unlink(missing_ok=True)


def _live(folder: Path) -> bool:
    try:
        return time.time() - (folder / ALIVE).stat().st_mtime < ALIVE_S
    except OSError:
        return False


def delegate(argv: list[str]) -> int | None:
    """From an agent's shell: have the run's process run ``refactory <argv>``.

    None when this shell has no live service (not an agent's shell, or not while its
    agent works): the command then runs here as before."""
    if not argv or argv[0] != "run":
        return None
    home = (os.environ.get("DSH_HOME") or "").strip()
    if not home:
        return None
    folder = requests_dir(home)
    if not _live(folder):
        return None
    name = uuid.uuid4().hex
    request, done, log = (folder / f"{name}{suffix}" for suffix in (".request", ".result", ".log"))
    partial = folder / f"{name}.partial-request"
    partial.write_text(json.dumps({"argv": list(argv), "cwd": os.getcwd(),
                                   "project": os.environ.get("REFACTORY_PROJECT", "")}))
    partial.replace(request)
    started = time.monotonic()
    while request.exists() and time.monotonic() - started < PICKUP_TIMEOUT_S:
        time.sleep(0.2)
    if request.exists():
        request.unlink(missing_ok=True)
        print("refactory: the build's own process did not pick up this command.", file=sys.stderr)
        return 2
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
        time.sleep(0.5)
    try:
        code = int(json.loads(done.read_text()).get("code", 2))
    except (OSError, ValueError):
        code = 2
    for leftover in (done, log):
        leftover.unlink(missing_ok=True)
    return code
