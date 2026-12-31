"""Running ops in child processes, timeouts, kills."""

from __future__ import annotations

import importlib
import io
import multiprocessing
import os
import signal
import sys
import threading
import time
import traceback as traceback_mod
from pathlib import Path
from typing import Any

from refactory_dsh import activity

from ..graph import Graph
from .context import RunContext

# Gap 20 / correction C: the spine's RUN_WARNING pattern (execute.ts:166).
import re as _re_mod
_RUN_WARNING_RE = _re_mod.compile(r"^(?:[\w.-]+:\s*)?run warning:\s*\S", _re_mod.IGNORECASE)


def _emit_run_warnings(workdir: Path, node_id: str, stderr: str) -> None:
    """Emit ``run_warning`` events for stderr lines that match the spine's pattern.

    The spine (execute.ts:177-178, index.ts:1681-1683) scans an op's stderr for
    lines matching ``/^(?:[\\w.-]+:\\s*)?run warning:\\s*\\S/i`` and journals each as
    a ``run_warning`` event.  The walker captures stderr from child-process ops
    and calls this helper after a successful dispatch.
    """
    if not stderr:
        return
    from refactory_dsh.live import emit as _emit_event
    for line in stderr.split("\n"):
        stripped = line.strip()
        if _RUN_WARNING_RE.match(stripped):
            _emit_event(workdir, "run_warning", node_id=node_id,
                        state="warning", summary=stripped)


# ── forkserver context (module-level, shared across all Executor instances) ──
_forkserver_ctx = multiprocessing.get_context("forkserver")
_forkserver_modules: set[str] = set()
# Lock for thread-safe manipulation of __main__.__file__ during child.start().
# Concurrent fork-branch threads must not race on the process-wide global.
_main_file_lock = threading.Lock()


def _has_own_libraries(target: str) -> bool:
    """Whether ``target``'s package declares libraries of its own (`package_env`): its
    modules are imported only in the step's process, with them first on the path."""
    from refactory_dsh import package_env

    package_dir = package_env.package_dir_for(target)
    return package_dir is not None and package_env.requirements_file(package_dir) is not None


def _ensure_forkserver_preload(graph: Graph) -> None:
    """Collect modules from the graph's ops and fn gates and preload them.

    The forkserver is a separate single-threaded process; forking from it is
    safe while the walker runs fork branches on threads.  It has the same
    picklable-arguments contract as spawn.

    ``set_forkserver_preload`` is idempotent before the server starts and is a
    hint afterwards (the server restarts with the updated list if it dies).
    """
    global _forkserver_modules
    modules: set[str] = {"refactory_dsh.nn.executor", "refactory_dsh.run"}
    for node in graph.nodes.values():
        for target in (node.call, node.evaluator):
            if not target:
                continue
            if ":" in target:
                mod_name = target.partition(":")[0]
            else:
                mod_name = target.rpartition(".")[0]
            if mod_name and not _has_own_libraries(target):
                modules.add(mod_name)
    if not modules.issubset(_forkserver_modules):
        _forkserver_modules = _forkserver_modules | modules
        _forkserver_ctx.set_forkserver_preload(sorted(_forkserver_modules))


def _ask_model(model: Any, prompt: str, *, system: str, workdir: Path,
               confine: bool = False, cwd: Path | None = None,
               env: dict[str, str | None] | None = None) -> str:
    """One completion, telling the client where the node's artifacts belong.

    ``workdir`` is not part of the vendored ``ModelClient`` protocol — the optimizer
    needs only text back — so a client that does not accept it is asked without it. The
    client that spawns an agent has to know: that agent has tools and writes files with
    relative paths, and a completion run from the checkout writes a node's artifacts
    into the repository. The reviewing nodes did exactly that, leaving the run's own
    `reviews/` empty while the QA synthesis read nothing.

    ``confine``, ``cwd`` and ``env`` confine a non-workspace agent to the run directory
    (`workers.permission_patch`).
    """
    import inspect

    kwargs: dict[str, Any] = {"system": system}
    try:
        parameters = inspect.signature(model.complete).parameters
    except (TypeError, ValueError):  # pragma: no cover - a builtin or a stub
        parameters = {}
    if "workdir" in parameters:
        kwargs["workdir"] = workdir
    if confine and "confine" in parameters:
        kwargs["confine"] = True
    if cwd is not None and "cwd" in parameters:
        kwargs["cwd"] = cwd
    if env is not None and "env" in parameters:
        kwargs["env"] = env
    return str(model.complete(prompt, **kwargs))


def _package_root_for(callable_target: str) -> Path | None:
    """The package root for a callable target like ``refactory_packages.pkg.ops:fn``."""
    module = callable_target.partition(":")[0] if ":" in callable_target else callable_target.rpartition(".")[0]
    parts = module.split(".")
    if len(parts) >= 2 and parts[0] == "refactory_packages":
        try:
            pkg = importlib.import_module(f"{parts[0]}.{parts[1]}")
            init = getattr(pkg, "__file__", None)
            if init:
                return Path(init).resolve().parent
        except Exception:
            pass
    return None


class _ShieldedChild:
    """A shielded op's process (`start_shielded`), with what the walker uses of a
    multiprocessing child: its pid (it leads a session of its own), join, is_alive,
    terminate and kill."""

    def __init__(self, proc: Any, stderr: Any) -> None:
        self._proc = proc
        self._stderr = stderr
        self.pid = proc.pid
        # In a watched run a stopped run ends this group (`activity.end_recorded`). Recorded
        # here, by the pid the shield's process has outside it: inside, the op's pid is its
        # own namespace's.
        self._record = activity.record_process(pid=proc.pid)

    def join(self, timeout: float | None = None) -> None:
        import subprocess

        try:
            self._proc.wait(timeout)
        except subprocess.TimeoutExpired:
            return
        activity.forget_process(self._record)
        self._record = None
        self._replay()

    def is_alive(self) -> bool:
        return self._proc.poll() is None

    def terminate(self) -> None:
        self._proc.terminate()

    def kill(self) -> None:
        self._proc.kill()

    def _replay(self) -> None:
        """Pass on what the process wrote to stderr outside the op's own capture (the
        shield's refusal, a subprocess's output), once, and keep its tail."""
        if self._stderr is None:
            return
        try:
            self._stderr.seek(0)
            text = self._stderr.read().decode(errors="replace")
            self._stderr.close()
        except (OSError, ValueError):
            text = ""
        self._stderr = None
        self.stderr_tail = text[-2000:].strip()
        if text:
            sys.stderr.write(text)
            sys.stderr.flush()

    stderr_tail = ""


def package_environment(env: dict[str, str]) -> dict[str, str]:
    """``env`` as a package's code may have it: without credential-like variables
    (`sandbox.drop_credentials`, a provider's declared key variable among them), keeping
    the ones the package was granted by name (``secrets.GRANTED_ENV``, which is kept too:
    made here and again where the op starts, it comes out the same)."""
    from refactory_dsh.sandbox import drop_credentials
    from refactory_dsh.secrets import GRANTED_ENV

    granted = {name: env[name] for name in (GRANTED_ENV, *(env.get(GRANTED_ENV) or "").split(":"))
               if name in env}
    return {**drop_credentials(env), **granted}


def start_shielded(runner: tuple[str, ...], args_dict: dict[str, Any]) -> tuple[Any, Any]:
    """Start one op behind the shield (`run_confine.code_runner`'s ``runner``): a fresh
    interpreter under it runs `_op_child_target` with ``args_dict``, reporting on the
    connection returned beside it, as a forkserver child does.

    A forkserver child cannot be put behind the shield: the shield is a program in front
    of a command (bubblewrap, or Landlock's launcher in namespaces of its own), so the op
    gets a process of its own, as each op on the spine has (``python -m refactory_dsh.run``).
    """
    import subprocess
    import tempfile
    from multiprocessing.connection import Connection

    stderr = tempfile.TemporaryFile()
    here = str(Path(__file__).resolve().parents[3])
    code = (f"import sys; sys.path.insert(0, {here!r}); "
            "from refactory_dsh.nn.executor.op_child import shielded_main; shielded_main()")
    # Its standard input and output carry the conversation: every program the shield puts
    # in front of the op hands those on (pasta, which gives a package its declared network,
    # closes any other descriptor).
    # What the shield's own process is started with is what /proc shows of it, and what
    # the op is sent is what its call frames hold: both are the environment package code
    # may have (`package_environment`), made here, outside the shield.
    args_dict["env_snapshot"] = started_with = package_environment(
        dict(args_dict.get("env_snapshot") or os.environ))
    proc = subprocess.Popen([*runner, sys.executable, "-c", code],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                            env=started_with, start_new_session=True)
    child = _ShieldedChild(proc, stderr)
    conn = _Duplex(Connection(os.dup(proc.stdout.fileno()), writable=False),
                   Connection(os.dup(proc.stdin.fileno()), readable=False))
    proc.stdin.close()
    proc.stdout.close()
    try:
        # The path first, on its own: what follows is unpickled with it in place.
        conn.send(list(sys.path))
        conn.send(args_dict)
    except (BrokenPipeError, ConnectionResetError, OSError):
        pass  # it died before reading: the walker finds no report and says so
    except BaseException:
        conn.close()
        _kill_op_child(child)
        raise
    return child, conn


class _Duplex:
    """Two one-way connections as the one the walker talks to an op's child through.

    The report (child → driver) is JSON, not pickle: a shielded child's report must
    not be able to run code in the driver on decode.  The initial sends (driver →
    child) stay as pickle because the driver is trusted.
    """

    def __init__(self, reader: Any, writer: Any) -> None:
        self._reader, self._writer = reader, writer

    def send(self, value: Any) -> None:
        self._writer.send(value)

    def recv(self) -> Any:
        return self._reader.recv()

    def send_json(self, value: Any) -> None:
        """Write a length-prefixed JSON message (no pickle, no code execution on decode)."""
        import json as _json
        import struct

        data = _json.dumps(value, default=str).encode()
        fd = self._writer.fileno()
        os.write(fd, struct.pack("!I", len(data)))
        os.write(fd, data)

    def recv_json(self) -> Any:
        """Read a length-prefixed JSON message (no pickle, no code execution on decode)."""
        import json as _json
        import struct

        fd = self._reader.fileno()
        header = b""
        while len(header) < 4:
            chunk = os.read(fd, 4 - len(header))
            if not chunk:
                raise EOFError("shielded child closed the report channel")
            header += chunk
        length = struct.unpack("!I", header)[0]
        data = b""
        while len(data) < length:
            chunk = os.read(fd, min(65536, length - len(data)))
            if not chunk:
                raise EOFError("shielded child closed mid-report")
            data += chunk
        return _json.loads(data)

    def poll(self, timeout: float | None = 0.0) -> bool:
        return self._reader.poll(timeout)

    def close(self) -> None:
        for end in (self._reader, self._writer):
            try:
                end.close()
            except OSError:
                pass


def shielded_main() -> None:
    """The process `start_shielded` starts: take the parent's path and the op's arguments
    from its standard input, run the op, report on its standard output. Whatever the op's
    own programs print to standard output goes to standard error instead: the report's
    channel is the report's alone."""
    from multiprocessing.connection import Connection

    conn = _Duplex(Connection(os.dup(0), writable=False), Connection(os.dup(1), readable=False))
    os.dup2(2, 1)
    os.close(0)
    sys.path[:] = conn.recv()
    _op_child_target(conn, conn.recv(), own_session=False)


def _op_child_target(conn: Any, args_dict: dict[str, Any], *, own_session: bool = True) -> None:
    """Target for the child process that runs one op or fn gate, and then exits.

    One child per call, so an op that crashes, hangs or leaves state behind cannot
    affect the next one: the interpreter is the parent's as it is at this dispatch.
    The parent kills the child's whole process group at the node's deadline.
    ``own_session=False`` for a shielded child, which the shield's own process leads.
    """
    if own_session:
        os.setsid()

    def _sigterm_handler(signum: int, frame: Any) -> None:
        raise SystemExit(f"terminated by signal {signum}")
    signal.signal(signal.SIGTERM, _sigterm_handler)

    record = None
    try:
        # Apply the parent's environment snapshot: the forkserver child inherits
        # the forkserver's env (created once), but the parent may have set vars
        # (e.g. via monkeypatch.setenv in tests) that the child needs to see.
        env_snapshot = args_dict.get("env_snapshot")
        if env_snapshot:
            from refactory_dsh.package_env import ROOT_PACKAGE

            target = args_dict.get("callable_target", "")
            module = target.partition(":")[0] if ":" in target else target.rpartition(".")[0]
            if module.split(".")[0] == ROOT_PACKAGE:
                env_snapshot = package_environment(env_snapshot)
            os.environ.clear()
            os.environ.update(env_snapshot)
            # The op's caller holds no copy of what it was started with: an op can walk
            # up its call frames.
            args_dict.pop("env_snapshot", None)
        # In a watched run (`activity.WATCH_ENV`) this child, which leads a session of
        # its own, records its group, so a stopped run can end it. A shielded child's
        # group is recorded by the walker (`_ShieldedChild`).
        record = activity.record_process() if own_session else None
        # The child imports what an op names on its own: the forkserver started with the
        # parent's sys.path. A workspace package installed since then is picked up here.
        for pkg_name, pkg_paths in args_dict.get("_package_paths", {}).items():
            pkg = importlib.import_module(pkg_name)
            pkg.__path__ = list(pkg_paths)
            if pkg_name == "refactory_packages" and pkg_paths:
                os.environ["_REFACTORY_WORKSPACE_PATHS"] = os.pathsep.join(pkg_paths)
        importlib.invalidate_caches()
        # SWEEP-3: Run ops in the run directory, matching the spine (execute.ts:204).
        # Set REFACTORY_PROJECT so project_for_nodes() still resolves to the
        # launcher rather than the run directory after the chdir.
        if not os.environ.get("REFACTORY_PROJECT"):
            os.environ["REFACTORY_PROJECT"] = os.getcwd()
        os.chdir(args_dict["workdir"])

        try:
            from refactory_dsh.budgets import ENV_LEDGER, RunBudget

            ledger = args_dict.get("budget_ledger")
            if ledger is None:
                os.environ.pop(ENV_LEDGER, None)
            else:
                os.environ[ENV_LEDGER] = ledger

            # SWEEP-5: ctx.model for ops is None, matching the spine (run.py:314,
            # 344-365) and the documented op API (create_ops.py:126).
            ctx = RunContext(
                Path(args_dict["workdir"]), knobs=args_dict["knobs"],
                facts=args_dict["facts"], task=args_dict["task"],
                memory=args_dict["memory"],
                verdicts=args_dict["verdicts"], enforce_writes=args_dict["enforce_writes"],
            )
            ctx.node_id = args_dict["node_id"]
            ctx.iteration = args_dict["iteration"]
            ctx.attempt = int(args_dict.get("attempt") or 1)
            ctx._declared = tuple(args_dict.get("writes", ()))
            ctx._declared_reads = tuple(args_dict.get("reads", ()))
            ctx._declared_facts = tuple(args_dict.get("produces", ()))
            ctx.read_renames = dict(args_dict.get("read_renames") or {})
            ctx.write_renames = dict(args_dict.get("write_renames") or {})
            ctx.fact_renames = dict(args_dict.get("fact_renames") or {})
            ctx.knob_renames = dict(args_dict.get("knob_renames") or {})
            ctx.snippet = args_dict.get("snippet")

            # Open the same shared ledger the parent holds, so an op that records usage
            # is charged once, in this run (dm-173).
            ctx.budget = RunBudget.from_path(ledger) if ledger else None

            from ..resolve import resolve

            from refactory_dsh import package_env

            package_env.activate_for(args_dict["callable_target"])
            fn = resolve(args_dict["callable_target"])
            # The run's model context, for an op that declares it calls the run's model
            # (`op_model`); every other op's environment is left as it was.
            from refactory_dsh import op_model

            run_model = args_dict.pop("run_model", None)
            if run_model and op_model.declared(fn):
                import json as _json

                os.environ[op_model.ENV] = _json.dumps(run_model, separators=(",", ":"))
            # Gap 20 / correction C: capture stderr so run_warning lines can
            # be emitted by the parent, matching the spine (execute.ts:177-178).
            # SWEEP-4: also capture stdout so the parent can extract fn-gate
            # feedback the same way the spine does (execute.ts:148-157).
            _old_stderr = sys.stderr
            _old_stdout = sys.stdout
            _capture_stderr = _MarkedCapture()
            _capture_stdout = _MarkedCapture()
            sys.stderr = _capture_stderr
            sys.stdout = _capture_stdout
            try:
                result = fn(ctx)
            except BaseException as op_exc:
                from refactory_dsh.secrets import expected_unreachable
                _pkg_root = _package_root_for(args_dict.get("callable_target", ""))
                if expected_unreachable(op_exc, _pkg_root):
                    result = None
                else:
                    raise
            finally:
                sys.stderr = _old_stderr
                sys.stdout = _old_stdout
            _captured_stderr = _capture_stderr.getvalue()
            _captured_stdout = _capture_stdout.getvalue()

            _report = ("ok", {
                "result": result,
                "facts": dict(ctx.facts),
                "writes_made": list(ctx.writes_made),
                "_produced": list(ctx._produced),
                "_stderr": _captured_stderr,
                "_stdout": _captured_stdout,
            })
            (conn.send_json if not own_session else conn.send)(_report)
        except SystemExit:
            raise  # propagate SIGTERM
        except BaseException as exc:
            # Include any stderr and stdout captured before the exception for
            # error diagnosis: an op that prints and then raises is exactly the
            # run whose diagnostics are wanted.
            try:
                from refactory_dsh.step_errors import keep as _keep_step_error
                _keep_step_error(args_dict["workdir"], args_dict["node_id"], exc)
            except Exception:
                pass
            try:
                _err_stderr = _capture_stderr.getvalue()
            except Exception:
                _err_stderr = ""
            try:
                _err_stdout = _capture_stdout.getvalue()
            except Exception:
                _err_stdout = ""
            _report = ("error", {
                "type": type(exc).__qualname__,
                "module": type(exc).__module__,
                "message": str(exc),
                "traceback": "".join(traceback_mod.format_exception(exc)),
                "_stderr": _err_stderr,
                "_stdout": _err_stdout,
            })
            (conn.send_json if not own_session else conn.send)(_report)
    finally:
        activity.forget_process(record)
        conn.close()


class _MarkedCapture(io.StringIO):
    """An op child's captured output, which a watched run counts as work as it is
    written (`activity.mark`), as the spine's node runner does."""

    def write(self, text: str) -> int:
        activity.mark()
        return super().write(text)


def _finish_op_child(child: Any) -> None:
    """Reap a child that has reported, killing it if it is still there.

    An op that returns with a non-daemon thread still running keeps its child alive,
    and multiprocessing joins every child at interpreter exit: the run would hang after
    the node that caused it. So a child that outlives its grace is killed like a
    timed-out one.
    """
    child.join(timeout=1)
    if child.is_alive():
        _kill_op_child(child)


def _kill_op_child(child: Any) -> None:
    """Stop one op's process group: terminate, grace, then kill whatever is left.

    The grace waits on the group rather than on the child: polling the child would reap
    the leader, freeing its pid, and the kill below names the group by that pid.
    """
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except (ProcessLookupError, OSError):
        try:
            child.terminate()
        except OSError:
            pass
    grace_until = time.monotonic() + 5
    while time.monotonic() < grace_until:
        try:
            os.killpg(child.pid, 0)  # the group is still there, and so is its id
        except OSError:
            break
        time.sleep(0.05)
    # The leader may have exited on TERM while a descendant ignored it: kill the group
    # anyway, before the join that would free the pid.
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except (ProcessLookupError, OSError):
        if child.is_alive():
            try:
                child.kill()
            except OSError:
                pass
    child.join(timeout=5)
