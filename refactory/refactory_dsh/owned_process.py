"""Settle an owned CLI through its shutdown lifecycle before returning failure."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

# Inactivity grace: how long (seconds) the shutdown waits with no process
# activity before killing it.  Activity is measured through /proc/<pid>/stat
# CPU counters (Linux) with a wall-clock fallback on other platforms.
SHUTDOWN_GRACE_S = 10


class EvaluationStopped(SystemExit):
    """An evaluation ended by a stop (``Run.evaluate_many``'s stop event).

    Raised instead of returning a result, so nothing is recorded for it. A
    ``SystemExit`` so every passthrough that lets a stop through lets it through.
    """

    def __init__(self, detail: str = "the evaluation was stopped") -> None:
        super().__init__(143)
        self.detail = detail

    def __str__(self) -> str:
        return self.detail


class StoppableGate:
    """An item gate that refuses new items once ``event`` is set.

    Wraps the walker's run-wide item semaphore for one ``evaluate_many`` call:
    an item that has not started raises ``EvaluationStopped`` instead of
    starting; one in flight finishes, and ``check`` then ends the evaluation.
    """

    def __init__(self, gate: Any, event: threading.Event) -> None:
        self._gate = gate
        self._event = event

    def check(self) -> None:
        if self._event.is_set():
            raise EvaluationStopped("the evaluation was stopped before it finished")

    def acquire(self, *args: Any, **kwargs: Any) -> bool:
        self.check()
        acquired = self._gate.acquire(*args, **kwargs)
        if acquired and self._event.is_set():
            self._gate.release()
            self.check()
        return acquired

    def release(self) -> None:
        self._gate.release()

    def report_item(self, duration_s: float, *, throttled: bool = False,
                    item_id: str = "") -> None:
        report = getattr(self._gate, "report_item", None)
        if report is not None:
            report(duration_s, throttled=throttled, item_id=item_id)

    def get_item_duration(self, item_id: str) -> float:
        fn = getattr(self._gate, "get_item_duration", None)
        return fn(item_id) if fn is not None else 0.0

    def record_item_duration(self, item_id: str, duration_s: float) -> None:
        fn = getattr(self._gate, "record_item_duration", None)
        if fn is not None:
            fn(item_id, duration_s)


@contextmanager
def termination_as_exit() -> Iterator[None]:
    """Let a CLI's default SIGTERM path unwind its owned subprocess first: on the main
    thread, while SIGTERM still has its default action, it raises ``SystemExit(128 +
    signum)`` instead, so ``finally`` blocks and context managers end what they own (a
    pool's threads, a child's process) before the process exits. Elsewhere it changes
    nothing. Public: a pack that owns threads or processes enters it as core does."""
    main = threading.current_thread() is threading.main_thread()
    previous = signal.getsignal(signal.SIGTERM) if main else None
    changed = main and previous == signal.SIG_DFL

    def terminate(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    if changed:
        signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        if changed:
            signal.signal(signal.SIGTERM, previous)


#: The name core's callers import it by.
_termination_as_exit = termination_as_exit


def _process_cpu(pid: int) -> int | None:
    """Sum of user+system CPU ticks from /proc, or None when unavailable."""
    try:
        with open(f'/proc/{pid}/stat') as fh:
            fields = fh.read().split()
            return int(fields[13]) + int(fields[14])
    except (OSError, IndexError, ValueError):
        return None


def shutdown(proc: subprocess.Popen, *, label: str = 'model runtime') -> None:
    """Request runtime-owned disposal; a forced exit reports unconfirmed cleanup.

    Only this direct process is signalled. The selected runtime owns its managed
    tool processes. No PID discovery or unrelated process groups are involved.

    The grace period is *inactivity-based*: the process is killed after
    ``SHUTDOWN_GRACE_S`` of zero CPU activity (measured via ``/proc``), not
    after a fixed wall-clock timeout. On platforms without ``/proc`` the
    grace degrades to wall-clock.
    """
    try:
        proc.terminate()
    except ProcessLookupError:
        pass
    prev_cpu = _process_cpu(proc.pid)
    last_activity = time.monotonic()
    try:
        while True:
            try:
                proc.wait(timeout=1)
                return
            except subprocess.TimeoutExpired:
                pass
            cur_cpu = _process_cpu(proc.pid)
            if cur_cpu is not None and prev_cpu is not None and cur_cpu != prev_cpu:
                last_activity = time.monotonic()
                prev_cpu = cur_cpu
            if time.monotonic() - last_activity >= SHUTDOWN_GRACE_S:
                break
    except KeyboardInterrupt:
        # A second interrupt while it shuts down: the person will not wait. Left running,
        # the child -- in a session of its own -- outlived the owner.
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        raise
    proc.kill()
    try:
        proc.communicate(timeout=1)
    except subprocess.TimeoutExpired:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        proc.wait(timeout=1)
    raise RuntimeError(
        f'{label} did not finish shutdown within {SHUTDOWN_GRACE_S}s of '
        'inactivity; forced exit; child cleanup unconfirmed; not retried'
    )


#: What a person reads when their Ctrl-C reaches an owner. The child runs in a session of
#: its own, so the interrupt reaches the owner alone, which asks the child to shut down and
#: waits; the child may print on while it finishes, and silence read as "ignored".
STOPPING = ("\nrefactory: stopping -- the run was asked to shut down and is finishing what it "
            "was doing; press Ctrl-C again to stop it now.\n")


def end_owned(proc: subprocess.Popen, error: BaseException, *, label: str) -> None:
    """End an owned child after ``error`` interrupted the wait for it (`shutdown`); a
    person's Ctrl-C is told first that the run is stopping, not ignored (`STOPPING`)."""
    if isinstance(error, KeyboardInterrupt):
        sys.stderr.write(STOPPING)
        sys.stderr.flush()
    shutdown(proc, label=label)


#: Grace period before ending a process whose stop condition holds.
#: Long enough for the coordinator's final report to be written.
STOP_CONDITION_GRACE_S = 60


def run_owned(argv: list[str], *, timeout: float | None = None,
              label: str = 'DSH runtime',
              stop_condition: Any | None = None,
              **kwargs: Any) -> subprocess.CompletedProcess:
    """Run one owned CLI, preserving inherited terminal I/O and failure truth.

    POSIX isolates its signals so a terminal interrupt reaches this owner once;
    the owner forwards a single shutdown request and awaits disposal. CLI calls
    on the main thread also unwind default SIGTERM. Existing custom/ignored
    handlers and worker-thread signal policy remain the caller's responsibility.

    When *stop_condition* is given (a callable returning bool), it is polled
    after each wait interval. When it returns True, the process's stdin is
    closed (sending EOF to the coordinator), a grace period is waited, and if
    the process has not exited, it is terminated the same way a timeout ends it.
    """
    import time as _time
    with _termination_as_exit():
        proc = subprocess.Popen(argv, start_new_session=os.name == 'posix', **kwargs)
        try:
            if stop_condition is not None:
                stdout, stderr = _communicate_with_stop(
                    proc, timeout=timeout, stop_condition=stop_condition, label=label)
            else:
                stdout, stderr = proc.communicate(timeout=timeout)
        except BaseException as error:
            end_owned(proc, error, label=label)
            raise
    return subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)


def _communicate_with_stop(proc: subprocess.Popen, *, timeout: float | None,
                           stop_condition: Any, label: str) -> tuple[Any, Any]:
    """Poll stop_condition while waiting for the process; end it on terminal status.

    The condition must hold for the entire grace period: a status that goes
    failed -> executing during that window (a node retry) does not end the owner.
    """
    import time as _time

    deadline = _time.monotonic() + timeout if timeout else None
    poll_interval = 1.0
    while proc.poll() is None:
        if deadline is not None and _time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(proc.args, timeout)
        # Check stop condition
        try:
            should_stop = stop_condition()
        except Exception:
            should_stop = False
        if should_stop:
            # Wait the grace period; the process may exit on its own
            try:
                proc.wait(timeout=STOP_CONDITION_GRACE_S)
                break  # exited during grace period
            except subprocess.TimeoutExpired:
                pass
            # Re-check: only stop if the condition still holds after the full
            # grace period.  A transient failed -> executing transition (a node
            # retry) resets the condition and keeps the owner alive.
            try:
                still_stopped = stop_condition()
            except Exception:
                still_stopped = False
            if not still_stopped:
                continue  # condition no longer holds; keep polling
            # Still terminal after full grace period — close stdin and terminate
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    shutdown(proc, label=label)
                except RuntimeError:
                    pass
            break
        try:
            proc.wait(timeout=min(poll_interval, (deadline - _time.monotonic()) if deadline else poll_interval))
        except subprocess.TimeoutExpired:
            continue
    return None, None
