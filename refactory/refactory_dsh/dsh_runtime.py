"""Evaluate a candidate on DSH instead of the Python walker.

The walker is a debug runtime: it makes the outer loop fast, and fast iteration is
what found every bug so far. DSH is the runtime that ships. Both score a mode the
same way, and the equivalence tests are what keep that true.

The boundary is deliberate and is the whole point:

- **DSH produces facts on disk.** The lowered graph's nodes run and leave a
  `facts.json` behind, because the IR's nodes do not have facts.
- **Python turns the facts into a number.** `score()` stays a method on the class,
  out of the graph, so no proposal can reach it.

That is why `fact_produced` is the runtime boundary contract and not only a safety
check: it says "when the run ends, these facts exist", which is exactly what is
needed to score a run that DSH executed.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Thread
from typing import Any, Callable

from refactory_dsh import activity, lowering
from refactory_dsh.nn import RunResult
from refactory_dsh.paths import REPO_ROOT, dsh_command, require_build, venv_bin
from refactory_dsh.run import FACTS

#: What the CEO is asked to do. A deterministic mode needs the CEO only to advance
#: the cursor; the bundle mounts the spine with `executeCommands: true`, so the
#: nodes themselves run in-process.
TASK = "Read current user steering before advancing; honor requested pause boundaries, then use wf_next to execute the graph."

#: Wall-clock ceiling for one inner run on DSH.
DEFAULT_TIMEOUT_S = 900


@dataclass
class DshRun:
    """What a DSH evaluation produced."""

    facts: dict[str, Any]
    workdir: Path
    returncode: int
    stdout: str = ""
    stderr: str = ""
    duration_s: float = 0.0
    best_score: float | None = None
    #: What stopped the run before it finished: ``'inactivity'`` or ``'backstop'``,
    #: or ``None`` when no timeout fired.
    timeout_kind: str | None = None


#: Spine runs in flight in this process, so a stop that reaches the main thread
#: while pool threads run them (``Run.evaluate_many``) can shut them down: they
#: start in their own session, and only a main-thread run installs the SIGTERM
#: handler that would unwind them.
_TRACKED_RUNS: set[subprocess.Popen] = set()
_TRACKED_LOCK = threading.Lock()


def track_run(process: subprocess.Popen) -> None:
    """Track ``process`` as an in-flight spine run (see ``shutdown_tracked_runs``)."""
    with _TRACKED_LOCK:
        _TRACKED_RUNS.add(process)


def untrack_run(process: subprocess.Popen) -> None:
    with _TRACKED_LOCK:
        _TRACKED_RUNS.discard(process)


def shutdown_tracked_runs() -> int:
    """Ask every tracked spine run to shut down and wait for it; return how many.

    Each gets SIGTERM (its own disposal path), then the shutdown grace; one
    still running after it is killed.
    """
    from refactory_dsh.owned_process import SHUTDOWN_GRACE_S
    with _TRACKED_LOCK:
        running = [proc for proc in _TRACKED_RUNS if proc.poll() is None]
    for proc in running:
        try:
            proc.terminate()
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + SHUTDOWN_GRACE_S
    for proc in running:
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
    return len(running)


def _run_group(process: subprocess.Popen) -> int | None:
    """The process group a DSH child leads, read as it starts, or ``None``.

    The child is started in a session of its own (``start_new_session``), so its group
    id is its pid. Anything else -- not POSIX, a child already gone or with no pid, a
    group that is not the child's own or is this process's -- is ``None``, and
    `_kill_run_group` then signals nothing: cleanup bookkeeping never fails a run.
    """
    pid = getattr(process, "pid", None)
    if os.name != "posix" or not isinstance(pid, int) or pid <= 0:
        return None
    try:
        group = os.getpgid(pid)
    except OSError:
        return None
    return group if group == pid and group != os.getpgrp() else None


def _kill_run_group(group: int | None) -> None:
    """End what is left of a stopped DSH child's process group (`_run_group`).

    The group holds what the child started that did not leave it -- its shell and node
    commands, with a runtime that keeps them there. `owned_process.shutdown` asks only
    the child to stop; a child that exits without ending its commands leaves them
    running with no parent. A group id is not reused while any member is alive, so
    nothing outside the run is signalled (`activity.end_groups`).
    """
    if group is not None:
        activity.end_groups([group])


#: How long a stopped or finished run waits, in all, for its output readers to reach the
#: end of the child's pipes. A descendant that left the child's process group (a worker
#: in a session of its own) can hold them open for as long as it runs; the readers are
#: daemon threads and are left to end with it.
READERS_GRACE_S = 5.0


def _stop_run(process: subprocess.Popen, group: int | None, watch: Path | None) -> bool:
    """Stop a DSH child promptly, however it behaves; return whether it had to be killed.

    The child is asked first (SIGTERM), so DSH ends its workers by its own disposal, and
    given at most ``owned_process.SHUTDOWN_GRACE_S`` to exit. Then, whether it exited or
    not, its whole process group and every group the run's node commands and workers
    recorded are ended (`activity.end_groups`: SIGTERM, then SIGKILL), and a child still
    there is killed. Nothing here reads, waits on or closes the child's pipes: the run's
    reader threads own them, and closing one a reader is blocked on waits for that
    reader -- that is, for whatever still holds the pipe, a model session included.
    """
    from refactory_dsh import owned_process

    try:
        process.terminate()
    except ProcessLookupError:
        pass
    forced = False
    try:
        process.wait(timeout=owned_process.SHUTDOWN_GRACE_S)
    except subprocess.TimeoutExpired:
        forced = True
    try:
        _kill_run_group(group)
        activity.end_recorded(watch)
    finally:
        if process.poll() is None:
            forced = True
            try:
                process.kill()
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
    return forced


def _join_readers(readers: list[Thread]) -> None:
    """Wait for the output readers, at most ``READERS_GRACE_S`` in all."""
    deadline = time.monotonic() + READERS_GRACE_S
    for reader in readers:
        reader.join(timeout=max(0.0, deadline - time.monotonic()))


def run_on_dsh(
    state: dict[str, Any],
    workdir: Path,
    *,
    name: str = "mode",
    timeout_s: int = DEFAULT_TIMEOUT_S,
    repo_root: Path | None = None,
    on_output: Callable[[str], None] | None = None,
    model: Any = None,
    item_slots_dir: str | None = None,
    item_slots: int | None = None,
    stop_event: threading.Event | None = None,
    inactivity: bool = False,
    activity_file: Path | None = None,
) -> DshRun:
    """Lower ``state``, run it on DSH, and read back the facts it produced.

    ``on_output`` hands each line of the child's output to a watcher as it arrives.
    It is not a replacement for capturing: the same lines are still collected, and
    the runner's final JSON object is still parsed out of them, because
    ``best_score`` comes from there.

    ``stop_event`` (``Run.evaluate_many``'s): once it is set the run does not
    start, and a run in flight is shut down and raises ``EvaluationStopped``
    rather than returning a result.

    ``inactivity`` makes ``timeout_s`` an inactivity limit -- no output from DSH and no
    sign of work in the run for that long (`activity.signs`): the spine's state, every
    item's pass, every worker's activity, and each node command's output and declared
    writes, which the node runner marks in the run's watch directory -- with a
    wall-clock backstop, instead of a wall clock. ``activity_file`` is where this run
    marks each sign of work it sees (`sandbox.mark_activity`), for a watched sandbox it
    runs inside (a smoke's), which then looks at nothing else.

    A run that is stopped (a timeout, a stop, an error) has its DSH child shut down and
    then whatever is left of the child's process group killed (`_kill_run_group`); a
    watched run also ends the process group each of its node commands recorded
    (`activity.end_recorded`), since DSH runs each in a group of its own.
    """
    import time

    from refactory_dsh.owned_process import EvaluationStopped

    def _stopped() -> bool:
        return stop_event is not None and stop_event.is_set()

    if _stopped():
        raise EvaluationStopped("the spine run was not started: the evaluation was stopped")

    from refactory_dsh import dsh_profile

    # DSH's session header requires an absolute cwd, and a run root spelled
    # relatively (the CLI's default) would otherwise fail every candidate with
    # "session header cwd must be an absolute path". Resolved here, at the one
    # boundary that hands the path to DSH.
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    context = model.context() if callable(getattr(model, "context", None)) else None
    selected_home = dsh_profile.model_home(context.get("dsh_home") if context else None)
    if context:
        context = {**context, "dsh_home": str(selected_home)}
    _dsh_profile_name = "graph"
    _dsh_pin_checkout: Path | None = None
    try:
        _run_config_path = workdir / ".refactory" / "run-config.json"
        if _run_config_path.exists():
            import refactory_dsh.pin as _pin_mod
            _dsh_profile_name = _pin_mod.driver_profile(workdir)
            if _dsh_profile_name.startswith("graph-pin-"):
                _rc_data = json.loads(_run_config_path.read_text())
                _pco = _rc_data.get("driver", {}).get("pin_checkout")
                if _pco:
                    _dsh_pin_checkout = Path(_pco)
    except Exception:
        pass
    problem = dsh_profile.requirement(name=_dsh_profile_name, home=selected_home, checkout=_dsh_pin_checkout)
    if problem is not None:
        # Checked here rather than left to the child: DSH's own error is about a
        # missing profile, which reads as a packaging bug. The profile is machine
        # state, and this is the one place that knows the command that creates it.
        return DshRun(facts={}, workdir=workdir, returncode=2, stderr=problem)

    require_build(root=Path(context["runtime_root"]) if context else None, check_only=True)

    graphs = workdir / "graphs"
    # The steering layer, on the runtime that ships. A run a person steered has a
    # ledger in its work directory; folding it in here is what makes the CEO's agent
    # nodes carry what was said, and what a resumed run replays.
    from refactory_dsh import steering, workers
    budget = getattr(model, "_budget", None)
    if budget is not None:
        budget.checkpoint()

    lowering.write_mode_graph(
        state,
        graphs,
        name=name,
        transform=lambda workflow: workers.lower_workflow(steering.for_run(workflow, workdir), workdir, context, lowering.node_declarations(state)),
    )
    # The IR cannot carry the facts a node produces, so they travel in the run
    # directory and the runner reads them from there.
    lowering.write_declarations(state, workdir)

    command = [
        *dsh_command(root=Path(context["runtime_root"]) if context else None, cli=context.get("dsh_cli") if context else None),
        "--profile", _dsh_profile_name, "run",
        "--mode", name,
        "--task", TASK,
        "--budget", "1",
        "--graphs", str(graphs),
        "--workdir", str(workdir),
        "--python-bin", str(venv_bin()),
        # The knob environment is already the JSON string `--knobs` wants; dumping
        # it again makes the node runner read a string where it needs an object,
        # and every node falls back to its op's default.
        "--knobs", lowering.knob_environment(state)[lowering.KNOBS_ENV],
    ]
    env = {**os.environ, "DSH_HOME": str(selected_home),
           "REFACTORY_MODEL_DSH_HOME": str(selected_home)}
    watched = inactivity or activity_file is not None
    watch = activity.watch_dir(workdir) if watched else None
    if watch is not None:
        # Each node command marks its output and writes here, and records its process
        # group (`run.main`), so a node that prints counts as working and a stop can end
        # it however the runtime spawned it.
        env[activity.WATCH_ENV] = str(watch)
    if item_slots_dir is not None and item_slots is not None:
        env["REFACTORY_ITEM_SLOTS_DIR"] = str(item_slots_dir)
        env["REFACTORY_ITEM_SLOTS"] = str(item_slots)
    env.update(workers.environment(context))
    telemetry = workers.GraphTelemetry(workdir, context, budget) if context else None
    if telemetry is not None:
        command = telemetry.command(command)
        env.update(telemetry.environment())
    elif (sessions := workers.session_patch(workdir)) is not None:
        # No client, so no observer patch: the coordinator still keeps its own store.
        index = command.index("--profile")
        command[index:index] = ["--patch", str(sessions)]
    if context:
        if context.get("budget_ledger"):
            env["REFACTORY_BUDGET_LEDGER"] = str(context["budget_ledger"])
        if context.get("worker_backend", "dsh") == "dsh":
            if context.get("provider"):
                command += ["--provider", context["provider"]]
            if context.get("model"):
                command += ["--model", context["model"]]
    else:
        # No client was given, but a CEO that runs still runs on the one choice, never
        # on the graph profile's default; with no choice the graph runner refuses (dm-258).
        stored = dsh_profile.stored_model_choice(selected_home)
        if stored["provider"]:
            command += ["--provider", stored["provider"], "--model", stored["model"]]
    started = time.time()
    from refactory_dsh import owned_process
    from refactory_dsh.owned_process import _termination_as_exit
    with _termination_as_exit():
        process = subprocess.Popen(command, cwd=str(repo_root or REPO_ROOT), env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, start_new_session=os.name == "posix")
        track_run(process)
        # Whatever happens below -- a failure in this bookkeeping included -- the run is
        # no longer tracked once it is over.
        try:
            run_group = _run_group(process)
            # The DSH child's own group, in the watch directory with its node commands', so
            # the sandbox around this run ends it should this process die without doing so
            # (a CPU limit, a kill).
            child_record = activity.record_process(watch, pid=process.pid) if run_group else None
            out_lines: list[str] = []
            err_lines: list[str] = []

            # activity[0]: the last time real work arrived -- file-based signs
            # when watched, DSH's output otherwise.  DSH's stdout includes
            # narration heartbeats that print regardless of model progress;
            # counting those as activity defeats the inactivity limit, so a
            # watched run reads activity only from files the run's work writes
            # (_watch_progress), not from DSH's stdout.
            _activity = [time.monotonic()]

            _passed_on = [0.0]

            def _pump(stream: Any, sink: list[str]) -> None:
                for line in stream:
                    sink.append(line)
                    now = time.monotonic()
                    if not watched:
                        _activity[0] = now
                    if activity_file is not None and now - _passed_on[0] >= 1.0:
                        _passed_on[0] = now
                        from refactory_dsh.sandbox import mark_activity
                        mark_activity(activity_file)
                    if on_output is not None:
                        on_output(line)

            readers = [Thread(target=_pump, args=(process.stdout, out_lines), daemon=True),
                       Thread(target=_pump, args=(process.stderr, err_lines), daemon=True)]
            for reader in readers:
                reader.start()

            # The run's watcher: the run's signs of work (`activity.signs`), wherever in the
            # graph it happens, at a cost that does not grow with what sits in the run
            # directory. With an activity_file it also marks there each time it sees new
            # work, for the sandbox this run is nested in. Its own mark and the run's budget
            # ledger are not the run's work, so they are never looked at.
            _progress_thread: Thread | None = None
            _watch_done = threading.Event()
            if watched:
                from refactory_dsh import sandbox

                ledger = (context or {}).get("budget_ledger") or env.get("REFACTORY_BUDGET_LEDGER")
                watch_run = activity.Watch(workdir, ignore=(activity_file, ledger))
                interval = activity.look_interval(timeout_s, sandbox.WATCH_INTERVAL_S)

                def _watch_progress() -> None:
                    prev = watch_run.look()
                    marked = 0.0
                    while not _watch_done.wait(interval) and process.poll() is None:
                        looking = time.monotonic()
                        snap = watch_run.look()
                        if snap != prev:
                            _activity[0] = looking
                            prev = snap
                        if activity_file is not None and _activity[0] != marked:
                            marked = _activity[0]
                            sandbox.mark_activity(activity_file)

                _progress_thread = Thread(target=_watch_progress, daemon=True, name="dsh-progress-watch")
                _progress_thread.start()

            def _stop_watching() -> None:
                # No watcher outlives the run: one still looking would mark the sandbox's
                # activity file after this run was reported stopped.
                _watch_done.set()
                if _progress_thread is not None:
                    _progress_thread.join(timeout=5)

            _timeout_kind: str | None = None
            try:
                if inactivity:
                    from refactory_dsh.sandbox import COMMAND_BACKSTOP_S

                    _began = time.monotonic()
                    _backstop_s = min(4 * timeout_s, COMMAND_BACKSTOP_S)
                    while True:
                        if telemetry is not None:
                            telemetry.checkpoint()
                        if budget is not None:
                            budget.checkpoint()
                        if callable(getattr(model, "_raise_if_cancelled", None)):
                            model._raise_if_cancelled()
                        if _stopped():
                            raise EvaluationStopped("the spine run was shut down: the evaluation was stopped")
                        now = time.monotonic()
                        if now - _activity[0] >= timeout_s:
                            _timeout_kind = "inactivity"
                        elif now - _began >= _backstop_s:
                            _timeout_kind = "backstop"
                        if _timeout_kind is not None:
                            # Stopping is work: the sandbox around this run gives the
                            # shutdown below its window rather than stopping it midway.
                            if activity_file is not None:
                                from refactory_dsh.sandbox import mark_activity
                                mark_activity(activity_file)
                            raise subprocess.TimeoutExpired(command, timeout_s)
                        try:
                            # Half a second between checks: `Popen.wait` polls within
                            # its timeout, and a run with an inactivity limit of
                            # minutes does not need its checks ten times a second.
                            returncode = process.wait(timeout=0.5)
                            break
                        except subprocess.TimeoutExpired:
                            continue
                else:
                    deadline = time.monotonic() + timeout_s
                    while True:
                        if telemetry is not None:
                            telemetry.checkpoint()
                        if budget is not None:
                            budget.checkpoint()
                        if callable(getattr(model, "_raise_if_cancelled", None)):
                            model._raise_if_cancelled()
                        if _stopped():
                            raise EvaluationStopped("the spine run was shut down: the evaluation was stopped")
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(command, timeout_s)
                        try:
                            returncode = process.wait(timeout=min(remaining, 0.1))
                            break
                        except subprocess.TimeoutExpired:
                            continue
                # Ended by the stop's shutdown (or just as it came): not a result.
                if _stopped():
                    raise EvaluationStopped("the spine run was shut down: the evaluation was stopped")
            except BaseException as error:
                try:
                    forced = _stop_run(process, run_group, watch)
                finally:
                    activity.forget_process(child_record)
                    untrack_run(process)
                _join_readers(readers)
                _stop_watching()
                if telemetry is not None:
                    telemetry.finish("timed_out" if isinstance(error, subprocess.TimeoutExpired) else (
                        "budget_exhausted" if type(error).__name__ == "BudgetExhausted" else "cancelled"), str(error))
                if isinstance(error, subprocess.TimeoutExpired):
                    # The limit that fired, by its own length: the backstop is not the
                    # inactivity limit it backs.
                    if _timeout_kind == "backstop":
                        stopped = (f" (backstop) after {round(_backstop_s)}s, the backstop of its "
                                   f"{timeout_s}s inactivity limit")
                    else:
                        stopped = (f" ({_timeout_kind})" if _timeout_kind else "") + f" after {timeout_s}s"
                    note = (f"; it did not stop within {owned_process.SHUTDOWN_GRACE_S}s of being asked; forced exit"
                            if forced else "")
                    return DshRun(facts={}, workdir=workdir, returncode=-1,
                                  stderr=f"dsh timed out{stopped}; owned runtime shutdown requested{note}",
                                  duration_s=time.time() - started,
                                  timeout_kind=_timeout_kind)
                raise
            untrack_run(process)
            # DSH ended on its own: what it left running in its group, and every node
            # command group the run recorded that is still there, end as on any other
            # exit.
            _kill_run_group(run_group)
            activity.end_recorded(watch)
            activity.forget_process(child_record)
            _join_readers(readers)
            _stop_watching()
            stdout, stderr = "".join(out_lines), "".join(err_lines)
            try:
                if telemetry is not None:
                    telemetry.checkpoint(final=True)
            except BaseException as error:
                if telemetry is not None:
                    telemetry.finish("budget_exhausted", str(error))
                raise
            if telemetry is not None:
                telemetry.finish("completed" if returncode == 0 else "failed")
        finally:
            untrack_run(process)

    payload = _last_json_object(stdout)
    facts_path = workdir / FACTS
    facts: dict[str, Any] = {}
    if facts_path.exists():
        try:
            loaded = json.loads(facts_path.read_text())
            facts = loaded if isinstance(loaded, dict) else {}
        except json.JSONDecodeError:
            facts = {}
    return DshRun(
        facts=facts,
        workdir=workdir,
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        duration_s=round(time.time() - started, 4),
        best_score=(
            float(payload["best_score"])
            if isinstance(payload.get("best_score"), (int, float))
            else None
        ),
    )


def _last_json_object(text: str) -> dict[str, Any]:
    """The runner prints one pretty-printed object; take the last one it printed."""
    for start in range(len(text) - 1, -1, -1):
        if text[start] != "{":
            continue
        try:
            loaded = json.loads(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict):
            return loaded
    return {}


def evaluate_on_dsh(
    mode: Any, state: dict[str, Any], workdir: Path, *, timeout_s: int = DEFAULT_TIMEOUT_S,
    on_output: Callable[[str], None] | None = None,
    model: Any = None,
    item_slots_dir: str | None = None,
    item_slots: int | None = None,
    stop_event: threading.Event | None = None,
    inactivity: bool = False,
    activity_file: Path | None = None,
) -> RunResult:
    """One forward pass on DSH, scored by the mode's own `score()`.

    A run that stopped before the graph finished is a **failure naming why**, not a
    score of 0. The distinction matters most at a `user` gate: the runtime refuses to
    route one nobody answered, and without this the refusal would look like a run that
    merely scored badly.
    """
    name = f"{type(mode).__module__.split('.')[-2]}-{mode.name}"
    # A state an earlier version of the mode saved runs as the walker runs it: upgraded
    # by the mode, and the upgrade recorded (`Mode.upgrade_state`).
    upgrade = getattr(type(mode), "upgrade_state", None)
    if callable(upgrade):
        from refactory_dsh.nn.mode import record_state_upgrades

        state, notes = upgrade(state)
        record_state_upgrades(Path(workdir), notes)
    # A mode create built runs its agents confined to the run folder (`run_confine`).
    from refactory_dsh.run_confine import mark_run, package_root
    from refactory_dsh import secrets as _secrets
    import os as _os
    Path(workdir).mkdir(parents=True, exist_ok=True)
    _pkg_name, _pkg_root = package_root(mode)
    _secret_names, _granted = _secrets.grant_at_start(_pkg_root, _pkg_name, dict(_os.environ))
    if _secret_names:
        _secrets.record_names(Path(workdir), _secret_names)
    if mark_run(Path(workdir), mode, granted_secrets=_secret_names):
        # Its inputs are copied into the run first, and its knobs name the copies.
        from refactory_dsh.run_confine import copy_inputs_state
        state = copy_inputs_state(Path(workdir), mode, state)
    try:
        run = run_on_dsh(state, workdir, name=name, timeout_s=timeout_s, on_output=on_output,
                         **({"model": model} if model is not None else {}),
                         **({"item_slots_dir": item_slots_dir, "item_slots": item_slots}
                            if item_slots_dir is not None else {}),
                         **({"stop_event": stop_event} if stop_event is not None else {}),
                         inactivity=inactivity, activity_file=activity_file)
        # The DSH evaluator's run end (a spine run it launched and waited for): the
        # same cleanups the walker runs when its own run ends.
        from refactory_dsh.nn.executor import _run_end_cleanup
        _run_end_cleanup(Path(run.workdir))
    finally:
        _secrets.cleanup()
    if run.returncode != 0 or not run.facts:
        detail = run.stderr.strip().splitlines()[-1] if run.stderr.strip() else "no output"
        if run.returncode == 0 and not run.facts:
            error = ("the run finished but recorded no results (no facts.json). "
                     "If this is a Task-bound mode, its data node must declare "
                     "item_scores in produces")
        else:
            error = f"dsh run failed (exit {run.returncode}): {detail[:300]}"
        return RunResult(
            facts=run.facts,
            duration_s=run.duration_s,
            exit_ok=False,
            error=error,
            workdir=run.workdir,
            model_calls=spine_model_calls(Path(run.workdir)),
            timeout_kind=run.timeout_kind,
        )
    status = _spine_status(run.workdir)
    if status.get("status") not in ("", "done"):
        failure = status.get("last_failure") if isinstance(status.get("last_failure"), dict) else {}
        detail = str(status.get("error") or failure.get("error") or status.get("status"))
        return RunResult(
            facts=run.facts,
            duration_s=run.duration_s,
            exit_ok=False,
            error=f"the graph did not finish: {detail[:300]}",
            workdir=run.workdir,
            model_calls=spine_model_calls(Path(run.workdir)),
            timeout_kind=run.timeout_kind,
        )
    result = RunResult(facts=run.facts, duration_s=run.duration_s, workdir=run.workdir,
                       model_calls=spine_model_calls(Path(run.workdir)),
                       timeout_kind=run.timeout_kind)
    from refactory_dsh.nn.executor.context import _TrackedDict
    tracked = _TrackedDict(result.facts)
    result.facts = tracked
    try:
        result.score = float(mode.score(result))
    except Exception as exc:
        result.exit_ok = False
        result.error = f"score() raised {type(exc).__name__}: {exc}"
    score_reads = tracked._reads
    result.facts = dict(tracked)
    graph_fn = getattr(mode, "graph", None)
    if callable(graph_fn):
        from refactory_dsh.nn.unread_outputs import collect_unread_findings
        graph = graph_fn()
        findings = collect_unread_findings(
            graph, Path(workdir), knobs=mode.values(), ports=mode.port_declarations(),
        )
        result.unread_outputs = [
            f for f in findings
            if f["kind"] not in ("fact", "unread-model-output-partial")
            or f["output"] not in score_reads
        ]
    return result


def spine_model_calls(workdir: Path) -> int:
    """The agent-node model calls a spine run made: one worker receipt per call.

    The walker counts each agent call it makes (``Executor.model_calls``); the
    spine leaves a receipt per agent worker, in the run directory and in each
    item's pass directory. The coordinator's own receipt names no node and is
    not an agent call, and nested ``trials``/``occasions`` directories are other
    evaluations, so only the run's own and its passes' receipts are counted.
    """
    workdir = Path(workdir)
    receipts = [*workdir.glob(".refactory/workers/*.json"),
                *workdir.glob("passes/**/.refactory/workers/*.json")]
    count = 0
    for path in receipts:
        try:
            receipt = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(receipt, dict) and receipt.get("node_id"):
            count += 1
    return count


def _spine_status(workdir: Path) -> dict[str, Any]:
    """What the spine recorded about where the graph got to, if it recorded anything."""
    path = Path(workdir) / ".refactory" / "spine-status.json"
    if not path.exists():
        return {}
    try:
        loaded = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}
