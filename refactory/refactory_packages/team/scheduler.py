"""The team's scheduler: agent threads make the tasks' calls, the coordinator takes them back
in task order.

Ported from refactory-swarm ``src/swarm/engine.py`` (``Run._worker``: every free agent takes
the next task its board's policy chooses) and adapted (akashgit/refactory#7): the swarm's
agents are asyncio tasks that read and write the board and the budget as they finish, in
whatever order they finish; here the agents are threads that only make calls, and one
thread -- the strategy's own, the **coordinator** -- does everything else, in task order,
so a run does not depend on which call ends first.

- **A task in flight** is a ``Ticket``: its number, its stage, the agent it runs on, its
  island, the board's mark when it was chosen (``Board.snapshot``) and what its stage
  needs (the candidate it shows or reviews; a strategize task's fresh builds taken per
  strategy; a build's mode, parents, strategy and the best val score before it). The
  coordinator journals every ticket with the strategy's state, so a resumed run makes each
  again, as the same task, from the board it was chosen on (``Board.until``) and the
  counts it was chosen with, whatever was taken since.
- **An agent** (``Agents``, one thread each) runs one task's work: its model calls and,
  for a build, its folder. The work is given everything it reads -- the request, the
  folder's texts, the parents' values -- when the task is chosen; it reads no run, board
  or gate, and writes nothing a later task reads. Its calls go through
  ``strategy_trace.ask`` with a ``Held`` as the trace: one per task, so a failed call's
  error is that task's, and nothing is written to the trace yet.
- **Taking back** (``Agents.take``) waits for one task's work, by number: the coordinator
  takes the lowest in flight, so it applies tasks in task order whatever order they ended
  in. It writes the held calls to the trace (``Held.replay``, each with the time it ended)
  and then applies the task.
- **Stopping.** ``Agents`` is a context: leaving it on an error (a spent budget, a person's
  Ctrl-C or SIGTERM, a crash) sets its ``cancel`` event -- bound to every client a task's
  work makes (``DshModelClient.with_cancellation``), so a call in flight ends its process
  and raises -- and waits for every agent to finish before the error goes on. On the
  coordinator a SIGTERM is a ``SystemExit`` while it runs (``owned_process.
  _termination_as_exit``, as ``Run.evaluate_many`` makes it for its pool), so the agents'
  calls are ended, not orphaned.

This module has one job: tasks in flight -- what each is, the threads that make them, and
taking them back in order. It reads no run and no board; which task comes next, and what
applying it does, are the engine's (``engine.py``).
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from refactory_dsh.workers import noting_workers

#: The most agents a team may have: each runs a model session (a build is a sealed agent
#: session with its own process), so a run asks for this many at most at once.
MAX_AGENTS = 16
#: The team a run gets when it names none: four agents, the swarm's own default and the
#: only team with evidence (Swarm Refactory's study: it matched one agent's quality at
#: equal dollars and finished about 3.6 times sooner). It spends no more in all than one
#: agent would; it spends it faster.
DEFAULT_AGENTS = 4
#: A ticket's fields, as ``Ticket.state_dict`` writes them.
TICKET_FIELDS = ("task", "stage", "agent", "island", "mark", "current", "target", "mode",
                 "parents", "strategy", "best", "strategy_builds")


@dataclass(frozen=True)
class Ticket:
    """A task in flight (see the module docstring): ``task`` its number, ``stage``,
    ``agent`` the agent it runs on (from 1), ``island`` its board (from 0) and ``mark`` that
    board's ``snapshot`` when it was chosen; ``current`` the candidate research or
    strategize shows, ``target`` the candidate a review takes; a build's ``mode``,
    ``parents`` and ``strategy`` (the bandit's ``Pick``) and ``best``, the best val score
    on its board before it (its reward's bar); ``strategy_builds``, a strategize task's
    fresh builds taken per strategy on its board when it was chosen (what its request
    shows; ``Island.strategy_builds`` goes on counting while it is in flight)."""

    task: int
    stage: str
    agent: int
    island: int
    mark: dict[str, int]
    current: str | None = None
    target: str | None = None
    mode: str | None = None
    parents: tuple[str, ...] = ()
    strategy: str | None = None
    best: float | None = None
    strategy_builds: dict[str, int] = field(default_factory=dict)

    def state_dict(self) -> dict[str, Any]:
        return {"task": self.task, "stage": self.stage, "agent": self.agent,
                "island": self.island, "mark": dict(self.mark), "current": self.current,
                "target": self.target, "mode": self.mode, "parents": list(self.parents),
                "strategy": self.strategy, "best": self.best,
                "strategy_builds": dict(self.strategy_builds)}

    @classmethod
    def from_state_dict(cls, data: Any) -> "Ticket":
        """The ticket ``state_dict`` wrote; anything else is refused (``ValueError``),
        never repaired."""
        def whole(value: Any, least: int) -> bool:
            return isinstance(value, int) and not isinstance(value, bool) and value >= least

        def text(value: Any) -> bool:
            return value is None or isinstance(value, str)

        if (not isinstance(data, dict) or set(data) != set(TICKET_FIELDS)
                or not whole(data["task"], 1) or not isinstance(data["stage"], str)
                or not whole(data["agent"], 1) or not whole(data["island"], 0)
                or not isinstance(data["mark"], dict)
                or not all(isinstance(k, str) and whole(v, 0) for k, v in data["mark"].items())
                or not isinstance(data["strategy_builds"], dict)
                or not all(isinstance(k, str) and whole(v, 0)
                           for k, v in data["strategy_builds"].items())
                or not all(text(data[k]) for k in ("current", "target", "mode", "strategy"))
                or not isinstance(data["parents"], list)
                or not all(isinstance(p, str) for p in data["parents"])
                or not (data["best"] is None or (isinstance(data["best"], (int, float))
                                                 and not isinstance(data["best"], bool)))):
            raise ValueError(f"a task in flight is {', '.join(TICKET_FIELDS)} as the "
                             f"scheduler wrote them, not {data!r}")
        return cls(task=data["task"], stage=data["stage"], agent=data["agent"],
                   island=data["island"], mark=dict(data["mark"]), current=data["current"],
                   target=data["target"], mode=data["mode"], parents=tuple(data["parents"]),
                   strategy=data["strategy"],
                   best=None if data["best"] is None else float(data["best"]),
                   strategy_builds=dict(data["strategy_builds"]))


def free_agent(agents: int, tickets: Iterable[Ticket]) -> int:
    """The lowest-numbered agent with no task in flight (``0`` when every one has one), so
    which agent takes a task depends on the tasks in flight, never on timing."""
    busy = {ticket.agent for ticket in tickets}
    return next((agent for agent in range(1, agents + 1) if agent not in busy), 0)


class Held:
    """One task's model calls, held until the coordinator applies the task: the trace
    ``strategy_trace.ask`` writes to on an agent's thread (its ``record_model_call`` and
    ``count_call``), in order, each call with the time it ended; ``failures`` are this
    task's failed calls, and ``workers`` the worker receipts its calls began
    (``workers.noting_workers``), which price it under a cost limit."""

    def __init__(self) -> None:
        self._entries: list[tuple[str, Any, Any, float]] = []
        self.failures: list[str] = []
        self.workers: list[str] = []

    def record_model_call(self, *args: Any, **kwargs: Any) -> None:
        self._entries.append(("call", args, kwargs, time.time()))

    def count_call(self, error: str | None) -> None:
        self._entries.append(("count", error, None, 0.0))
        if error is not None:
            self.failures.append(error)

    def replay(self, trace: Any) -> None:
        """Write the held calls to ``trace`` (a ``TraceRecorder``) as ``ask`` would have:
        each line with the time its call ended, each count to its listener; then hold
        nothing."""
        entries, self._entries = self._entries, []
        for kind, first, second, ended in entries:
            if kind == "call":
                trace.record_model_call(*first, **second, timestamp=ended)
            else:
                trace.count_call(first)


@dataclass
class Done:
    """A task's work, ended: its ``held`` calls and what it returned (``value``) or
    raised (``error``)."""

    held: Held
    value: Any = None
    error: BaseException | None = None


@dataclass
class Agents:
    """``agents`` threads that run tasks' work (see the module docstring); a context."""

    agents: int
    cancel: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self) -> None:
        self._pool: ThreadPoolExecutor | None = None
        self._running: dict[int, tuple[Held, Future]] = {}
        self._stack = ExitStack()

    def __enter__(self) -> "Agents":
        from refactory_dsh.owned_process import _termination_as_exit

        self._stack.enter_context(_termination_as_exit())
        self._pool = ThreadPoolExecutor(max_workers=self.agents, thread_name_prefix="team-agent")
        return self

    def __exit__(self, kind: Any, error: Any, _tb: Any) -> None:
        try:
            if error is not None:
                self.cancel.set()
            pool, self._pool = self._pool, None
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=error is not None)
            self._running.clear()
        finally:
            self._stack.close()

    def running(self) -> list[int]:
        """The numbers of the tasks started and not taken back, in order."""
        return sorted(self._running)

    def start(self, number: int, work: Callable[[Held], Any]) -> None:
        """Run task ``number``'s ``work`` on a free agent; it is given the task's ``Held``
        to pass to ``ask`` as the trace."""
        if self._pool is None:
            raise RuntimeError("team: the agents are not running")
        if number in self._running:
            raise RuntimeError(f"team: task {number} is already in flight")
        held = Held()
        self._running[number] = (held, self._pool.submit(_noting, work, held))

    def take(self, number: int) -> Done:
        """Wait for task ``number``'s work and take it back: what it returned or raised,
        and its held calls."""
        held, future = self._running.pop(number)
        try:
            value = future.result()
        except BaseException as error:  # noqa: BLE001 - the coordinator decides what it means
            if not future.done():
                # The wait itself was interrupted (a signal on the coordinator): the task
                # is still in flight, and the interruption goes on.
                self._running[number] = (held, future)
                raise
            return Done(held, error=error if future.cancelled() else future.exception())
        return Done(held, value=value)


def _noting(work: Callable[[Held], Any], held: Held) -> Any:
    """``work`` on its agent's thread, every worker receipt its calls begin noted in
    ``held.workers``."""
    with noting_workers(held.workers):
        return work(held)
