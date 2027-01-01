"""The team's scheduler (``refactory_packages/team/scheduler.py``, akashgit/refactory#7).

A task in flight is a ``Ticket`` that round-trips through the strategy state and is
refused when malformed; a task goes to the lowest free agent; an agent's calls are held per
task (``Held``) and written to the trace later with the time each ended, so calls made at
once on several threads never share a ``TraceRecorder`` and never read another task's
error; ``Agents`` takes tasks back by number whatever order they end in, hands back what a
task's work raised, and on leaving with an error cancels the calls in flight and waits for
them. Each test fails when the behaviour it names is reverted.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.strategy_trace import TraceRecorder, ask, current_call_key

from refactory_packages.team.scheduler import (
    MAX_AGENTS, TICKET_FIELDS, Agents, Held, Ticket, free_agent,
)

MARK = {"notes": 2, "strategies": 1, "candidates": 3, "reviews": 0}


@pytest.fixture(autouse=True)
def _no_retry_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("refactory_dsh.strategy_trace._sleep", lambda _s: None)


def _ticket(**changes: Any) -> Ticket:
    fields: dict[str, Any] = {"task": 7, "stage": "build", "agent": 2, "island": 1,
                              "mark": dict(MARK), "mode": "crossover",
                              "parents": ("c1", "c2"), "best": 0.5}
    return Ticket(**{**fields, **changes})


# ── tickets and agents ─────────────────────────────────────────────────────


def test_a_ticket_saved_and_loaded_is_the_same_ticket():
    for ticket in (_ticket(), _ticket(stage="review", target="c2", mode=None, parents=(),
                                      best=None),
                   _ticket(stage="research", current="c1", mode=None, parents=(), best=None),
                   _ticket(stage="strategize", current="c1", mode=None, parents=(), best=None,
                           strategy_builds={"s1": 2, "s2": 0})):
        saved = json.loads(json.dumps(ticket.state_dict()))
        assert list(saved) == list(TICKET_FIELDS)
        assert Ticket.from_state_dict(saved) == ticket


@pytest.mark.parametrize("change", [
    {"task": 0}, {"task": True}, {"agent": 0}, {"island": -1}, {"stage": 3},
    {"mark": {"notes": -1}}, {"mark": [1, 2]}, {"parents": "c1"}, {"parents": [1]},
    {"mode": 5}, {"best": "high"}, {"best": False}, {"extra": 1}, {"best": None, "task": None},
    {"strategy_builds": None}, {"strategy_builds": [["s1", 1]]}, {"strategy_builds": {"s1": -1}},
    {"strategy_builds": {"s1": True}}, {"strategy_builds": {"s1": 1.5}},
])
def test_a_malformed_ticket_is_refused_not_repaired(change):
    saved = {**_ticket().state_dict(), **change}
    with pytest.raises(ValueError, match="a task in flight is task, stage, agent, island, mark"):
        Ticket.from_state_dict(saved)


def test_a_task_goes_to_the_lowest_free_agent():
    assert free_agent(4, []) == 1
    assert free_agent(4, [_ticket(agent=1), _ticket(agent=2)]) == 3
    assert free_agent(4, [_ticket(agent=1), _ticket(agent=3)]) == 2
    assert free_agent(2, [_ticket(agent=1), _ticket(agent=2)]) == 0
    assert MAX_AGENTS == 16


# ── held calls ─────────────────────────────────────────────────────────────


class _Flaky:
    """A scripted model: the call named by ``fail`` fails; any other answers its key."""

    def __init__(self, fail: tuple = ()) -> None:
        self.fail = fail

    def complete(self, prompt: str, *, system: str = "", **_session: Any) -> str:
        key = current_call_key()
        if key == self.fail:
            raise RuntimeError(f"down at {key}")
        return f"reply to {key}"


def test_held_calls_are_written_later_in_order_each_with_the_time_it_ended(tmp_path):
    """The calls a task makes into its ``Held`` reach the trace only on ``replay``, in
    order, in the epoch the trace is in then, each line with the time its call ended (not
    the replay's); each count reaches the listener; the task's failures are its own."""
    held = Held()
    assert ask(_Flaky(fail=("build", 3, 0, 0)), held, "build", "go", system="",
               call_key=("build", 3, 0, 0), attempts=2) is None
    ended = time.time()
    time.sleep(0.05)
    assert held.failures == ["RuntimeError: down at ('build', 3, 0, 0)"] * 2
    trace = TraceRecorder(tmp_path / "trace.jsonl")
    counted: list[Any] = []
    trace.listener = counted.append
    assert not trace.path.exists()
    trace.set_epoch(3)
    replayed = time.time()
    held.replay(trace)
    lines = [json.loads(line) for line in trace.path.read_text().splitlines()]
    assert [(line["call_key"], line["attempt"], line["epoch"]) for line in lines] == [
        (["build", 3, 0, 0], 1, 3), (["build", 3, 0, 0], 2, 3)]
    assert all(line["timestamp"] <= ended < replayed for line in lines)
    assert counted == held.failures and trace.optimizer_calls == 2
    held.replay(trace)
    assert len(trace.path.read_text().splitlines()) == 2, "replayed once"


def test_tasks_calling_at_once_on_their_agents_keep_their_own_calls_and_errors(tmp_path):
    """Eight tasks on four agents each make 25 calls at once, one of each task failing:
    replayed in task order, every task's lines are together, in its epoch, with its own
    keys, and each task's failure is its own -- what one shared ``TraceRecorder`` cannot
    keep (its epoch and its last failure are the last writer's)."""
    calls = 25

    def work(task: int, held: Held) -> list[str]:
        client = _Flaky(fail=(f"s{task}", task, task, 0))
        for n in range(calls):
            ask(client, held, f"s{task}", f"call {n}", system="",
                call_key=(f"s{task}", task, n, 0), attempts=1)
        return list(held.failures)

    trace = TraceRecorder(tmp_path / "trace.jsonl")
    with Agents(4) as agents:
        for task in range(1, 9):
            agents.start(task, lambda held, task=task: work(task, held))
        for task in range(1, 9):
            done = agents.take(task)
            assert done.error is None
            assert done.value == [f"RuntimeError: down at ('s{task}', {task}, {task}, 0)"]
            trace.set_epoch(task)
            done.held.replay(trace)
    lines = [json.loads(line) for line in trace.path.read_text().splitlines()]
    assert [(line["epoch"], line["call_key"]) for line in lines] == [
        (task, [f"s{task}", task, n, 0]) for task in range(1, 9) for n in range(calls)]
    assert [line.get("error") is not None for line in lines] == [
        n == task for task in range(1, 9) for n in range(calls)]


# ── agents ─────────────────────────────────────────────────────────────────


def test_tasks_are_taken_back_by_number_whatever_order_they_end_in():
    ended: list[int] = []

    def work(task: int, held: Held) -> str:
        time.sleep(0.02 * (5 - task))
        ended.append(task)
        return f"task {task} on {threading.current_thread().name}"

    with Agents(4) as agents:
        for task in range(1, 5):
            agents.start(task, lambda held, task=task: work(task, held))
        assert agents.running() == [1, 2, 3, 4]
        taken = [agents.take(task) for task in range(1, 5)]
        assert agents.running() == []
    assert ended == [4, 3, 2, 1]
    assert [d.value.split(" on ")[0] for d in taken] == [f"task {t}" for t in range(1, 5)]
    assert all(" on team-agent" in d.value for d in taken)
    assert len({d.value.split(" on ")[1] for d in taken}) == 4, "one thread each"


def test_what_a_task_raised_is_handed_back_not_raised():
    def work(held: Held) -> None:
        raise RuntimeError("the session broke")

    with Agents(1) as agents:
        agents.start(1, work)
        done = agents.take(1)
    assert isinstance(done.error, RuntimeError) and done.value is None


def test_a_task_is_started_once_and_only_while_the_agents_run():
    agents = Agents(1)
    with pytest.raises(RuntimeError, match="the agents are not running"):
        agents.start(1, lambda held: None)
    with agents:
        agents.start(1, lambda held: time.sleep(0.05))
        with pytest.raises(RuntimeError, match="task 1 is already in flight"):
            agents.start(1, lambda held: None)
        agents.take(1)


def test_leaving_on_an_error_cancels_the_calls_in_flight_and_waits_for_them():
    """An error leaving ``Agents`` sets its ``cancel`` (bound to every client a task
    makes), so a call waiting in flight ends, and the error goes on only once every agent
    has finished."""
    finished: list[str] = []

    def work(held: Held, *, cancel: threading.Event) -> None:
        if not cancel.wait(5):
            finished.append("never cancelled")
            return
        time.sleep(0.05)
        finished.append("cancelled")

    with pytest.raises(KeyError):
        with Agents(2) as agents:
            agents.start(1, lambda held: work(held, cancel=agents.cancel))
            agents.start(2, lambda held: work(held, cancel=agents.cancel))
            raise KeyError("the budget is spent")
    assert finished == ["cancelled", "cancelled"]
    assert agents.cancel.is_set()

    with Agents(1) as calm:
        calm.start(1, lambda held: None)
        calm.take(1)
    assert not calm.cancel.is_set(), "a clean exit cancels nothing"


def test_the_team_packs_import_no_private_name_of_the_core():
    """A pack that imports a core helper by its private name breaks, unnoticed, when the
    core changes it: the team packs import only public names from ``refactory_dsh``
    (``owned_process.termination_as_exit`` among them)."""
    import ast

    packs = Path(__file__).resolve().parents[1] / "refactory_packages"
    found = []
    for path in sorted([*(packs / "team").glob("*.py"), *(packs / "team_design").glob("*.py")]):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                    "refactory_dsh"):
                found += [f"{path.name}: {node.module}.{alias.name}" for alias in node.names
                          if alias.name.startswith("_")]
    assert found == []
