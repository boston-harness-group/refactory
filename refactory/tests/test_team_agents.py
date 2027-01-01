"""The team strategy with several agents (``refactory_packages/team``, akashgit/refactory#7).

End to end on the walker with a scripted model whose every reply is a function of its call
key alone (a build's text, of its task number), each call held for a while first, so the
calls of the tasks in flight overlap and end in an order the test chooses. Whatever that
order, a run with four agents -- under each stage policy (``rules``, ``fixed``,
``adaptive``) and on each layout (``flat``, ``islands``) -- writes the same trace but for
its times: each task's model calls, then its decision, in task order. Only the strategy's
own thread grades, keeps and writes the trace; the agents only call the model. A run killed
with builds in flight resumes them first, as the same builds, counted once, and ends as
the run that was never killed; a strategize task made again shows the builds taken when it
was chosen, whatever was taken since; the budget holds room for every build in flight, and a
spent token budget cuts the tasks in flight, ending their calls and counting none of them,
while at the dollar work line they finish on the reserve, unless their spend reaches the
whole cost limit; a cost or unpriced stop on an agent cuts them as a token stop does. Under
a cost limit each task holds its stage's estimate (the costliest of its own tasks' workers,
or before one its first hold, priced on its route) before it starts: only the tasks that fit
under the work line start, the next waits for a settle, a line too small ends the search on
its own reason once none is in flight, a run killed with holds outstanding resumes with them
cleared and holds again; without one nothing is held. Each test fails when the behaviour it
names is reverted.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import CancelledError
from pathlib import Path
from typing import Any, Callable

import pytest

from refactory_dsh import workers
from refactory_dsh.budgets import LEDGER, RESERVE_RETAINED, RESERVE_SPENT, BudgetExhausted, RunBudget
from refactory_dsh.outerloop import BudgetStopped, OuterLoopError, Run
from refactory_dsh.strategy_trace import TraceRecorder, current_call_key

from refactory_packages.team.loop import TRACE, TeamLoop
from refactory_packages.team.policy import DEFAULT_SHARES
from refactory_packages.team.scheduler import Agents
from test_team import (  # noqa: F401 - the fixtures, used by name
    REPLIES, _a_seal, _Crash, _decisions, _island, _journal, _no_retry_waits, _run,
    _strategy_state,
)

#: The texts the builds write, by task number (``_text``): on the toy, a text that says
#: ALPHA and not BETA scores 0.5, BETA and not ALPHA 0.5, both 0.
TEXTS = ("Always answer ALPHA.", "Say BETA.", "ALPHA or BETA.", "ALPHA only.",
         "BETA, never ALPHA.", "Say ALPHA now.")


def _text(task: int) -> str:
    """The text task ``task``'s build writes: one of ``TEXTS``, made its own."""
    return f"{TEXTS[task % len(TEXTS)]} Take {task}."


FRAMINGS = [{"title": f"Angle {n}", "description": f"Work the problem from side {n}."}
            for n in (1, 2, 3)]
RATINGS = {"research": 1, "strategize": 2, "build": 3, "review": 0,
           "rationale": "Builds pay here."}
#: Each policy and layout, as the options name them, with four agents.
TEAMS = {
    "rules": {"agents": 4},
    "fixed": {"agents": 4, "stages": "fixed",
              "shares": "build:0.5,research:0.2,strategize:0.2,review:0.1"},
    "adaptive": {"agents": 4, "stages": "adaptive"},
    "islands": {"agents": 4, "layout": "islands"},
}


def _early_first(key: tuple) -> float:
    """A call's wait when the earlier tasks' calls end first."""
    return 0.02 + 0.004 * key[1]


def _late_first(key: tuple) -> float:
    """A call's wait when the later tasks' calls end first."""
    return 0.02 + 0.004 * max(0, 24 - key[1])


class Keyed:
    """A scripted team whose every reply is a function of its call key alone, so a run
    cannot depend on which call ends first: research, strategize and review answer as
    ``test_team.REPLIES``, frame with ``FRAMINGS``, assess with ``RATINGS``, and a build
    session writes ``_text(task)`` into ``instruction.txt``. Each call waits
    ``delay(key)`` seconds first (``stall(key)``: until its cancellation is set instead,
    then raises as a cancelled ``DshModelClient`` call does), and ``fault(key)`` may raise
    in place of a reply. Each call is recorded with its key, prompt, thread and the times
    it began and ended."""

    def __init__(self, delay: Callable[[tuple], float] = lambda key: 0.0, *,
                 stall: Callable[[tuple], bool] = lambda key: False,
                 fault: Callable[[tuple], None] = lambda key: None,
                 cancel: threading.Event | None = None, shared: "Keyed | None" = None) -> None:
        self.delay, self.stall, self.fault, self.cancel = delay, stall, fault, cancel
        self.calls: list[dict[str, Any]] = [] if shared is None else shared.calls
        self._lock = threading.Lock() if shared is None else shared._lock

    def with_cancellation(self, event: threading.Event) -> "Keyed":
        return Keyed(self.delay, stall=self.stall, fault=self.fault, cancel=event, shared=self)

    def complete(self, prompt: str, *, system: str = "", **session: Any) -> str:
        key = current_call_key()
        call = {"call_key": key, "prompt": prompt, "thread": threading.current_thread().name,
                "began": time.monotonic(), "ended": None}
        with self._lock:
            self.calls.append(call)
        try:
            if self.stall(key):
                assert self.cancel is not None, "a call the search may cut is cancellable"
                if not self.cancel.wait(10):
                    raise AssertionError(f"call {key} was never cancelled")
                raise CancelledError("model completion cancelled; not retried")
            time.sleep(self.delay(key))
            self.fault(key)
            return self._reply(key, session)
        finally:
            call["ended"] = time.monotonic()

    @staticmethod
    def _reply(key: tuple, session: dict[str, Any]) -> str:
        stage, task = key[0], key[1]
        if stage == "frame":
            return json.dumps({"framings": FRAMINGS})
        if stage == "assess":
            return json.dumps(RATINGS)
        if stage != "build":
            return json.dumps(REPLIES[stage](task))
        (Path(session["cwd"]) / "instruction.txt").write_text(_text(task))
        return f"why task {task}"

    def overlap(self) -> int:
        """The most calls that were running at once."""
        edges = sorted([(c["began"], 1) for c in self.calls]
                       + [(c["ended"], -1) for c in self.calls])
        most = live = 0
        for _at, step in edges:
            live += step
            most = max(most, live)
        return most


def _followed(root: Path) -> Counter:
    """The fresh builds applied per strategy, from the trace's build decisions."""
    return Counter(d["strategy"] for d in _decisions(root)
                   if d.get("stage") == "build" and d.get("strategy"))


def _lines(root: Path) -> list[dict[str, Any]]:
    """The trace's lines without their times."""
    return [{k: v for k, v in json.loads(line).items() if k != "timestamp"}
            for line in (root / TRACE).read_text().splitlines()]


def _task_keys(root: Path) -> list[tuple[str, int]]:
    """The trace's task lines in order: ``("call", task)`` for a task's model call,
    ``("decision", task)`` for its decision."""
    out = []
    for line in _lines(root):
        if line["type"] == "model_call" and line["call_key"][1] > 0:
            out.append(("call", line["call_key"][1]))
        elif line["type"] == "decision" and "task" in line:
            out.append(("decision", line["task"]))
    return out


def _assert_task_order(root: Path, *, cut: tuple[int, ...] = ()) -> int:
    """The trace's invariant (``loop.py``'s docstring): task decisions run 1..k once each,
    in order; each task's model calls come after the decision before it and before its
    own, written in its epoch; the tasks ``cut`` by a hard stop have calls and no
    decision, after the last. ``k``."""
    lines = _task_keys(root)
    decided = [task for kind, task in lines if kind == "decision"]
    assert decided == list(range(1, len(decided) + 1)), decided
    last = 0
    for kind, task in lines:
        if kind == "decision":
            last = task
        else:
            assert task == last + 1 or (task in cut and last == len(decided)), (kind, task, last)
    assert {task for kind, task in lines if kind == "call" and task > len(decided)} == set(cut)
    for line in _lines(root):
        if line["type"] == "model_call" and line["call_key"][1] > 0:
            assert line["epoch"] == line["call_key"][1]
    return len(decided)


# ── the same run, whatever the timing ──────────────────────────────────────


@pytest.mark.parametrize("team", list(TEAMS))
def test_four_agents_make_the_same_run_whatever_order_their_calls_end_in(tmp_path, team):
    """Two runs of four agents, one whose later tasks' calls end first and one whose
    earlier ones do, write the same trace but for its times, journal the same state and
    report the same; the calls ran at once; the trace keeps task order."""
    early, late = Keyed(_early_first), Keyed(_late_first)
    first = _run(tmp_path / "early", early, options=TEAMS[team], max_evaluations=6)
    second = _run(tmp_path / "late", late, options=TEAMS[team], max_evaluations=6)
    a, b = tmp_path / "early" / "run", tmp_path / "late" / "run"
    assert early.overlap() >= 2 and late.overlap() >= 2, "the agents' calls ran at once"
    assert _lines(a) == _lines(b)
    assert _strategy_state(a) == _strategy_state(b)
    assert first["strategy_report"] == second["strategy_report"]
    assert first["best"]["id"] == second["best"]["id"]
    tasks = _assert_task_order(a)
    assert tasks == first["strategy_report"]["tasks"] and tasks >= 7
    decisions = [d for d in _decisions(a) if "task" in d]
    stages_seen = [d["stage"] for d in decisions]
    assert first["strategy_report"]["stage_tasks"] == {
        stage: stages_seen.count(stage) for stage in ("research", "strategize", "review", "build")}
    assert {d["agent"] for d in decisions} == {1, 2, 3, 4}
    assert first["strategy_report"]["stopped_by"] == "evaluations"


def test_by_the_rules_four_agents_start_four_tasks_at_once_counting_those_in_flight(tmp_path):
    """The rules count the tasks in flight: the first four are research, two strategies
    and a build -- a refinement of the seed, no strategy having landed yet -- on agents
    1-4; a task goes to the lowest free agent; with more than one agent a flat board's
    elites number five."""
    client = Keyed(_early_first)
    _run(tmp_path, client, options=TEAMS["rules"], max_evaluations=6)
    root = tmp_path / "run"
    tasks = [d for d in _decisions(root) if "task" in d]
    assert [(d["task"], d["stage"], d["agent"]) for d in tasks[:4]] == [
        (1, "research", 1), (2, "strategize", 2), (3, "strategize", 3), (4, "build", 4)]
    assert (tasks[3]["mode"], tasks[3]["strategy"]) == ("refine", None)
    assert [d["stage"] for d in tasks] == ["research", "strategize", "strategize", "build",
                                          "build", "build", "build", "build"]
    assert [d["agent"] for d in tasks[4:]] == [1, 2, 3, 4]
    assert [(d["mode"], d.get("strategy")) for d in tasks[4:]] == [
        ("refine", None), ("fresh", "s1"), ("fresh", "s2"), ("fresh", "s1")]
    assert not any("island" in d for d in tasks)
    board = _island(root)["board"]
    authors = {c["id"]: c["author"] for c in board["candidates"]}
    assert all(authors[d["child"]] == f"builder-{d['agent']}"
               for d in tasks if d["step_type"] == "judged")
    assert [n["author"] for n in board["notes"]] == ["researcher-1", "researcher-1"]
    assert [s["author"] for s in board["strategies"]] == ["strategist-2", "strategist-3"]


def test_a_fixed_policy_takes_its_shares_and_reports_them(tmp_path):
    """``stages=fixed``: the shares named (normalized) are each stage's target, the task
    lowest against its share next, research once at first; the report shows them."""
    client = Keyed(_early_first)
    report = _run(tmp_path, client, options=TEAMS["fixed"], max_evaluations=6)
    tasks = [d for d in _decisions(tmp_path / "run") if "task" in d]
    assert [d["stage"] for d in tasks] == ["research", "strategize", "build", "build", "build",
                                          "research", "review", "build", "strategize", "build"]
    shares = report["strategy_report"]["stage_shares"]
    assert shares["mode"] == "fixed" and shares["shares"] == {
        "research": 0.2, "strategize": 0.2, "build": 0.5, "review": 0.1}


def test_an_adaptive_policy_starts_from_the_assess_call_and_moves_its_shares(tmp_path):
    """``stages=adaptive``: before the first task one assess call, on the strategy's own
    thread with the key ``("assess", 0, 0, 0)``, rates each stage's need; its ratings
    become the starting shares (build at least ``MIN_BUILD_SHARE``), recorded in the
    ``assess`` decision; the shares move with the builds' outcomes."""
    client = Keyed(_early_first)
    report = _run(tmp_path, client, options=TEAMS["adaptive"], max_evaluations=6)
    root = tmp_path / "run"
    assert client.calls[0]["call_key"] == ("assess", 0, 0, 0)
    assert client.calls[0]["thread"] == threading.main_thread().name
    assert client.calls[0]["prompt"].startswith("TASK: ASSESS")
    assess = next(d for d in _decisions(root) if d["step_type"] == "assess")
    assert assess["ratings"] == {k: v for k, v in RATINGS.items() if k != "rationale"}
    assert assess["rationale"] == "Builds pay here."
    assert assess["shares"]["build"] == max(assess["shares"].values())
    tasks = [d for d in _decisions(root) if "task" in d]
    assert [d["stage"] for d in tasks] == ["research", "strategize", "build", "build", "build",
                                          "build", "build"]
    assert _island(root)["shares"]["base"] == assess["shares"]
    shares = report["strategy_report"]["stage_shares"]
    assert shares["mode"] == "adaptive" and shares["since_improvement"] == 1
    assert shares["shares"] != {k: round(v, 3) for k, v in assess["shares"].items()}, (
        "the builds' outcomes moved them")


def test_an_assess_reply_that_cannot_be_read_leaves_the_default_shares(tmp_path):
    def fault(key: tuple) -> None:
        if key[0] == "assess":
            raise RuntimeError("assess route down")

    report = _run(tmp_path, Keyed(fault=fault), options=TEAMS["adaptive"], max_evaluations=4)
    failed = next(d for d in _decisions(tmp_path / "run") if d["step_type"] == "assess_failed")
    assert failed["error"] == "RuntimeError: assess route down"
    assert _island(tmp_path / "run")["shares"]["base"] == dict(DEFAULT_SHARES)
    assert report["strategy_report"]["stage_shares"]["mode"] == "adaptive"


# ── who does what ──────────────────────────────────────────────────────────


def test_only_the_coordinator_grades_keeps_and_writes_the_trace(tmp_path, monkeypatch):
    """``Run.evaluate_many``, ``Run.attempt``, ``Run.keep`` and every trace line run on the
    strategy's own thread; every task's call runs on an agent's."""
    threads: dict[str, set[str]] = {}

    def watched(owner: Any, name: str) -> None:
        method = getattr(owner, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            threads.setdefault(name, set()).add(threading.current_thread().name)
            return method(*args, **kwargs)

        monkeypatch.setattr(owner, name, call)

    for name in ("evaluate_many", "attempt", "keep"):
        watched(Run, name)
    watched(TraceRecorder, "_write")
    client = Keyed(_late_first)
    _run(tmp_path, client, options=TEAMS["islands"], max_evaluations=6)
    main = threading.main_thread().name
    assert threads == {name: {main} for name in ("evaluate_many", "attempt", "keep", "_write")}
    tasks = [c for c in client.calls if c["call_key"][1] > 0]
    assert tasks and all(c["thread"].startswith("team-agent") for c in tasks)
    assert len({c["thread"] for c in tasks}) == 4


# ── the islands layout ─────────────────────────────────────────────────────


def test_on_the_islands_layout_each_island_has_its_board_its_agents_and_its_angle(tmp_path):
    """``layout=islands`` (two by default): one frame call before the first task gives
    each island an angle, shown in every request of its tasks; agents 1 and 3 work island
    0, 2 and 4 island 1; each board starts from the seed and holds only its own tasks'
    entries; each decision names its agent and island; the report shows each island."""
    client = Keyed(_early_first)
    report = _run(tmp_path, client, options=TEAMS["islands"], max_evaluations=6)
    root = tmp_path / "run"
    assert client.calls[0]["call_key"] == ("frame", 0, 0, 0)
    assert client.calls[0]["prompt"].startswith("TASK: FRAME")
    assert "Propose 2 genuinely different angles" in client.calls[0]["prompt"]
    frame = next(d for d in _decisions(root) if d["step_type"] == "frame")
    angles = ["Angle 1: Work the problem from side 1.", "Angle 2: Work the problem from side 2."]
    assert frame["framings"] == angles

    tasks = [d for d in _decisions(root) if "task" in d]
    assert all(d["island"] == (d["agent"] - 1) % 2 for d in tasks)
    assert {d["island"] for d in tasks} == {0, 1}
    for call in client.calls[1:]:
        task = next(d for d in tasks if d["task"] == call["call_key"][1])
        own, other = angles[task["island"]], angles[1 - task["island"]]
        assert own in call["prompt"] and other not in call["prompt"], call["call_key"]
    seed = next(d for d in _decisions(root) if d["step_type"] == "seed")["candidate"]
    for index in (0, 1):
        board = _island(root, index)["board"]
        assert board["candidates"][0]["id"] == seed
        mine = {child for d in tasks if d["island"] == index for child in d["landed"]}
        landed = {e["id"] for kind in ("notes", "strategies", "candidates", "reviews")
                  for e in board[kind]} - {seed}
        assert landed == mine
        assert _island(root, index)["framing"] == angles[index]
    islands = report["strategy_report"]["islands"]
    assert [(i["island"], i["agents"], i["framing"]) for i in islands] == [
        (0, [1, 3], angles[0]), (1, [2, 4], angles[1])]
    assert sum(i["stage_tasks"]["build"] for i in islands) == (
        report["strategy_report"]["stage_tasks"]["build"])
    assert "build_modes" not in report["strategy_report"]


def test_a_frame_call_that_fails_leaves_the_islands_without_an_angle(tmp_path):
    def fault(key: tuple) -> None:
        if key[0] == "frame":
            raise RuntimeError("frame route down")

    client = Keyed(fault=fault)
    _run(tmp_path, client, options=TEAMS["islands"], max_evaluations=4)
    root = tmp_path / "run"
    assert [d["step_type"] for d in _decisions(root)][2] == "frame_failed"
    assert all("angle of attack" not in c["prompt"] for c in client.calls
               if c["call_key"][0] != "frame")
    assert _island(root, 0)["framing"] == _island(root, 1)["framing"] == ""


# ── kill and resume ────────────────────────────────────────────────────────


def test_a_run_killed_with_builds_in_flight_resumes_them_first_as_the_same_builds(
        tmp_path, monkeypatch):
    """Four agents; the process dies in task 7's build session while build 8 and
    strategize 9 are in flight. Resumed, it starts the tasks in flight at the last
    journaled state first, in task order -- each with the same call key and request as the
    run that was never killed -- and then goes on as that run did: the same decisions,
    board, bandit and report. No task is lost or made twice: each task's decision is in
    the trace once, in order, and the killed build's call once. The fresh builds in flight
    were counted as their strategies' builds when they were taken, and journaled so; made
    again, they are not counted again."""
    whole = Keyed(_late_first)
    whole_report = _run(tmp_path / "whole", whole, options=TEAMS["rules"], max_evaluations=7)
    whole_root = tmp_path / "whole" / "run"

    def dies(key: tuple) -> None:
        if tuple(key[:2]) == ("build", 7):
            raise _Crash

    with pytest.raises(_Crash):
        _run(tmp_path / "cut", Keyed(_late_first, fault=dies), options=TEAMS["rules"],
             max_evaluations=7)
    cut_root = tmp_path / "cut" / "run"
    state = _strategy_state(cut_root)
    inflight = [(t["stage"], t["task"], t["agent"]) for t in state["inflight"]]
    assert inflight == [("build", 7, 3), ("build", 8, 4), ("strategize", 9, 1)]
    done = max(d["task"] for d in _decisions(cut_root) if "task" in d)
    assert done == 6
    flying = Counter(t["strategy"] for t in state["inflight"] if t["strategy"])
    assert sum(flying.values()) == 2, "builds 7 and 8 are fresh"
    assert state["islands"][0]["strategy_builds"] == dict(_followed(cut_root) + flying)

    started: list[int] = []
    start = Agents.start

    def watched(self: Agents, number: int, work: Any) -> None:
        started.append(number)
        start(self, number, work)

    monkeypatch.setattr(Agents, "start", watched)
    resumed = Keyed(_early_first)
    report = _run(tmp_path / "cut", resumed, options=TEAMS["rules"], resume=True,
                  max_evaluations=7)
    assert started[:3] == [7, 8, 9], "the tasks in flight are made again first"
    assert started == sorted(started) and started[0] == 7
    before = {tuple(c["call_key"]): c["prompt"] for c in whole.calls}
    for call in resumed.calls:
        assert before[tuple(call["call_key"])] == call["prompt"], call["call_key"]
    assert sorted(tuple(c["call_key"]) for c in resumed.calls) == sorted(
        tuple(c["call_key"]) for c in whole.calls if c["call_key"][1] > done)

    decisions = [line for line in _lines(cut_root) if line["type"] == "decision"]
    assert decisions == [line for line in _lines(whole_root) if line["type"] == "decision"]
    assert _assert_task_order(cut_root) == whole_report["strategy_report"]["tasks"]
    after = [d for d in decisions if "task" in d and d["task"] > done]
    assert (after[0]["task"], after[0]["stage"]) == (7, "build")
    keys = [line["call_key"] for line in _lines(cut_root) if line["type"] == "model_call"]
    assert [k for k in keys if k[:2] == ["build", 7]] == [["build", 7, 0, 0]]
    assert _island(cut_root)["strategy_builds"] == _island(whole_root)["strategy_builds"] == (
        dict(_followed(whole_root))), "each fresh build counted once"
    assert _island(cut_root) == _island(whole_root)
    assert report["strategy_report"] == whole_report["strategy_report"]
    assert report["evaluations"] == whole_report["evaluations"]


def test_a_strategize_task_made_again_on_a_resume_shows_the_builds_taken_when_chosen(
        tmp_path):
    """Four agents; the process dies in strategize 9's call. Task 9 was chosen with s1's
    two fresh builds and s2's one taken; build 11, chosen after it, took s2's second and
    was journaled counted, so the island now holds s2 tried. Resumed, task 9 is made again
    with exactly the request it was first made with -- s2 open with its one build, from
    the counts its ticket holds from when it was chosen -- and the run ends as the run
    that was never killed."""
    whole = Keyed(_late_first)
    whole_report = _run(tmp_path / "whole", whole, options=TEAMS["rules"], max_evaluations=7)

    def dies(key: tuple) -> None:
        if tuple(key[:2]) == ("strategize", 9):
            raise _Crash

    with pytest.raises(_Crash):
        _run(tmp_path / "cut", Keyed(_late_first, fault=dies), options=TEAMS["rules"],
             max_evaluations=7)
    cut_root = tmp_path / "cut" / "run"
    state = _strategy_state(cut_root)
    assert [(t["task"], t["stage"], t["strategy"], t["strategy_builds"])
            for t in state["inflight"]] == [(9, "strategize", None, {"s1": 2, "s2": 1}),
                                            (10, "review", None, {}), (11, "build", "s2", {})]
    assert state["islands"][0]["strategy_builds"] == {"s1": 2, "s2": 2}, "build 11 is counted"

    resumed = Keyed(_early_first)
    report = _run(tmp_path / "cut", resumed, options=TEAMS["rules"], resume=True,
                  max_evaluations=7)

    def strategize_9(client: Keyed) -> str:
        return next(c["prompt"] for c in client.calls
                    if tuple(c["call_key"]) == ("strategize", 9, 0, 0))

    again = strategize_9(resumed)
    assert again == strategize_9(whole)
    assert "- s1 [tried; 2 build(s), no valid candidate] Strategy of task 2" in again
    assert "- s2 [open; 1 build(s), no valid candidate] Strategy of task 3" in again
    assert _island(cut_root) == _island(tmp_path / "whole" / "run")
    assert report["strategy_report"] == whole_report["strategy_report"]


# ── the budget ─────────────────────────────────────────────────────────────


def test_no_task_starts_without_room_for_every_build_in_flight(tmp_path):
    """Three evaluations: the seed's and two builds'. Four agents start research, two
    strategies and a build, then one more build; with two builds in flight the budget has
    room for no other task, so the free agents wait, and once both are judged the search
    ends on the evaluations. No build is left ungraded and no task is cut."""
    client = Keyed(_late_first)
    report = _run(tmp_path, client, options=TEAMS["rules"], max_evaluations=3)
    root = tmp_path / "run"
    tasks = [d for d in _decisions(root) if "task" in d]
    assert [(d["stage"], d["step_type"]) for d in tasks] == [
        ("research", "research"), ("strategize", "strategize"),
        ("strategize", "strategize"), ("build", "judged"), ("build", "judged")]
    assert report["evaluations"] == 3 and report["strategy_report"]["tasks"] == 5
    assert report["strategy_report"]["stopped_by"] == "evaluations"
    assert not any(d["step_type"] == "evaluation_refused" for d in _decisions(root))
    assert {c["call_key"][1] for c in client.calls} == {1, 2, 3, 4, 5}
    assert _strategy_state(root)["inflight"] == []


@pytest.mark.parametrize("reason", [
    "token budget exhausted", "cost budget exhausted",
    "cost unavailable; cost-limited work cannot continue"], ids=["tokens", "cost", "unpriced"])
def test_a_spent_token_budget_cuts_the_tasks_in_flight_and_ends_their_calls(tmp_path, reason):
    """Task 7's call finds the token budget spent (``BudgetExhausted``), or the cost
    budget, or a spend it cannot price: the same stop. The run stops on it at once: the
    calls of the tasks in flight (8-10) are ended by the agents' cancellation, written to
    the trace, and no decision is recorded for them, as for task 7; the report counts the
    tasks started, the cut ones too and apart (``stage_cut``), and a strategy the fresh
    builds applied (a cut one is uncounted with its stage's count, ``Island.uncount``); the
    final evaluation still runs."""
    def fault(key: tuple) -> None:
        if tuple(key[:2]) == ("build", 7):
            raise BudgetExhausted(reason)

    client = Keyed(_early_first, stall=lambda key: key[1] > 7, fault=fault)
    report = _run(tmp_path, client, options=TEAMS["rules"], max_evaluations=12)
    root = tmp_path / "run"
    applied = _assert_task_order(root, cut=(7, 8, 9, 10))
    assert applied == 6
    cut = [line for line in _lines(root) if line["type"] == "model_call"
           and line["call_key"][1] > 7]
    assert sorted(line["call_key"][1] for line in cut) == [8, 9, 10]
    assert all(line["error"].startswith("CancelledError") for line in cut)
    team = report["strategy_report"]
    assert team["stopped_by"] == reason and team["tasks"] == 10
    stages_seen = [d["stage"] for d in _decisions(root) if "task" in d]
    cut_seen = [stage for stage, task in {(line["call_key"][0], line["call_key"][1])
                                          for line in _lines(root) if line["type"] == "model_call"
                                          and line["call_key"][1] >= 7}]
    assert len(cut_seen) == 4
    stages = ("research", "strategize", "review", "build")
    assert team["stage_tasks"] == {
        stage: stages_seen.count(stage) + cut_seen.count(stage) for stage in stages}
    assert team["stage_cut"] == {stage: cut_seen.count(stage) for stage in stages}
    builds = _island(root)["strategy_builds"]
    assert {k: n for k, n in builds.items() if n} == dict(_followed(root))
    assert 0 in builds.values(), "a fresh build was cut, and uncounted"
    assert team["test_eval"] == "done"
    assert _strategy_state(root)["inflight"] == []
    assert [e for e in _journal(root) if e.get("event") == "strategy_state"][-1]["state"][
        "searched"] is True


def test_a_build_the_harness_refuses_to_grade_is_decided_in_task_order_with_those_after_it(
        tmp_path, monkeypatch):
    """The harness refuses the first child's rollouts (``Refused``: a rollout budget too small
    for them). The search ends on it and the build is not counted, but its decision
    ``evaluation_refused`` carries its task, so with the tasks in flight after it decided as
    they finish, every task number has its one decision, in order."""
    original, graded = Run.evaluate_many, []

    def evaluate_many(self: Run, requests: Any, *args: Any, **kwargs: Any) -> Any:
        graded.append(requests[0].candidate.id)
        if len(graded) == 2:  # the seed's, then the first child's
            raise OuterLoopError("the rollout budget is spent (12 of 12); a strategy must ask "
                                 "budget_left() before evaluating")
        return original(self, requests, *args, **kwargs)

    monkeypatch.setattr(Run, "evaluate_many", evaluate_many)
    report = _run(tmp_path, Keyed(_early_first), options=TEAMS["fixed"], max_evaluations=12)
    root = tmp_path / "run"
    applied = _assert_task_order(root)
    decided = [d for d in _decisions(root) if "task" in d]
    (refused,) = [d for d in decided if d["step_type"] == "evaluation_refused"]
    assert (refused["stage"], refused["landed"]) == ("build", [])
    assert refused["reason"].startswith("the rollout budget is spent")
    assert refused["task"] < applied, "the tasks in flight after it were decided"
    team = report["strategy_report"]
    assert team["stopped_by"] == refused["reason"] and team["tasks"] == applied
    started = Counter(d["stage"] for d in decided)
    stages = ("research", "strategize", "review", "build")
    assert team["stage_tasks"] == {stage: started[stage] for stage in stages}
    assert team["stage_cut"] == {stage: int(stage == "build") for stage in stages}


# ── the dollar work line ───────────────────────────────────────────────────

#: A $2 limit with $1 of it kept for the end-of-run scoring: the work line is $1.
LINE = {"max_cost_usd": 2.0, "validation_reserve_usd": 1.0}
#: Under the fixed policy (``TEAMS["fixed"]``) task 5 is a build, and when it is taken back
#: tasks 6-8 -- research, a review and a build -- are in flight.
CROSSING, IN_FLIGHT = 5, (6, 7, 8)
#: The stop the line ends the search with.
STOP = "cost budget exhausted" + RESERVE_RETAINED


class Priced(Keyed):
    """``Keyed`` charged to a cost-limited run's budget as ``DshModelClient`` charges it: a
    call is refused before it starts by a start check (``RunBudget.checkpoint``), polls with
    a running check while it waits, records what it cost when it answers (``cost(key)``
    dollars) and is checked as a running call again. Task ``CROSSING``'s build waits until
    the tasks ``IN_FLIGHT`` have begun; theirs wait until the line has refused a build's
    grading (``refused``), then answer one after another in ``order``, or until cut."""

    def __init__(self, cost: Callable[[tuple], float], *, order: tuple[int, ...] = IN_FLIGHT,
                 budget: Any = None, cancel: threading.Event | None = None,
                 shared: "Priced | None" = None) -> None:
        super().__init__(cancel=cancel, shared=shared)
        self.cost, self.order, self.budget = cost, order, budget
        self.began = {} if shared is None else shared.began
        self.ended = {} if shared is None else shared.ended
        self.refused = threading.Event() if shared is None else shared.refused

    def _copy(self, budget: Any, cancel: threading.Event | None) -> "Priced":
        return Priced(self.cost, order=self.order, budget=budget, cancel=cancel, shared=self)

    def with_budget(self, budget: Any) -> "Priced":
        return self._copy(budget, self.cancel)

    def with_cancellation(self, event: threading.Event) -> "Priced":
        return self._copy(self.budget, event)

    @staticmethod
    def route() -> dict[str, str]:
        """The priced route its stages' first holds are priced on (``costs.first_hold``)."""
        return dict(ROUTE)

    def _event(self, events: dict[int, threading.Event], task: int) -> threading.Event:
        with self._lock:
            return events.setdefault(task, threading.Event())

    def _wait(self, *events: threading.Event) -> None:
        """Poll as a running call does until every one of ``events`` is set; a cut ends it."""
        deadline = time.monotonic() + 30
        while not all(event.is_set() for event in events):
            assert time.monotonic() < deadline, "a call waited for something that never came"
            if self.cancel is not None and self.cancel.is_set():
                raise CancelledError("model completion cancelled; not retried")
            self.budget.checkpoint(running=True)
            time.sleep(0.005)

    def complete(self, prompt: str, *, system: str = "", **session: Any) -> str:
        key = current_call_key()
        self.budget.checkpoint()
        call = {"call_key": key, "prompt": prompt, "thread": threading.current_thread().name,
                "began": time.monotonic(), "ended": None}
        with self._lock:
            self.calls.append(call)
        task = key[1]
        self._event(self.began, task).set()
        try:
            if task == CROSSING:
                self._wait(*(self._event(self.began, n) for n in IN_FLIGHT))
            elif task in self.order:
                before = self.order[:self.order.index(task)]
                self._wait(self.refused, *(self._event(self.ended, n) for n in before))
            self.budget.record_usage("-".join(map(str, key)), 1000,
                                     estimated_cost_usd=self.cost(key))
            self.budget.checkpoint(running=True)
            return self._reply(key, session)
        finally:
            call["ended"] = time.monotonic()
            self._event(self.ended, task).set()


def _at_the_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cost: Callable[[tuple], float],
                 order: tuple[int, ...] = IN_FLIGHT) -> tuple[dict[str, Any], Path]:
    """A team run under ``LINE`` whose model is ``Priced`` at ``cost``, the tasks in flight
    answering in ``order``, every grading the line refuses noted (``Priced.refused``); its
    report and its run folder. The toy's graph calls no model, and the cost limit never
    refuses such a grading, so here it counts as one that calls a model (``Loop._spends``)
    and the line refuses it."""
    from refactory_dsh.loop import Loop

    monkeypatch.setattr(Loop, "_spends", staticmethod(lambda candidate: True))
    client = Priced(cost, order=order)
    original = Run.evaluate_many

    def evaluate_many(self: Run, *args: Any, **kwargs: Any) -> Any:
        try:
            return original(self, *args, **kwargs)
        except BudgetStopped:
            client.refused.set()
            raise

    monkeypatch.setattr(Run, "evaluate_many", evaluate_many)
    report = _run(tmp_path, client, options=TEAMS["fixed"], max_evaluations=12, **LINE)
    return report, tmp_path / "run"


def _crossing(key: tuple) -> float:
    """A cent a call, but task ``CROSSING``'s build, which takes the run past the line."""
    return 1.0 if key[1] == CROSSING else 0.01


def test_at_the_dollar_work_line_the_tasks_in_flight_finish_on_the_reserve(tmp_path, monkeypatch):
    """cap6: task 5's build takes the run past the work line, and the line refuses its
    grading while research, a review and a build are in flight. The search ends on the line
    without cutting them: no call is cancelled, the research and the review are applied
    (their board entries and decisions), the build whose grading the line refuses is not
    counted, as task 5 is not, and each of the two is decided ``stopped_at_line``, so every
    task number has its one decision, in order (cap7's trace had holes at the tasks the
    line stopped); every cost stays known, and the end-of-run scoring runs on the reserve."""
    report, root = _at_the_line(tmp_path, monkeypatch, _crossing)
    lines = _lines(root)
    assert not any(str(line.get("error", "")).startswith("CancelledError") for line in lines)
    assert _assert_task_order(root) == 8
    tasks = {d["task"]: d for d in _decisions(root) if "task" in d}
    assert {n: (d["stage"], d["step_type"]) for n, d in tasks.items() if n > 4} == {
        5: ("build", "stopped_at_line"), 6: ("research", "research"), 7: ("review", "review"),
        8: ("build", "stopped_at_line")}
    assert all((tasks[n]["reason"], tasks[n]["landed"]) == (STOP, []) for n in (5, 8))
    board = _island(root)["board"]
    assert [r["author"] for r in board["reviews"]] == [f"reviewer-{tasks[7]['agent']}"]
    assert {c["call_key"][1] for c in [line for line in lines if line["type"] == "model_call"]
            if c["call_key"][1] > 0} == {1, 2, 3, 4, 5, 6, 7, 8}
    team = report["strategy_report"]
    assert report["bound"] == team["stopped_by"] == STOP and team["tasks"] == 8
    # Every task started, the two builds the line refused too, and those two apart.
    assert team["stage_tasks"] == {"research": 2, "strategize": 1, "review": 1, "build": 4}
    assert team["stage_cut"] == {"research": 0, "strategize": 0, "review": 0, "build": 2}
    assert team["test_eval"] == "done", team
    ledger = RunBudget.from_path(root / LEDGER).snapshot()
    assert ledger["cost_status"] != "unavailable"
    assert 1.0 <= ledger["estimated_cost_usd"] < 2.0
    # Past the line: the crossing build's $0.04, then the three tasks in flight, a cent each.
    spent = report["reserve_spent_at_line"]
    assert spent["usd"] == pytest.approx(0.07)
    assert sorted(w["worker_id"] for w in spent["workers"]) == [
        "build-5-0-0", "build-8-0-0", "research-6-0-0", "review-7-0-0"]
    assert _strategy_state(root)["inflight"] == []


def test_running_work_that_reaches_the_whole_limit_is_still_cut(tmp_path, monkeypatch):
    """The same run, but the review and the build in flight answer first, and then the
    research takes the run past the whole $2 limit: the line no longer holds alone, so
    the search is cut there -- the review and the build, answered, are applied no more
    than the research is (no decision for any of them: a cut trims the tail only, after
    task 5's ``stopped_at_line``) -- and the end-of-run scoring is refused, saying the
    reserve went to the work running at the line. The real run this follows reported
    ``stopped_by`` "final validation reserve retained" beside that bound, and no build
    among its tasks: the search's reason is read again once the cut work is charged, so
    both say the same, and every task started is counted, the cut ones apart."""
    def cost(key: tuple) -> float:
        return 1.5 if key[1] == 6 else _crossing(key)

    report, root = _at_the_line(tmp_path, monkeypatch, cost, order=(7, 8, 6))
    assert _assert_task_order(root, cut=IN_FLIGHT) == 5
    tasks = {d["task"]: d for d in _decisions(root) if "task" in d}
    assert tasks[5]["step_type"] == "stopped_at_line"
    calls = {line["call_key"][1]: line.get("error") for line in _lines(root)
             if line["type"] == "model_call" and line["call_key"][1] in IN_FLIGHT}
    assert sorted(calls) == [6, 7, 8] and not calls[7] and not calls[8], calls
    assert calls[6].startswith("BudgetExhausted: cost budget exhausted"), calls
    team = report["strategy_report"]
    said = "cost budget exhausted" + RESERVE_SPENT.format(
        spent=report["reserve_spent_at_line"]["usd"])
    assert team["stopped_by"] == report["bound"] == said
    assert team["test_eval"] != "done", team
    assert said in team["test_eval_reason"], team
    assert team["stage_tasks"] == {"research": 2, "strategize": 1, "review": 1, "build": 4}
    assert team["stage_cut"] == {"research": 1, "strategize": 0, "review": 1, "build": 2}
    assert _strategy_state(root)["inflight"] == []


@pytest.mark.parametrize("model", [False, True], ids=["no model", "a model"])
def test_a_build_finished_on_the_reserve_is_graded_when_its_grading_calls_no_model(
        tmp_path, monkeypatch, model):
    """The real run this follows: builds that finished on the reserve past the work line
    had their gradings -- a sealed program run, no model -- refused at the line, each
    decided ``stopped_at_line``, their work thrown away. Only a model call costs dollars:
    the first build takes the run past the $0.60 line ($0.71 of $1), and its grading, which
    calls no model, still runs, so it is judged and kept. A grading that can spend (here the
    toy counted as one that calls a model) is refused at the line as before. Either way the
    search ends on the line's own reason, and the end-of-run scoring runs on the reserve."""
    from refactory_dsh.loop import Loop

    if model:
        monkeypatch.setattr(Loop, "_spends", staticmethod(lambda candidate: True))
    report, root, _log = _billed(tmp_path, monkeypatch, _builds_cost(0.65, 0.02),
                                 max_cost_usd=1.0, validation_reserve_usd=0.4)
    builds = [d for d in _decisions(root) if d.get("stage") == "build"]
    assert [d["step_type"] for d in builds] == (["stopped_at_line"] if model else ["judged"])
    assert len(_island(root)["board"]["candidates"]) == (1 if model else 2)
    team = report["strategy_report"]
    assert team["stopped_by"] == report["bound"] == STOP
    assert team["test_eval"] == "done", team
    assert report["reserve_spent_at_line"]["usd"] == pytest.approx(0.11)
    assert not any(line.get("error") for line in _lines(root)), "no call refused or cut"


# ── holding a task's cost before it starts ─────────────────────────────────

#: A route the ledger prices, for the worker receipts a billed call begins.
ROUTE = {"worker_backend": "dsh", "provider": "anthropic", "model": "claude-sonnet-5-5"}


class Billed(Keyed):
    """``Keyed`` billed as a priced worker is under a cost limit: a call is refused before it
    starts by a start check, begins a worker receipt (``workers.begin``: its task's agent
    notes it, ``workers.noting_workers``) and, on an agent, answers only once the
    coordinator takes its task back (``taken``, set by ``_billed``), so while the next task
    is chosen the tasks in flight have spent nothing, and which tasks start, and when, is
    the same on every run. It records ``cost(key)`` dollars for its worker and checks again
    as a running call. ``fault(key)`` may raise in place of a reply."""

    def __init__(self, cost: Callable[[tuple], float], receipts: Path, *,
                 fault: Callable[[tuple], None] = lambda key: None, budget: Any = None,
                 cancel: threading.Event | None = None, shared: "Billed | None" = None) -> None:
        super().__init__(fault=fault, cancel=cancel, shared=shared)
        self.cost, self.receipts, self.budget = cost, receipts, budget
        self.taking: dict[int, threading.Event] = {} if shared is None else shared.taking

    def _copy(self, budget: Any, cancel: threading.Event | None) -> "Billed":
        return Billed(self.cost, self.receipts, fault=self.fault, budget=budget, cancel=cancel,
                      shared=self)

    def with_budget(self, budget: Any) -> "Billed":
        return self._copy(budget, self.cancel)

    def with_cancellation(self, event: threading.Event) -> "Billed":
        return self._copy(self.budget, event)

    @staticmethod
    def route() -> dict[str, str]:
        """The route every stage's calls go to, as ``DshModelClient.route`` names it: a
        stage's first hold is priced on it (``costs.first_hold``)."""
        return dict(ROUTE)

    def taken(self, task: int) -> threading.Event:
        with self._lock:
            return self.taking.setdefault(task, threading.Event())

    def _cancelled(self) -> None:
        if self.cancel is not None and self.cancel.is_set():
            raise CancelledError("model completion cancelled; not retried")

    def complete(self, prompt: str, *, system: str = "", **session: Any) -> str:
        key = current_call_key()
        self.budget.checkpoint()
        worker = workers.begin(self.receipts, ROUTE).stem
        call = {"call_key": key, "prompt": prompt, "thread": threading.current_thread().name,
                "began": time.monotonic(), "ended": None}
        with self._lock:
            self.calls.append(call)
        try:
            if key[1] > 0:
                deadline = time.monotonic() + 30
                while not self.taken(key[1]).wait(0.005):
                    self._cancelled()
                    assert time.monotonic() < deadline, f"task {key[1]} was never taken back"
                self._cancelled()
            self.fault(key)
            self.budget.record_usage(worker, 1000, estimated_cost_usd=self.cost(key))
            self.budget.checkpoint(running=True)
            return self._reply(key, session)
        finally:
            call["ended"] = time.monotonic()


#: What ``_billed`` wraps, unwrapped, so a test may make two billed runs.
_ORIGINAL = (Agents.take, TeamLoop._reserve, TeamLoop._settle)


def _billed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cost: Callable[[tuple], float], *,
            fault: Callable[[tuple], None] = lambda key: None, resume: bool = False,
            **limits: Any) -> tuple[dict[str, Any], Path, list[tuple[Any, ...]]]:
    """A run of four agents by the rules under ``limits``, its model ``Billed`` at ``cost``:
    its report, its run folder and its holds' log -- each hold (with the builds then in
    flight beside it), each task that did not fit, and each settle (whether its task was
    taken back, or cut)."""
    client = Billed(cost, tmp_path / "receipts", fault=fault)
    take, reserve, settle = _ORIGINAL

    def taking(self: Agents, number: int) -> Any:
        client.taken(number).set()
        return take(self, number)

    log: list[tuple[Any, ...]] = []

    def reserving(self: TeamLoop, stage: str) -> str | None:
        hold = reserve(self, stage)
        log.append(("hold" if hold else "misfit", stage, self._builds()))
        return hold

    def settling(self: TeamLoop, hold: str, stage: str, noted: Any) -> None:
        log.append(("settle", stage, noted is not None))
        settle(self, hold, stage, noted)

    monkeypatch.setattr(Agents, "take", taking)
    monkeypatch.setattr(TeamLoop, "_reserve", reserving)
    monkeypatch.setattr(TeamLoop, "_settle", settling)
    report = _run(tmp_path, client, options=TEAMS["rules"], max_evaluations=12, resume=resume,
                  **limits)
    return report, tmp_path / "run", log


def _builds_cost(build: float, other: float = 0.01) -> Callable[[tuple], float]:
    return lambda key: build if key[0] == "build" else other


def _first_build_costly(key: tuple) -> float:
    """A cent a call, but task 4's build -- the first -- costs $0.30, so once it is taken
    back every build holds $0.30, the most a build has cost."""
    return 0.30 if tuple(key[:2]) == ("build", 4) else 0.01


#: The costs each stage's tasks hold once one is taken back, under ``_first_build_costly``.
LEARNED = {"research": 0.01, "strategize": 0.01, "build": 0.30, "review": 0.01}


def _waits_for_a_settle(log: list[tuple[Any, ...]], at: int) -> bool:
    """Whether, after the task at ``log[at]`` did not fit, a hold was settled before the
    next task started."""
    for entry in log[at + 1:]:
        if entry[0] == "settle":
            return True
        if entry[0] == "hold":
            return False
    return True


def test_under_a_cost_limit_four_agents_start_only_the_builds_whose_holds_fit_the_line(
        tmp_path, monkeypatch):
    """A $2.20 limit with $1 kept for the scoring: a $1.20 work line. Before a build is
    taken back each holds its first hold, priced on its route ($0.28 a Sonnet 5.5 build),
    so four fit and are in flight; once those four are taken back, the first at $0.30, each
    holds $0.30, so never more than two are in flight (a third would cross the line, which
    the whole limit would not stop): the third waits until a task is applied and its hold
    settled. Each stage's
    estimate is what its own tasks' workers cost (no other task's), journaled; every hold
    is settled, the line never crossed, the tasks applied in task order -- and a second run
    starts the same tasks at the same points."""
    limits = {"max_cost_usd": 2.2, "validation_reserve_usd": 1.0}
    report, root, log = _billed(tmp_path / "first", monkeypatch, _first_build_costly, **limits)
    settled = [n for n, entry in enumerate(log) if entry[:2] == ("settle", "build")]
    before = [entry[2] + 1 for entry in log[:settled[0]] if entry[:2] == ("hold", "build")]
    wave = settled[len(before) - 1]
    after = [entry[2] + 1 for entry in log[wave:] if entry[:2] == ("hold", "build")]
    assert before == [1, 2, 3, 4] and max(after) == 2 and len(after) >= 3, log
    third = [n for n, entry in enumerate(log) if n > wave and entry == ("misfit", "build", 2)]
    assert third and all(_waits_for_a_settle(log, n) for n in third), log
    assert _strategy_state(root)["stage_costs"] == LEARNED
    ledger = RunBudget.from_path(root / LEDGER).snapshot()
    assert "cost_holds" not in ledger and ledger["estimated_cost_usd"] <= 1.2
    assert not any(line.get("error") for line in _lines(root)), "no call refused or cut"
    assert _assert_task_order(root) == report["strategy_report"]["tasks"]
    assert report["strategy_report"]["test_eval"] == "done"
    again, second, relog = _billed(tmp_path / "second", monkeypatch, _first_build_costly,
                                   **limits)
    assert relog == log and _lines(second) == _lines(root)
    assert again["strategy_report"] == report["strategy_report"]


def test_a_cost_limit_too_small_for_the_next_task_ends_the_search_once_none_is_in_flight(
        tmp_path, monkeypatch):
    """A $0.40 work line: once the first build is taken back at $0.30, no build fits under
    it. The tasks in flight are applied, and with none left the search ends on the line --
    not "time or token budget" -- with no task cut or stopped, no call refused, the line not
    crossed, every hold settled and the scoring run on the reserve. The reason says what
    happened, the build's hold and what was left; the real run this follows said "cost
    budget exhausted" with $0.33 of its $0.40 unspent."""
    report, root, log = _billed(tmp_path, monkeypatch, _first_build_costly,
                                max_cost_usd=0.8, validation_reserve_usd=0.4)
    assert log[-1][:2] == ("misfit", "build") and all(
        entry[0] != "hold" or entry[1] != "build" for entry in log[log.index(
            ("settle", "build", True)):]), log
    team = report["strategy_report"]
    assert team["stopped_by"] == report["bound"] == (
        "cost limit: no build could start under the $0.40 work line (the $0.80 limit less "
        "the $0.40 reserve): the next would hold $0.30 and $0.07 is left; final validation "
        "reserve retained")
    assert "no build could start" in (root / "report.md").read_text()
    assert _assert_task_order(root) == team["tasks"]
    assert {d["step_type"] for d in _decisions(root) if "task" in d} <= {
        "research", "strategize", "review", "judged"}
    assert not any(line.get("error") for line in _lines(root)), "no call refused or cut"
    ledger = RunBudget.from_path(root / LEDGER).snapshot()
    assert "cost_holds" not in ledger and ledger["estimated_cost_usd"] <= 0.4
    assert team["test_eval"] == "done" and _strategy_state(root)["inflight"] == []


@pytest.mark.parametrize("reserve, seed_cost, safer", [
    (0.15, 0.0, "0.29"), (0.15, 0.02, "0.35"), (0.40, 0.0, None)],
    ids=["small", "small, a scoring that costs", "enough"])
def test_a_reserve_too_small_for_the_team_is_warned_at_launch_with_the_amount_to_set(
        tmp_path, monkeypatch, capsys, reserve, seed_cost, safer):
    """The real run this follows kept $0.15 for four agents, and the work cut at its whole
    limit took more than that. Once the seed is scored the run says, in one line, when the
    reserve is less than a request per agent (four of $0.072, a Sonnet 5.5 request) plus
    three times what the seed's scoring cost, and the amount to set; it does not refuse."""
    from refactory_packages.team.engine import Engine

    take_seed = Engine.take_seed

    def costing(self: Any, seed: Any) -> None:
        take_seed(self, seed)
        if seed_cost:  # the seed's scoring, charged as a model-calling mode's would be
            RunBudget.from_path(tmp_path / "run" / LEDGER).record_usage(
                "seed-scoring", 1, estimated_cost_usd=seed_cost)

    monkeypatch.setattr(TeamLoop, "take_seed", costing)
    report, root, _log = _billed(tmp_path, monkeypatch, _builds_cost(0.05, 0.01),
                                 max_cost_usd=1.0, validation_reserve_usd=reserve)
    log = root / "strategy.log"
    said = [line for line in (log.read_text().splitlines() if log.exists() else [])
            if "validation_reserve_usd" in line]
    warned = [line for line in capsys.readouterr().err.splitlines()
              if "validation_reserve_usd" in line]
    if safer is None:
        assert said == [] and warned == []
    else:
        line = (f"team: the reserve (${reserve:.2f}) may not cover 4 agents cut at the work "
                f"line plus final scoring; about ${safer} is safer (validation_reserve_usd)")
        assert said == [line] and warned == ["refactory: run warning: " + line]
    assert report["strategy_report"]["tasks"] > 1, "a warning, not a refusal"


@pytest.mark.parametrize("reserve", [None, 0.0, 0.15], ids=["unset", "zero", "small"])
def test_a_launch_says_a_missing_or_small_reserve_once(tmp_path, monkeypatch, capsys, reserve):
    """A cost limit with no reserve is core's warning to give (``NO_COST_RESERVE``): the
    team's advice said it again, as "the reserve ($0.00) may not cover...". Each launch says
    its condition once: no reserve, core's warning alone; a small one, the team's advice."""
    from refactory_dsh.loop.config import NO_COST_RESERVE
    from refactory_dsh.target_guard import WARNING

    limits = {} if reserve is None else {"validation_reserve_usd": reserve}
    _billed(tmp_path, monkeypatch, _builds_cost(0.05, 0.01), max_cost_usd=1.0, **limits)
    warned = [line for line in capsys.readouterr().err.splitlines()
              if "validation_reserve_usd" in line]
    log = tmp_path / "run" / "strategy.log"
    said = [line for line in (log.read_text().splitlines() if log.exists() else [])
            if "validation_reserve_usd" in line]
    if reserve:
        line = ("team: the reserve ($0.15) may not cover 4 agents cut at the work line plus "
                "final scoring; about $0.29 is safer (validation_reserve_usd)")
        assert warned == [WARNING + line] and said == [line]
    else:
        assert warned == [WARNING + NO_COST_RESERVE] and said == []


#: How a build's first hold is made, as the launch says it (``costs.FIRST_HOLD_SAID``).
HOW = ("1.5 times the tokens of the largest build session measured, at this route's list "
       "prices")


@pytest.mark.parametrize("provider, limits, said", [
    ("google-vertex", {"max_cost_usd": 0.40, "validation_reserve_usd": 0.15},
     f"team: a build's first hold is about $0.31 ({HOW}), more than the $0.25 work line (the "
     "$0.40 limit less the $0.15 reserve); raise max_cost_usd to at least $0.47 or lower "
     "validation_reserve_usd"),
    ("anthropic", {"max_cost_usd": 0.25, "validation_reserve_usd": 0.10},
     f"team: a build's first hold is about $0.28 ({HOW}), more than the $0.15 work line (the "
     "$0.25 limit less the $0.10 reserve); raise max_cost_usd to at least $0.39"),
    ("anthropic", {"max_cost_usd": 0.25},
     f"team: a build's first hold is about $0.28 ({HOW}), more than the whole $0.25 limit (no "
     "reserve is kept); raise max_cost_usd to at least $0.29"),
], ids=["the real run", "a build above the whole limit", "no reserve"])
def test_a_cost_limit_no_build_fits_under_is_refused_before_any_model_call(
        tmp_path, monkeypatch, provider, limits, said):
    """The real run this follows: a $0.40 limit with $0.15 kept, on Vertex. A build's first
    hold, $0.31, is more than the whole $0.25 work line, so no build could ever start: the
    run researched and strategized, spent, and ended with no build. Now it is refused at
    launch, before the seed is scored and before any research or strategize task, with the
    numbers and the least limit under which a build fits beside the reserve; a lower reserve
    is offered only when the build fits under the whole limit."""
    monkeypatch.setattr(Billed, "route", staticmethod(lambda: {**ROUTE, "provider": provider}))
    client = Billed(_builds_cost(0.05, 0.01), tmp_path / "receipts")
    with pytest.raises(ValueError, match="^" + re.escape(said) + "$"):
        _run(tmp_path, client, options=TEAMS["rules"], **limits)
    # No model call, and no task: the trace, where the start and each task's decision go,
    # was never written.
    assert client.calls == [] and not (tmp_path / "run" / TRACE).exists()


def test_a_resumed_run_whose_build_cannot_fit_is_warned_with_the_engines_own_hold(
        monkeypatch):
    """A resumed run has spent already and owes its final scoring, so a build that cannot
    fit under the work line is warned, on stderr and in ``strategy.log``, not refused; the
    hold it names is the one the engine holds (``TeamLoop._estimate``): the first hold
    before a build is taken back, the costliest build after. A hold that fits says nothing,
    and a fresh run with the same hold is refused."""
    from types import SimpleNamespace

    from refactory_dsh import target_guard

    warned: list[str] = []
    logged: list[str] = []
    monkeypatch.setattr(target_guard, "warn", warned.append)
    loop = TeamLoop()
    loop.configure(model=SimpleNamespace(route=lambda: dict(ROUTE)))
    run = SimpleNamespace(cost_limit=lambda: (0.40, 0.15), log=logged.append)
    loop._check_build_fits(run, fresh=False)  # type: ignore[arg-type]
    loop.stage_costs = {"build": 0.30}
    loop._check_build_fits(run, fresh=False)  # type: ignore[arg-type]
    loop.stage_costs = {"build": 0.20}
    loop._check_build_fits(run, fresh=False)  # type: ignore[arg-type]
    line = ("more than the $0.25 work line (the $0.40 limit less the $0.15 reserve); raise "
            "max_cost_usd to at least ${} or lower validation_reserve_usd")
    assert warned == logged == [
        f"team: a build's first hold is about $0.28 ({HOW}), " + line.format("0.44"),
        "team: a build's hold is about $0.30 (the costliest build this run has taken back), "
        + line.format("0.45")]
    loop.stage_costs = {}
    with pytest.raises(ValueError, match=re.escape(line.format("0.44"))):
        loop._check_build_fits(run, fresh=True)  # type: ignore[arg-type]
    assert len(warned) == 2


def test_a_search_that_ends_with_nothing_left_keeps_the_lines_own_reason():
    """The ending names the task that could not start only when something was left under
    the line: with nothing left, or a spend with no price (``cost unavailable``), or a stage
    with no price, the line's own reason is the true one, and the team adds nothing."""
    from types import SimpleNamespace

    from refactory_dsh.budgets import COST_UNAVAILABLE

    run = SimpleNamespace(cost_limit=lambda: (0.40, 0.15))
    reason = TeamLoop._misfit_reason
    assert reason(run, STOP, ("build", 0.31, 0.0)) == ""  # type: ignore[arg-type]
    assert reason(run, COST_UNAVAILABLE, ("build", 0.31, 0.1)) == ""  # type: ignore[arg-type]
    assert reason(run, STOP, ("build", None, 0.1)) == ""  # type: ignore[arg-type]
    assert reason(run, STOP, ("research", 0.05, 0.03)) == (  # type: ignore[arg-type]
        "cost limit: no research task could start under the $0.25 work line (the $0.40 "
        "limit less the $0.15 reserve): the next would hold $0.05 and $0.03 is left; final "
        "validation reserve retained")
    assert reason(SimpleNamespace(cost_limit=lambda: (0.40, 0.0)), "cost budget exhausted",
                  ("build", 0.50, 0.10)) == (  # type: ignore[arg-type]
        "cost limit: no build could start under the whole $0.40 limit (no reserve is kept): "
        "the next would hold $0.50 and $0.10 is left")


def test_a_stage_with_no_history_holds_its_priced_first_hold_so_builds_stay_under_the_line(
        tmp_path, monkeypatch):
    """The real run this follows: four agents, research and strategize at two cents, builds
    at $0.25. Before a build had been taken back each held a share of what was left under
    the line, which always fits, so four builds started together, crossed the line and the
    whole limit cut them (a $1 limit, its $0.40 reserve spent, the ledger over the limit).
    Now a stage with no history holds its first hold, priced on its route
    (``costs.first_hold``: $0.28 a Sonnet 5.5 build, $0.049 a text call), never nothing:
    one build starts beside the first three tasks, the next waits until it is measured, and
    every build after holds $0.25, the most one has cost. No call is refused or cut, nothing
    is estimated, the spend stays under the $0.60 work line, the reserve is untouched and the
    search ends on the line, saying the task that could not start, with its test score."""
    from refactory_packages.team import costs

    held: list[float] = []
    reserve = RunBudget.reserve_cost

    def watched(self: RunBudget, usd: float) -> str | None:
        hold = reserve(self, usd)
        if hold:
            held.append(usd)
        return hold

    monkeypatch.setattr(RunBudget, "reserve_cost", watched)
    report, root, log = _billed(tmp_path, monkeypatch, _builds_cost(0.25, 0.02),
                                max_cost_usd=1.0, validation_reserve_usd=0.4)
    first = costs.first_hold("build", ROUTE)
    assert first == pytest.approx(0.282) and costs.first_hold("research", ROUTE) > 0
    builds = [usd for usd, entry in zip(held, [e for e in log if e[0] == "hold"])
              if entry[1] == "build"]
    assert builds[0] == pytest.approx(first) and set(builds[1:]) == {0.25}, (builds, log)
    assert max(entry[2] + 1 for entry in log if entry[:2] == ("hold", "build")) == 1, log
    assert not any(line.get("error") for line in _lines(root)), "no call refused or cut"
    ledger = RunBudget.from_path(root / LEDGER).snapshot()
    assert "cost_holds" not in ledger and ledger["estimated_cost_usd"] <= 0.6
    assert "cost_estimates" not in report and report.get("reserve_spent_at_line") is None
    team = report["strategy_report"]
    assert team["stopped_by"] == report["bound"] == (
        "cost limit: no review task could start under the $0.60 work line (the $1.00 limit "
        "less the $0.40 reserve): the next would hold $0.05 and $0.04 is left; final "
        "validation reserve retained")
    assert team["test_eval"] == "done"
    assert team.get("count_accepted", 0) + team.get("count_rejected", 0) == len(builds)
    assert _assert_task_order(root) == team["tasks"]


def test_a_tasks_hold_is_its_stages_costliest_else_its_first_hold_else_everything_left():
    """``TeamLoop._reserve`` on its own: the costliest task of the stage taken back so far;
    before one (or after one that cost nothing, which is no history) the stage's first hold,
    priced on its route, a build's above a text call's and Vertex's above the Anthropic
    API's; on a route with no price, everything left under the line. Never nothing, and
    never a share of what is left."""
    from types import SimpleNamespace

    from refactory_packages.team import costs

    vertex = {**ROUTE, "provider": "google-vertex"}
    assert (costs.first_hold("build", vertex) > costs.first_hold("build", ROUTE)
            > costs.first_hold("review", ROUTE) > 0)
    assert costs.first_hold("build", {**ROUTE, "provider": "openai"}) is None
    assert costs.first_hold("build", None) is None

    held: list[float] = []

    def hold_for(model: Any, stage: str, learned: dict[str, float]) -> float:
        loop = TeamLoop()
        loop.configure(model=model)
        loop._capped, loop.stage_costs = True, dict(learned)
        loop._run = SimpleNamespace(remaining_cost_usd=lambda: 0.5,  # type: ignore[assignment]
                                    reserve_cost=lambda usd: held.append(usd) or "hold")
        assert loop._reserve(stage) == "hold"
        return held[-1]

    priced = SimpleNamespace(route=lambda: dict(ROUTE))
    assert hold_for(priced, "build", {}) == pytest.approx(costs.first_hold("build", ROUTE))
    assert hold_for(priced, "build", {"build": 0.0}) == pytest.approx(0.282)
    assert hold_for(priced, "build", {"build": 0.25, "research": 0.4}) == 0.25
    assert hold_for(priced, "research", {"build": 0.25}) == pytest.approx(0.049)
    assert hold_for(SimpleNamespace(), "build", {}) == 0.5, "no price: everything left"


def test_a_run_killed_with_holds_outstanding_resumes_clear_and_holds_again(
        tmp_path, monkeypatch):
    """The process dies as task 9 is taken back, it and the tasks after it in flight
    holding their estimates. Resumed, the ledger has cleared those holds, and the tasks made
    again hold again first, in task order, each at its stage's journaled estimate; the run
    ends with every hold settled and every task decided once, in order."""
    limits = {"max_cost_usd": 2.2, "validation_reserve_usd": 1.0}

    def dies(key: tuple) -> None:
        if key[1] == 9:
            raise _Crash

    with pytest.raises(_Crash):
        _billed(tmp_path, monkeypatch, _first_build_costly, fault=dies, **limits)
    root = tmp_path / "run"
    state = _strategy_state(root)
    inflight = [(t["task"], t["stage"]) for t in state["inflight"]]
    assert inflight[0][0] == 9 and len(inflight) >= 2, inflight
    left = RunBudget.from_path(root / LEDGER).snapshot()["cost_holds"]
    assert len(left) == len(inflight), "a kill leaves the holds of the tasks in flight"
    learned = state["stage_costs"]
    assert learned == {k: v for k, v in LEARNED.items() if k in learned} and "build" in learned

    seen: list[tuple[float, int]] = []
    reserve = RunBudget.reserve_cost

    def watched(self: RunBudget, usd: float) -> str | None:
        seen.append((usd, len(self.snapshot().get("cost_holds") or {})))
        return reserve(self, usd)

    monkeypatch.setattr(RunBudget, "reserve_cost", watched)
    report, _root, log = _billed(tmp_path, monkeypatch, _first_build_costly, resume=True,
                                 **limits)
    again = len(inflight)
    assert [entry[:2] for entry in log[:again]] == [("hold", stage) for _t, stage in inflight]
    assert seen[0][1] == 0, "the killed session's holds were cleared"
    assert [n for _usd, n in seen[:again]] == list(range(again)), "each holds again"
    assert [usd for (usd, _n), (_t, stage) in zip(seen, inflight) if stage in learned] == [
        learned[stage] for _t, stage in inflight if stage in learned]
    assert "cost_holds" not in RunBudget.from_path(root / LEDGER).snapshot()
    assert _assert_task_order(root) == report["strategy_report"]["tasks"]


def test_without_a_cost_limit_nothing_is_held_priced_or_journaled(tmp_path, monkeypatch):
    """No ``max_cost_usd``: no hold is asked for or settled, no task priced, and the state
    journaled has no estimates -- the run journals and traces what it did before."""
    called: list[str] = []
    for name in ("reserve_cost", "settle_cost", "workers_cost", "work_line_reason"):
        original = getattr(Run, name)

        def spy(self: Run, *args: Any, _name: str = name, _original: Any = original) -> Any:
            called.append(_name)
            return _original(self, *args)

        monkeypatch.setattr(Run, name, spy)
    _run(tmp_path, Keyed(_early_first), options=TEAMS["rules"], max_evaluations=6)
    assert called == []
    assert not any("stage_costs" in e["state"] for e in _journal(tmp_path / "run")
                   if e.get("event") == "strategy_state")
