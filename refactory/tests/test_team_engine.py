"""The team engine without a run (``refactory_packages/team/engine.py``, akashgit/refactory#13).

The engine -- the scheduler, the boards and the stages -- reaches a candidate only through
its two seams (``seams.py``): a workspace, where candidates live, and a grader, how they
are scored. Here both are fakes and nothing else is: a workspace whose candidates are
texts held in memory (a build's place is a draft of its first parent's text, which a
scripted session rewrites), a grader that scores a text by the words it holds (the
selection side by words the train side never mentions), and a scripted model. No
``OuterLoop``, ``Run``, mode state or folder. End to end, by the rules policy, the team
researches, strategizes, builds, reviews and stops on the fake's budget; the board, the
decisions and the kept candidates come from the seams; a request and a build show train
evidence only; a build's place, session and read-back run on the agents' threads with only
the plan, and everything else on the coordinator; a refused, unchanged or ungradable build
ends as the workspace or the grader says; a task starts only when the driver's hold for it
fits, the next waiting for a settle, the search ends on the driver's reason when none fits
and none is in flight, and every hold is settled once however its task ends. Each test
fails when the behaviour it names is reverted.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import pytest

from refactory_dsh.outerloop import OuterLoop
from refactory_dsh.strategy_trace import TraceRecorder, current_call_key

from refactory_packages.team.engine import Engine, Shape
from refactory_packages.team.problem import result_lines
from refactory_packages.team.seams import Build, Graded, Left, Parent, Refused

#: The words the grader's train side scores, and the one only its selection side counts.
TRAIN = ("apple", "pear")
HELD = ("plum",)
SEED = "fig"
COORDINATOR = threading.main_thread().name


@pytest.fixture(autouse=True)
def _no_retry_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("refactory_dsh.strategy_trace._sleep", lambda _s: None)


@dataclass
class Draft:
    """A build's place: its first parent's ``text``, which the session rewrites."""

    start: str
    text: str


@dataclass(frozen=True)
class Made:
    """A candidate the workspace made: its ``id`` and its ``text``."""

    id: str
    text: str


class Texts:
    """A workspace whose candidates are texts, by id (``c0`` the seed), in memory. Each
    method records the thread it ran on."""

    system = "You are one agent of a team improving a text."
    build_system = "You are this build's builder: rewrite the draft."
    unchanged = "the session left the draft as it was"

    def __init__(self) -> None:
        self.texts = {"c0": SEED}
        self.kept: list[str] = []
        self.made = 0
        self.made_from: list[tuple[str, ...]] = []
        self.threads: dict[str, set[str]] = {}

    def _on(self, name: str) -> None:
        self.threads.setdefault(name, set()).add(threading.current_thread().name)

    def _shown(self, task: str, candidate: str, records: Sequence[Mapping[str, Any]] = (),
               board: str = "", framing: str = "") -> str:
        return "\n".join([f"TASK: {task}", f"The text: {self.texts[candidate]}",
                          *result_lines(records), board, framing])

    def research_request(self, candidate: str, records: Sequence[Mapping[str, Any]],
                         board: str, *, framing: str) -> str:
        self._on("research_request")
        return self._shown("RESEARCH", candidate, records, board, framing)

    def strategize_request(self, candidate: str, board: str, *, framing: str) -> str:
        self._on("strategize_request")
        return self._shown("STRATEGIZE", candidate, board=board, framing=framing)

    def review_request(self, candidate: str, board: str, *, framing: str) -> str:
        self._on("review_request")
        return self._shown("REVIEW", candidate, board=board, framing=framing)

    def frame_request(self, seed: str, records: Sequence[Mapping[str, Any]],
                      islands: int) -> str:
        return self._shown(f"FRAME {islands}", seed, records)

    def assess_request(self, seed: str, records: Sequence[Mapping[str, Any]]) -> str:
        return self._shown("ASSESS", seed, records)

    def build(self, mode: str, parents: Sequence[Parent], board: str, *, best: Any,
              strategy: str | None, framing: str) -> Build:
        self._on("build")
        lines = [f"TASK: BUILD ({mode}) from {', '.join(p.id for p in parents)}",
                 *(f"{p.id}: train {p.score}" for p in parents),
                 *result_lines(parents[0].records), board, f"best {best}",
                 f"strategy {strategy}"]
        return Build("\n".join(lines), self.texts[parents[0].id])

    @contextmanager
    def opened(self, plan: str) -> Iterator[Draft]:
        self._on("opened")
        yield Draft(plan, plan)

    def session(self, place: Draft) -> Mapping[str, Any]:
        self._on("session")
        return {"draft": place}

    def read_back(self, place: Draft) -> Left:
        self._on("read_back")
        if place.text == place.start:
            return Left(changed={})
        refusals = ["the draft is empty"] if not place.text.strip() else []
        return Left(changed={"text": place.text}, refusals=refusals,
                    receipt=[{"bytes": len(place.text)}])

    def make(self, left: Left, parents: Sequence[str], rationale: str) -> Made | list[str]:
        self._on("make")
        self.made_from.append(tuple(parents))
        text = left.changed["text"]
        if "thorn" in text.split():
            return ["the text names a thorn, which no candidate may"]
        self.made += 1
        return Made(f"c{self.made}", text)

    def keep(self, candidate: Made) -> None:
        self._on("keep")
        self.texts[candidate.id] = candidate.text
        self.kept.append(candidate.id)


class Words:
    """A grader: a text's train score is the share of ``TRAIN`` words it holds, its
    selection score the share of ``TRAIN`` and ``HELD`` words; a child is accepted only
    above the current's selection score. ``refuse`` refuses to grade a child."""

    def __init__(self, refuse: str = "") -> None:
        self.refuse = refuse
        self.graded: list[str] = []
        self._scores: dict[str, float] = {}
        self._train: dict[str, float] = {}
        self._records: dict[str, list[dict[str, Any]]] = {}
        self._current: str | None = None
        self._best = 0.0
        self.threads: set[str] = set()

    def _grade(self, candidate: Made) -> tuple[float, float]:
        self.threads.add(threading.current_thread().name)
        words = candidate.text.split()
        self._records[candidate.id] = [
            {"id": word, "score": float(word in words),
             "fail_reason": "" if word in words else f"the text never says {word}"}
            for word in TRAIN]
        self._train[candidate.id] = sum(w in words for w in TRAIN) / len(TRAIN)
        score = sum(w in words for w in TRAIN + HELD) / len(TRAIN + HELD)
        self._scores[candidate.id] = score
        self.graded.append(candidate.id)
        return self._train[candidate.id], score

    def start(self, seed: Made) -> Graded:
        train, score = self._grade(seed)
        self._current, self._best = seed.id, score
        return Graded(train=train, score=score)

    def judge(self, child: Made) -> Graded:
        if self.refuse:
            raise Refused(self.refuse)
        train, score = self._grade(child)
        incumbent = self._scores[str(self._current)]
        accepted = score > incumbent
        best = accepted and score > self._best
        if accepted:
            self._current = child.id
        if best:
            self._best = score
        return Graded(train=train, score=score, incumbent=incumbent, accepted=accepted,
                      best=best)

    @property
    def scores(self) -> Mapping[str, float]:
        return self._scores

    @property
    def current(self) -> str | None:
        return self._current

    @property
    def best_score(self) -> float:
        return self._best

    def train_score(self, candidate: str) -> Any:
        self.threads.add(threading.current_thread().name)
        return self._train.get(candidate)

    def records(self, candidate: str) -> Sequence[Mapping[str, Any]]:
        self.threads.add(threading.current_thread().name)
        return list(self._records.get(candidate, []))


REPLIES = {
    "research": lambda task: {"notes": [{"title": f"Note of task {task}",
                                         "body": "Graders count fruit words."}]},
    "strategize": lambda task: {"title": f"Strategy of task {task}",
                                "approach": "Name one more fruit.", "rationale": "Words count.",
                                "differs_from": "None names a fruit."},
    "review": lambda task: {"diagnosis": f"Diagnosis of task {task}.", "keep": "The fig.",
                            "next_steps": ["Name a pear."]},
}


class Scripted:
    """A scripted model: research, strategize and review answer ``REPLIES`` for their task;
    a build session rewrites its draft with ``write(task, text)`` (by default the text and
    the next of ``WORDS``) and replies with a rationale. Each call is recorded with its key,
    system, prompt and thread; a call waits ``delay(key)`` seconds first."""

    WORDS = ("apple", "plum", "pear", "kiwi", "lime", "date")

    def __init__(self, write: Any = None, delay: Any = lambda key: 0.0) -> None:
        self.write = write or (lambda task, text, n: f"{text} {self.WORDS[n % len(self.WORDS)]}")
        self.delay = delay
        self.calls: list[dict[str, Any]] = []
        self.builds: list[int] = []
        self._lock = threading.Lock()

    def complete(self, prompt: str, *, system: str = "", **session: Any) -> str:
        key = current_call_key()
        with self._lock:
            self.calls.append({"call_key": key, "system": system, "prompt": prompt,
                               "thread": threading.current_thread().name})
            if key[0] == "build":
                self.builds.append(key[1])
                n = len(self.builds) - 1
        time.sleep(self.delay(key))
        if key[0] != "build":
            return json.dumps(REPLIES[key[0]](key[1]))
        draft = session["draft"]
        draft.text = self.write(key[1], draft.text, n)
        return f"why build {n + 1}"


class Team(Engine):
    """The engine driven by a test: ``budget`` gradings in all (the seed's among them),
    its state journaled into ``saves`` (the tasks in flight and the task counter)."""

    def __init__(self, tmp_path: Path, model: Any, workspace: Texts, grader: Words, *,
                 budget: int, shape: Shape = Shape()) -> None:
        self._fresh(7, shape)
        self.model = model
        self.budget = budget
        self.halted: list[str] = []
        self.saves: list[dict[str, Any]] = []
        self.attach(workspace, grader, TraceRecorder(tmp_path / "trace.jsonl"))

    def _room(self, builds: int) -> bool:
        return self.budget - len(self.grader.graded) > builds

    def _spent(self) -> str:
        return "gradings"

    def _halt(self, reason: str) -> str:
        self.halted.append(reason)
        return reason

    def _save(self) -> None:
        self.saves.append({"task": self.task, "inflight": [t.task for t in self.inflight]})

    def run(self) -> None:
        self.take_seed(Made("c0", SEED))
        self.open()
        self.search()


def _decisions(tmp_path: Path) -> list[dict[str, Any]]:
    lines = (tmp_path / "trace.jsonl").read_text().splitlines()
    return [line for line in map(json.loads, lines) if line["type"] == "decision"]


def _tasks(tmp_path: Path) -> list[tuple[int, str, str]]:
    return [(d["task"], d["stage"], d["step_type"]) for d in _decisions(tmp_path) if "task" in d]


def test_the_engine_runs_end_to_end_on_a_workspace_of_texts_with_no_run(tmp_path):
    """One agent by the rules: research once, two strategies, a fresh build on the first,
    a review of it, a fresh build on the second, another review and a crossover of the two
    fresh lines, and then the fake's budget of four gradings is spent. Every
    candidate is the workspace's, made from every parent of its build (the first first),
    graded by the grader, kept by the workspace and landed on the board with its lineage; the decisions carry the grader's train and selection
    scores; the search ends on the budget the driver names."""
    workspace, grader, model = Texts(), Words(), Scripted()
    team = Team(tmp_path, model, workspace, grader, budget=4)
    assert not isinstance(team, OuterLoop)
    team.run()

    assert _tasks(tmp_path) == [
        (1, "research", "research"), (2, "strategize", "strategize"),
        (3, "strategize", "strategize"), (4, "build", "judged"), (5, "review", "review"),
        (6, "build", "judged"), (7, "review", "review"), (8, "build", "judged")]
    assert team.halted == ["gradings"] and team.inflight == []
    assert grader.graded == ["c0", "c1", "c2", "c3"] and workspace.kept == ["c1", "c2", "c3"]
    builds = [(d["task"], d["mode"], d["parents"], d["child"], d["accepted"])
              for d in _decisions(tmp_path) if d.get("stage") == "build"]
    assert builds == [(4, "fresh", ["c0"], "c1", True), (6, "fresh", ["c0"], "c2", False),
                      (8, "crossover", ["c1", "c2"], "c3", True)]
    assert workspace.made_from == [("c0",), ("c0",), ("c1", "c2")], "every parent, first first"
    assert workspace.texts == {"c0": "fig", "c1": "fig apple", "c2": "fig plum",
                               "c3": "fig apple pear"}
    assert grader.current == "c3" and grader.best_score == pytest.approx(2 / 3)

    seed = _decisions(tmp_path)[0]
    assert (seed["step_type"], seed["candidate"], seed["train"], seed["val"]) == (
        "seed", "c0", 0.0, 0.0)
    first = next(d for d in _decisions(tmp_path) if d.get("task") == 4)
    assert (first["child"], first["mode"], first["parents"], first["strategy"]) == (
        "c1", "fresh", ["c0"], "s1")
    assert (first["train"], first["val"], first["incumbent"], first["accepted"]) == (
        0.5, pytest.approx(1 / 3), 0.0, True)
    assert first["changed"] == [{"bytes": len("fig apple")}] and first["reply"] == "why build 1"

    board = team.islands[0].board
    assert [(c.id, c.mode, c.parents) for c in board.candidates] == [
        ("c0", "seed", ()), ("c1", "fresh", ("c0",)), ("c2", "fresh", ("c0",)),
        ("c3", "crossover", ("c1", "c2"))]
    assert [n.id for n in board.notes] == ["n1"] and [s.id for s in board.strategies] == [
        "s1", "s2"]
    assert [r.candidate for r in board.reviews] == ["c1", "c2"], "one elite per lineage"
    assert team.saves[-1] == {"task": 8, "inflight": []}
    review = next(c for c in model.calls if c["call_key"][0] == "review")
    assert "The text: fig apple" in review["prompt"], "the review is shown its candidate"


def test_a_request_and_a_build_show_train_evidence_only(tmp_path):
    """Every call's prompt is the workspace's, with the workspace's system prompt; the
    train scores and records it shows are the grader's train side, and no selection score
    (a third or two thirds here, which no train score is) is ever in one."""
    model = Scripted()
    Team(tmp_path, model, Texts(), Words(), budget=5).run()
    assert {c["system"] for c in model.calls} == {Texts.system, Texts.build_system}
    assert all(c["system"] == (Texts.build_system if c["call_key"][0] == "build"
                               else Texts.system) for c in model.calls)
    selection = {"0.3333", "0.6667", "0.333", "0.667"}
    assert not any(score in call["prompt"] for call in model.calls for score in selection)
    build = next(c for c in model.calls if c["call_key"][:2] == ("build", 6))
    assert "the text never says pear" in build["prompt"], "the parent's train records"
    assert "train 0.5" in build["prompt"], "the board's train scores"


def test_builds_are_made_on_the_agents_with_their_plan_and_everything_else_on_the_coordinator(
        tmp_path):
    """Three agents: each build's place, session and read-back run on an agent's thread,
    from the plan alone; the requests, the build plans, ``make``, ``keep`` and every grade
    and train-side read run on the coordinator, the driver's own thread. Whatever order the
    calls end in, the decisions are the same."""
    def slow_early(key: tuple) -> float:
        return 0.002 * max(0, 12 - key[1])

    runs = {}
    for name, delay in (("early", lambda key: 0.0), ("late", slow_early)):
        workspace, grader = Texts(), Words()
        Team(tmp_path / name, Scripted(delay=delay), workspace, grader, budget=6,
             shape=Shape(agents=3)).run()
        runs[name] = [{k: v for k, v in d.items() if k != "timestamp"}
                      for d in _decisions(tmp_path / name)]
        agent_side = {"opened", "session", "read_back"}
        for method, threads in workspace.threads.items():
            if method in agent_side:
                assert all(t.startswith("team-agent") for t in threads), (method, threads)
            else:
                assert threads == {COORDINATOR}, (method, threads)
        assert agent_side <= set(workspace.threads)
        assert grader.threads == {COORDINATOR}
    assert runs["early"] == runs["late"]
    assert {d["agent"] for d in runs["early"] if "task" in d} == {1, 2, 3}


def test_a_refused_or_unchanged_build_ends_as_the_workspace_says(tmp_path):
    """A draft left empty is refused by the read-back, one left as it was fails as the
    workspace's ``unchanged`` says, and a text the workspace will not hold is refused by
    ``make`` (it names a thorn): each spends no grading, a refusal lands on the board as a
    note the next build sees, and three builds in a row with no candidate end the search."""
    writes = {0: lambda text: "", 1: lambda text: text, 2: lambda text: f"{text} thorn"}
    model = Scripted(write=lambda task, text, n: writes[n](text))
    workspace, grader = Texts(), Words()
    team = Team(tmp_path, model, workspace, grader, budget=10)
    team.run()

    builds = [d for d in _decisions(tmp_path) if d.get("stage") == "build"]
    assert [d["step_type"] for d in builds] == ["refused", "build_unchanged", "refused"]
    assert builds[0]["reasons"] == ["the draft is empty"] and builds[0]["landed"] == ["n2"]
    assert builds[1]["error"] == Texts.unchanged and builds[1]["landed"] == []
    assert builds[2]["reasons"] == ["the text names a thorn, which no candidate may"]
    assert grader.graded == ["c0"] and workspace.kept == []
    refusal = team.islands[0].board.notes[1]
    assert (refusal.kind, refusal.author) == ("refusal", "builder-1")
    assert refusal.body.startswith("Changed text; why: why build 1. Refused: the draft is empty")
    later = next(c for c in model.calls if c["call_key"][:2] == ("build", builds[1]["task"]))
    assert "the draft is empty" in later["prompt"]
    assert team.halted == ["no new candidate in 3 builds in a row"]


def test_a_build_the_grader_refuses_to_grade_ends_the_search(tmp_path):
    """``Refused`` from the grader ends the search on its reason; the build is not counted
    and nothing is kept."""
    workspace, grader = Texts(), Words(refuse="the grader's sandbox is gone")
    team = Team(tmp_path, Scripted(), workspace, grader, budget=10)
    team.run()
    steps = [d["step_type"] for d in _decisions(tmp_path)]
    assert steps[-1] == "evaluation_refused"
    assert team.halted == ["the grader's sandbox is gone"] and workspace.kept == []
    assert team.islands[0].stage_tasks.get("build", 0) == 0


# ── holding a task's cost before it starts ─────────────────────────────────


class Purse(Team):
    """``Team`` with a purse of ``dollars`` that each task of a stage holds ``price[stage]``
    of before it starts (``_reserve``) and gives back as it is settled (``_settle``): a task
    that does not fit does not start. ``log`` has each hold (with the builds then in
    flight), each misfit and each settle (whether its task was taken back, or cut); a hold
    settled twice, or never held, fails."""

    def __init__(self, *args: Any, dollars: float, price: Mapping[str, float],
                 **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.dollars, self.price = dollars, price
        self.held: dict[str, float] = {}
        self.log: list[tuple[Any, ...]] = []
        self.made = 0
        self.short = False

    def _reserve(self, stage: str) -> str | None:
        usd = self.price.get(stage, 0.0)
        self.short = sum(self.held.values()) + usd > self.dollars
        if self.short:
            self.log.append(("misfit", stage))
            return None
        self.made += 1
        hold = f"h{self.made}"
        self.held[hold] = usd
        self.log.append(("hold", stage, self._builds()))
        return hold

    def _settle(self, hold: str, stage: str, workers: Sequence[str] | None) -> None:
        assert hold in self.held, f"hold {hold!r} settled twice, or never held"
        del self.held[hold]
        self.log.append(("settle", stage, workers is not None))

    def _spent(self) -> str:
        return "the purse" if self.short else super()._spent()


def test_four_agents_start_only_the_builds_their_holds_fit_and_the_rest_after_a_settle(
        tmp_path):
    """A purse that fits two builds' holds: four agents never have more than two builds in
    flight; a build that does not fit is chosen again only after a task is applied and its
    hold settled, and no task number is taken by it. Every hold is settled once, as its
    task is taken back."""
    team = Purse(tmp_path, Scripted(), Texts(), Words(), budget=8, shape=Shape(agents=4),
                 dollars=2.0, price={"build": 1.0})
    team.run()

    builds = [entry[2] + 1 for entry in team.log if entry[:2] == ("hold", "build")]
    assert max(builds) == 2 and len(builds) >= 4, team.log
    misfits = [n for n, entry in enumerate(team.log) if entry[0] == "misfit"]
    assert misfits and all(entry == ("misfit", "build") for entry in
                           (team.log[n] for n in misfits))
    for n in misfits:
        after = team.log[n + 1:]
        start = next(i for i, entry in enumerate(after) if entry[0] in ("hold", "misfit"))
        assert any(entry[0] == "settle" for entry in after[:start]), (n, team.log)
    assert [task for task, _stage, _step in _tasks(tmp_path)] == list(range(1, team.task + 1))
    assert team.made == team.task and team.held == {}
    assert all(entry[2] for entry in team.log if entry[0] == "settle"), "none was cut"
    assert team.halted == ["gradings"]


def test_a_purse_too_small_for_the_next_task_ends_the_search_when_none_is_in_flight(tmp_path):
    """The purse fits no build: research and the two strategies run, then the build the
    policy chooses waits for them, and with nothing left in flight the search ends on the
    driver's reason, nothing cut, no build started and every hold settled."""
    team = Purse(tmp_path, Scripted(), Texts(), Words(), budget=8, shape=Shape(agents=4),
                 dollars=0.5, price={"build": 1.0})
    team.run()
    assert _tasks(tmp_path) == [(1, "research", "research"), (2, "strategize", "strategize"),
                                (3, "strategize", "strategize")]
    assert team.halted == ["the purse"] and team.inflight == [] and team.held == {}
    assert ("hold", "build") not in [entry[:2] for entry in team.log]
    assert team.log[-1] == ("misfit", "build") and team.made == team.task == 3


class Stopping(Words):
    """``Words`` whose ``stop_at``-th judging finds a budget spent."""

    def __init__(self, stop_at: int) -> None:
        super().__init__()
        self.stop_at, self.judged = stop_at, 0

    def judge(self, child: Made) -> Graded:
        from refactory_dsh.budgets import BudgetExhausted

        self.judged += 1
        if self.judged == self.stop_at:
            raise BudgetExhausted("token budget exhausted")
        return super().judge(child)


def _broken(task: int, text: str, n: int) -> str:
    """The first build writes a text the workspace refuses, the second breaks its session."""
    if n == 0:
        return f"{text} thorn"
    if n == 1:
        raise RuntimeError("the session broke")
    return f"{text} {Scripted.WORDS[n % len(Scripted.WORDS)]}"


@pytest.mark.parametrize("ending", ["refused and failed builds", "a build the grader refuses",
                                    "a budget stop cuts"])
def test_every_hold_is_settled_once_however_its_task_ends(tmp_path, ending):
    """A refused build, a failed one, a build the grader will not grade (the tasks in flight
    after it finish and are applied) or a budget stop that cuts the tasks in flight: each
    task held once and settled once, a cut one as cut, and nothing is held at the end."""
    model, grader = Scripted(), Words()
    if ending == "refused and failed builds":
        model = Scripted(write=_broken)
    elif ending == "a build the grader refuses":
        grader = Words(refuse="the grader's sandbox is gone")
    else:
        grader = Stopping(stop_at=2)
    team = Purse(tmp_path, model, Texts(), grader, budget=8, shape=Shape(agents=3),
                 dollars=100.0, price={"research": 1.0, "strategize": 1.0, "review": 1.0,
                                       "build": 1.0})
    if ending == "a budget stop cuts":
        from refactory_dsh.budgets import BudgetExhausted

        with pytest.raises(BudgetExhausted):
            team.run()
    else:
        team.run()
    settles = [entry for entry in team.log if entry[0] == "settle"]
    assert team.held == {} and len(settles) == team.made == team.task
    steps = {step for _task, _stage, step in _tasks(tmp_path)}
    cut = [entry for entry in settles if not entry[2]]
    if ending == "refused and failed builds":
        assert {"refused", "build_failed"} <= steps, steps
    elif ending == "a build the grader refuses":
        assert "evaluation_refused" in steps and not cut
    else:
        assert cut, "the tasks in flight were cut, and settled so"


class Walled(Scripted):
    """A scripted model that takes a wall (``with_wall``), as the model client does: each
    build session's wall is recorded by its task."""

    def __init__(self) -> None:
        super().__init__()
        self.walls: list[int] = []

    def with_wall(self, seconds: int) -> "Walled":
        self.walls.append(seconds)
        return self


def test_a_build_session_is_bounded_by_the_engine_wall_or_the_driver_s_less(tmp_path):
    """A build session's client takes the engine's ``BUILD_WALL_S``; a driver that says it
    has less time (``_build_wall``) bounds the session by that, in whole seconds."""
    from refactory_packages.team.engine import BUILD_WALL_S

    model = Walled()
    Team(tmp_path / "default", model, Texts(), Words(), budget=2).run()
    assert model.walls and set(model.walls) == {BUILD_WALL_S}

    class Short(Team):
        def _build_wall(self) -> float:
            return 42.7

    model = Walled()
    Short(tmp_path / "short", model, Texts(), Words(), budget=2).run()
    assert model.walls and set(model.walls) == {42}


def test_the_engine_s_journaled_state_reads_back_into_an_engine_with_no_run(tmp_path):
    """``engine_state``: the state a driver journals of an engine -- its counters, boards and
    tasks in flight -- reads back into a fresh engine as it was, and a team the options
    could not ask for is refused, never repaired."""
    from refactory_packages.team import engine_state

    team = Team(tmp_path / "a", Scripted(), Texts(), Words(), budget=4, shape=Shape(agents=2))
    team.run()
    saved = json.loads(json.dumps(engine_state.state_dict(team)))
    assert saved["task"] == team.task and saved["searched"] is False
    assert saved["shape"]["agents"] == 2 and len(saved["islands"]) == 1

    again = Team(tmp_path / "b", Scripted(), Texts(), Words(), budget=4)
    engine_state.load_state_dict(again, saved)
    assert engine_state.state_dict(again) == saved
    assert [c.id for c in again.islands[0].board.candidates] == [
        c.id for c in team.islands[0].board.candidates]
    with pytest.raises(ValueError, match="team: the agents option is a whole number"):
        engine_state.load_state_dict(again, {**saved, "shape": {**saved["shape"], "agents": 0}})
