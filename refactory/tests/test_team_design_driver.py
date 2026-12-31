"""The team engine as the ``team_build`` op drives it: its room, its time and its client
(``refactory_packages/team_design/driver.py`` and ``ops.team_build``,
akashgit/refactory#14).

A task starts only while the cap has room and a build session starting now would be
given ``MIN_BUILD_S`` at least, beside a grading for every agent's build and the op's end;
the op's time is its envelope, never more than the run's shared budget has left; a grading
runs under the grader's wall or what is left; and the op's client is the run's own, bound
to the run's budget. The clock, the grader and the client are fakes.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from refactory_packages.team.engine import Shape
from refactory_packages.team_design import ops
from refactory_packages.team_design.driver import (
    FINISH_S, GRADE_SLACK_S, MIN_BUILD_S, MIN_GRADE_S, Envelope, TeamDriver,
)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Budget:
    def __init__(self, left: float | None) -> None:
        self.left = left

    def remaining_s(self) -> float | None:
        return self.left


def _driver(tmp_path: Path, *, seconds: float, agents: int = 2, cap: int = 6,
            longest: float = 70.0, graded: int = 1, check_s: float = 180,
            budget: Budget | None = None) -> tuple[TeamDriver, Clock]:
    clock = Clock()
    driver = TeamDriver(model=None, state=tmp_path / "state.json",
                        envelope=Envelope(seconds, budget, clock=clock), cap=cap,
                        grade_s=check_s, ledger=None, key={})
    driver.shape = Shape(agents=agents)
    driver.grader = SimpleNamespace(longest=longest,
                                    graded={f"c{n}": {} for n in range(graded)})
    return driver, clock


def test_no_task_starts_unless_a_build_starting_now_gets_its_least_session(tmp_path):
    """Two agents, a grading of 70 s so far (100 s kept for each), 371 s left: room for
    one grading and a 120 s session once, but every agent's build may be graded, which
    leaves a session 51 s -- so no task starts. With 440 s left a session gets 120 s."""
    grade = 70.0 + GRADE_SLACK_S
    driver, _ = _driver(tmp_path, seconds=371)
    assert not driver._room(0)
    assert driver._build_wall() == pytest.approx(371 - 2 * grade - FINISH_S)
    assert driver._build_wall() < MIN_BUILD_S
    roomy, later = _driver(tmp_path, seconds=2 * grade + MIN_BUILD_S + FINISH_S)
    assert roomy._room(0) and roomy._room(1)
    assert roomy._build_wall() == pytest.approx(MIN_BUILD_S)
    later.now += 1
    assert not roomy._room(0), "a second less and the session would be short"


def test_the_cap_counts_every_build_in_flight_and_says_why_it_stopped(tmp_path):
    driver, _ = _driver(tmp_path, seconds=3000, cap=6, graded=1 + 4)
    assert driver._room(1) and not driver._room(2)
    full, _ = _driver(tmp_path, seconds=3000, cap=6, graded=1 + 6)
    assert not full._room(0)
    assert full._spent() == "the team's build cap: 6 builds graded (team_builds)"
    late, _ = _driver(tmp_path, seconds=200)
    assert not late._room(0)
    assert late._spent() == ("the team's time: 200 s left of its 200 s envelope, too little "
                             "for another build and its grading")


def test_the_envelope_is_its_own_time_never_more_than_the_run_s_budget_has_left():
    clock = Clock()
    budget = Budget(None)
    envelope = Envelope(600, budget, clock=clock)
    assert envelope.left() == 600
    clock.now += 100
    assert envelope.left() == 500
    budget.left = 42.0
    assert envelope.left() == 42.0
    assert Envelope(600, clock=clock).left() == 600


def test_a_grading_runs_under_the_grader_s_wall_or_what_is_left(tmp_path):
    driver, clock = _driver(tmp_path, seconds=1000, check_s=180)
    assert driver.grade_timeout() == 180
    clock.now += 1000 - FINISH_S - 50
    assert driver.grade_timeout() == pytest.approx(50)
    clock.now += 100
    assert driver.grade_timeout() == MIN_GRADE_S


def test_the_op_s_client_is_the_run_s_own_bound_to_the_run_s_budget(monkeypatch, tmp_path):
    """``team_build`` makes the run's client (``DshModelClient``) on the run's DSH home, its
    receipts kept in the run, and binds it to the run's shared budget, which every call of
    the team is then charged to. Handed no model context, it refuses rather than fall back
    to the person's default home."""
    import json

    from refactory_dsh import op_model

    made: list[Any] = []

    class Client:
        def __init__(self) -> None:
            made.append(self)
            self.budget = None
            self.receipts = None

        def with_receipts(self, folder: Any) -> Any:
            self.receipts = folder
            return self

        def with_budget(self, budget: Any) -> Any:
            bound = Client.__new__(Client)
            bound.budget, bound.receipts = budget, self.receipts
            return bound

    given: list[Any] = []
    monkeypatch.setattr("refactory_dsh.model.DshModelClient", Client)
    monkeypatch.setattr(ops, "run", lambda ctx, model: given.append(model) or {})
    monkeypatch.delenv(op_model.ENV, raising=False)
    with pytest.raises(ValueError, match="no model context naming the run's DSH home"):
        ops.team_build(SimpleNamespace(budget=None, workdir=tmp_path))
    assert not made
    monkeypatch.setenv(op_model.ENV, json.dumps({"dsh_home": str(tmp_path / "dsh-home")}))
    budget = object()
    ops.team_build(SimpleNamespace(budget=budget, workdir=tmp_path))
    assert len(made) == 1 and given[0] is not made[0] and given[0].budget is budget
    assert given[0].receipts == tmp_path
    ops.team_build(SimpleNamespace(budget=None, workdir=tmp_path))
    assert given[1] is made[1], "a run with no budget: the client as it is"
