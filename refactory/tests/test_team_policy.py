"""The team's stage policy (``refactory_packages/team/policy.py``): the swarm's rules.

Research once, keep two strategies open, review about one elite per three builds,
otherwise build, following the open strategy built fewest times. Every rule is bounded by
the tasks taken, never by what landed on the board, so even when every other stage fails
the team builds again within ``MOST_BETWEEN_BUILDS`` tasks. Each test fails when the
behaviour it names is reverted.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Callable

from refactory_packages.team.board import Board
from refactory_packages.team.policy import (
    ELITE_K, MIN_OPEN_STRATEGIES, MOST_BETWEEN_BUILDS, REVIEW_RATIO, STRATEGY_BUILDS, Task, rules,
)

SEED = "c0"


def _board(*, strategies: int = 0) -> Board:
    board = Board()
    board.add_candidate(SEED, author="seed", mode="seed")
    for index in range(strategies):
        board.add_strategy(title=f"S{index + 1}", approach="A.", author="strategist-1")
    return board


def _next(board: Board, elites: list[str] = (), **counts: int) -> Task:  # type: ignore[assignment]
    """The rules' next task, with ``counts`` as ``stage_tasks`` (``research=1`` by default)
    and ``since_<stage>`` ones as ``since_build``."""
    stage_tasks = {"research": 1, **{k: v for k, v in counts.items() if not k.startswith("since_")}}
    since = {k[len("since_"):]: v for k, v in counts.items() if k.startswith("since_")}
    return rules(board, stage_tasks=stage_tasks, since_build=since, elites=list(elites))


def test_research_is_the_first_task_and_is_not_tried_again():
    board = _board()
    assert rules(board, stage_tasks={}, since_build={}, elites=[]) == Task("research")
    # Taken once, failed (no note landed): the next task is another stage.
    assert _next(board).stage == "strategize"


def test_strategize_keeps_two_strategies_open_at_most_two_tasks_before_a_build():
    board = _board()
    assert _next(board).stage == "strategize"
    assert _next(board, since_strategize=1).stage == "strategize"
    assert _next(board, since_strategize=MIN_OPEN_STRATEGIES) == Task("build"), (
        "two strategize tasks in a row, neither landed: build without a strategy")
    board.add_strategy(title="S1", approach="A.", author="strategist-1")
    assert _next(board).stage == "strategize", "one open strategy is too few"
    board.add_strategy(title="S2", approach="A.", author="strategist-1")
    assert _next(board) == Task("build", strategy="s1")


def test_a_strategy_built_twice_or_superseded_is_no_longer_open():
    board = _board(strategies=2)
    board.add_candidate("c1", author="builder-1", mode="refine", parents=[SEED], strategy="s1")
    assert _next(board, build=1) == Task("build", strategy="s2"), "the one built fewest times"
    board.add_candidate("c2", author="builder-1", mode="refine", parents=["c1"], strategy="s2")
    assert _next(board, build=2) == Task("build", strategy="s1"), "the earliest on a tie"
    board.add_candidate("c3", author="builder-1", mode="refine", parents=["c2"], strategy="s1")
    assert len(board.builds_of("s1")) == STRATEGY_BUILDS
    assert _next(board, build=3).stage == "strategize"
    board.add_strategy(title="S3", approach="A.", author="strategist-1", supersedes="s2")
    assert [s.id for s in board.open_strategies(STRATEGY_BUILDS)] == ["s3"]


def test_review_takes_the_best_unreviewed_elite_that_is_not_the_seed():
    board = _board(strategies=2)
    for cid in ("c1", "c2"):
        board.add_candidate(cid, author="builder-1", mode="fresh")
    assert _next(board, [SEED], build=2).stage == "build", "the seed is never reviewed"
    assert _next(board, [SEED, "c2", "c1"], build=2) == Task("review", target="c2")
    board.add_review(candidate="c2", author="reviewer-1", diagnosis="D.")
    assert _next(board, [SEED, "c2", "c1"], build=2) == Task("review", target="c1")
    board.add_review(candidate="c1", author="reviewer-1", diagnosis="D.")
    assert _next(board, [SEED, "c2", "c1"], build=2).stage == "build", "every elite reviewed"


def test_review_is_about_one_elite_per_three_builds_and_one_before_a_build():
    board = _board(strategies=2)
    board.add_candidate("c1", author="builder-1", mode="fresh", strategy="s1")
    elites = ["c1"]
    # Reviews fewer than a third of the builds plus one: two after one build or two, a
    # third after three.
    assert REVIEW_RATIO * 2 + 1 < 2 < REVIEW_RATIO * 3 + 1
    assert _next(board, elites, build=1).stage == "review"
    assert _next(board, elites, build=1, review=1).stage == "review"
    assert _next(board, elites, build=2, review=2).stage == "build"
    assert _next(board, elites, build=3, review=2).stage == "review"
    # A review just failed: the next is a build, though the elite still has no review.
    assert _next(board, elites, build=9, review=1, since_review=1).stage == "build"


def _simulate(tasks: int, lands: Callable[[Task, int], bool], *, migrant: bool = False
              ) -> list[str]:
    """The stages the rules choose for ``tasks`` tasks, each landing on the board when
    ``lands`` says so; a build that lands is a new lineage and the best on val, so the
    elites always hold an unreviewed candidate. ``migrant``: the board holds a candidate
    other than the seed before any build."""
    board = _board()
    val = {SEED: 0.0}
    if migrant:
        board.add_candidate("m1", author="migrant", mode="fresh")
        val["m1"] = 0.5
    stage_tasks: Counter[str] = Counter()
    since_build: Counter[str] = Counter()
    taken = []
    for n in range(tasks):
        elites = [e.id for e in board.elites(val, ELITE_K)]
        task = rules(board, stage_tasks=stage_tasks, since_build=since_build, elites=elites)
        if lands(task, n):
            if task.stage == "research":
                board.add_note(kind="research", title="T", body="B.", author="r")
            elif task.stage == "strategize":
                board.add_strategy(title="T", approach="A.", author="s")
            elif task.stage == "review":
                board.add_review(candidate=task.target or "", author="v", diagnosis="D.")
            else:
                board.add_candidate(f"c{n + 1}", author="b", mode="fresh", strategy=task.strategy)
                val[f"c{n + 1}"] = float(n + 1)
        taken.append(task.stage)
        stage_tasks[task.stage] += 1
        since_build = Counter() if task.stage == "build" else since_build + Counter([task.stage])
    return taken


def _longest_without_a_build(taken: list[str]) -> int:
    return max(len(run) for run in "".join("b" if s == "build" else "x" for s in taken).split("b"))


def test_when_every_other_stage_fails_the_team_still_builds_within_the_bound():
    taken = _simulate(200, lambda task, _n: task.stage == "build")
    assert _longest_without_a_build(taken) == 3 <= MOST_BETWEEN_BUILDS
    assert taken[:4] == ["research", "strategize", "strategize", "build"]
    assert taken[4:8] == ["strategize", "strategize", "review", "build"]
    assert taken.count("build") >= 200 // (MOST_BETWEEN_BUILDS + 1)
    # The bound is reached when a reviewable candidate is there before the first build.
    taken = _simulate(50, lambda task, _n: task.stage == "build", migrant=True)
    assert taken[:5] == ["research", "strategize", "strategize", "review", "build"]
    assert _longest_without_a_build(taken) == MOST_BETWEEN_BUILDS


def test_whatever_lands_the_team_builds_again_within_the_bound():
    nothing = _simulate(60, lambda _task, _n: False)
    assert _longest_without_a_build(nothing) <= MOST_BETWEEN_BUILDS
    assert nothing.count("research") == 1 and nothing.count("review") == 0
    for seed in range(20):
        rng = random.Random(seed)
        taken = _simulate(300, lambda _task, _n: rng.random() < 0.5, migrant=bool(seed % 2))
        assert _longest_without_a_build(taken) <= MOST_BETWEEN_BUILDS, seed


def test_when_everything_lands_the_mix_is_mostly_builds():
    taken = _simulate(120, lambda _task, _n: True)
    counts = Counter(taken)
    assert counts["research"] == 1
    assert counts["review"] < REVIEW_RATIO * counts["build"] + 2
    assert counts["build"] > counts["strategize"] + counts["review"]
    assert counts["strategize"] <= counts["build"] // STRATEGY_BUILDS + MIN_OPEN_STRATEGIES
