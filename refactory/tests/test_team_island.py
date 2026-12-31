"""An island of the team (``refactory_packages/team/island.py``, akashgit/refactory#7).

The agents go round the islands in turn; a flat team of several agents chooses from five
elites and any other board from three, as the swarm's arms do; an island counts the tasks
each stage takes, in all and since its last build, and the fresh builds taken following
each strategy, and uncounts one the search cut; it reports its agents, angle, board,
windows, tasks and shares; and it round-trips through the strategy state, a malformed one
refused with the island named. Each test fails when the behaviour it names is reverted.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from refactory_packages.team import policy
from refactory_packages.team.island import (
    DEFAULT_ISLANDS, FLAT_ELITE_K, FRAMING_CHARS, LAYOUTS, Island, elite_k, island_of,
)
from refactory_packages.team.policy import Shares


def _island() -> Island:
    island = Island(1, shares=Shares("adaptive", base=dict(policy.DEFAULT_SHARES)),
                    framing="Angle: " + "x" * 300)
    island.board.add_candidate("c0", author="seed", mode="seed")
    island.board.add_note(kind="research", title="Labels", body="Each item wants a word.",
                          author="researcher-2")
    island.board.add_strategy(title="Words", approach="Name the word.", author="strategist-2")
    island.bandit.record("fresh", 1.0)
    for stage in ("research", "strategize", "build", "review"):
        island.count(stage, "s1" if stage == "build" else None)
    island.shares.record_build(True, 1, 1)
    return island


def test_the_agents_go_round_the_islands_and_the_elites_follow_the_swarms_arms():
    assert LAYOUTS == ("flat", "islands") and DEFAULT_ISLANDS == 2
    assert [island_of(agent, 2) for agent in range(1, 7)] == [0, 1, 0, 1, 0, 1]
    assert [island_of(agent, 3) for agent in range(1, 5)] == [0, 1, 2, 0]
    assert [island_of(agent, 1) for agent in range(1, 4)] == [0, 0, 0]
    assert (elite_k("flat", 1), elite_k("flat", 4), elite_k("islands", 4)) == (
        policy.ELITE_K, FLAT_ELITE_K, policy.ELITE_K) == (3, 5, 3)


def test_an_island_counts_each_stage_in_all_and_since_its_last_build_and_uncounts_a_cut_one():
    island = Island(0)
    for stage in ("research", "strategize", "strategize"):
        island.count(stage)
    assert island.stage_tasks == {"research": 1, "strategize": 2}
    assert island.since_build == {"research": 1, "strategize": 2}
    island.count("build")
    assert island.since_build == {} and island.stage_tasks["build"] == 1
    island.count("review")
    island.uncount("review")
    assert island.stage_tasks == {"research": 1, "strategize": 2, "build": 1, "review": 0}


def test_an_island_counts_a_fresh_build_as_its_strategys_when_taken_and_uncounts_a_cut_one():
    """A fresh build is one of its strategy's builds from the moment it is taken, whatever
    comes of it (``policy._open`` closes the strategy on these counts); a refinement or a
    crossover follows none. A build the search cut goes back from both counts together."""
    island = Island(0)
    for strategy in ("s1", None, "s2", "s1"):
        island.count("build", strategy)
    assert island.strategy_builds == {"s1": 2, "s2": 1} and island.stage_tasks["build"] == 4
    island.count("research")
    assert island.strategy_builds == {"s1": 2, "s2": 1}
    island.uncount("build", "s2")
    assert island.strategy_builds == {"s1": 2, "s2": 0} and island.stage_tasks["build"] == 3


def test_an_island_counts_the_tasks_it_started_and_those_cut_apart():
    """A task the search ended before it was applied goes back out of the policy's count
    and into its stage's cut count: the report counts it started, and cut. The cut count
    is journaled only once a task is cut, so an island with none saves what it did before,
    and a state saved before it loads."""
    island = Island(0)
    for stage in ("research", "build", "build"):
        island.count(stage)
    before = island.state_dict()
    assert "stage_cut" not in before
    island.uncount("build")
    assert island.stage_tasks["build"] == 1 and island.stage_cut == {"build": 1}
    report = island.report([1])
    assert report["stage_tasks"] == {"research": 1, "strategize": 0, "review": 0, "build": 2}
    assert report["stage_cut"] == {"research": 0, "strategize": 0, "review": 0, "build": 1}
    saved = json.loads(json.dumps(island.state_dict()))
    assert saved["stage_cut"] == {"build": 1}
    assert Island.from_state_dict(0, saved).stage_cut == {"build": 1}
    assert Island.from_state_dict(0, before).stage_cut == {}
    with pytest.raises(ValueError, match="stage_cut"):
        Island.from_state_dict(0, {**saved, "stage_cut": {"build": -1}})


def test_an_island_reports_its_agents_angle_board_windows_tasks_and_shares():
    island = _island()
    report = island.report([2, 4])
    assert report["island"] == 1 and report["agents"] == [2, 4]
    assert report["framing"] == island.framing[:FRAMING_CHARS]
    assert report["board"] == {"notes": 1, "strategies": 1, "candidates": 1, "reviews": 0}
    assert report["build_modes"]["fresh"] == [1, 1.0]
    assert report["stage_tasks"] == {"research": 1, "strategize": 1, "review": 1, "build": 1}
    assert report["stage_shares"]["mode"] == "adaptive"
    assert "stage_shares" not in Island(0).report([1])


def test_an_island_saved_and_loaded_is_the_same_island():
    island = _island()
    saved = json.loads(json.dumps(island.state_dict()))
    loaded = Island.from_state_dict(1, saved)
    assert loaded.state_dict() == island.state_dict()
    assert (loaded.index, loaded.framing, loaded.stage_tasks, loaded.since_build,
            loaded.strategy_builds) == (1, island.framing, island.stage_tasks,
                                        island.since_build, {"s1": 1})
    assert loaded.shares is not None and loaded.shares.shares() == island.shares.shares()
    plain = Island(0)
    assert Island.from_state_dict(0, plain.state_dict()).state_dict() == plain.state_dict()


@pytest.mark.parametrize("change, says", [
    ({"extra": 1},
     "island 1: its state is its framing, board, bandit, stage and strategy counts and shares"),
    ({"framing": 3}, "island 1: its framing is a text, not 3"),
    ({"board": {"notes": []}}, "island 1: cannot resume the board: "),
    ({"bandit": {"fresh": [2.0], "refine": [], "crossover": []}},
     "island 1: cannot resume the bandit: "),
    ({"shares": {"mode": "fixed"}}, "island 1: cannot resume the shares: "),
    ({"stage_tasks": {"brainstorm": 1}},
     "island 1: cannot resume the strategy state's stage_tasks: "),
    ({"since_build": {"build": -1}},
     "island 1: cannot resume the strategy state's since_build: "),
    ({"strategy_builds": {"s2": 1}},
     "island 1: cannot resume the strategy state's strategy_builds: {'s2': 1} is not a count "
     "per strategy on the board"),
    ({"strategy_builds": {"s1": -1}},
     "island 1: cannot resume the strategy state's strategy_builds: "),
    ({"strategy_builds": {"s1": True}},
     "island 1: cannot resume the strategy state's strategy_builds: "),
])
def test_a_malformed_island_is_refused_with_the_island_named(change: dict[str, Any], says: str):
    saved = {**json.loads(json.dumps(_island().state_dict())), **change}
    with pytest.raises(ValueError, match="^" + says.replace("(", r"\(").replace(")", r"\)")):
        Island.from_state_dict(1, saved)
