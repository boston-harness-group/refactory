"""An island: one board of the team and what its policy and its bandit keep.

Ported from refactory-swarm ``src/swarm/island.py`` (``Island``: a board, a framing, some
agent slots, its build-mode statistics and its stage state) and ``src/swarm/engine.py``'s
layouts (``RunConfig.shape``), for the two layouts the ``layout`` option names
(akashgit/refactory#7):

- **flat** (the default): one island, every agent on it. Its elites number
  ``policy.ELITE_K`` with one agent (the swarm's ``single`` arm) and ``FLAT_ELITE_K``
  with more (its ``flat`` arm), as the swarm's do.
- **islands**: ``islands`` boards (``DEFAULT_ISLANDS`` unless the option says), each with
  the seed, its own bandit, its own policy counts and shares, and its own angle of attack
  (the frame call's), isolated from the others: the swarm's ``islands`` arm, which has no
  global layer (no consolidation, migration or slot moves; those are the swarm arm's, not
  ported). Each island's elites number ``policy.ELITE_K``. The agents are divided among
  them, agent ``a`` on island ``(a - 1) % islands`` (``island_of``), so each has its
  share, and a task runs on its agent's island.

An island holds no score: its board's elites, best and bandit reward are chosen by the
engine from the grader's selection scores (``Grader.scores``: for a mode state, the gate's
val means), never shown to a model.

**The counts** are the policy's: the tasks each stage has taken, in all and since the last
build, and the fresh builds taken following each strategy (the swarm's
``Strategy.builds``, counted in ``Island._build_task``), which close a strategy after
``policy.STRATEGY_BUILDS``. Each is counted when its task is chosen and started, whatever
comes of it -- a fresh build that fails, is refused or makes no candidate is still one of
its strategy's builds -- so a task in flight is counted, and journaled counted, beside its
ticket: a resumed run makes the journaled tasks in flight again without counting them
twice, and a task chosen after the last journal is chosen again, and counted then. A task
the search ends before it is applied (cut, or refused at the dollar work line) goes back out
of them, and into its stage's cut count (``stage_cut``, journaled only once one is cut), so
the report counts every task started, cut ones included, and the cut ones apart.

This module has one job: an island's state -- its board, its bandit, its counts, its
shares and its angle -- with its (de)serialisation, journaled inside the team's strategy
state, and its report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from refactory_packages.team import policy
from refactory_packages.team.bandit import Bandit
from refactory_packages.team.board import Board
from refactory_packages.team.policy import Shares

#: The layouts, by the name the ``layout`` option takes.
LAYOUTS = ("flat", "islands")
#: A flat team's elites with more than one agent (the swarm's ``flat`` arm).
FLAT_ELITE_K = 5
#: The islands an islands layout has unless the ``islands`` option says.
DEFAULT_ISLANDS = 2
#: The characters of an island's angle a report shows.
FRAMING_CHARS = 200


def island_of(agent: int, islands: int) -> int:
    """The island agent ``agent`` (from 1) works on: round the islands in turn."""
    return (agent - 1) % islands


def elite_k(layout: str, agents: int) -> int:
    """The elites a board's policy and bandit choose from, as the swarm's arms have them."""
    return FLAT_ELITE_K if layout == "flat" and agents > 1 else policy.ELITE_K


@dataclass
class Island:
    """One board of the team (see the module docstring): its ``index`` (from 0), its
    ``board`` and ``bandit``, how many tasks each stage has taken on it, in all and since
    its last build (``stage_tasks``, ``since_build``), how many fresh builds have followed
    each strategy (``strategy_builds``, by strategy id) -- the policy's counts, tasks in
    flight included -- its ``shares`` (a fixed or adaptive policy's; ``None`` under the
    rules), its ``framing`` (its angle of attack; empty on a flat team) and how many
    tasks of each stage the search ended before they were applied (``stage_cut``)."""

    index: int
    board: Board = field(default_factory=Board)
    bandit: Bandit = field(default_factory=Bandit)
    stage_tasks: dict[str, int] = field(default_factory=dict)
    since_build: dict[str, int] = field(default_factory=dict)
    strategy_builds: dict[str, int] = field(default_factory=dict)
    shares: Shares | None = None
    framing: str = ""
    stage_cut: dict[str, int] = field(default_factory=dict)

    def count(self, stage: str, strategy: str | None = None) -> None:
        """A task of ``stage`` taken: counted in all, and since the last build (a build
        starts the count again); a fresh build following ``strategy``, as one of that
        strategy's builds, whatever comes of it."""
        self.stage_tasks[stage] = self.stage_tasks.get(stage, 0) + 1
        if stage == "build":
            self.since_build = {}
            if strategy is not None:
                self.strategy_builds[strategy] = self.strategy_builds.get(strategy, 0) + 1
        else:
            self.since_build[stage] = self.since_build.get(stage, 0) + 1

    def uncount(self, stage: str, strategy: str | None = None) -> None:
        """A task of ``stage`` (a fresh build following ``strategy``) that the search ended
        before it was applied: not counted in all, but as one of its stage's cut tasks
        (``stage_cut``), nor as one of its strategy's builds. The swarm has no such task: it never ends a
        task it started (its tasks in flight finish), and the one build it takes back from
        a strategy is one its budget would not start, which its stage count never counted
        either (``engine.py``, ``Run._worker``). So the two counts go back together here
        too, as they were counted together. The search has ended, so no choice reads
        either again."""
        self.stage_tasks[stage] = self.stage_tasks.get(stage, 0) - 1
        self.stage_cut[stage] = self.stage_cut.get(stage, 0) + 1
        if stage == "build" and strategy is not None:
            self.strategy_builds[strategy] = self.strategy_builds.get(strategy, 0) - 1

    def started(self, stage: str) -> int:
        """The tasks of ``stage`` started on the island: counted, and cut."""
        return self.stage_tasks.get(stage, 0) + self.stage_cut.get(stage, 0)

    def report(self, agents: list[int]) -> dict[str, Any]:
        """The island in a report: its ``agents``, angle, board, build modes, tasks started
        per stage (``stage_tasks``) and how many of them were cut (``stage_cut``), and
        shares."""
        out: dict[str, Any] = {
            "island": self.index, "agents": list(agents),
            "framing": self.framing[:FRAMING_CHARS],
            "board": self.board.snapshot(), "build_modes": self.bandit.snapshot(),
            "stage_tasks": {stage: self.started(stage) for stage in policy.STAGES},
            "stage_cut": {stage: self.stage_cut.get(stage, 0) for stage in policy.STAGES}}
        if self.shares is not None:
            out["stage_shares"] = self.shares.snapshot()
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"framing": self.framing, "board": self.board.state_dict(),
                "bandit": self.bandit.state_dict(), "stage_tasks": dict(self.stage_tasks),
                "since_build": dict(self.since_build),
                "strategy_builds": dict(self.strategy_builds),
                "shares": self.shares.state_dict() if self.shares is not None else None,
                # Only once a task is cut: an island with none journals what it did before.
                **({"stage_cut": dict(self.stage_cut)} if self.stage_cut else {})}

    @classmethod
    def from_state_dict(cls, index: int, data: Any) -> "Island":
        """Island ``index`` as ``state_dict`` wrote it; anything else is refused
        (``ValueError`` saying what), never repaired. ``stage_cut`` is there only once a
        task was cut."""
        if not isinstance(data, dict) or set(data) - {"stage_cut"} != {
                "framing", "board", "bandit", "stage_tasks", "since_build", "strategy_builds",
                "shares"}:
            raise ValueError(f"island {index}: its state is its framing, board, bandit, "
                             f"stage and strategy counts and shares, not {data!r}")
        if not isinstance(data["framing"], str):
            raise ValueError(f"island {index}: its framing is a text, not {data['framing']!r}")
        try:
            board = Board.from_state_dict(data["board"])
        except ValueError as exc:
            raise ValueError(f"island {index}: cannot resume the board: {exc}") from exc
        try:
            bandit = Bandit.from_state_dict(data["bandit"])
        except ValueError as exc:
            raise ValueError(f"island {index}: cannot resume the bandit: {exc}") from exc
        try:
            shares = None if data["shares"] is None else Shares.from_state_dict(data["shares"])
        except ValueError as exc:
            raise ValueError(f"island {index}: cannot resume the shares: {exc}") from exc
        try:
            counts = {key: stage_counts(data[key], key) for key in ("stage_tasks", "since_build")}
            cut = stage_counts(data["stage_cut"], "stage_cut") if "stage_cut" in data else {}
            builds = strategy_counts(data["strategy_builds"], board)
        except ValueError as exc:
            raise ValueError(f"island {index}: {exc}") from exc
        return cls(index=index, board=board, bandit=bandit, stage_tasks=counts["stage_tasks"],
                   since_build=counts["since_build"], strategy_builds=builds, shares=shares,
                   framing=data["framing"], stage_cut=cut)


def stage_counts(value: Any, key: str) -> dict[str, int]:
    """A saved per-stage count: stage names of ``policy.STAGES`` to whole numbers; anything
    else is refused, not repaired."""
    if not isinstance(value, dict) or any(
            stage not in policy.STAGES or isinstance(count, bool) or not isinstance(count, int)
            or count < 0 for stage, count in value.items()):
        raise ValueError(f"cannot resume the strategy state's {key}: {value!r} is not a count "
                         f"per stage of {', '.join(policy.STAGES)}")
    return dict(value)


def strategy_counts(value: Any, board: Board) -> dict[str, int]:
    """A saved count of fresh builds per strategy: ids of strategies on ``board`` to whole
    numbers; anything else is refused, not repaired."""
    if not isinstance(value, dict) or any(
            not isinstance(strategy, str) or board.strategy(strategy) is None
            or isinstance(count, bool) or not isinstance(count, int) or count < 0
            for strategy, count in value.items()):
        raise ValueError(f"cannot resume the strategy state's strategy_builds: {value!r} is "
                         f"not a count per strategy on the board")
    return dict(value)
