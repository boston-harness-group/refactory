"""The team engine's journaled state: the team a driver asks for, and the state it saves.

Every driver of the engine (``engine.py``) journals the same state of it, so a resumed team
goes on where it stopped: ``TeamLoop`` (``loop.py``) inside its strategy state, beside the
gate's and the final evaluation's, and the design-run op (akashgit/refactory#14) in its own
state file under the run. So the engine's part is written and read here, once:

- ``state_dict``: the engine's state as a driver journals it -- its seed, its team
  (``Shape``), its counters, how its search went and ended, each island (``Island
  .state_dict``) and each task in flight (``Ticket.state_dict``).
- ``load_state_dict``: that state read back into an engine, every part checked first and
  refused (``ValueError``, ``team: ...``) rather than repaired: a team the options could not
  ask for, islands that are not the team's, a task in flight on no agent or island of the
  team, or one whose counts its board cannot hold.
- ``team_shape``: the team the options ask for (``agents``, ``layout``, ``islands``,
  ``stages``, ``shares``), each checked, from a strategy's options or an op's knobs; and
  ``whole``, the check of an option or knob that is a whole number.

What a driver keeps around the engine (``TeamLoop``'s gate and knobs, the op's workspace
and grader) is the driver's to journal, and so is the version of what it writes.
"""

from __future__ import annotations

from typing import Any, Mapping

from refactory_packages.team import island as islands_, policy
from refactory_packages.team.engine import Engine, Shape
from refactory_packages.team.island import Island
from refactory_packages.team.scheduler import DEFAULT_AGENTS, MAX_AGENTS, Ticket


def state_dict(engine: Engine) -> dict[str, Any]:
    """``engine``'s state, as every driver journals it (see the module docstring)."""
    return {
        "base_seed": engine.base_seed,
        "shape": engine.shape.state_dict(),
        "task": engine.task,
        "idle": engine.idle,
        "failed": engine.failed,
        "failed_builds": engine.failed_builds,
        "last_failure": engine.last_failure,
        "started": engine.started,
        "opened": engine.opened,
        "searched": engine.searched,
        "ending": engine.ending,
        "stopped_by": engine.stopped_by,
        "stats": dict(engine.stats),
        "run_error": engine._run_error,
        "islands": [each.state_dict() for each in engine.islands],
        "inflight": [ticket.state_dict() for ticket in engine.inflight],
    }


def load_state_dict(engine: Engine, data: Mapping[str, Any]) -> None:
    """``data`` (``state_dict``'s) read back into ``engine``: its team, islands and tasks in
    flight checked first, and refused (``ValueError``, ``team: ...``) when they are not
    what ``state_dict`` writes; then the engine's state set afresh (``Engine._fresh``, which
    a driver extends) and filled in."""
    try:
        shape = saved_shape(data.get("shape"))
        saved = data.get("islands")
        if not isinstance(saved, list) or len(saved) != shape.islands:
            raise ValueError(f"the strategy state holds {shape.islands} island(s), not "
                             f"{saved!r}")
        boards = [Island.from_state_dict(index, each) for index, each in enumerate(saved)]
        tickets = saved_tickets(data.get("inflight"), shape, boards)
    except ValueError as exc:
        raise ValueError(f"team: {exc}") from exc
    engine._fresh(int(data.get("base_seed", 0)), shape)
    engine.islands = boards
    engine.inflight = tickets
    engine.task = int(data.get("task", 0))
    engine.idle = int(data.get("idle", 0))
    engine.failed = int(data.get("failed", 0))
    engine.failed_builds = int(data.get("failed_builds", 0))
    engine.last_failure = str(data.get("last_failure") or "")
    engine.started = bool(data.get("started", False))
    engine.opened = bool(data.get("opened", False))
    engine.searched = bool(data.get("searched", False))
    engine.ending = str(data.get("ending") or "")
    engine.stopped_by = str(data.get("stopped_by") or "")
    engine.stats = {str(k): int(v) for k, v in (data.get("stats") or {}).items()}
    engine._run_error = str(data.get("run_error") or "")


def team_shape(options: Mapping[str, Any]) -> Shape:
    """The team the options ask for (``agents``, ``layout``, ``islands``, ``stages``,
    ``shares``); a ``ValueError`` saying what is wrong with any of them."""
    agents = whole(options.get("agents", DEFAULT_AGENTS), "agents", 1, MAX_AGENTS)
    layout = options.get("layout", "flat")
    if layout not in islands_.LAYOUTS:
        raise ValueError(f"the layout option is one of {', '.join(islands_.LAYOUTS)}, not "
                         f"{layout!r}")
    count = 1
    if layout == "islands":
        count = whole(options.get("islands", islands_.DEFAULT_ISLANDS), "islands", 2, MAX_AGENTS)
        if count > agents:
            raise ValueError(f"the islands layout gives each island an agent at least: "
                             f"{agents} agent(s) cannot work {count} islands (set agents to "
                             f"{count} or more)")
    elif "islands" in options:
        raise ValueError("the islands option counts the islands of the islands layout; this "
                         f"run's layout is {layout}")
    name = options.get("stages", "rules")
    if name not in policy.POLICIES:
        raise ValueError(f"the stages option is one of {', '.join(policy.POLICIES)}, not "
                         f"{name!r}")
    shares = None
    if "shares" in options:
        if name != "fixed":
            raise ValueError(f"the shares option is a fixed policy's shares; this run's "
                             f"policy is {name} (set stages to fixed)")
        shares = policy.parse_shares(options["shares"])
    return Shape(agents=agents, layout=layout, islands=count, policy=name, shares=shares)


def whole(value: Any, name: str, least: int, most: int | None = None, *,
          kind: str = "option") -> int:
    """An option (or a knob: ``kind``) that is a whole number from ``least`` to ``most`` (or
    of at least ``least``), a number or its digits as the command line gives them; a
    ``ValueError`` otherwise."""
    number = value if isinstance(value, int) and not isinstance(value, bool) else (
        int(value) if isinstance(value, str) and value.strip().isdigit() else None)
    if number is None or number < least or (most is not None and number > most):
        span = f"from {least} to {most}" if most is not None else f"of at least {least}"
        raise ValueError(f"the {name} {kind} is a whole number {span}, not {value!r}")
    return number


def saved_shape(data: Any) -> Shape:
    """The team a strategy state holds; anything else is refused."""
    if not isinstance(data, dict) or set(data) != {"agents", "layout", "islands", "policy",
                                                   "shares"}:
        raise ValueError(f"the strategy state's team is its agents, layout, islands, policy "
                         f"and shares, not {data!r}")
    options: dict[str, Any] = {"agents": data["agents"], "layout": data["layout"],
                               "stages": data["policy"]}
    if data["layout"] == "islands":
        options["islands"] = data["islands"]
    if data["shares"] is not None:
        options["shares"] = data["shares"]
    shape = team_shape(options)
    if shape.islands != data["islands"]:
        raise ValueError(f"the strategy state's team has {data['islands']!r} island(s) on "
                         f"the {shape.layout} layout")
    if data["shares"] is not None:
        # Kept as saved: a resumed run's shares to the bit.
        shape = Shape(shape.agents, shape.layout, shape.islands, shape.policy,
                      {k: float(v) for k, v in data["shares"].items()})
    return shape


def saved_tickets(data: Any, shape: Shape, boards: list[Island]) -> list[Ticket]:
    """The tasks in flight a strategy state holds, each on an island and an agent of the
    team, marking its board as it was and counting builds of strategies on that board;
    anything else is refused."""
    if not isinstance(data, list):
        raise ValueError(f"the strategy state's tasks in flight are a list, not {data!r}")
    tickets = []
    for row in data:
        ticket = Ticket.from_state_dict(row)
        if (ticket.stage not in policy.STAGES or ticket.island >= len(boards)
                or ticket.agent > shape.agents
                or islands_.island_of(ticket.agent, len(boards)) != ticket.island):
            raise ValueError(f"task {ticket.task} in flight is not a stage's task on an agent "
                             f"and island of this team: {row!r}")
        seen = boards[ticket.island].board.until(ticket.mark)
        try:
            islands_.strategy_counts(ticket.strategy_builds, seen)
        except ValueError as exc:
            raise ValueError(f"task {ticket.task} in flight: {exc}") from exc
        tickets.append(ticket)
    if len({t.agent for t in tickets}) != len(tickets) or len(
            {t.task for t in tickets}) != len(tickets):
        raise ValueError("the strategy state's tasks in flight share an agent or a number")
    return tickets
