"""The team engine: a team of agents at work on its boards, over a workspace and a grader.

``Engine`` (akashgit/refactory#13) holds the team's work -- choosing each task, making it on
an agent, taking it back in task order and applying it, the stages applied -- and names a
candidate by its id only. It reaches candidates through its two seams (``seams.py``): a
``Workspace``, where they live (each request's text, a build's place, what its session
left, the new candidate, keeping it), and a ``Grader``, how they are scored (the selection
side the engine chooses by, never shown; the train side, all a request shows). Whoever
drives it gives it those two and its model, implements the hooks that are the driver's --
the budget's room (``_room``, ``_spent``) and dollar work line (``_at_work_line``), a
person's control (``_control``), the stop (``_halt``), the log (``_log``), the journal
(``_save``) and, if it bounds them below the engine's own, how long a build session may
run (``_build_wall``) -- and calls ``take_seed``, ``open`` and ``search``:

- ``TeamLoop`` (``loop.py``), the team outer-loop strategy, is an ``Engine`` over a run: a
  mode state's workspace and grader (``mode_state.py``), its hooks the run's, and around
  it the options, the seed's rollouts, the final evaluation, the report and the strategy
  state;
- a design-run op (akashgit/refactory#14) drives it over a git clone's workspace and a
  test-command grader, with no ``Run``;
- ``tests/test_team_engine.py`` drives it over fakes.

**The team** (``scheduler.py``, akashgit/refactory#7). ``agents`` agents (the options'
default ``scheduler.DEFAULT_AGENTS``, 4; at most ``scheduler.MAX_AGENTS``) work at once,
each on one task. The ``layout`` arranges them
(``island.py``): ``flat`` (the default), one board that every agent works on; or
``islands``, ``islands`` boards (default 2, each with at least one agent), each with its own
policy counts, bandit and angle of attack, isolated. The driver's own thread is the
**coordinator**; the agents are threads that only make a task's model calls and a build's
place:

- **Choosing.** Whenever an agent is free (the lowest-numbered free one) and the budget
  has room (below), the coordinator chooses its board's next task by the policy -- with
  the tasks in flight on that board counted (``policy.Busy``), and a build's mode and
  parents by the bandit, which weighs an elite down by the builds in flight from it --
  numbers it (``task`` counts every task from 1), counts it on its island
  (``Island.count``: a fresh build as one of its strategy's builds, whatever comes of
  it, so a strategy closes after the fresh builds taken, as the swarm's does), and makes
  everything it needs from the workspace, the grader's train side and the board as they
  are then: its request and, for a build, its plan (``Workspace.build``). Its ``Ticket``
  (stage, agent, island, the board's mark, the candidate it shows or reviews, a
  strategize task's fresh builds taken per strategy, a build's mode, parents, strategy
  and the best selection score on its board before it) goes into the journaled state.
- **Applying, in task order.** The coordinator takes the tasks back by number, lowest
  first, however they finished (``Agents.take``): it writes the task's held model calls
  to the trace (each with the time it ended) and then applies it -- the board, and for a
  build what its session left (``Workspace.read_back``), the new candidate
  (``Workspace.make``), its grading and decision (``Grader.judge``), keeping it
  (``Workspace.keep``), the bandit and the shares -- records its decision, and journals
  the engine's state (``_save``). Only the coordinator grades, keeps, reads the workspace
  and the grader and writes the trace; an agent reads nothing but what it was given -- a
  request, and a build's plan, which only ``Workspace.opened``, ``session`` and
  ``read_back`` read -- so nothing grader-derived reaches it (V17), as nothing reaches a
  request.
- **So a run is a function of its seed and its scripted replies**, whatever order the
  calls end in. The coordinator chooses tasks only after the seed and after each task it
  applies -- as many as there are free agents and room -- and it applies the lowest task
  in flight, waiting for it however long the others take. So the tasks applied when a
  task is chosen, the state it is chosen from and the agent it goes to depend on task
  numbers only, never on which call ended first; and its draws come from the engine's
  seed and its number. The trace -- each task's model calls, then its decision, task
  after task in task order -- is the same but for its times. With one agent (``agents=1``)
  the team is the sequential loop it was: each task chosen, made and applied before the
  next.
- **Resume.** The journaled state holds every task in flight. A run killed with tasks in
  flight resumes by making each again first, in task order, as the same task -- the same
  stage, agent, mode and parents, the same request rebuilt from the board it was chosen
  on (``Board.until``) and the counts its ticket holds from then (a strategize task's
  builds taken, though builds were taken since), the same call keys -- then goes on as the
  run would have. So no task is lost or made twice: a task's decision is recorded once,
  when it is applied, and a task applied before the kill is never made again. Nor is one
  counted twice: a task in flight was counted on its island when it was chosen, and
  journaled counted, so making it again counts nothing. Its calls before the kill are not
  in the trace (the model calls of a task are written when it is applied); they are in
  the model client's own receipts and charged to its budget.

**Calls.** Every model call goes through ``strategy_trace.ask``, which makes up to three
attempts, with the call key ``(stage, task, read, 0)``: ``read`` is 0, or 1 when a reply
that could not be read is asked for again (``READS``, as refactory-swarm asks twice for a
reply it cannot parse). A call that failed every attempt, or a reply still unreadable, is
the task's failure: recorded (``<stage>_failed``, ``<stage>_unreadable``), never raised.
Each stage's calls go to the team's model routed for the stage's node (``NODES``, role
``optimizer``: ``DshModelClient.for_node``), so a profile's ``node_routes`` choose the
model and effort of each stage, over the run's optimizer route. A research, strategize,
review, frame or assess call is a prompt in and JSON out (the workspace writes the prompt,
the ``stages.read_*`` readers read the reply), so its routed client is made text only
(``random_optimizer.text_only``: tool policy ``none``, and a reply that writes tool calls
instead of JSON is corrected once): on an agentic route it never gets tools in a working
directory beside the run's records. Every client a task makes is bound to the agents'
cancellation, so a call in flight when the search must end at once is ended.

**Before the first task** (``open``), two calls only some runs make, on the coordinator,
with the call key ``(<call>, 0, read, 0)`` and the seed as the workspace shows it, with its
train results: on the islands layout, ``frame`` (one angle of attack per island, shown in
every request of the island's tasks; when it fails the islands have none), and with the
adaptive policy, ``assess`` (each stage's need rated 0-3, the islands' starting shares;
when it fails, the default shares).

**The build session** gets tools on purpose, and only sealed ones: its routed client is
moved onto the sealed route (``workspace.for_sealed_step``: the dsh backend in ``skip``
mode with the team's model) and its one tool is DSH's shell, confined to the build's place
by the workspace (``Workspace.session``; each command under ``sealed_shell.runner``, the
seal's for the place with HOME and TMPDIR in its ``.refactory/``) -- it reads and writes
that place only (beside the
system's programs and libraries, read only), has no network and none of the run's
variables, and DSH's in-process file and web tools are not offered. So it cannot read the
run's records, held-out data or grader, whatever path it guesses; and the place and the
request hold no path into the run. A driver refuses, before anything is spent, a run whose
machine or route cannot seal a session (``workspace.sealed_steps``, as ``TeamLoop``
does), and a place the workspace cannot confine is a failed build. The session is one
``strategy_trace.ask`` attempt (``attempts=1``: the client retries a transport failure
inside it, and a failed session is a failed build, ``build_failed``) with the call key
``("build", task, 0, 0)``, bounded by ``BUILD_WALL_S``, or less when the driver says
(``_build_wall``: a design-run op bounds it by its time envelope) (``with_wall``; a session
that reaches it is a failed build), and charged to the token budget as every call of the
team's client is (``DshModelClient.complete`` accounts its worker's usage).

**The budget.** No task starts without room for it: a task is chosen only while the
driver's budget has room for one more build beside every build in flight (``_room``;
``TeamLoop``'s is the run's evaluations, rollouts, time and tokens: an evaluation each,
and, under a rollout budget, a child's train and val rollouts each), so every build in
flight can be graded. When none has room and nothing is in flight, the search ends on the
budget (``_spent`` names it). A spent time, token or cost budget ends it at once
(``BudgetStopped``, ``BudgetExhausted``, raised by a grading or a call): the tasks in
flight are cut -- their calls ended, the calls they made written to the trace, and no
decision recorded for them, as for the task that met the end -- and ``search`` raises it
on. The dollar work line alone (``_at_work_line``; ``TeamLoop``'s is
``Run.at_work_line``: the cost limit less its validation reserve, short of the whole
limit) cuts nothing: it refuses every call and grading that would start, so the task that
meets it -- a call refused, or a build's grading -- is not counted, its decision
``stopped_at_line`` with the stop's reason, and the search ends on it; the tasks in flight
finish on the reserve and are applied in task order, as at any other end (one the line
refuses is not counted either, and decided the same way). So every task number up to the
last has one decision, which a cut never leaves but at the tail. Should their spend reach
the whole limit, the rest are cut. A task cut, or not counted at the line, is one of its
stage's cut tasks (``Island.uncount``), which the report counts apart. A build the grader refuses to grade (``Refused``) ends the
search on its reason, and is not counted, its decision ``evaluation_refused``; one the
grader finds unfit to grade (``Unfit``) is refused as a candidate the workspace refused is,
and the search goes on. Before a task starts, the driver holds what one of its stage is
expected to cost (``_reserve``; ``TeamLoop``'s, under a cost limit, the costliest task of
that stage taken back so far, or before one, its stage's first hold priced on its route,
``costs.first_hold``): a task that does not fit does not start, and is chosen again once a
task in flight has been applied, or, with none in flight, the search ends on the budget
(``_spent``: ``TeamLoop`` names the work line's own reason). Each hold is settled once, as
its task is taken back or cut (``_settle``).

**The end.** The search also ends when a person stops it (``_control``), ``IDLE_BUILDS``
builds in a row make no candidate (a failed or unchanged build, or a refused one, spends
no grading; a driver whose grader cannot tell a graded candidate from no progress counts
one the grader did not accept too, ``PROGRESS``), or ``FAILED_TASKS`` tasks in a row fail,
counted in task order. Research,
strategize and review spend tokens only, so they neither count as nor break a run of idle
builds, and the policy gives them at most ``policy.MOST_BETWEEN_BUILDS`` tasks in a row:
the team always builds again. ``FAILED_TASKS`` is one more than that, so a run of failed
tasks always holds a failed build: a model whose builds work is never stopped for its
other replies. Such an end is decided once, when a task is applied (``ending``), and no
task starts after it; the tasks in flight are finished and applied (the end is journaled,
so a run killed meanwhile ends the same way). When the model failed every task of such a
run, or every build of the idle run, the run failed (``_run_error``).

**The board** (``board.py``) is a board's shared state: the seed (author ``seed``, mode
``seed``), each judged child (author ``builder-<agent>``; its build mode and parents; a
fresh build's strategy; the build's rationale), a refusal note for each refused build, a
``state`` note for each build whose read-back left work out (``Left.dropped``), and the
notes, strategies and reviews the other stages write (authors
``researcher-<agent>``, ``strategist-<agent>``, ``reviewer-<agent>``). It never holds a
score: a stage's view is given each board candidate's train score (``Grader.train_score``)
and train feedback (``Grader.records``), never a selection score. So a rejected child is
kept too (``Workspace.keep``): the workspace must hold every candidate a board names,
through a resume (for a mode state the journal holds a candidate only once it is kept, and
a resumed run counts an evaluation only of a candidate it holds, so this also keeps its
evaluation budget right).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Mapping, NoReturn, Sequence

from refactory_dsh import seal
from refactory_dsh.budgets import BudgetExhausted
from refactory_dsh.optim.evidence import clip
from refactory_dsh.optim.random_optimizer import text_only
from refactory_dsh.outerloop import BudgetStopped, OuterLoopError
from refactory_dsh.seal import SEALED_TOOLS
from refactory_dsh.strategy_trace import TraceRecorder, ask
from refactory_dsh.workspace import for_sealed_step

from refactory_packages.team import bandit, island as islands_, policy, stages
from refactory_packages.team.bandit import Pick
from refactory_packages.team.board import Board
from refactory_packages.team.island import Island
from refactory_packages.team.policy import Shares, Task
from refactory_packages.team.scheduler import Agents, Held, Ticket, free_agent
from refactory_packages.team.seams import Grader, Left, Parent, Refused, Unfit, Workspace

#: Builds in a row that make no candidate before the search ends.
IDLE_BUILDS = 3
#: Tasks in a row that fail before the search ends, failed: enough to hold a build.
FAILED_TASKS = policy.MOST_BETWEEN_BUILDS + 1
#: Replies a task asks for when one cannot be read.
READS = 2
#: What a failed task's outcome says after its stage: its call failed, its reply could not
#: be read, or (a build) its session changed nothing.
FAILURES = ("failed", "unreadable", "unchanged")
#: The longest a build session runs (seconds). A session reads its task and rewrites a few
#: files; it runs neither the pipeline nor an evaluation, so half an hour is room for
#: a model that thinks long and edits several files, and a stuck session costs a run that
#: long at most, not the four hours of the harness's backstop (`DEFAULT_BACKSTOP_S`, which
#: a repository builder that installs and tests gets).
BUILD_WALL_S = 1800
#: The characters of a build's rationale (its reply) on the board, of its reply in a
#: decision, and of a refusal note's body.
RATIONALE_CHARS = 600
REPLY_CHARS = 2000
REFUSAL_CHARS = 1200
#: The model-route node of each stage's calls, and of the calls before the first task, and
#: their role: a profile's ``node_routes`` route a stage by its node.
NODES = {"research": "team_research", "strategize": "team_strategize",
         "build": "team_build", "review": "team_review",
         "frame": "team_frame", "assess": "team_assess"}
ROLE = "optimizer"
#: Who writes each stage's board entries: ``<role>-<agent>``.
ROLES = {"research": "researcher", "strategize": "strategist", "build": "builder",
         "review": "reviewer"}


def routed(model: Any, stage: str) -> Any:
    """``model`` on ``stage``'s route (``NODES``, role ``ROLE``); a client that routes no
    node, a test's, as it is."""
    route = getattr(model, "for_node", None)
    return route(NODES[stage], role=ROLE) if callable(route) else model


@dataclass(frozen=True)
class Shape:
    """The team the options ask for: its ``agents``, its ``layout`` and ``islands`` (1 on a
    flat team), its stage ``policy`` and, for a fixed one, its ``shares``."""

    agents: int = 1
    layout: str = "flat"
    islands: int = 1
    policy: str = "rules"
    shares: Mapping[str, float] | None = None

    def state_dict(self) -> dict[str, Any]:
        return {"agents": self.agents, "layout": self.layout, "islands": self.islands,
                "policy": self.policy,
                "shares": dict(self.shares) if self.shares is not None else None}


class Engine:
    """The team at work (see the module docstring), over a ``workspace`` and a ``grader``
    (``seams.py``) with the model client ``model``.

    Whoever drives it -- ``TeamLoop``, or a test's fakes -- subclasses it: it sets the
    engine's state (``_fresh``), its ``model``, and what it works through (``attach``),
    then calls ``take_seed``, ``open`` and ``search``, and implements the hooks that are
    the driver's (below: the budget's room and dollar work line, a person's control, the
    stop, the log and the journal); the engine itself reads no run."""

    model: Any = None
    #: The outcomes of a build that end a run of idle builds, and what the end of such a
    #: run says the builds made none of.
    PROGRESS: tuple[str, ...] = ("accepted", "rejected")
    IDLE = "no new candidate"

    def _fresh(self, seed: int, shape: Shape) -> None:
        """The engine's state before the seed is graded, its draws seeded by ``seed``, for
        the team ``shape`` describes."""
        self.base_seed = int(seed)
        self.shape = shape
        self.islands = [Island(index, shares=self._shares(shape)) for index in range(shape.islands)]
        self.elite_k = islands_.elite_k(shape.layout, shape.agents)
        #: The tasks in flight, and tasks so far (the last task's number).
        self.inflight: list[Ticket] = []
        self.task = 0
        #: Builds in a row with no candidate, tasks in a row that failed, and builds in a
        #: row that failed; the last failure, said.
        self.idle = 0
        self.failed = 0
        self.failed_builds = 0
        self.last_failure = ""
        self.started = False
        self.opened = False
        self.searched = False
        #: The search's end, decided while tasks were in flight: why it stopped.
        self.ending = ""
        self.stopped_by = ""
        self.stats: dict[str, int] = {}
        self._run_error = ""

    def attach(self, workspace: Workspace, grader: Grader, trace: TraceRecorder) -> None:
        """What the engine works through: where candidates live, how they are graded, and
        the trace every model call and decision goes to."""
        self.workspace = workspace
        self.grader = grader
        self._trace = trace

    # ── the driver's hooks ────────────────────────────────────────────────

    def _room(self, builds: int) -> bool:
        """Whether the budget has room for one more build beside the ``builds`` in flight,
        so every build in flight can be graded."""
        raise NotImplementedError

    def _spent(self) -> str:
        """The budget that ended the search, when it had no room and nothing was in
        flight."""
        raise NotImplementedError

    def _control(self) -> str | None:
        """A person's request: ``stop``, ``abort`` (stop without a test evaluation) or
        ``None``. None here."""
        return None

    def _at_work_line(self) -> bool:
        """Whether the budget stands at its dollar work line alone (``Run.at_work_line``):
        nothing may start, and the calls running finish on the reserve, so a budget stop
        met now ends the search without cutting the tasks in flight. Never here."""
        return False

    def _reserve(self, stage: str) -> str | None:
        """Hold what a task of ``stage`` is expected to cost, before it starts: the hold
        (``""`` when nothing is held), or ``None`` when the budget cannot fit it, and the
        task does not start. Nothing is held here."""
        return ""

    def _settle(self, hold: str, stage: str, workers: Sequence[str] | None) -> None:
        """Release ``hold`` (``""``: nothing held) as its task of ``stage`` ends, once per
        task: ``workers`` are the worker receipts its calls began when it was taken back to
        be applied, ``None`` when it was cut. Nothing here."""

    def _halt(self, reason: str) -> str:
        """Stop the run for ``reason``; the reason it stopped for."""
        return reason or "stopped"

    def _log(self, message: str) -> None:
        """Say ``message`` where the run's log goes: nowhere here."""

    def _save(self) -> None:
        """Journal the engine's state: after the seed, the calls before the first task, and
        every task applied. Nowhere here."""

    def _build_wall(self) -> float:
        """The longest a build session starting now may run (seconds): ``BUILD_WALL_S``
        here; a driver with less time left says less. Read on the agent's thread, as the
        session starts."""
        return BUILD_WALL_S

    # ── the seed and the calls before the first task ──────────────────────

    def take_seed(self, seed: Any) -> None:
        """Grade the seed (``Grader.start``, an object with its ``id``): it is the first
        candidate of each board."""
        graded = self.grader.start(seed)
        for each in self.islands:
            each.board.add_candidate(seed.id, author="seed", mode="seed")
        self._decide("seed", candidate=seed.id, train=graded.train, val=graded.score)

    @staticmethod
    def _shares(shape: Shape) -> Shares | None:
        """A board's shares for ``shape``'s policy: none under the rules; fixed ones; or the
        default shares an adaptive policy starts from until the assess call rates them."""
        if shape.policy == "fixed":
            return Shares("fixed", base=dict(shape.shares or policy.DEFAULT_SHARES))
        if shape.policy == "adaptive":
            return Shares("adaptive", base=dict(policy.DEFAULT_SHARES))
        return None

    def open(self) -> None:
        """The calls before the first task: frame on the islands layout, assess with the
        adaptive policy (see the module docstring)."""
        seed = self.islands[0].board.seed()
        if seed is None:
            raise OuterLoopError("team: the board holds no seed")
        records = self.grader.records(seed.id)
        made = False
        if self.shape.layout == "islands":
            count = len(self.islands)
            framings = self._opener("frame", self.workspace.frame_request(seed.id, records,
                                                                          count),
                                    lambda raw: stages.read_frame(raw, count))
            if framings is not None:
                for each, framing in zip(self.islands, framings):
                    each.framing = framing
                self._decide("frame", framings=framings)
            made = True
        if self.shape.policy == "adaptive":
            answer = self._opener("assess", self.workspace.assess_request(seed.id, records),
                                  stages.read_assess)
            base = policy.shares_from_ratings(answer["ratings"] if answer else {})
            for each in self.islands:
                each.shares = Shares("adaptive", base=dict(base))
            if answer is not None:
                self._decide("assess", ratings=answer["ratings"], shares=base,
                             rationale=answer["rationale"])
            made = True
        self.opened = True
        if made:
            self._save()

    def _opener(self, call: str, request: str, reader: Callable[[str], Any]) -> Any:
        """A call before the first task, on the coordinator, and its reply as ``reader``
        reads it, asked for again as a task's is; ``None`` when it failed, recorded as
        ``<call>_failed`` or ``<call>_unreadable``."""
        client = text_only(self._routed(call))
        errors: list[str] = []
        for read in range(READS):
            raw = ask(client, self._trace, call, request, system=self.workspace.system,
                      call_key=(call, 0, read, 0))
            if raw is None:
                self._decide(f"{call}_failed", error=self._trace.optimizer_failures[-1])
                return None
            try:
                return reader(raw)
            except ValueError as exc:
                errors.append(str(exc))
        self._decide(f"{call}_unreadable", error=errors[-1], errors=errors)
        return None

    # ── the search ────────────────────────────────────────────────────────

    def search(self) -> None:
        """The tasks, on the agents, until the search ends (see the module docstring)."""
        if self.ending:
            # Resumed while the tasks in flight at its end were being finished.
            self._halt(self.ending)
        #: Each task in flight's hold (``_reserve``), by number: never journaled, as a
        #: resume clears the holds of the session that was killed.
        self._holds: dict[int, str] = {}
        with Agents(self.shape.agents) as agents:
            self._agents = agents
            try:
                for ticket in sorted(self.inflight, key=lambda t: t.task):
                    # Made again on a resume: it holds again, and starts even when its hold
                    # does not fit, being chosen already (each of its calls is still refused
                    # at the work line).
                    self._hold(ticket.task, self._reserve(ticket.stage))
                    self._launch(ticket)
                while True:
                    if not self.ending:
                        self._end()
                    while (not self.ending and len(self.inflight) < self.shape.agents
                           and self._room(self._builds())):
                        if not self._schedule():
                            break  # the next task does not fit: wait for one in flight
                    if not self.inflight:
                        if not self.ending:
                            self._halt(self._spent())
                        return
                    self._apply_next()
                    self._save()
            except (BudgetStopped, BudgetExhausted):
                # Any budget stop but the dollar work line's (``_apply_next``).
                self._cut()
                raise
            finally:
                self._agents = None

    def _end(self) -> None:
        """End the search when a person asked, or tasks or builds in a row failed or made
        nothing (``ending``)."""
        ctrl = self._control()
        if ctrl in ("stop", "abort"):
            from refactory_dsh.control import PERSON_ABORT, PERSON_STOP

            self._stop(PERSON_ABORT if ctrl == "abort" else PERSON_STOP)
        elif self.failed >= FAILED_TASKS:
            self._fail(f"the model failed {self.failed} tasks in a row: {self.last_failure}")
        elif self.idle >= IDLE_BUILDS:
            if self.failed_builds >= IDLE_BUILDS:
                self._fail(f"the model failed {self.failed_builds} builds in a row: "
                           f"{self.last_failure}")
            else:
                self._stop(f"{self.IDLE} in {self.idle} builds in a row")

    def _stop(self, reason: str) -> None:
        self.ending = str(self._halt(reason) or reason)

    def _fail(self, error: str) -> None:
        """End the search as failed: the run is not scored on test."""
        self._run_error = error
        self._log(f"team: {error}")
        self._stop(error)

    def _builds(self) -> int:
        """The builds in flight: each must be graded when it is applied."""
        return sum(1 for ticket in self.inflight if ticket.stage == "build")

    def _schedule(self) -> bool:
        """Choose the next task for the lowest free agent, on its island; hold what a task
        of its stage is expected to cost (``_reserve``), number it, count it (a fresh build,
        as one of its strategy's builds) and start it. False, with nothing numbered,
        counted or started, when the budget cannot fit it. Only here: a task in flight made
        again on a resume was counted when it was chosen."""
        agent = free_agent(self.shape.agents, self.inflight)
        island = self.islands[islands_.island_of(agent, len(self.islands))]
        task = self._next_task(island)
        hold = self._reserve(task.stage)
        if hold is None:
            return False
        self.task += 1
        ticket = self._ticket(island, agent, task)
        self._hold(ticket.task, hold)
        island.count(ticket.stage, ticket.strategy)
        self.inflight.append(ticket)
        self._launch(ticket)
        return True

    def _hold(self, task: int, hold: str | None) -> None:
        if hold:
            self._holds[task] = hold

    def _release(self, ticket: Ticket, workers: Sequence[str] | None) -> None:
        """Settle ``ticket``'s hold as it ends (``_settle``), with its calls' ``workers``."""
        self._settle(self._holds.pop(ticket.task, ""), ticket.stage, workers)

    def _next_task(self, island: Island) -> Task:
        """The policy's next task on ``island``, with its counts (tasks in flight among
        them) and its tasks in flight. The elites a review may take are chosen here, by
        selection score (``Grader.scores``: val means, never shown), and named to the
        policy by id."""
        tickets = [t for t in self.inflight if t.island == island.index]
        busy = policy.Busy(
            stages=Counter(t.stage for t in tickets),
            reviewing=frozenset(t.target for t in tickets if t.stage == "review" and t.target))
        counts = {"stage_tasks": island.stage_tasks, "since_build": island.since_build,
                  "strategy_builds": island.strategy_builds}
        elites = self._elites(island)
        if island.shares is None:
            return policy.rules(island.board, **counts, elites=elites, busy=busy)
        return policy.by_shares(island.board, island.shares.shares(), **counts, elites=elites,
                                busy=busy)

    def _elites(self, island: Island) -> list[str]:
        return [entry.id for entry in island.board.elites(self.grader.scores, self.elite_k)]

    def _ticket(self, island: Island, agent: int, task: Task) -> Ticket:
        """``task``'s ticket, numbered ``self.task``: what applying it and making it again
        on a resume need."""
        common = {"task": self.task, "stage": task.stage, "agent": agent,
                  "island": island.index, "mark": island.board.snapshot()}
        if task.stage == "research":
            return Ticket(**common, current=self._current(island))
        if task.stage == "strategize":
            # The builds taken now: the request shows them, and a resume makes it again
            # with them, however many are taken while it is in flight.
            return Ticket(**common, current=self._current(island),
                          strategy_builds=dict(island.strategy_builds))
        if task.stage == "review":
            return Ticket(**common, target=task.target)
        pick = self._pick(island, task)
        return Ticket(**common, mode=pick.mode, parents=pick.parents, strategy=pick.strategy,
                      best=self._best(island))

    def _current(self, island: Island) -> str:
        """The candidate research and strategize show: the grader's current on a flat
        team; an island's best by selection score (``Grader.scores``) on the islands
        layout."""
        if self.shape.layout == "flat":
            return str(self.grader.current)
        best = island.board.best(self.grader.scores) or island.board.seed()
        if best is None:
            raise OuterLoopError("team: the board holds no seed")
        return best.id

    def _best(self, island: Island) -> float:
        """The best selection score on ``island``'s board before a build: the bar its
        reward and its shares measure it by."""
        if self.shape.layout == "flat":
            return self.grader.best_score
        best = island.board.best(self.grader.scores)
        return float(self.grader.scores[best.id]) if best is not None else 0.0

    def _pick(self, island: Island, task: Task) -> Pick:
        """The bandit's build for ``task`` on ``island``: on the elites by selection score
        (``Grader.scores``), with the open strategy the policy named for a
        fresh one and the builds in flight by their first parent, and draws made from the
        run's seed and the task's number."""
        seed = island.board.seed()
        if seed is None:
            raise OuterLoopError("team: the board holds no seed to build from")
        busy = Counter(t.parents[0] for t in self.inflight
                       if t.island == island.index and t.stage == "build" and t.parents)
        return island.bandit.choose(bandit.rng(self.base_seed, self.task),
                                    elites=self._elites(island), seed=seed.id,
                                    lineage=island.board.lineage, strategy=task.strategy,
                                    busy=busy)

    # ── a task's work, made on an agent ───────────────────────────────────

    def _launch(self, ticket: Ticket) -> None:
        """Make ``ticket``'s work from the board it was chosen on, and start it on an
        agent."""
        island = self.islands[ticket.island]
        work = self._work(island, island.board.until(ticket.mark), ticket, self._agents.cancel)
        self._agents.start(ticket.task, work)

    def _work(self, island: Island, seen: Board, ticket: Ticket, cancel: Any
              ) -> Callable[[Held], Any]:
        """``ticket``'s work: its request (and a build's plan), made now through the
        workspace and the grader's train side, from ``seen`` -- the board when the task was
        chosen -- and the counts its ticket holds from then, and its calls, to make on an
        agent, every client bound to ``cancel``."""
        framing = island.framing
        if ticket.stage in ("research", "strategize"):
            current = ticket.current or ""
            if ticket.stage == "research":
                request = self.workspace.research_request(current, self.grader.records(current),
                                                          seen.research_view(), framing=framing)
                return partial(self._ask_work, ticket, request, stages.read_research, cancel)
            taken = ticket.strategy_builds
            view = seen.strategize_view(self._train_scores(seen), taken=taken,
                                        tried=policy.tried(taken))
            request = self.workspace.strategize_request(current, view, framing=framing)
            return partial(self._ask_work, ticket, request, stages.read_strategy, cancel)
        if ticket.stage == "review":
            target = ticket.target or ""
            view = seen.review_view(target, self._train_scores(seen), feedback={
                target: stages.feedback(self.grader.records(target))})
            request = self.workspace.review_request(target, view, framing=framing)
            return partial(self._ask_work, ticket, request, stages.read_review, cancel)
        parents = [Parent(cid, self.grader.train_score(cid), self.grader.records(cid))
                   for cid in ticket.parents]
        train = self._train_scores(seen)
        top = seen.best(train)
        made = self.workspace.build(
            ticket.mode or "", parents,
            seen.build_view(train, parent=parents[0].id, strategy=ticket.strategy),
            best=train.get(top.id) if top is not None else None, strategy=ticket.strategy,
            framing=framing)
        return partial(self._build_work, ticket, made.request, made.plan, cancel)

    def _ask_work(self, ticket: Ticket, request: str, reader: Callable[[str], Any],
                  cancel: Any, held: Held) -> Any:
        """A research, strategize or review task's call (on an agent), on its stage's route,
        and its reply as ``reader`` reads it: asked for again when it cannot be read,
        ``READS`` times in all; ``_Failed`` when the call failed every attempt or the reply
        is still unreadable."""
        client = self._client(ticket.stage, cancel)
        errors: list[str] = []
        for read in range(READS):
            raw = ask(client, held, ticket.stage, request, system=self.workspace.system,
                      call_key=(ticket.stage, ticket.task, read, 0))
            if raw is None:
                return _Failed("failed", held.failures[-1])
            try:
                return reader(raw)
            except ValueError as exc:
                errors.append(str(exc))
        return _Failed("unreadable", errors[-1], {"errors": errors})

    def _build_work(self, ticket: Ticket, request: str, plan: Any, cancel: Any,
                    held: Held) -> Any:
        """A build's place and session (on an agent), sealed to the place (see the module
        docstring), and what it left read back, all through the workspace from ``plan``
        only: ``_Built``, or ``_Failed`` when the place could not be made or read, or the
        session could not be sealed, could not run or failed."""
        try:
            with self.workspace.opened(plan) as place:
                try:
                    client = self._session_client(cancel)
                    session = self.workspace.session(place)
                except (ValueError, seal.SealError) as exc:
                    return _Failed("failed", f"{type(exc).__name__}: {exc}")
                reply = ask(client, held, "build", request, system=self.workspace.build_system,
                            call_key=("build", ticket.task, 0, 0), attempts=1, session=session)
                if reply is None:
                    return _Failed("failed", held.failures[-1])
                left = self.workspace.read_back(place)
        except (OSError, UnicodeError) as exc:
            return _Failed("failed", f"the build's folder: {type(exc).__name__}: {exc}")
        return _Built(reply, left)

    # ── taking a task back, in task order ────────────────────────────────

    def _apply_next(self) -> None:
        """Take back the lowest task in flight, write its calls, and apply it."""
        ticket = min(self.inflight, key=lambda t: t.task)
        done = self._agents.take(ticket.task)
        self._trace.set_epoch(ticket.task)
        done.held.replay(self._trace)
        self._release(ticket, done.held.workers)
        island = self.islands[ticket.island]
        try:
            if done.error is not None:
                raise done.error
            outcome = self._apply(island, ticket, done.value)
        except Refused as exc:
            # The grader refused to grade the build (for a mode state, the harness refused
            # its rollouts, a rollout budget too small for them): the search ends on it, and
            # the build is not counted.
            self._drop(ticket, str(exc))
            self._decide_task("evaluation_refused", ticket, [], reason=str(exc))
            return
        except (BudgetStopped, BudgetExhausted) as exc:
            if not self._at_work_line():
                raise
            # The dollar work line refused one of the task's calls or its grading: the
            # search ends on it, and the task is not counted, but its decision says so,
            # since the tasks still in flight after it finish on the reserve and are
            # decided: a task number with no decision would read as a task lost.
            reason = getattr(exc, "reason", "") or str(exc)
            self._drop(ticket, reason)
            self._decide_task("stopped_at_line", ticket, [], reason=reason)
            return
        self.inflight.remove(ticket)
        self._tally(ticket, outcome)

    def _drop(self, ticket: Ticket, reason: str) -> None:
        """``ticket`` taken back uncounted (a fresh build, not one of its strategy's builds
        either), and the search ending on ``reason`` unless it is ending already."""
        self.inflight.remove(ticket)
        self.islands[ticket.island].uncount(ticket.stage, ticket.strategy)
        if not self.ending:
            self._stop(reason)

    def _cut(self) -> None:
        """The search ends at once: end the calls in flight, write the calls each task in
        flight made, and count none of them (no decision is recorded for them): a fresh
        build cut is not one of its strategy's builds either (``Island.uncount``)."""
        agents = self._agents
        if agents is None:
            return
        agents.cancel.set()
        running = set(agents.running())
        for ticket in sorted(self.inflight, key=lambda t: t.task):
            if ticket.task in running:
                done = agents.take(ticket.task)
                self._trace.set_epoch(ticket.task)
                done.held.replay(self._trace)
                self._release(ticket, None)
            self.islands[ticket.island].uncount(ticket.stage, ticket.strategy)
        self.inflight = []

    def _apply(self, island: Island, ticket: Ticket, value: Any) -> str:
        """Apply ``ticket``'s work; what came of it (its outcome)."""
        stage: dict[str, Callable[[Island, Ticket, Any], str]] = {
            "research": self._research, "strategize": self._strategize,
            "review": self._review, "build": self._build}
        try:
            return stage[ticket.stage](island, ticket, value)
        except _TaskFailed as exc:
            return exc.outcome

    def _tally(self, ticket: Ticket, outcome: str) -> None:
        """Count ``ticket``'s outcome: the search's ends."""
        self.stats[outcome] = self.stats.get(outcome, 0) + 1
        failed = outcome in {f"{ticket.stage}_{kind}" for kind in FAILURES}
        self.failed = self.failed + 1 if failed else 0
        if ticket.stage == "build":
            self.idle = 0 if outcome in self.PROGRESS else self.idle + 1
            self.failed_builds = self.failed_builds + 1 if failed else 0

    # ── the stages, applied ───────────────────────────────────────────────

    def _research(self, island: Island, ticket: Ticket, value: Any) -> str:
        """Notes for the builders, from the current candidate and its train results."""
        notes = self._answer(ticket, value, {"parent": ticket.current})
        landed = [island.board.add_note(kind="research", author=_author(ticket), **note).id
                  for note in notes]
        self._decide_task("research", ticket, landed, parent=ticket.current)
        return "researched"

    def _strategize(self, island: Island, ticket: Ticket, value: Any) -> str:
        """One new strategy, from the current candidate and the board."""
        answer = self._answer(ticket, value, {"parent": ticket.current})
        strategy = island.board.add_strategy(title=answer["title"], approach=answer["approach"],
                                            rationale=answer["rationale"],
                                            author=_author(ticket))
        self._decide_task("strategize", ticket, [strategy.id], title=strategy.title,
                          differs_from=answer["differs_from"])
        return "strategized"

    def _review(self, island: Island, ticket: Ticket, value: Any) -> str:
        """A review of the elite the policy chose, from it and its train evidence."""
        answer = self._answer(ticket, value, {"candidate": ticket.target})
        review = island.board.add_review(candidate=ticket.target or "", author=_author(ticket),
                                        **answer)
        self._decide_task("review", ticket, [review.id], candidate=ticket.target)
        return "reviewed"

    def _build(self, island: Island, ticket: Ticket, value: Any) -> str:
        """One build: what its session left, the new candidate, its grading and the
        grader's decision.
        Its outcome, whatever it is, goes into its mode's window (a build that made no
        child as 0) and its board's shares."""
        context: dict[str, Any] = {"mode": ticket.mode, "parents": list(ticket.parents),
                                   "strategy": ticket.strategy}
        try:
            outcome, score = self._build_from(island, ticket, value, context)
        except _TaskFailed:
            self._record_build(island, ticket, None, made=0)
            raise
        self._record_build(island, ticket, score, made=1)
        return outcome

    def _build_from(self, island: Island, ticket: Ticket, value: Any,
                    context: dict[str, Any]) -> tuple[str, float | None]:
        """The build's session's outcome, applied; its outcome, and the child's selection
        score when it made one."""
        if isinstance(value, _Failed):
            self._task_failed(ticket, value.kind, value.error, context)
        reply, left = value.reply, value.left
        rationale = clip(reply, RATIONALE_CHARS)
        context.update(changed=list(left.receipt), ignored=left.ignored,
                       reply=clip(reply, REPLY_CHARS))
        if left.dropped:
            context["dropped"] = list(left.dropped)
            self._dropped(island, ticket, left.dropped)
        if left.refusals:
            return self._refused(island, ticket, left.refusals, left.changed, rationale,
                                 context), None
        if not left.changed:
            self._task_failed(ticket, "unchanged", self.workspace.unchanged, context)
        outcome = self.workspace.make(left, ticket.parents, rationale)
        if isinstance(outcome, list):
            return self._refused(island, ticket, outcome, left.changed, rationale, context), None
        child = outcome
        try:
            graded = self.grader.judge(child)
        except Unfit as exc:
            # This build is not fit to grade; the search goes on.
            return self._refused(island, ticket, [str(exc)], left.changed, rationale,
                                 context), None
        # Kept accepted or not: the board names it, and its train score is the grader's.
        self.workspace.keep(child)
        island.board.add_candidate(child.id, author=_author(ticket), mode=ticket.mode or "",
                                  parents=ticket.parents, strategy=ticket.strategy,
                                  rationale=rationale)
        self._decide_task("judged", ticket, [child.id], **context, child=child.id,
                          train=graded.train, val=graded.score, incumbent=graded.incumbent,
                          accepted=graded.accepted, best=graded.best)
        return ("accepted" if graded.accepted else "rejected"), graded.score

    def _dropped(self, island: Island, ticket: Ticket, dropped: Sequence[str]) -> None:
        """Work a build left that its read-back does not carry, as a note on the board (a
        ``state`` note), so a person -- and every later build -- can see it."""
        count = len(dropped)
        island.board.add_note(
            kind="state", author=_author(ticket),
            title=f"{ticket.mode} build from {', '.join(ticket.parents) or 'nothing'} (task "
                  f"{ticket.task}): work not carried",
            body=clip(f"{count} file{'' if count == 1 else 's'} not carried: "
                      + "; ".join(dropped), REFUSAL_CHARS))

    def _record_build(self, island: Island, ticket: Ticket, score: float | None, *,
                      made: int) -> None:
        """A build's reward into its mode's window, and (a fixed or adaptive policy) its
        outcome into its board's shares: whether it raised the board's best before it, and
        whether the candidate it ``made`` was valid (judged)."""
        bar = float(ticket.best or 0.0)
        first = None if ticket.mode == "fresh" else self.grader.scores.get(ticket.parents[0])
        island.bandit.record(ticket.mode or "", 0.0 if score is None
                            else bandit.reward(score, best=bar, parent=first))
        if island.shares is not None:
            island.shares.record_build(score is not None and score > bar + bandit.MARGIN,
                                      made, int(score is not None))

    def _refused(self, island: Island, ticket: Ticket, reasons: Sequence[str],
                 changed: Mapping[str, Any], rationale: str, context: dict[str, Any]) -> str:
        """A build the workspace refused (what its session left, or the candidate it would
        make): a refusal note on the board, for later builds, and its decision with the
        reasons."""
        body = (f"Changed {', '.join(changed) or 'no setting'}"
                + (f"; why: {rationale}" if rationale else "")
                + ". Refused: " + "; ".join(reasons))
        note = island.board.add_note(
            kind="refusal", author=_author(ticket),
            title=f"{ticket.mode} build from {', '.join(ticket.parents)} (task {ticket.task})",
            body=clip(body, REFUSAL_CHARS))
        self._decide_task("refused", ticket, [note.id], **context, reasons=list(reasons))
        return "refused"

    def _answer(self, ticket: Ticket, value: Any, context: dict[str, Any]) -> Any:
        """A research, strategize or review task's reply as its reader read it, or its
        failure recorded (``_TaskFailed``), with ``context``."""
        if isinstance(value, _Failed):
            self._task_failed(ticket, value.kind, value.error, {**context, **value.extra})
        return value

    def _client(self, stage: str, cancel: Any = None) -> Any:
        """``stage``'s routed client, text only (``text_only``): the call has no tools."""
        return text_only(_cancellable(self._routed(stage), cancel))

    def _routed(self, stage: str) -> Any:
        """The team's model on ``stage``'s route (``routed``)."""
        return routed(self.model, stage)

    def _session_client(self, cancel: Any = None) -> Any:
        """The build's routed client on the sealed route (``for_sealed_step``; a client
        without routes, a test's, as it is), its session bounded by ``BUILD_WALL_S`` or the
        driver's less (``_build_wall``, a whole second at least), with the route's own tools
        (``with_tool_policy("")``): a strategy's client may make its calls without tools,
        and a build needs its shell, which the seal confines."""
        routed = self._routed("build")
        tools = getattr(routed, "with_tool_policy", None)
        routed = tools("") if callable(tools) else routed
        client = for_sealed_step(routed, NODES["build"], True, SEALED_TOOLS)
        wall = getattr(client, "with_wall", None)
        seconds = max(1, int(min(BUILD_WALL_S, self._build_wall())))
        return _cancellable(wall(seconds) if callable(wall) else client, cancel)

    def _task_failed(self, ticket: Ticket, kind: str, error: str, context: dict[str, Any]
                     ) -> NoReturn:
        step = f"{ticket.stage}_{kind}"
        self.last_failure = f"{step}: {error}"
        self._decide_task(step, ticket, [], error=error, **context)
        raise _TaskFailed(step)

    def _train_scores(self, board: Board) -> dict[str, Any]:
        """Each of ``board``'s candidates' train score, from the grader: the board holds no
        score, and what it shows a model is train only (never ``Grader.scores``)."""
        return {entry.id: self.grader.train_score(entry.id) for entry in board.candidates}

    # ── the trace and the journal ─────────────────────────────────────────

    def _decide(self, step: str, **fields: Any) -> None:
        if self._trace is not None:
            self._trace.record_decision(step, **fields)

    def _decide_task(self, step: str, ticket: Ticket, landed: list[str], **fields: Any) -> None:
        """A task's decision: its stage, its number and the board entries it landed; with
        several agents its agent, and on the islands layout its island."""
        where: dict[str, Any] = {}
        if self.shape.agents > 1:
            where["agent"] = ticket.agent
        if self.shape.layout == "islands":
            where["island"] = ticket.island
        self._decide(step, stage=ticket.stage, task=ticket.task, landed=landed, **where,
                     **fields)


@dataclass(frozen=True)
class _Failed:
    """A task's work that failed: ``kind`` (``FAILURES``), the ``error`` and what else its
    decision says (``extra``)."""

    kind: str
    error: str
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _Built:
    """A build session's work: its ``reply`` and what it left (``left``)."""

    reply: str
    left: Left


class _TaskFailed(Exception):
    """A task's call failed, or its reply could not be read; recorded already."""

    def __init__(self, outcome: str) -> None:
        super().__init__(outcome)
        self.outcome = outcome


def _author(ticket: Ticket) -> str:
    """Who writes ``ticket``'s board entries: ``<role>-<agent>``."""
    return f"{ROLES[ticket.stage]}-{ticket.agent}"


def _cancellable(client: Any, cancel: Any) -> Any:
    """``client`` bound to ``cancel`` (``with_cancellation``: a call in flight ends when it is
    set); a client that cannot be, a test's, as it is."""
    bind = getattr(client, "with_cancellation", None)
    return bind(cancel) if cancel is not None and callable(bind) else client
