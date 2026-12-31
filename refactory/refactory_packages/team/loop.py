"""TeamLoop: the team strategy, a gated search by a team of agents over the core blocks.

The team method (akashgit/refactory#1). It works only through ``Run``'s public API and
composes the core blocks. The seed is rolled out on train and val first and is the first
candidate of each board; then the team works in **tasks**, each one of one stage, which
the board's stage policy chooses (``policy.py``; the ``stages`` option: ``rules``, the
default -- research once, keep two strategies open, review about one elite per three
builds, otherwise build -- or ``fixed`` or ``adaptive`` shares):

- **Research** (``stages.py``) writes notes for the builders from the open knobs, the
  current candidate's train results and the notes already on the board.
- **Strategize** writes one strategy: an approach a builder can carry out in one build,
  meaningfully different from the strategies on the board, each shown, as the swarm's,
  open, tried (closed by its fresh builds taken, ``policy.tried``) or superseded, with
  those builds and the best train score they landed.
- **Review** diagnoses one elite -- the best board candidates by val mean, one per
  lineage, chosen here and never shown to a model -- from its knobs and its train
  evidence: what limits it, what to keep, what to try next.
- **Build** is an agent session (``build.py``, akashgit/refactory#6). The build-mode
  bandit (``bandit.py``, the swarm's) chooses a **fresh** line (from the seed, following
  the open strategy the policy names), a **refinement** of an elite or a **crossover** of
  two, on the elites by val mean (selection side, never shown); its reward is the child's
  val score against the board's best before the build and against its first parent's,
  and every build's outcome feeds its mode. The session works in a fresh folder outside
  the run (``workdir.py``) holding one file per knob the team may edit, with the first
  parent's value (and, for a crossover, the second parent's beside them), the task (the
  board's build view -- the notes, a fresh build's strategy, the parent's latest review,
  the refused builds, the candidates with their train scores -- and each parent's train
  results) and the first parent's train items in full. It rewrites the files of the knobs
  it changes and stops; its reply is the build's rationale. The files are read back
  byte-exact (``workdir.read_back``): each changed one is a ``set_knob`` with the knob's
  whole new value, several make one compound proposal (``Proposal.edits``, applied and
  judged as one candidate, and refused beyond the core's edit limit), and none is a
  failed build (``build_unchanged``). ``Run.attempt`` validates the proposal before
  anything is spent; a refused proposal, or a knob file that cannot be a value, goes on
  the board as a refusal note with its reasons, which later builds see. ``Run.
  evaluate_many`` rolls the child out on train (the next tasks' evidence) and val (the
  gate's score), with the run's seed; and ``ValidationGate`` accepts it only on a
  strictly higher val score than the current candidate's. Every judged child is kept
  (``Run.keep``), accepted or not, and added to its board with its mode, its parents (two
  for a crossover; ``Proposal.parent`` is the first, which is all the run's lineage
  holds until core lineage takes several, akashgit/refactory#8) and its strategy.

**The team** (``scheduler.py``, akashgit/refactory#7). ``agents`` agents (the option;
default 1, at most ``scheduler.MAX_AGENTS``) work at once, each on one task. The
``layout`` option arranges them (``island.py``): ``flat`` (the default), one board that
every agent works on; or ``islands``, ``islands`` boards (default 2, each with at least
one agent), each with its own policy counts, bandit and angle of attack, isolated. The
strategy's own thread is the **coordinator**; the agents are threads that only make a
task's model calls and its build folder:

- **Choosing.** Whenever an agent is free (the lowest-numbered free one) and the budget
  has room (below), the coordinator chooses its board's next task by the policy -- with
  the tasks in flight on that board counted (``policy.Busy``), and a build's mode and
  parents by the bandit, which weighs an elite down by the builds in flight from it --
  numbers it (``task`` counts every task from 1), counts it on its island
  (``Island.count``: a fresh build as one of its strategy's builds, whatever comes of
  it, so a strategy closes after the fresh builds taken, as the swarm's does), and makes
  everything it needs from the run and the board as they are then: its request, its
  folder's texts and its parents' values. Its ``Ticket`` (stage, agent, island, the
  board's mark, the candidate it shows or reviews, a strategize task's fresh builds taken
  per strategy, a build's mode, parents, strategy and the best val score on its board
  before it) goes into the strategy state.
- **Applying, in task order.** The coordinator takes the tasks back by number, lowest
  first, however they finished (``Agents.take``): it writes the task's held model calls
  to the trace (each with the time it ended) and then applies it -- the board, and for a
  build the read-back, ``Run.attempt``, ``Run.evaluate_many``, the gate, ``Run.keep``,
  the bandit and the shares -- records its decision, and journals the strategy state.
  Only the coordinator grades, keeps, reads the run and writes the trace; an agent reads
  nothing but what it was given, so nothing grader-derived reaches it (V17), as nothing
  reaches a request.
- **So a run is a function of its seed and its scripted replies**, whatever order the
  calls end in. The coordinator chooses tasks only after the seed and after each task it
  applies -- as many as there are free agents and room -- and it applies the lowest task
  in flight, waiting for it however long the others take. So the tasks applied when a
  task is chosen, the state it is chosen from and the agent it goes to depend on task
  numbers only, never on which call ended first; and its draws come from the run's seed
  and its number. The trace -- each task's model calls, then its decision, task after
  task in task order -- is the same but for its times. With one agent the team is the
  sequential loop it was: each task chosen, made and applied before the next.
- **Resume.** The strategy state holds every task in flight. A run killed with tasks in
  flight resumes by making each again first, in task order, as the same task -- the same
  stage, agent, mode and parents, the same request rebuilt from the board it was chosen
  on (``Board.until``) and the counts its ticket holds from then (a strategize task's
  builds taken, though builds were taken since), the same call keys -- then goes on as the
  run would have. So no task is lost or made twice: a task's decision is recorded once,
  when it is applied, and a task applied before the kill is never made again. Nor is one
  counted twice: a task in flight was counted on its island when it was chosen, and
  journaled counted, so making it again counts nothing. Its calls before the kill are not
  in the trace (the model calls of a task are written when it is applied); they are in
  the run's worker receipts and charged to its budget.

**Calls.** Every model call goes through ``strategy_trace.ask``, which makes up to three
attempts, with the call key ``(stage, task, read, 0)``: ``read`` is 0, or 1 when a reply
that could not be read is asked for again (``READS``, as refactory-swarm asks twice for a
reply it cannot parse). A call that failed every attempt, or a reply still unreadable, is
the task's failure: recorded (``<stage>_failed``, ``<stage>_unreadable``), never raised.
Each stage's calls go to the run's model routed for the stage's node (``NODES``, role
``optimizer``: ``DshModelClient.for_node``), so a profile's ``node_routes`` choose the
model and effort of each stage, over the run's optimizer route. A research, strategize,
review, frame or assess call is a prompt in and JSON out, so its routed client is made
text only (``random_optimizer.text_only``: tool policy ``none``, and a reply that writes
tool calls instead of JSON is corrected once): on an agentic route it never gets tools in
a working directory beside the run's records. Every client a task makes is bound to the
agents' cancellation, so a call in flight when the search must end at once is ended.

**Before the first task**, two calls only some runs make, on the coordinator, with the
call key ``(<call>, 0, read, 0)`` and the seed's settings and train results: on the
islands layout, ``frame`` (one angle of attack per island, shown in every request of the
island's tasks; when it fails the islands have none), and with the adaptive policy,
``assess`` (each stage's need rated 0-3, the islands' starting shares; when it fails,
the default shares).

**The build session** gets tools on purpose, and only sealed ones: its routed client is
moved onto the sealed route (``workspace.for_sealed_step``: the dsh backend in ``skip``
mode with the run's model) and its one tool is DSH's shell, each command of which runs
under ``seal.runner_command`` for its folder -- it reads and writes that folder only
(beside the system's programs and libraries, read only), has no network and none of the
run's variables, and DSH's in-process file and web tools are not offered. So it cannot
read the run's records, val or test data, whatever path it guesses; and the folder and
the request hold no path into the run. A run whose machine or route cannot seal a
session is refused before anything is spent (``workspace.sealed_steps``). The session is
one ``strategy_trace.ask`` attempt (``attempts=1``: the client retries a transport
failure inside it, and a failed session is a failed build, ``build_failed``) with the
call key ``("build", task, 0, 0)``, bounded by ``BUILD_WALL_S`` (``with_wall``; a session
that reaches it is a failed build), and charged to the run's token budget as every call
of the run's client is (``DshModelClient.complete`` accounts its worker's usage).

**The budget.** No task starts without room for it: a task is chosen only while the
run's budget (``Run.budget_left``: evaluations, rollouts, time and tokens) has room for
one more build beside every build in flight -- an evaluation each, and, under a rollout
budget, a child's train and val rollouts each (``rollout_cost``, what the seed's took) --
so every build in flight can be graded. When none has room and nothing is in flight, the
search ends on the budget. A spent time or token budget ends it at once
(``BudgetStopped``, ``BudgetExhausted``, raised by an evaluation or a call): the tasks in
flight are cut -- their calls ended, the calls they made written to the trace, and no
decision recorded for them, as for the task that met the end -- and the run stops.

**The end.** The search also ends when a person stops it, ``IDLE_BUILDS`` builds in a row
make no candidate (a failed or unchanged build, or a refused proposal, spends no
evaluation), or ``FAILED_TASKS`` tasks in a row fail, counted in task order. Research,
strategize and review spend tokens only, so they neither count as nor break a run of idle
builds, and the policy gives them at most ``policy.MOST_BETWEEN_BUILDS`` tasks in a row:
the team always builds again. ``FAILED_TASKS`` is one more than that, so a run of failed
tasks always holds a failed build: a model whose builds work is never stopped for its
other replies. Such an end is decided once, when a task is applied, and no task starts
after it; the tasks in flight are finished and applied (the end is journaled, so a run
killed meanwhile ends the same way). When the model failed every task of such a run, or
every build of the idle run, the run failed (``run_error``) and is not scored on test.
Otherwise ``FinalEvaluation`` scores the seed, the best and the final candidate on test
with the run's seed (skipped, with the reason, when the parts manifest has no test part
or a person aborted).

**The board** (``board.py``) is a board's shared state: the seed (author ``seed``, mode
``seed``), each judged child (author ``builder-<agent>``; its build mode and parents; a
fresh build's strategy; the build's rationale), a refusal note for each refused build,
and the notes, strategies and reviews the other stages write (authors
``researcher-<agent>``, ``strategist-<agent>``, ``reviewer-<agent>``). It never holds a
score: a stage's view is given each board candidate's train score from the run
(``Candidate.score``) and train feedback from ``Run.item_records``, never a val one. So a
rejected child is kept too: the run must hold every candidate a board names, through a
resume, and the journal holds a candidate only once it is kept (a resumed run counts an
evaluation only of a candidate it holds, so this also keeps its evaluation budget right).

Every model call and every decision goes to ``team_trace.jsonl`` (``TraceRecorder``): the
start (knobs, options), the seed's scores, the frame and assess calls' outcomes, each
task's outcome with its ``stage``, its ``task`` number, the board entries it ``landed``
(and, with several agents, its ``agent``; on the islands layout, its ``island``):
``research`` with its notes, ``strategize`` with its strategy, ``review`` with its review
and candidate, a build's ``judged`` with the child's train and val scores, the
incumbent's and the verdict, or ``refused`` with its reasons and its refusal note, or a
stage's ``_failed`` / ``_unreadable`` / ``build_unchanged`` with its error; a build's
decision also names its mode, parents and strategy, the knobs it changed (``changed``:
each knob's file, the sha256 and size of its new value), the files the session wrote that
were ignored, and its reply, clipped. Then the stop and its reason, then the final
evaluation's own decisions. The strategy state -- the gate, each island, the tasks in
flight, the task counter -- is journaled (``Run.save_strategy_state``) after the seed and
after every task applied. A run resumed after its search ended only finishes the final
evaluation. The report counts each stage's tasks applied (``stage_tasks``) and each
outcome (``count_<outcome>``), the bandit's windows (``build_modes``) and, per island on
the islands layout (``islands``), its board, windows, tasks and shares.

Options: ``knobs`` names the knobs the team may edit (comma-separated; default every
open text or code knob); ``agents``, ``layout`` and ``islands`` the team (above);
``stages`` the policy, and ``shares`` a fixed policy's shares (``stage:share`` pairs,
``policy.parse_shares``). Each is checked before anything is spent, and recorded
(``config.json``, the trace's ``start`` and the report's ``options``).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Mapping, NoReturn

from refactory_dsh import seal
from refactory_dsh.budgets import BudgetExhausted
from refactory_dsh.optim import Candidate, Proposal
from refactory_dsh.optim.evidence import clip
from refactory_dsh.optim.random_optimizer import text_only
from refactory_dsh.outerloop import (
    BudgetStopped, EvalRequest, FinalEvaluation, OuterLoop, OuterLoopError, Run, ValidationGate,
)
from refactory_dsh.seal import SEALED_TOOLS
from refactory_dsh.strategy_trace import TraceRecorder, ask
from refactory_dsh.workspace import for_sealed_step, sealed_steps

from refactory_packages.team import bandit, build, island as islands_, policy, stages, workdir
from refactory_packages.team.bandit import Pick
from refactory_packages.team.board import Board
from refactory_packages.team.island import Island
from refactory_packages.team.policy import Shares, Task
from refactory_packages.team.problem import editable, item_traces
from refactory_packages.team.scheduler import MAX_AGENTS, Agents, Held, Ticket, free_agent

#: The version of the strategy state this code writes and reads: 6 holds each island's
#: fresh builds taken per strategy (#7); 5 (the islands and the tasks in flight, #7), 4
#: (the bandit's windows, #6), 3 (the stage tasks, #5), 2 (the board, #4) and 1 (before it)
#: are refused rather than resumed without them.
STATE_VERSION = 6
#: The trace file, in the run's directory.
TRACE = "team_trace.jsonl"
#: Builds in a row that make no candidate before the search ends.
IDLE_BUILDS = 3
#: Tasks in a row that fail before the search ends, failed: enough to hold a build.
FAILED_TASKS = policy.MOST_BETWEEN_BUILDS + 1
#: Replies a task asks for when one cannot be read.
READS = 2
#: What a failed task's outcome says after its stage: its call failed, its reply could not
#: be read, or (a build) its session changed no knob file.
FAILURES = ("failed", "unreadable", "unchanged")
#: The longest a build session runs (seconds). A session reads its task and rewrites a few
#: knob files; it runs neither the pipeline nor an evaluation, so half an hour is room for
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


class TeamLoop(OuterLoop):
    """The team outer-loop strategy (see the module docstring)."""

    name = "team"
    requires_model = True
    #: A build's proposal is a ``set_knob`` with the knob's whole new value.
    required_ops = ("set_knob",)
    text_only = ("the team writes new values for the mode's open text and code knobs with "
                 "set_knob; it never changes the graph")
    #: The options (see the module docstring).
    accepted_options = ("agents", "islands", "knobs", "layout", "shares", "stages")

    def configure(self, *, model: Any = None, model_name: str = "", provider: str = "auto",
                  **options: Any) -> None:
        super().configure(model=model, model_name=model_name, provider=provider, **options)
        self._fresh(0, Shape())
        self._trace: TraceRecorder | None = None
        self._agents: Agents | None = None

    def _fresh(self, seed: int, shape: Shape) -> None:
        """The state before the seed is scored, every rollout seeded by ``seed``, for the
        team ``shape`` describes."""
        self.base_seed = int(seed)
        self.shape = shape
        self.gate = ValidationGate(seed=self.base_seed)
        self.final = FinalEvaluation(label="team")
        self.knobs: list[str] = []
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
        #: A child's train and val rollouts (what the seed's took), for the budget's room.
        self.rollout_cost = 0
        self.started = False
        self.opened = False
        self.searched = False
        #: The search's end, decided while tasks were in flight: why it stopped.
        self.ending = ""
        self.stopped_by = ""
        self.stats: dict[str, int] = {}
        self._run_error = ""

    @staticmethod
    def _shares(shape: Shape) -> Shares | None:
        """A board's shares for ``shape``'s policy: none under the rules; fixed ones; or the
        default shares an adaptive policy starts from until the assess call rates them."""
        if shape.policy == "fixed":
            return Shares("fixed", base=dict(shape.shares or policy.DEFAULT_SHARES))
        if shape.policy == "adaptive":
            return Shares("adaptive", base=dict(policy.DEFAULT_SHARES))
        return None

    # ── the search ────────────────────────────────────────────────────────

    def strategy(self, run: Run) -> None:
        if not self.started:
            knobs, shape = self._check(run)
            self._fresh(run.run_seed(), shape)
            self.knobs = knobs
        self._trace = TraceRecorder(run.root / TRACE)
        # Every model call counts as a proposal round in the run report, so a run whose
        # model never answered says so (``Loop._proposer_health``).
        self._trace.listener = run.record_proposal_round
        self.final.record = self._trace.record_decision
        if self.searched:
            # Resumed after the search: it stays ended, for the reason it ended on.
            run.stop(self.stopped_by)
        else:
            try:
                if not self.started:
                    self._start(run)
                if not self.opened:
                    self._open(run)
                self._search(run)
            except (BudgetStopped, BudgetExhausted) as exc:
                # A time or token budget stopped an evaluation or a model call; a search
                # already ending keeps the reason it ended on.
                if not run.stopped:
                    run.stop(getattr(exc, "reason", "") or str(exc))
            self.searched = True
            self.ending = ""
            self.stopped_by = str(run.stopped or "")
            self._decide("stop", reason=self.stopped_by, tasks=self.task)
            self._save(run)
        self._final_evaluation(run)

    def _check(self, run: Run) -> tuple[list[str], Shape]:
        """Refuse, before anything is spent, a run this loop cannot search: no model, no
        val part, no knob the team may edit (or a ``knobs`` option that names one it may
        not), a team option it cannot take, or no sealed build session on this machine and
        route. The knobs a build may write, and the team."""
        if self.model is None:
            raise OuterLoopError("team: the team's stages ask a model, and the run has none")
        if not run.has_part("val"):
            raise ValueError(f"team: the validation gate needs val items, but "
                             f"{run.empty_part_reason('val')}; give the run a parts manifest "
                             "with a val part")
        state = run.seed().state
        try:
            shape = team_shape(self.options)
            knobs = editable(state, self.options.get("knobs"))
            if not knobs:
                raise ValueError("a build writes an open text or code knob, and the mode "
                                 "declares none")
            workdir.file_names(state, knobs)
        except ValueError as exc:
            raise ValueError(f"team: {exc}") from exc
        ok, why = sealed_steps(self._routed("build"))
        if not ok:
            raise ValueError("team: a build is an agent session whose shell is sealed to its "
                             "own folder (it reads and writes that folder only, with no "
                             "network), so it never reads the run's records; this run cannot "
                             f"seal one: {why}")
        return knobs, shape

    def _start(self, run: Run) -> None:
        """Roll the seed out on train and val; it is the gate's first current and best, and
        each board's first candidate."""
        seed = run.seed()
        self._decide("start", seed=self.base_seed, knobs=list(self.knobs),
                     options=dict(self.options))
        before = run.rollouts_spent()
        self._roll_out(run, seed)
        self.rollout_cost = run.rollouts_spent() - before
        score = self.gate.start(run, seed)
        for each in self.islands:
            each.board.add_candidate(seed.id, author="seed", mode="seed")
        self._decide("seed", candidate=seed.id, train=seed.score, val=score)
        self.started = True
        self._save(run)

    def _open(self, run: Run) -> None:
        """The calls before the first task: frame on the islands layout, assess with the
        adaptive policy (see the module docstring)."""
        seed = run.seed()
        records = run.item_records(seed)
        made = False
        if self.shape.layout == "islands":
            count = len(self.islands)
            framings = self._opener("frame", stages.frame_request(seed.state, self.knobs,
                                                                  records, count),
                                    lambda raw: stages.read_frame(raw, count))
            if framings is not None:
                for each, framing in zip(self.islands, framings):
                    each.framing = framing
                self._decide("frame", framings=framings)
            made = True
        if self.shape.policy == "adaptive":
            answer = self._opener("assess", stages.assess_request(seed.state, self.knobs,
                                                                  records), stages.read_assess)
            base = policy.shares_from_ratings(answer["ratings"] if answer else {})
            for each in self.islands:
                each.shares = Shares("adaptive", base=dict(base))
            if answer is not None:
                self._decide("assess", ratings=answer["ratings"], shares=base,
                             rationale=answer["rationale"])
            made = True
        self.opened = True
        if made:
            self._save(run)

    def _opener(self, call: str, request: str, reader: Callable[[str], Any]) -> Any:
        """A call before the first task, on the coordinator, and its reply as ``reader``
        reads it, asked for again as a task's is; ``None`` when it failed, recorded as
        ``<call>_failed`` or ``<call>_unreadable``."""
        client = text_only(self._routed(call))
        errors: list[str] = []
        for read in range(READS):
            raw = ask(client, self._trace, call, request, system=stages.SYSTEM,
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

    def _search(self, run: Run) -> None:
        """The tasks, on the agents, until the search ends (see the module docstring)."""
        if self.ending:
            # Resumed while the tasks in flight at its end were being finished.
            run.stop(self.ending)
        with Agents(self.shape.agents) as agents:
            self._agents = agents
            try:
                for ticket in sorted(self.inflight, key=lambda t: t.task):
                    self._launch(run, ticket)
                while True:
                    if not self.ending:
                        self._end(run)
                    while (not self.ending and len(self.inflight) < self.shape.agents
                           and self._room(run)):
                        self._schedule(run)
                    if not self.inflight:
                        if not self.ending:
                            run.stop(_spent(run))
                        return
                    self._apply_next(run)
                    self._save(run)
            except (BudgetStopped, BudgetExhausted):
                self._cut()
                raise
            finally:
                self._agents = None

    def _end(self, run: Run) -> None:
        """End the search when a person asked, or tasks or builds in a row failed or made
        nothing (``ending``)."""
        ctrl = run.check_control()
        if ctrl in ("stop", "abort"):
            from refactory_dsh.control import PERSON_ABORT, PERSON_STOP

            self._stop(run, PERSON_ABORT if ctrl == "abort" else PERSON_STOP)
        elif self.failed >= FAILED_TASKS:
            self._fail(run, f"the model failed {self.failed} tasks in a row: "
                            f"{self.last_failure}")
        elif self.idle >= IDLE_BUILDS:
            if self.failed_builds >= IDLE_BUILDS:
                self._fail(run, f"the model failed {self.failed_builds} builds in a row: "
                                f"{self.last_failure}")
            else:
                self._stop(run, f"no new candidate in {self.idle} builds in a row")

    def _stop(self, run: Run, reason: str) -> None:
        run.stop(reason)
        self.ending = str(run.stopped or reason)

    def _fail(self, run: Run, error: str) -> None:
        """End the search as failed: the run is not scored on test."""
        self._run_error = error
        run.log(f"team: {error}")
        self._stop(run, error)

    def _room(self, run: Run) -> bool:
        """Whether the budget has room for one more build beside every build in flight:
        an evaluation each and, under a rollout budget, a child's rollouts each."""
        builds = sum(1 for ticket in self.inflight if ticket.stage == "build")
        if run.budget_left() <= builds:
            return False
        left = run.rollouts_left()
        return left is None or not self.rollout_cost or left > builds * self.rollout_cost

    def _schedule(self, run: Run) -> None:
        """Choose the next task for the lowest free agent, on its island; number it, count
        it (a fresh build, as one of its strategy's builds) and start it. Only here: a
        task in flight made again on a resume was counted when it was chosen."""
        agent = free_agent(self.shape.agents, self.inflight)
        island = self.islands[islands_.island_of(agent, len(self.islands))]
        task = self._next_task(island)
        self.task += 1
        ticket = self._ticket(island, agent, task)
        island.count(ticket.stage, ticket.strategy)
        self.inflight.append(ticket)
        self._launch(run, ticket)

    def _next_task(self, island: Island) -> Task:
        """The policy's next task on ``island``, with its counts (tasks in flight among
        them) and its tasks in flight. The elites a review may take are chosen here, by
        val mean (the gate's cache, on the selection side), and named to the policy by
        id."""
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
        return [entry.id for entry in island.board.elites(self.gate.cache, self.elite_k)]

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
        """The candidate research and strategize show: the gate's current on a flat team;
        an island's best by val (the gate's cache) on the islands layout."""
        if self.shape.layout == "flat":
            return str(self.gate.current_id)
        best = island.board.best(self.gate.cache) or island.board.seed()
        if best is None:
            raise OuterLoopError("team: the board holds no seed")
        return best.id

    def _best(self, island: Island) -> float:
        """The best val score on ``island``'s board before a build: the bar its reward and
        its shares measure it by."""
        if self.shape.layout == "flat":
            return self.gate.best_score
        best = island.board.best(self.gate.cache)
        return float(self.gate.cache[best.id]) if best is not None else 0.0

    def _pick(self, island: Island, task: Task) -> Pick:
        """The bandit's build for ``task`` on ``island``: on the elites by val mean (the
        gate's cache, on the selection side), with the open strategy the policy named for a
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

    def _launch(self, run: Run, ticket: Ticket) -> None:
        """Make ``ticket``'s work from the run and the board it was chosen on, and start it
        on an agent."""
        island = self.islands[ticket.island]
        work = self._work(run, island, island.board.until(ticket.mark), ticket,
                          self._agents.cancel)
        self._agents.start(ticket.task, work)

    def _work(self, run: Run, island: Island, seen: Board, ticket: Ticket, cancel: Any
              ) -> Callable[[Held], Any]:
        """``ticket``'s work: its request (and a build's folder), made now from the run,
        ``seen`` -- the board when the task was chosen -- and the counts its ticket holds
        from then, and its calls, to make on an agent, every client bound to ``cancel``."""
        framing = island.framing
        if ticket.stage in ("research", "strategize"):
            parent = self._held(run, ticket.current or "")
            if ticket.stage == "research":
                request = stages.research_request(parent.state, self.knobs,
                                                  run.item_records(parent),
                                                  seen.research_view(), framing=framing)
                return partial(self._ask_work, ticket, request, stages.read_research, cancel)
            taken = ticket.strategy_builds
            view = seen.strategize_view(self._train_scores(run, seen), taken=taken,
                                        tried=policy.tried(taken))
            request = stages.strategize_request(parent.state, self.knobs, view, framing=framing)
            return partial(self._ask_work, ticket, request, stages.read_strategy, cancel)
        if ticket.stage == "review":
            target = run.candidate(ticket.target or "")
            if target is None:
                raise OuterLoopError(f"team: the board names candidate {ticket.target!r} to "
                                     "review, which the run does not hold")
            view = seen.review_view(target.id, self._train_scores(run, seen), feedback={
                target.id: stages.feedback(run.item_records(target))})
            request = stages.review_request(target.state, self.knobs, view, framing=framing)
            return partial(self._ask_work, ticket, request, stages.read_review, cancel)
        parents = [self._held(run, cid) for cid in ticket.parents]
        first = parents[0]
        train = self._train_scores(run, seen)
        top = seen.best(train)
        files = workdir.file_names(first.state, self.knobs)
        request = build.request(
            ticket.mode or "", first.state, files,
            [build.Parent(p.id, p.score, run.item_records(p)) for p in parents],
            seen.build_view(train, parent=first.id, strategy=ticket.strategy),
            best=train.get(top.id) if top is not None else None, strategy=ticket.strategy,
            framing=framing)
        notes = {workdir.TASK_FILE: request,
                 workdir.ITEMS_FILE: item_traces(run.item_records(first))}
        other = parents[1].state if ticket.mode == "crossover" else None
        return partial(self._build_work, ticket, request, first.state, notes, other, cancel)

    def _ask_work(self, ticket: Ticket, request: str, reader: Callable[[str], Any],
                  cancel: Any, held: Held) -> Any:
        """A research, strategize or review task's call (on an agent), on its stage's route,
        and its reply as ``reader`` reads it: asked for again when it cannot be read,
        ``READS`` times in all; ``_Failed`` when the call failed every attempt or the reply
        is still unreadable."""
        client = self._client(ticket.stage, cancel)
        errors: list[str] = []
        for read in range(READS):
            raw = ask(client, held, ticket.stage, request, system=stages.SYSTEM,
                      call_key=(ticket.stage, ticket.task, read, 0))
            if raw is None:
                return _Failed("failed", held.failures[-1])
            try:
                return reader(raw)
            except ValueError as exc:
                errors.append(str(exc))
        return _Failed("unreadable", errors[-1], {"errors": errors})

    def _build_work(self, ticket: Ticket, request: str, state: Mapping[str, Any],
                    notes: Mapping[str, str], other: Mapping[str, Any] | None, cancel: Any,
                    held: Held) -> Any:
        """A build's folder and session (on an agent), sealed to the folder (see the module
        docstring), and the folder read back: ``_Built``, or ``_Failed`` when the folder
        could not be made or read, or the session could not run or failed."""
        try:
            with workdir.opened(state, self.knobs, notes=notes, other=other) as folder:
                try:
                    client = self._session_client(cancel)
                    runner = seal.runner_command(folder.path)
                except (ValueError, seal.SealError) as exc:
                    return _Failed("failed", f"{type(exc).__name__}: {exc}")
                reply = ask(client, held, "build", request, system=build.SYSTEM,
                            call_key=("build", ticket.task, 0, 0), attempts=1,
                            session={"cwd": folder.path, "confine": True,
                                     "seal": {"tools": list(SEALED_TOOLS),
                                              "runner": list(runner)}})
                if reply is None:
                    return _Failed("failed", held.failures[-1])
                back = workdir.read_back(folder)
        except (OSError, UnicodeError) as exc:
            return _Failed("failed", f"the build's folder: {type(exc).__name__}: {exc}")
        return _Built(reply, back)

    # ── taking a task back, in task order ────────────────────────────────

    def _apply_next(self, run: Run) -> None:
        """Take back the lowest task in flight, write its calls, and apply it."""
        ticket = min(self.inflight, key=lambda t: t.task)
        done = self._agents.take(ticket.task)
        self._trace.set_epoch(ticket.task)
        done.held.replay(self._trace)
        if done.error is not None:
            raise done.error
        island = self.islands[ticket.island]
        try:
            outcome = self._apply(run, island, ticket, done.value)
        except _Refused as exc:
            # The harness refused the build's rollouts (a rollout budget too small for
            # them): the search ends on it, and the build is not counted.
            self.inflight.remove(ticket)
            island.uncount(ticket.stage, ticket.strategy)
            self._decide("evaluation_refused", reason=str(exc))
            if not self.ending:
                self._stop(run, str(exc))
            return
        self.inflight.remove(ticket)
        self._tally(ticket, outcome)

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
            self.islands[ticket.island].uncount(ticket.stage, ticket.strategy)
        self.inflight = []

    def _apply(self, run: Run, island: Island, ticket: Ticket, value: Any) -> str:
        """Apply ``ticket``'s work; what came of it (its outcome)."""
        stage: dict[str, Callable[[Run, Island, Ticket, Any], str]] = {
            "research": self._research, "strategize": self._strategize,
            "review": self._review, "build": self._build}
        try:
            return stage[ticket.stage](run, island, ticket, value)
        except _TaskFailed as exc:
            return exc.outcome

    def _tally(self, ticket: Ticket, outcome: str) -> None:
        """Count ``ticket``'s outcome: the search's ends."""
        self.stats[outcome] = self.stats.get(outcome, 0) + 1
        failed = outcome in {f"{ticket.stage}_{kind}" for kind in FAILURES}
        self.failed = self.failed + 1 if failed else 0
        if ticket.stage == "build":
            self.idle = 0 if outcome in ("accepted", "rejected") else self.idle + 1
            self.failed_builds = self.failed_builds + 1 if failed else 0

    # ── the stages, applied ───────────────────────────────────────────────

    def _research(self, run: Run, island: Island, ticket: Ticket, value: Any) -> str:
        """Notes for the builders, from the current candidate's knobs and train results."""
        notes = self._answer(ticket, value, {"parent": ticket.current})
        landed = [island.board.add_note(kind="research", author=_author(ticket), **note).id
                  for note in notes]
        self._decide_task("research", ticket, landed, parent=ticket.current)
        return "researched"

    def _strategize(self, run: Run, island: Island, ticket: Ticket, value: Any) -> str:
        """One new strategy, from the current candidate's knobs and the board."""
        answer = self._answer(ticket, value, {"parent": ticket.current})
        strategy = island.board.add_strategy(title=answer["title"], approach=answer["approach"],
                                            rationale=answer["rationale"],
                                            author=_author(ticket))
        self._decide_task("strategize", ticket, [strategy.id], title=strategy.title,
                          differs_from=answer["differs_from"])
        return "strategized"

    def _review(self, run: Run, island: Island, ticket: Ticket, value: Any) -> str:
        """A review of the elite the policy chose, from its knobs and train evidence."""
        answer = self._answer(ticket, value, {"candidate": ticket.target})
        review = island.board.add_review(candidate=ticket.target or "", author=_author(ticket),
                                        **answer)
        self._decide_task("review", ticket, [review.id], candidate=ticket.target)
        return "reviewed"

    def _build(self, run: Run, island: Island, ticket: Ticket, value: Any) -> str:
        """One build: the read-back, the attempt, the evaluation and the gate's decision.
        Its outcome, whatever it is, goes into its mode's window (a build that made no
        child as 0) and its board's shares."""
        context: dict[str, Any] = {"mode": ticket.mode, "parents": list(ticket.parents),
                                   "strategy": ticket.strategy}
        try:
            outcome, score = self._build_from(run, island, ticket, value, context)
        except _TaskFailed:
            self._record_build(island, ticket, None, made=0)
            raise
        self._record_build(island, ticket, score, made=1)
        return outcome

    def _build_from(self, run: Run, island: Island, ticket: Ticket, value: Any,
                    context: dict[str, Any]) -> tuple[str, float | None]:
        """The build's session's outcome, applied; its outcome, and the child's val score
        when it made one."""
        if isinstance(value, _Failed):
            self._task_failed(ticket, value.kind, value.error, context)
        reply, back = value.reply, value.back
        first = self._held(run, ticket.parents[0])
        files = workdir.file_names(first.state, self.knobs)
        rationale = clip(reply, RATIONALE_CHARS)
        context.update(changed=[{"knob": knob, "file": files[knob], "bytes": len(data),
                                 "sha256": hashlib.sha256(data).hexdigest()}
                                for knob, value in back.changed.items()
                                for data in (value.encode("utf-8"),)],
                       ignored=back.ignored, reply=clip(reply, REPLY_CHARS))
        if back.refusals:
            return self._refused(island, ticket, back.refusals, back.changed, rationale,
                                 context), None
        if not back.changed:
            self._task_failed(ticket, "unchanged", "the session changed none of the knob "
                              "files, so the build made nothing", context)
        proposal = Proposal(edits=tuple({"op": "set_knob", "name": knob, "value": value}
                                        for knob, value in back.changed.items()),
                            parent=first.id, rationale=rationale)
        outcome = run.attempt(proposal, first)
        if isinstance(outcome, list):
            return self._refused(island, ticket, outcome, back.changed, rationale, context), None
        child = outcome
        try:
            self._roll_out(run, child)
        except BudgetStopped:
            raise
        except OuterLoopError as exc:
            raise _Refused(str(exc)) from exc
        verdict = self.gate.judge(run, child)
        # Kept accepted or not: the board names it, and its train score is the run's.
        run.keep(child)
        island.board.add_candidate(child.id, author=_author(ticket), mode=ticket.mode or "",
                                  parents=ticket.parents, strategy=ticket.strategy,
                                  rationale=rationale)
        self._decide_task("judged", ticket, [child.id], **context, child=child.id,
                          train=child.score, val=verdict.score, incumbent=verdict.incumbent,
                          accepted=verdict.accepted, best=verdict.best)
        return ("accepted" if verdict.accepted else "rejected"), verdict.score

    def _record_build(self, island: Island, ticket: Ticket, score: float | None, *,
                      made: int) -> None:
        """A build's reward into its mode's window, and (a fixed or adaptive policy) its
        outcome into its board's shares: whether it raised the board's best before it, and
        whether the candidate it ``made`` was valid (judged)."""
        bar = float(ticket.best or 0.0)
        first = None if ticket.mode == "fresh" else self.gate.cache.get(ticket.parents[0])
        island.bandit.record(ticket.mode or "", 0.0 if score is None
                            else bandit.reward(score, best=bar, parent=first))
        if island.shares is not None:
            island.shares.record_build(score is not None and score > bar + bandit.MARGIN,
                                      made, int(score is not None))

    def _refused(self, island: Island, ticket: Ticket, reasons: list[str],
                 changed: dict[str, str], rationale: str, context: dict[str, Any]) -> str:
        """A build the validator refused: a refusal note on the board, for later builds,
        and its decision with the reasons."""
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

    def _held(self, run: Run, candidate_id: str) -> Candidate:
        held = run.candidate(candidate_id)
        if held is None:
            raise OuterLoopError(f"team: the board names candidate {candidate_id} to build from, "
                                 "which the run does not hold")
        return held

    def _client(self, stage: str, cancel: Any = None) -> Any:
        """``stage``'s routed client, text only (``text_only``): the call has no tools."""
        return text_only(_cancellable(self._routed(stage), cancel))

    def _routed(self, stage: str) -> Any:
        """The run's model on ``stage``'s route (``NODES``; a client that routes no node,
        a test's, as it is)."""
        route = getattr(self.model, "for_node", None)
        return route(NODES[stage], role=ROLE) if callable(route) else self.model

    def _session_client(self, cancel: Any = None) -> Any:
        """The build's routed client on the sealed route (``for_sealed_step``; a client
        without routes, a test's, as it is), its session bounded by ``BUILD_WALL_S``, with
        the route's own tools (``with_tool_policy("")``): a strategy's client may make its
        calls without tools, and a build needs its shell, which the seal confines."""
        routed = self._routed("build")
        tools = getattr(routed, "with_tool_policy", None)
        routed = tools("") if callable(tools) else routed
        client = for_sealed_step(routed, NODES["build"], True, SEALED_TOOLS)
        wall = getattr(client, "with_wall", None)
        return _cancellable(wall(BUILD_WALL_S) if callable(wall) else client, cancel)

    def _task_failed(self, ticket: Ticket, kind: str, error: str, context: dict[str, Any]
                     ) -> NoReturn:
        step = f"{ticket.stage}_{kind}"
        self.last_failure = f"{step}: {error}"
        self._decide_task(step, ticket, [], error=error, **context)
        raise _TaskFailed(step)

    def _train_scores(self, run: Run, board: Board) -> dict[str, float | None]:
        """Each of ``board``'s candidates' train score, from the run: the board holds no
        score, and what it shows a model is train only (never ``gate.cache``, which is
        val)."""
        scores: dict[str, float | None] = {}
        for entry in board.candidates:
            held = run.candidate(entry.id)
            if held is None:
                raise OuterLoopError(f"team: the board names candidate {entry.id}, which the "
                                     "run does not hold")
            scores[entry.id] = held.score
        return scores

    def _roll_out(self, run: Run, candidate: Candidate) -> None:
        """The candidate on train and val in one batch; its val score cached for the gate."""
        run.evaluate_many([EvalRequest(candidate=candidate, part="train", seed=self.base_seed),
                           EvalRequest(candidate=candidate, part="val", seed=self.base_seed)])
        self.gate.cache[candidate.id] = ValidationGate.val_score(run, candidate)

    # ── after the search ──────────────────────────────────────────────────

    def _final_evaluation(self, run: Run) -> None:
        """The seed, the best and the final candidate on test (``FinalEvaluation``), unless
        the run cannot or should not be scored there."""
        if self.final.result.get("status") in ("done", "skipped"):
            return
        save = lambda: self._save(run)  # noqa: E731
        reason = self._final_eval_skip(run)
        if reason:
            self.final.skip(run, reason, save)
            return
        self.final.run(run, self.gate, seed=self.base_seed, save=save)

    def _final_eval_skip(self, run: Run) -> str:
        """Why the test evaluation does not run; empty when it does."""
        from refactory_dsh.control import PERSON_ABORT

        if not run.has_part("test"):
            return run.empty_part_reason("test")
        if self._run_error:
            return f"the search failed: {self._run_error}"
        if self.gate.best_id is None:
            return "the search holds no val-scored candidate"
        if run.stopped == PERSON_ABORT:
            return "a person asked to stop without test evaluation"
        return ""

    def report(self, run: Run) -> dict[str, Any]:
        """The search's figures -- its tasks, each stage's applied (``stage_tasks``) and each
        outcome's (``count_<outcome>``), the boards and the bandits' windows -- then the test
        evaluation's: ``test_eval`` (``done``, ``skipped``, ``incomplete``, ``not_run``)
        with ``test_eval_reason``, and the ``baseline_test``, ``best_test``, ``final_test``
        scores and their deltas."""
        result = self.final.result
        flat = self.shape.layout == "flat"
        totals: Counter[str] = Counter()
        for each in self.islands:
            totals.update(each.board.snapshot())
        report: dict[str, Any] = {
            "tasks": self.task,
            "stage_tasks": {stage: sum(each.stage_tasks.get(stage, 0) for each in self.islands)
                            for stage in policy.STAGES},
            "knobs": list(self.knobs),
            "options": dict(self.options),
            "seed": self.base_seed,
            "stopped_by": self.stopped_by or None,
            "best_val": self.gate.best_score if self.gate.best_id else None,
            "current_val": self.gate.current_score if self.gate.current_id else None,
            "test_eval": result.get("status") or "not_run",
            "board": (self.islands[0].board.snapshot() if flat
                      else {kind: totals[kind] for kind in self.islands[0].board.snapshot()}),
            **({"build_modes": self.islands[0].bandit.snapshot()} if flat else {}),
            **{f"count_{k}": v for k, v in sorted(self.stats.items())},
        }
        if flat and self.islands[0].shares is not None:
            report["stage_shares"] = self.islands[0].shares.snapshot()
        if not flat:
            report["islands"] = [
                each.report([a for a in range(1, self.shape.agents + 1)
                             if islands_.island_of(a, len(self.islands)) == each.index])
                for each in self.islands]
        if result.get("reason"):
            report["test_eval_reason"] = result["reason"]
        for key in ("final_selection", "baseline_test", "best_test", "final_test",
                    "best_test_delta", "final_test_delta"):
            if key in result:
                report[key] = result[key]
        return report

    def best_candidate(self, population: "list[Candidate]") -> "Candidate | None":
        """The best on val, by id; an error when the population does not hold it."""
        return self.gate.best_in(population)

    def run_error(self) -> str | None:
        return self._run_error or None

    # ── state ─────────────────────────────────────────────────────────────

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

    def _save(self, run: Run) -> None:
        run.save_strategy_state()

    def strategy_state_dict(self) -> dict[str, Any]:
        return {
            "team_state_version": STATE_VERSION,
            "base_seed": self.base_seed,
            "knobs": list(self.knobs),
            "shape": self.shape.state_dict(),
            "task": self.task,
            "idle": self.idle,
            "failed": self.failed,
            "failed_builds": self.failed_builds,
            "last_failure": self.last_failure,
            "rollout_cost": self.rollout_cost,
            "started": self.started,
            "opened": self.opened,
            "searched": self.searched,
            "ending": self.ending,
            "stopped_by": self.stopped_by,
            "stats": dict(self.stats),
            "run_error": self._run_error,
            "islands": [each.state_dict() for each in self.islands],
            "inflight": [ticket.state_dict() for ticket in self.inflight],
            **self.gate.state_dict(),
            **self.final.state_dict(),
        }

    def load_strategy_state(self, data: dict[str, Any]) -> None:
        if not data:
            return
        version = data.get("team_state_version")
        if version != STATE_VERSION:
            before = {1: "before the board, akashgit/refactory#4",
                      2: "before the stage tasks, akashgit/refactory#5",
                      3: "before the build sessions, akashgit/refactory#6",
                      4: "before the scheduler, akashgit/refactory#7",
                      5: "before the strategies' builds taken, akashgit/refactory#7"}
            raise ValueError(f"team: cannot resume strategy state version {version!r}; this "
                             f"code reads {STATE_VERSION}" + (
                                 f" (version {version} was written {before[version]}: start "
                                 "a new run)" if version in before else ""))
        try:
            shape = _saved_shape(data.get("shape"))
            saved = data.get("islands")
            if not isinstance(saved, list) or len(saved) != shape.islands:
                raise ValueError(f"the strategy state holds {shape.islands} island(s), not "
                                 f"{saved!r}")
            boards = [Island.from_state_dict(index, each) for index, each in enumerate(saved)]
            tickets = _saved_tickets(data.get("inflight"), shape, boards)
        except ValueError as exc:
            raise ValueError(f"team: {exc}") from exc
        self._fresh(int(data.get("base_seed", 0)), shape)
        self.islands = boards
        self.inflight = tickets
        self.knobs = [str(k) for k in data.get("knobs") or ()]
        self.task = int(data.get("task", 0))
        self.idle = int(data.get("idle", 0))
        self.failed = int(data.get("failed", 0))
        self.failed_builds = int(data.get("failed_builds", 0))
        self.last_failure = str(data.get("last_failure") or "")
        self.rollout_cost = int(data.get("rollout_cost", 0))
        self.started = bool(data.get("started", False))
        self.opened = bool(data.get("opened", False))
        self.searched = bool(data.get("searched", False))
        self.ending = str(data.get("ending") or "")
        self.stopped_by = str(data.get("stopped_by") or "")
        self.stats = {str(k): int(v) for k, v in (data.get("stats") or {}).items()}
        self._run_error = str(data.get("run_error") or "")
        self.gate.load_state_dict(data)
        self.final.load_state_dict(data)


@dataclass(frozen=True)
class _Failed:
    """A task's work that failed: ``kind`` (``FAILURES``), the ``error`` and what else its
    decision says (``extra``)."""

    kind: str
    error: str
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _Built:
    """A build session's work: its ``reply`` and its folder read back (``back``)."""

    reply: str
    back: workdir.ReadBack


class _Refused(Exception):
    """The harness refused a build's rollouts: the search ends."""


class _TaskFailed(Exception):
    """A task's call failed, or its reply could not be read; recorded already."""

    def __init__(self, outcome: str) -> None:
        super().__init__(outcome)
        self.outcome = outcome


def team_shape(options: Mapping[str, Any]) -> Shape:
    """The team the options ask for (``agents``, ``layout``, ``islands``, ``stages``,
    ``shares``); a ``ValueError`` saying what is wrong with any of them."""
    agents = _whole(options.get("agents", 1), "agents", 1, MAX_AGENTS)
    layout = options.get("layout", "flat")
    if layout not in islands_.LAYOUTS:
        raise ValueError(f"the layout option is one of {', '.join(islands_.LAYOUTS)}, not "
                         f"{layout!r}")
    count = 1
    if layout == "islands":
        count = _whole(options.get("islands", islands_.DEFAULT_ISLANDS), "islands", 2, MAX_AGENTS)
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


def _whole(value: Any, name: str, least: int, most: int) -> int:
    """An option that is a whole number from ``least`` to ``most`` (a number, or its digits
    as the command line gives them); a ``ValueError`` otherwise."""
    number = value if isinstance(value, int) and not isinstance(value, bool) else (
        int(value) if isinstance(value, str) and value.strip().isdigit() else None)
    if number is None or not least <= number <= most:
        raise ValueError(f"the {name} option is a whole number from {least} to {most}, not "
                         f"{value!r}")
    return number


def _saved_shape(data: Any) -> Shape:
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


def _saved_tickets(data: Any, shape: Shape, boards: list[Island]) -> list[Ticket]:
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


def _author(ticket: Ticket) -> str:
    """Who writes ``ticket``'s board entries: ``<role>-<agent>``."""
    return f"{ROLES[ticket.stage]}-{ticket.agent}"


def _cancellable(client: Any, cancel: Any) -> Any:
    """``client`` bound to ``cancel`` (``with_cancellation``: a call in flight ends when it is
    set); a client that cannot be, a test's, as it is."""
    bind = getattr(client, "with_cancellation", None)
    return bind(cancel) if cancel is not None and callable(bind) else client


def _spent(run: Run) -> str:
    """The budget that ended the search: evaluations and rollouts named as the default loop
    names them."""
    if run.evaluations_left() <= 0:
        return "evaluations"
    left = run.rollouts_left()
    if left is not None and left <= 0:
        return "rollouts"
    return "time or token budget"
