"""The team engine: the team at work on its boards, its tasks chosen, made and applied.

Moved from ``loop.py`` (akashgit/refactory#13). ``Engine`` holds the team's work --
choosing each task, making it on an agent, taking it back in task order and applying
it, the stages applied -- and ``TeamLoop`` (``loop.py``), the team outer-loop strategy,
is the engine with the strategy around it: the options, the seed, the final evaluation,
the report and the strategy state.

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
from refactory_dsh.outerloop import BudgetStopped, EvalRequest, OuterLoopError, Run, ValidationGate
from refactory_dsh.seal import SEALED_TOOLS
from refactory_dsh.strategy_trace import ask
from refactory_dsh.workspace import for_sealed_step

from refactory_packages.team import bandit, build, island as islands_, policy, stages, workdir
from refactory_packages.team.bandit import Pick
from refactory_packages.team.board import Board
from refactory_packages.team.island import Island
from refactory_packages.team.policy import Shares, Task
from refactory_packages.team.problem import item_traces
from refactory_packages.team.scheduler import Agents, Held, Ticket, free_agent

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


class Engine:
    """The team at work (see the module docstring): mixed into ``TeamLoop``."""

    @staticmethod
    def _shares(shape: Shape) -> Shares | None:
        """A board's shares for ``shape``'s policy: none under the rules; fixed ones; or the
        default shares an adaptive policy starts from until the assess call rates them."""
        if shape.policy == "fixed":
            return Shares("fixed", base=dict(shape.shares or policy.DEFAULT_SHARES))
        if shape.policy == "adaptive":
            return Shares("adaptive", base=dict(policy.DEFAULT_SHARES))
        return None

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

    # ── the search ────────────────────────────────────────────────────────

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

    def _save(self, run: Run) -> None:
        run.save_strategy_state()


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
