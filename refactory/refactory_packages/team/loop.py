"""TeamLoop: the team strategy, a gated loop of stage tasks over the core blocks.

The loop the team method (akashgit/refactory#1) grows from. It works only through
``Run``'s public API and composes the core blocks. The seed is rolled out on train and
val first and is the board's first candidate; then each step is one **task** of one
stage, which the stage policy chooses (``policy.rules``: research once, keep two
strategies open, review about one elite per three builds, otherwise build):

- **Research** (``stages.py``) writes notes for the builders from the open knobs, the
  current candidate's train results and the notes already on the board.
- **Strategize** writes one strategy: an approach a builder can carry out in one build,
  meaningfully different from the strategies on the board.
- **Review** diagnoses one elite -- the best board candidates by val mean, one per
  lineage, chosen here and never shown to a model -- from its knobs and its train
  evidence: what limits it, what to keep, what to try next.
- **Build** is an agent session (``build.py``, akashgit/refactory#6). The build-mode
  bandit (``bandit.py``, the swarm's) chooses a **fresh** line (from the seed, following
  the open strategy the policy names), a **refinement** of an elite or a **crossover** of
  two, on the elites by val mean (selection side, never shown); its reward is the child's
  val score against the best before it and against its first parent's, and every build's
  outcome feeds its mode. The session works in a fresh folder outside the run
  (``workdir.py``) holding one file per knob the team may edit, with the first parent's
  value (and, for a crossover, the second parent's beside them), the task (the board's
  build view -- the notes, a fresh build's strategy, the parent's latest review, the
  refused builds, the candidates with their train scores -- and each parent's train
  results) and the first parent's train items in full. It rewrites the files of the
  knobs it changes and stops; its reply is the build's rationale. The files are read back
  byte-exact (``workdir.read_back``): each changed one is a ``set_knob`` with the knob's
  whole new value, several make one compound proposal (``Proposal.edits``, applied and
  judged as one candidate, and refused beyond the core's edit limit), and none is a
  failed build (``build_unchanged``). ``Run.attempt`` validates the proposal before
  anything is spent; a refused proposal, or a knob file that cannot be a value, goes on
  the board as a refusal note with its reasons, which later builds see. ``Run.
  evaluate_many`` rolls the child out on train (the next tasks' evidence) and val (the
  gate's score), with the run's seed; and ``ValidationGate`` accepts it only on a
  strictly higher val score than the current candidate's. Every judged child is kept
  (``Run.keep``), accepted or not, and added to the board with its mode, its parents (two
  for a crossover; ``Proposal.parent`` is the first, which is all the run's lineage
  holds until core lineage takes several, akashgit/refactory#8) and its strategy.

**Calls.** Every model call goes through ``strategy_trace.ask``, which makes up to three
attempts, with the call key ``(stage, task, read, 0)``: ``task`` counts every task of
every stage from 1, and ``read`` is 0, or 1 when a reply that could not be read is asked
for again (``READS``, as refactory-swarm asks twice for a reply it cannot parse). A call
that failed every attempt, or a reply still unreadable, is the task's failure: recorded
(``<stage>_failed``, ``<stage>_unreadable``), never raised. Each stage's calls go to the
run's model routed for the stage's node (``NODES``, role ``optimizer``:
``DshModelClient.for_node``), so a profile's ``node_routes`` choose the model and effort
of each stage, over the run's optimizer route. A research, strategize or review call is a
prompt in and JSON out, so its routed client is made text only
(``random_optimizer.text_only``: tool policy ``none``, and a reply that writes tool calls
instead of JSON is corrected once): on an agentic route it never gets tools in a working
directory beside the run's records.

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

**The end.** The search ends when the run's budget is spent (``Run.budget_left``:
evaluations, rollouts, time or tokens), a person stops it, ``IDLE_BUILDS`` builds in a
row make no candidate (a failed or unchanged build, or a refused proposal, spends no
evaluation), or ``FAILED_TASKS`` tasks in a row fail. Research, strategize and review
spend tokens only, so they neither count as nor break a run of idle builds, and the
policy gives them at most ``policy.MOST_BETWEEN_BUILDS`` tasks in a row: the team always
builds again. ``FAILED_TASKS`` is one more than that, so a run of failed tasks always
holds a failed build: a model whose builds work is never stopped for its other replies.
When the model failed every task of such a run, or every build of the idle run, the run
failed (``run_error``) and is not scored on test. Otherwise ``FinalEvaluation`` scores
the seed, the best and the final candidate on test with the run's seed (skipped, with
the reason, when the parts manifest has no test part or a person aborted).

**The board** (``board.py``) is the team's shared state: the seed (author ``seed``, mode
``seed``), each judged child (author ``builder-1`` until the scheduler brings agents, #7;
its build mode and parents; a fresh build's strategy; the build's rationale), a refusal
note for each refused build, and the notes, strategies and reviews the other stages write
(authors ``researcher-1``, ``strategist-1``, ``reviewer-1``). It never holds a score: a
stage's view is given each board candidate's train score from the run
(``Candidate.score``) and train feedback from ``Run.item_records``, never a val one. So a
rejected child is kept too: the run must hold every candidate the board names, through a
resume, and the journal holds a candidate only once it is kept (a resumed run counts an
evaluation only of a candidate it holds, so this also keeps its evaluation budget right).

Every model call and every decision goes to ``team_trace.jsonl`` (``TraceRecorder``): the
start (knobs, options), the seed's scores, each task's outcome with its ``stage``, its
``task`` number and the board entries it ``landed`` (``research`` with its notes,
``strategize`` with its strategy, ``review`` with its review and candidate, a build's
``judged`` with the child's train and val scores, the incumbent's and the verdict, or
``refused`` with its reasons and its refusal note, or a stage's ``_failed`` /
``_unreadable`` / ``build_unchanged`` with its error); a build's decision also names its
mode, parents and strategy, the knobs it changed (``changed``: each knob's file, the
sha256 and size of its new value), the files the session wrote that were ignored, and its
reply, clipped. Then the stop and its reason, then the final evaluation's own decisions.
The strategy state -- the gate, the board, the bandit's windows, the task counter and the
per-stage counts -- is journaled (``Run.save_strategy_state``) after the seed and after
every task, so a resumed run chooses the same next task and makes the same request with
the same call key (a build in the same mode, from the same parents); an unfinished task is
made again. A run resumed after its search ended only finishes the final evaluation. The
report counts each stage's tasks (``stage_tasks``) and each outcome (``count_<outcome>``),
and the bandit's windows (``build_modes``).

Options: ``knobs`` names the knobs the team may edit (comma-separated; default every
open text or code knob), checked against the mode before anything is spent
(``problem.editable``). ``agents``, ``layout`` and ``stages`` are accepted, so a run or a
profile can already name them, and recorded (``config.json``, the trace's ``start`` and
the report's ``options``), but they have no effect yet: there is one agent, no board
layout, and the stages are the rules policy's. The scheduler gives them their meaning
(#7).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, NoReturn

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

from refactory_packages.team import bandit, build, policy, stages, workdir
from refactory_packages.team.bandit import Bandit, Pick
from refactory_packages.team.board import Board
from refactory_packages.team.policy import Task
from refactory_packages.team.problem import editable, item_traces

#: The version of the strategy state this code writes and reads: 4 holds the bandit's
#: windows (#6); 3 (the stage tasks, #5), 2 (the board, #4) and 1 (before it) are refused
#: rather than resumed without them.
STATE_VERSION = 4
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
#: The model-route node of each stage's calls, and their role: a profile's ``node_routes``
#: route a stage by its node.
NODES = {"research": "team_research", "strategize": "team_strategize",
         "build": "team_build", "review": "team_review"}
ROLE = "optimizer"
#: The board's author of each stage's entries, until the scheduler brings agents (#7).
AUTHORS = {"research": "researcher-1", "strategize": "strategist-1",
           "build": "builder-1", "review": "reviewer-1"}
BUILDER = AUTHORS["build"]


class TeamLoop(OuterLoop):
    """The team outer-loop strategy (see the module docstring)."""

    name = "team"
    requires_model = True
    #: A build's proposal is a ``set_knob`` with the knob's whole new value.
    required_ops = ("set_knob",)
    text_only = ("the team writes new values for the mode's open text and code knobs with "
                 "set_knob; it never changes the graph")
    #: ``knobs`` names the knobs the team may edit; the others are accepted and recorded,
    #: with no effect yet (see the module docstring).
    accepted_options = ("agents", "knobs", "layout", "stages")

    def configure(self, *, model: Any = None, model_name: str = "", provider: str = "auto",
                  **options: Any) -> None:
        super().configure(model=model, model_name=model_name, provider=provider, **options)
        self._fresh(0)
        self._trace: TraceRecorder | None = None

    def _fresh(self, seed: int) -> None:
        """The state before the seed is scored, every rollout seeded by ``seed``."""
        self.base_seed = int(seed)
        self.gate = ValidationGate(seed=self.base_seed)
        self.board = Board()
        self.bandit = Bandit()
        self.final = FinalEvaluation(label="team")
        self.knobs: list[str] = []
        #: Tasks so far (the last task's number), and each stage's, in all and since the
        #: last build: the policy's counts.
        self.task = 0
        self.stage_tasks: dict[str, int] = {}
        self.since_build: dict[str, int] = {}
        #: Builds in a row with no candidate, tasks in a row that failed, and builds in a
        #: row that failed; the last failure, said.
        self.idle = 0
        self.failed = 0
        self.failed_builds = 0
        self.last_failure = ""
        self.started = False
        self.searched = False
        self.stopped_by = ""
        self.stats: dict[str, int] = {}
        self._run_error = ""

    # ── the search ────────────────────────────────────────────────────────

    def strategy(self, run: Run) -> None:
        if not self.started:
            knobs = self._check(run)
            self._fresh(run.run_seed())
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
                self._search(run)
            except (BudgetStopped, BudgetExhausted) as exc:
                # A time or token budget stopped an evaluation or a model call.
                run.stop(getattr(exc, "reason", "") or str(exc))
            self.searched = True
            self.stopped_by = str(run.stopped or "")
            self._decide("stop", reason=self.stopped_by, tasks=self.task)
            self._save(run)
        self._final_evaluation(run)

    def _check(self, run: Run) -> list[str]:
        """Refuse, before anything is spent, a run this loop cannot search: no model, no
        val part, no knob the team may edit (or a ``knobs`` option that names one it may
        not), or no sealed build session on this machine and route. The knobs a build may
        write."""
        if self.model is None:
            raise OuterLoopError("team: the team's stages ask a model, and the run has none")
        if not run.has_part("val"):
            raise ValueError(f"team: the validation gate needs val items, but "
                             f"{run.empty_part_reason('val')}; give the run a parts manifest "
                             "with a val part")
        state = run.seed().state
        try:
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
        return knobs

    def _start(self, run: Run) -> None:
        """Roll the seed out on train and val; it is the gate's first current and best."""
        seed = run.seed()
        self._decide("start", seed=self.base_seed, knobs=list(self.knobs),
                     options=dict(self.options))
        self._roll_out(run, seed)
        score = self.gate.start(run, seed)
        self.board.add_candidate(seed.id, author="seed", mode="seed")
        self._decide("seed", candidate=seed.id, train=seed.score, val=score)
        self.started = True
        self._save(run)

    def _search(self, run: Run) -> None:
        while True:
            ctrl = run.check_control()
            if ctrl in ("stop", "abort"):
                from refactory_dsh.control import PERSON_ABORT, PERSON_STOP

                run.stop(PERSON_ABORT if ctrl == "abort" else PERSON_STOP)
                return
            if self.failed >= FAILED_TASKS:
                self._fail(run, f"the model failed {self.failed} tasks in a row: "
                                f"{self.last_failure}")
                return
            if self.idle >= IDLE_BUILDS:
                if self.failed_builds >= IDLE_BUILDS:
                    self._fail(run, f"the model failed {self.failed_builds} builds in a row: "
                                    f"{self.last_failure}")
                else:
                    run.stop(f"no new candidate in {self.idle} builds in a row")
                return
            if run.budget_left() <= 0:
                run.stop(_spent(run))
                return
            task = self._next_task()
            self.task += 1
            self._trace.set_epoch(self.task)
            try:
                outcome = self._do(run, task)
            except _Refused as exc:
                # The harness refused the build's rollouts (a rollout budget too small
                # for them): the search ends on it.
                self._decide("evaluation_refused", reason=str(exc))
                run.stop(str(exc))
                return
            self._tally(task, outcome)
            self._save(run)

    def _fail(self, run: Run, error: str) -> None:
        """End the search as failed: the run is not scored on test."""
        self._run_error = error
        run.log(f"team: {error}")
        run.stop(error)

    def _next_task(self) -> Task:
        """The policy's next task. The elites a review may take are chosen here, by val
        mean (the gate's cache, on the selection side), and named to the policy by id."""
        elites = [entry.id for entry in self.board.elites(self.gate.cache, policy.ELITE_K)]
        return policy.rules(self.board, stage_tasks=self.stage_tasks,
                            since_build=self.since_build, elites=elites)

    def _do(self, run: Run, task: Task) -> str:
        """Make ``task``; what came of it (its outcome)."""
        parent = run.candidate(self.gate.current_id or "")
        if parent is None:
            raise OuterLoopError(f"team: the search does not hold the gate's current "
                                 f"candidate {self.gate.current_id!r}")
        stage: dict[str, Callable[[Run, Task, Candidate], str]] = {
            "research": self._research, "strategize": self._strategize,
            "review": self._review, "build": self._build}
        try:
            return stage[task.stage](run, task, parent)
        except _TaskFailed as exc:
            return exc.outcome

    def _tally(self, task: Task, outcome: str) -> None:
        """Count ``task`` and its outcome: the policy's counts and the search's ends."""
        self.stats[outcome] = self.stats.get(outcome, 0) + 1
        self.stage_tasks[task.stage] = self.stage_tasks.get(task.stage, 0) + 1
        failed = outcome in {f"{task.stage}_{kind}" for kind in FAILURES}
        self.failed = self.failed + 1 if failed else 0
        if task.stage == "build":
            self.since_build = {}
            self.idle = 0 if outcome in ("accepted", "rejected") else self.idle + 1
            self.failed_builds = self.failed_builds + 1 if failed else 0
        else:
            self.since_build[task.stage] = self.since_build.get(task.stage, 0) + 1

    # ── the stages ────────────────────────────────────────────────────────

    def _research(self, run: Run, task: Task, parent: Candidate) -> str:
        """Notes for the builders, from the current candidate's knobs and train results."""
        request = stages.research_request(parent.state, self.knobs, run.item_records(parent),
                                          self.board.research_view())
        notes = self._ask(task, request, stages.SYSTEM, stages.read_research, parent=parent.id)
        landed = [self.board.add_note(kind="research", author=AUTHORS["research"], **note).id
                  for note in notes]
        self._decide_task("research", task, landed, parent=parent.id)
        return "researched"

    def _strategize(self, run: Run, task: Task, parent: Candidate) -> str:
        """One new strategy, from the current candidate's knobs and the board."""
        request = stages.strategize_request(parent.state, self.knobs,
                                            self.board.strategize_view(self._train_scores(run)))
        answer = self._ask(task, request, stages.SYSTEM, stages.read_strategy,
                           parent=parent.id)
        strategy = self.board.add_strategy(title=answer["title"], approach=answer["approach"],
                                           rationale=answer["rationale"],
                                           author=AUTHORS["strategize"])
        self._decide_task("strategize", task, [strategy.id], title=strategy.title,
                          differs_from=answer["differs_from"])
        return "strategized"

    def _review(self, run: Run, task: Task, _parent: Candidate) -> str:
        """A review of the elite the policy chose, from its knobs and train evidence."""
        target = run.candidate(task.target or "")
        if target is None:
            raise OuterLoopError(f"team: the board names candidate {task.target!r} to review, "
                                 "which the run does not hold")
        view = self.board.review_view(target.id, self._train_scores(run), feedback={
            target.id: stages.feedback(run.item_records(target))})
        answer = self._ask(task, stages.review_request(target.state, self.knobs, view),
                           stages.SYSTEM, stages.read_review, candidate=target.id)
        review = self.board.add_review(candidate=target.id, author=AUTHORS["review"], **answer)
        self._decide_task("review", task, [review.id], candidate=target.id)
        return "reviewed"

    def _build(self, run: Run, task: Task, _current: Candidate) -> str:
        """One build: the bandit's mode and parents, the session, the read-back, the
        attempt, the evaluation and the gate's decision. Its outcome, whatever it is, goes
        into its mode's window (a build that made no child as 0)."""
        pick = self._pick(task)
        best = self.gate.best_score
        first = None if pick.mode == "fresh" else self.gate.cache.get(pick.parents[0])
        try:
            outcome, score = self._build_from(run, task, pick)
        except _TaskFailed:
            self.bandit.record(pick.mode, 0.0)
            raise
        self.bandit.record(pick.mode, 0.0 if score is None
                           else bandit.reward(score, best=best, parent=first))
        return outcome

    def _pick(self, task: Task) -> Pick:
        """The bandit's build for ``task``: on the elites by val mean (the gate's cache, on
        the selection side), with the open strategy the policy named for a fresh one, and
        draws made from the run's seed and the task's number."""
        elites = [entry.id for entry in self.board.elites(self.gate.cache, policy.ELITE_K)]
        seed = self.board.seed()
        if seed is None:
            raise OuterLoopError("team: the board holds no seed to build from")
        return self.bandit.choose(bandit.rng(self.base_seed, self.task), elites=elites,
                                  seed=seed.id, lineage=self.board.lineage,
                                  strategy=task.strategy)

    def _build_from(self, run: Run, task: Task, pick: Pick) -> tuple[str, float | None]:
        """``pick``'s build; its outcome, and the child's val score when it made one."""
        parents = [self._held(run, cid) for cid in pick.parents]
        first = parents[0]
        context: dict[str, Any] = {"mode": pick.mode, "parents": list(pick.parents),
                                   "strategy": pick.strategy}
        train = self._train_scores(run)
        top = self.board.best(train)
        files = workdir.file_names(first.state, self.knobs)
        request = build.request(
            pick.mode, first.state, files,
            [build.Parent(p.id, p.score, run.item_records(p)) for p in parents],
            self.board.build_view(train, parent=first.id, strategy=pick.strategy),
            best=train.get(top.id) if top is not None else None, strategy=pick.strategy)
        notes = {workdir.TASK_FILE: request,
                 workdir.ITEMS_FILE: item_traces(run.item_records(first))}
        try:
            with workdir.opened(first.state, self.knobs, notes=notes,
                                other=parents[1].state if pick.mode == "crossover" else None
                                ) as folder:
                reply = self._session(task, request, folder.path, context)
                back = workdir.read_back(folder)
        except (OSError, UnicodeError) as exc:
            self._task_failed(task, "failed", f"the build's folder: {type(exc).__name__}: {exc}",
                              context)
        rationale = clip(reply, RATIONALE_CHARS)
        context.update(changed=[{"knob": knob, "file": files[knob], "bytes": len(data),
                                 "sha256": hashlib.sha256(data).hexdigest()}
                                for knob, value in back.changed.items()
                                for data in (value.encode("utf-8"),)],
                       ignored=back.ignored, reply=clip(reply, REPLY_CHARS))
        if back.refusals:
            return self._refused(task, pick, back.refusals, back.changed, rationale, context), None
        if not back.changed:
            self._task_failed(task, "unchanged", "the session changed none of the knob files, "
                              "so the build made nothing", context)
        proposal = Proposal(edits=tuple({"op": "set_knob", "name": knob, "value": value}
                                        for knob, value in back.changed.items()),
                            parent=first.id, rationale=rationale)
        outcome = run.attempt(proposal, first)
        if isinstance(outcome, list):
            return self._refused(task, pick, outcome, back.changed, rationale, context), None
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
        self.board.add_candidate(child.id, author=BUILDER, mode=pick.mode, parents=pick.parents,
                                 strategy=pick.strategy, rationale=rationale)
        self._decide_task("judged", task, [child.id], **context, child=child.id,
                          train=child.score, val=verdict.score, incumbent=verdict.incumbent,
                          accepted=verdict.accepted, best=verdict.best)
        return ("accepted" if verdict.accepted else "rejected"), verdict.score

    def _session(self, task: Task, request: str, folder: Path, context: dict[str, Any]) -> str:
        """The build session in ``folder``, sealed to it (see the module docstring); its
        reply, or the task's failure (``_TaskFailed``) when it could not run or failed."""
        try:
            client = self._session_client()
            runner = seal.runner_command(folder)
        except (ValueError, seal.SealError) as exc:
            self._task_failed(task, "failed", f"{type(exc).__name__}: {exc}", context)
        reply = ask(client, self._trace, task.stage, request, system=build.SYSTEM,
                    call_key=(task.stage, self.task, 0, 0), attempts=1,
                    session={"cwd": folder, "confine": True,
                             "seal": {"tools": list(SEALED_TOOLS), "runner": list(runner)}})
        if reply is None:
            self._task_failed(task, "failed", self._trace.optimizer_failures[-1], context)
        return reply

    def _refused(self, task: Task, pick: Pick, reasons: list[str], changed: dict[str, str],
                 rationale: str, context: dict[str, Any]) -> str:
        """A build the validator refused: a refusal note on the board, for later builds,
        and its decision with the reasons."""
        body = (f"Changed {', '.join(changed) or 'no setting'}"
                + (f"; why: {rationale}" if rationale else "")
                + ". Refused: " + "; ".join(reasons))
        note = self.board.add_note(
            kind="refusal", author=BUILDER,
            title=f"{pick.mode} build from {', '.join(pick.parents)} (task {self.task})",
            body=clip(body, REFUSAL_CHARS))
        self._decide_task("refused", task, [note.id], **context, reasons=list(reasons))
        return "refused"

    def _held(self, run: Run, candidate_id: str) -> Candidate:
        held = run.candidate(candidate_id)
        if held is None:
            raise OuterLoopError(f"team: the board names candidate {candidate_id} to build from, "
                                 "which the run does not hold")
        return held

    def _ask(self, task: Task, request: str, system: str, reader: Callable[[str], Any],
             **context: Any) -> Any:
        """``task``'s call, on its stage's route, and its reply as ``reader`` reads it. A
        reply that cannot be read is asked for again, ``READS`` times in all; a call that
        failed every attempt, or a reply still unreadable, is recorded as the task's
        failure (``_TaskFailed``), with ``context``."""
        client = self._client(task.stage)
        errors: list[str] = []
        for read in range(READS):
            raw = ask(client, self._trace, task.stage, request, system=system,
                      call_key=(task.stage, self.task, read, 0))
            if raw is None:
                self._task_failed(task, "failed", self._trace.optimizer_failures[-1], context)
            try:
                return reader(raw)
            except ValueError as exc:
                errors.append(str(exc))
        self._task_failed(task, "unreadable", errors[-1], {**context, "errors": errors})

    def _client(self, stage: str) -> Any:
        """``stage``'s routed client, text only (``text_only``): the call has no tools."""
        return text_only(self._routed(stage))

    def _routed(self, stage: str) -> Any:
        """The run's model on ``stage``'s route (``NODES``; a client that routes no node,
        a test's, as it is)."""
        route = getattr(self.model, "for_node", None)
        return route(NODES[stage], role=ROLE) if callable(route) else self.model

    def _session_client(self) -> Any:
        """The build's routed client on the sealed route (``for_sealed_step``; a client
        without routes, a test's, as it is), its session bounded by ``BUILD_WALL_S``, with
        the route's own tools (``with_tool_policy("")``): a strategy's client may make its
        calls without tools, and a build needs its shell, which the seal confines."""
        routed = self._routed("build")
        tools = getattr(routed, "with_tool_policy", None)
        routed = tools("") if callable(tools) else routed
        client = for_sealed_step(routed, NODES["build"], True, SEALED_TOOLS)
        wall = getattr(client, "with_wall", None)
        return wall(BUILD_WALL_S) if callable(wall) else client

    def _task_failed(self, task: Task, kind: str, error: str, context: dict[str, Any]
                     ) -> NoReturn:
        step = f"{task.stage}_{kind}"
        self.last_failure = f"{step}: {error}"
        self._decide_task(step, task, [], error=error, **context)
        raise _TaskFailed(step)

    def _train_scores(self, run: Run) -> dict[str, float | None]:
        """Each board candidate's train score, from the run: the board holds no score, and
        what it shows a model is train only (never ``gate.cache``, which is val)."""
        scores: dict[str, float | None] = {}
        for entry in self.board.candidates:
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
        """The search's figures -- its tasks, each stage's (``stage_tasks``) and each
        outcome's (``count_<outcome>``) -- then the test evaluation's: ``test_eval``
        (``done``, ``skipped``, ``incomplete``, ``not_run``) with ``test_eval_reason``, and
        the ``baseline_test``, ``best_test``, ``final_test`` scores and their deltas."""
        result = self.final.result
        report: dict[str, Any] = {
            "tasks": self.task,
            "stage_tasks": {stage: self.stage_tasks.get(stage, 0) for stage in policy.STAGES},
            "knobs": list(self.knobs),
            "options": dict(self.options),
            "seed": self.base_seed,
            "stopped_by": self.stopped_by or None,
            "best_val": self.gate.best_score if self.gate.best_id else None,
            "current_val": self.gate.current_score if self.gate.current_id else None,
            "test_eval": result.get("status") or "not_run",
            "board": self.board.snapshot(),
            "build_modes": self.bandit.snapshot(),
            **{f"count_{k}": v for k, v in sorted(self.stats.items())},
        }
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

    def _decide_task(self, step: str, task: Task, landed: list[str], **fields: Any) -> None:
        """A task's decision: its stage, its number and the board entries it landed."""
        self._decide(step, stage=task.stage, task=self.task, landed=landed, **fields)

    def _save(self, run: Run) -> None:
        run.save_strategy_state()

    def strategy_state_dict(self) -> dict[str, Any]:
        return {
            "team_state_version": STATE_VERSION,
            "base_seed": self.base_seed,
            "knobs": list(self.knobs),
            "task": self.task,
            "stage_tasks": dict(self.stage_tasks),
            "since_build": dict(self.since_build),
            "idle": self.idle,
            "failed": self.failed,
            "failed_builds": self.failed_builds,
            "last_failure": self.last_failure,
            "started": self.started,
            "searched": self.searched,
            "stopped_by": self.stopped_by,
            "stats": dict(self.stats),
            "run_error": self._run_error,
            "board": self.board.state_dict(),
            "bandit": self.bandit.state_dict(),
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
                      3: "before the build sessions, akashgit/refactory#6"}
            raise ValueError(f"team: cannot resume strategy state version {version!r}; this "
                             f"code reads {STATE_VERSION}" + (
                                 f" (version {version} was written {before[version]}: start "
                                 "a new run)" if version in before else ""))
        if "board" not in data:
            raise ValueError("team: cannot resume a strategy state without its board")
        try:
            board = Board.from_state_dict(data["board"])
        except ValueError as exc:
            raise ValueError(f"team: cannot resume the board: {exc}") from exc
        counts = {key: _stage_counts(data.get(key), key) for key in ("stage_tasks", "since_build")}
        try:
            modes = Bandit.from_state_dict(data.get("bandit"))
        except ValueError as exc:
            raise ValueError(f"team: cannot resume the bandit: {exc}") from exc
        self._fresh(int(data.get("base_seed", 0)))
        self.board = board
        self.bandit = modes
        self.knobs = [str(k) for k in data.get("knobs") or ()]
        self.task = int(data.get("task", 0))
        self.stage_tasks, self.since_build = counts["stage_tasks"], counts["since_build"]
        self.idle = int(data.get("idle", 0))
        self.failed = int(data.get("failed", 0))
        self.failed_builds = int(data.get("failed_builds", 0))
        self.last_failure = str(data.get("last_failure") or "")
        self.started = bool(data.get("started", False))
        self.searched = bool(data.get("searched", False))
        self.stopped_by = str(data.get("stopped_by") or "")
        self.stats = {str(k): int(v) for k, v in (data.get("stats") or {}).items()}
        self._run_error = str(data.get("run_error") or "")
        self.gate.load_state_dict(data)
        self.final.load_state_dict(data)


class _Refused(Exception):
    """The harness refused a build's rollouts: the search ends."""


class _TaskFailed(Exception):
    """A task's call failed, or its reply could not be read; recorded already."""

    def __init__(self, outcome: str) -> None:
        super().__init__(outcome)
        self.outcome = outcome


def _stage_counts(value: Any, key: str) -> dict[str, int]:
    """A saved per-stage count: stage names of ``policy.STAGES`` to whole numbers; anything
    else is refused, not repaired."""
    if not isinstance(value, dict) or any(
            stage not in policy.STAGES or isinstance(count, bool) or not isinstance(count, int)
            or count < 0 for stage, count in value.items()):
        raise ValueError(f"team: cannot resume the strategy state's {key}: {value!r} is not "
                         f"a count per stage of {', '.join(policy.STAGES)}")
    return dict(value)


def _spent(run: Run) -> str:
    """The budget that ended the search: evaluations and rollouts named as the default loop
    names them."""
    if run.evaluations_left() <= 0:
        return "evaluations"
    left = run.rollouts_left()
    if left is not None and left <= 0:
        return "rollouts"
    return "time or token budget"
