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
  for a crossover; ``Proposal.parent`` is the first, the one its files hold, and
  ``Proposal.parents`` the second, so the run's lineage holds both) and its strategy.

The team at work -- its agents and layout, choosing, making and applying each task, the
calls, the build session, the budget, the end and the board -- is the engine's
(``engine.py``'s docstring), and ``TeamLoop`` is an ``Engine`` with the strategy around it
(akashgit/refactory#13). The engine reaches candidates only through its two seams
(``seams.py``); ``TeamLoop`` gives it a mode state's (``mode_state.py``): the knob-file
folders, ``Run.attempt`` and ``Run.keep`` above are its ``KnobWorkspace``, and
``Run.evaluate_many`` with ``ValidationGate`` its ``RunGrader``. Its hooks act on the run:
a task starts only while ``Run.budget_left`` and, under a rollout budget,
``Run.rollouts_left`` have room for one more build beside every build in flight (a
child's rollouts are what the seed's took, ``rollout_cost``); the dollar work line is
``Run.at_work_line``, a person's control ``Run.check_control``, and the journal
``Run.save_strategy_state``.

**Under a cost limit** (``max_cost_usd``) each task holds what it is expected to cost
before it starts (``Run.reserve_cost``): the costliest task of its stage taken back so far
(``stage_costs``, from the worker receipts its calls began, ``Run.workers_cost``; a task
that cost nothing is no history), or, before one, its stage's first hold, priced on the
stage's route (``costs.first_hold``: a build session's measured tokens, with room, at the
route's list prices), or, on a route with no price, everything left under the line. A task
starts only when what is spent, what the tasks in flight hold and its own hold fit under
the work line, so the only work running at the line is work whose holds fit under it, and
the reserve is left for estimate error and the end-of-run scoring. The next task waits
until a task in flight is applied and its hold settled (``Run.settle_cost``); with none in
flight, the search ends on the line's reason (``Run.work_line_reason``), said, when
something was left under the line, as the task that could not start, its hold and what
was left (``_misfit_reason``), and the log says which task did not fit. Without a cost
limit nothing is held. A fresh run whose build's hold is more than the whole work line,
so that no build could ever start, is refused before any model call, with the limit to
set (``_check_build_fits``); a resumed one is warned. Once the seed is scored, the run
warns when the reserve looks small for the team: less than a request per agent and the
end-of-run scoring (``_advise_reserve``, ``costs.reserve_advice``); with no reserve at all,
core's launch warning says so instead.

**After the search.** A run the engine ended as failed (the model failed every task of a
run of failed tasks, or every build of a run of idle builds: ``run_error``) is not scored
on test. Otherwise ``FinalEvaluation`` scores the seed, the best and the final candidate
on test with the run's seed (through the grader, ``RunGrader.final_evaluation``; skipped,
with the reason, when the parts manifest has no test part or a person aborted).

Every model call and every decision goes to ``team_trace.jsonl`` (``TraceRecorder``): the
start (knobs, options), the seed's scores, the frame and assess calls' outcomes, each
task's outcome with its ``stage``, its ``task`` number, the board entries it ``landed``
(and, with several agents, its ``agent``; on the islands layout, its ``island``):
``research`` with its notes, ``strategize`` with its strategy, ``review`` with its review
and candidate, a build's ``judged`` with the child's train and val scores, the
incumbent's and the verdict, or ``refused`` with its reasons and its refusal note, or a
stage's ``_failed`` / ``_unreadable`` / ``build_unchanged`` with its error, or
``stopped_at_line`` with the reason of the dollar work line that refused it, or a build's
``evaluation_refused`` with the reason the harness refused its rollouts (both uncounted,
``engine.py``'s budget paragraph); a build's
decision also names its mode, parents and strategy, the knobs it changed (``changed``:
each knob's file, the sha256 and size of its new value), the files the session wrote that
were ignored, and its reply, clipped. Then the stop and its reason, then the final
evaluation's own decisions. The strategy state -- the gate, each island, the tasks in
flight, the task counter and, under a cost limit, ``stage_costs`` -- is journaled
(``Run.save_strategy_state``) after the seed and after every task applied; the holds are
not, as a resume clears them, and each task in flight holds again. A run resumed after its
search ended only finishes the final evaluation. The report counts each stage's tasks
started (``stage_tasks``, cut ones included) and how many the search cut or refused at the
line before they were applied (``stage_cut``), each outcome (``count_<outcome>``), the
bandit's windows (``build_modes``) and, per island on the islands layout (``islands``), its
board, windows, tasks and shares. Its ``stopped_by`` is why the search stopped, a cost stop
read again once the tasks it cut are charged (``_settled``), so it says what the run's
bound says.

Options: ``knobs`` names the knobs the team may edit (comma-separated; default every
open text or code knob); ``agents``, ``layout`` and ``islands`` the team (above);
``stages`` the policy, and ``shares`` a fixed policy's shares (``stage:share`` pairs,
``policy.parse_shares``). Each is checked before anything is spent, and recorded
(``config.json``, the trace's ``start`` and the report's ``options``).
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from refactory_dsh.budgets import COST_STOP, COST_TOLERANCE, BudgetExhausted, cost_stop
from refactory_dsh.optim import Candidate
from refactory_dsh.outerloop import (
    BudgetStopped, FinalEvaluation, OuterLoop, OuterLoopError, Run, ValidationGate,
)
from refactory_dsh.strategy_trace import TraceRecorder
from refactory_dsh.workspace import sealed_steps

from refactory_packages.team import costs, engine_state, island as islands_, policy, workdir
from refactory_packages.team.engine import Engine, Shape
from refactory_packages.team.engine_state import team_shape
from refactory_packages.team.mode_state import KnobWorkspace, RunGrader
from refactory_packages.team.problem import editable, task_files
from refactory_packages.team.scheduler import Agents

#: The version of the strategy state this code writes and reads: 6 holds each island's
#: fresh builds taken per strategy (#7); 5 (the islands and the tasks in flight, #7), 4
#: (the bandit's windows, #6), 3 (the stage tasks, #5), 2 (the board, #4) and 1 (before it)
#: are refused rather than resumed without them.
STATE_VERSION = 6
#: The trace file, in the run's directory.
TRACE = "team_trace.jsonl"


def _work_line(limit: float, reserve: float) -> str:
    """The dollar work line, said with what makes it: the cost ``limit`` less its
    ``reserve``."""
    if not reserve:
        return f"the whole ${limit:.2f} limit (no reserve is kept)"
    return (f"the ${limit - reserve:.2f} work line (the ${limit:.2f} limit less the "
            f"${reserve:.2f} reserve)")


class TeamLoop(Engine, OuterLoop):
    """`--strategy team`: agents research, plan, build and review a mode's text/code knobs.

    The team outer-loop strategy (see the module docstring): a team of agents (option
    ``agents``, default 4) on a shared board rewrites the mode's open text and code knobs
    (``knobs``), and the validation gate selects on val; options ``layout`` and
    ``islands``, ``stages`` and ``shares``. The guide is ``docs/outer-loop.md``, "The team
    (``--strategy team``)"."""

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
        #: The run ``strategy`` drives: the engine's hooks act on it.
        self._run: Run | None = None
        #: Whether the run has a cost limit, so tasks hold their estimate before they
        #: start (``_reserve``); whether one did not fit since a hold was released, and
        #: the last that did not: its stage, its estimate and what was left.
        self._capped = False
        self._short = False
        self._misfit: tuple[str, float | None, float] | None = None

    def _fresh(self, seed: int, shape: Shape) -> None:
        """The state before the seed is scored, every rollout seeded by ``seed``, for the
        team ``shape`` describes: the engine's, and the strategy's own -- the gate, the
        final evaluation, the knobs a build may edit and what a child's rollouts cost."""
        super()._fresh(seed, shape)
        self.gate = ValidationGate(seed=self.base_seed)
        self.final = FinalEvaluation(label="team")
        self.knobs: list[str] = []
        #: A child's train and val rollouts (what the seed's took), for the budget's room.
        self.rollout_cost = 0
        #: Under a cost limit, the costliest task of each stage taken back so far, in
        #: dollars: what the next task of that stage holds before it starts.
        self.stage_costs: dict[str, float] = {}

    def run_shape(self) -> str:
        """The team, for the run header (``OuterLoop.run_shape``): its agents, its boards
        and its stage policy, as the options ask. The team ignores the epochs and the
        batch size. ``""`` when the options ask for no team it can work; the run is then
        refused, with why, before anything is spent (``_check``)."""
        try:
            shape = team_shape(self.options)
        except ValueError:
            return ""
        agents = f"{shape.agents} agent" + ("s" if shape.agents != 1 else "")
        boards = "one board" if shape.layout == "flat" else f"{shape.islands} islands"
        return f"{agents} · {boards} · stage policy {shape.policy}"

    # ── the search ────────────────────────────────────────────────────────

    def strategy(self, run: Run) -> None:
        if not self.started:
            knobs, shape = self._check(run)
            self._fresh(run.run_seed(), shape)
            self.knobs = knobs
        elif not self.searched:
            self._check_build_fits(run, fresh=False)
        self._run = run
        self._capped = run.remaining_cost_usd() is not None
        trace = TraceRecorder(run.root / TRACE)
        # Every model call counts as a proposal round in the run report, so a run whose
        # model never answered says so (``Loop._proposer_health``).
        trace.listener = run.record_proposal_round
        self.final.record = trace.record_decision
        self.attach(KnobWorkspace(run, self.knobs, task_files=task_files(run.seed().state)),
                    RunGrader(run, self.gate, self.final, seed=self.base_seed), trace)
        if self.searched:
            # Resumed after the search: it stays ended, for the reason it ended on.
            run.stop(self.stopped_by)
        else:
            try:
                if not self.started:
                    self._start(run)
                if not self.opened:
                    self.open()
                self.search()
            except (BudgetStopped, BudgetExhausted) as exc:
                # A budget stopped an evaluation or a model call; a search already ending
                # keeps the reason it ended on.
                if not run.stopped:
                    run.stop(getattr(exc, "reason", "") or str(exc))
            self.searched = True
            self.ending = ""
            self.stopped_by = self._settled(run)
            self._decide("stop", reason=self.stopped_by, tasks=self.task)
            self._save()
        self._final_evaluation(run)

    @staticmethod
    def _settled(run: Run) -> str:
        """Why the search stopped, said as the run's bound says it. A cost stop is read again
        from the ledger (``Run.work_line_reason``) once the tasks the search cut are charged:
        their estimates may take it past the whole limit, and then the reserve kept at the
        line went to that work (``budgets.RESERVE_SPENT``), not to the final scoring. The
        run stops on what it reads, so the report's ``stopped_by`` and ``bound`` agree. A
        search that ended because the next task's hold did not fit (``_misfit_reason``) had
        no task in flight to cut, and keeps its reason."""
        reason = str(run.stopped or "")
        if cost_stop(reason):
            reason = run.work_line_reason() or reason
            run.stop(reason)
        return reason

    def _check(self, run: Run) -> tuple[list[str], Shape]:
        """Refuse, before anything is spent, a run this loop cannot search: no model, no
        val part, no knob the team may edit (or a ``knobs`` option that names one it may
        not), a team option it cannot take, no sealed build session on this machine and
        route, or a cost limit under which no build can start (``_check_build_fits``). The
        knobs a build may write, and the team."""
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
        self._check_build_fits(run, fresh=True)
        return knobs, shape

    def _start(self, run: Run) -> None:
        """Roll the seed out on train and val (``take_seed``): it is the gate's first current
        and best, and each board's first candidate; what its rollouts took is a child's
        cost, and what they cost in dollars sizes the reserve the launch advises."""
        self._decide("start", seed=self.base_seed, knobs=list(self.knobs),
                     options=dict(self.options))
        before, left = run.rollouts_spent(), run.remaining_cost_usd()
        self.take_seed(run.seed())
        self.rollout_cost = run.rollouts_spent() - before
        if left is not None:
            self._advise_reserve(run, max(0.0, left - (run.remaining_cost_usd() or 0.0)))
        self.started = True
        self._save()

    def _advise_reserve(self, run: Run, seed_scoring: float) -> None:
        """Warn, once at launch, when the dollar reserve looks small for this team: less than
        a request for each agent, as each call cut at the whole limit is charged one beyond
        what it measured, and the end-of-run scoring, taken as ``costs.SCORING_RUNS`` times
        what the seed's train and val scoring cost (``seed_scoring``; nothing for a mode
        that calls no model). One request is priced on the costliest stage route
        (``costs.request_usd``); a run with no priced route is not advised, nor one with no
        reserve, which core's launch warning already covers (``loop.config.NO_COST_RESERVE``).
        A warning, not a refusal: measured spend stays within the limit either way, and a
        scoring the reserve cannot pay for is refused, saying so. Said on stderr and in
        ``strategy.log``."""
        from refactory_dsh import target_guard

        limit = run.cost_limit()
        requests = [usd for stage in policy.STAGES
                    if (usd := costs.request_usd(self._route(stage))) is not None]
        if limit is None or not limit[1] or not requests:
            return
        reserve = limit[1]
        agents = self.shape.agents
        advice = costs.reserve_advice(agents, max(requests), costs.SCORING_RUNS * seed_scoring)
        if reserve >= advice:
            return
        line = (f"team: the reserve (${reserve:.2f}) may not cover {agents} agent"
                f"{'s' if agents != 1 else ''} cut at the work line plus final scoring; about "
                f"${advice:.2f} is safer (validation_reserve_usd)")
        run.log(line)
        target_guard.warn(line)

    def _check_build_fits(self, run: Run, *, fresh: bool) -> None:
        """Under a cost limit, whether a build can ever start: its hold (``_estimate``, the
        number the engine holds) must fit under the dollar work line, the limit less its
        reserve, even with nothing else spent there. A fresh run whose build cannot is
        refused before any model call, saying the numbers and what to set: its search would
        spend on research and strategies and end with no build. A resumed run is warned
        instead, on stderr and in ``strategy.log``: it has spent already and owes its final
        scoring, which a refusal would leave undone, and its search ends on its own when the
        next build does not fit (``_misfit_reason``); its hold is the engine's, the
        costliest build taken back once there is one, so the two never disagree. Nothing on
        a route with no price, whose calls a cost-limited run refuses anyway."""
        from refactory_dsh import target_guard

        limit = run.cost_limit()
        hold = self._estimate("build")
        if limit is None or hold is None or hold <= limit[0] - limit[1] + COST_TOLERANCE:
            return
        total, reserve = limit
        measured = bool(self.stage_costs.get("build"))
        line = (f"team: a build's {'hold' if measured else 'first hold'} is about ${hold:.2f} ("
                + ("the costliest build this run has taken back" if measured
                   else costs.FIRST_HOLD_SAID)
                + f"), more than {_work_line(total, reserve)}; raise max_cost_usd to at least "
                f"${costs.limit_for(hold, reserve):.2f}"
                # A lower reserve helps only when the build fits under the whole limit.
                + (" or lower validation_reserve_usd" if reserve and hold < total else ""))
        if fresh:
            raise ValueError(line)
        run.log(line)
        target_guard.warn(line)

    # ── the engine's hooks, on the run ────────────────────────────────────

    def _room(self, builds: int) -> bool:
        """Whether the run's budget (``Run.budget_left``: evaluations, rollouts, time and
        tokens) has room for one more build beside the ``builds`` in flight: an evaluation
        each and, under a rollout budget, a child's rollouts each."""
        run = self._held_run()
        if run.budget_left() <= builds:
            return False
        left = run.rollouts_left()
        return left is None or not self.rollout_cost or left > builds * self.rollout_cost

    def _spent(self) -> str:
        """The budget that ended the search: evaluations and rollouts named as the default
        loop names them."""
        run = self._held_run()
        if run.evaluations_left() <= 0:
            return "evaluations"
        left = run.rollouts_left()
        if left is not None and left <= 0:
            return "rollouts"
        if self._capped and (self._short or run.remaining_cost_usd() == 0):
            # The next task's hold did not fit under the dollar work line, or nothing is
            # left under it (or a spend has no price): the line's own reason, said as the
            # hold that did not fit when something was left (``_misfit_reason``).
            line = run.work_line_reason()
            if self._short and self._misfit is not None:
                stage, estimate, left = self._misfit
                held = f"${estimate:.2f}" if estimate is not None else "everything left"
                self._log(f"team: the next {stage} task would hold {held} and ${left:.2f} is "
                          "left under the dollar work line, with no task in flight: the "
                          "search ends")
                if said := self._misfit_reason(run, line, self._misfit):
                    return said
            return line or "time or token budget"
        return "time or token budget"

    @staticmethod
    def _misfit_reason(run: Run, line: str | None,
                       misfit: tuple[str, float | None, float]) -> str:
        """Why the search ended when the next task's hold (``misfit``: its stage, its
        estimate and what was left under the line) did not fit under the dollar work line
        while something was left there: ``cost limit: no build could start under the $0.40
        work line (the $0.80 limit less the $0.40 reserve): the next would hold $0.30 and
        $0.07 is left``, then what the line's own reason (``line``, ``Run.work_line_reason``)
        adds about the reserve. Core's ``cost budget exhausted`` reads as a limit spent,
        when most of it may be left. It does not begin with ``budgets.COST_STOP``: no report
        code classifies a strategy's stop by it, and ``_settled``, which does, has nothing
        to read again, as no task was in flight to be cut. Empty when nothing was left, the
        stage has no price or the line's reason is another (``COST_UNAVAILABLE``): the
        line's own reason is then the true one."""
        stage, estimate, left = misfit
        limit = run.cost_limit()
        if (estimate is None or left <= 0 or limit is None or line is None
                or not line.startswith(COST_STOP)):
            return ""
        added = line[len(COST_STOP):].strip().removeprefix("(").removesuffix(")")
        task = "build" if stage == "build" else f"{stage} task"
        return (f"cost limit: no {task} could start under {_work_line(*limit)}: the next "
                f"would hold ${estimate:.2f} and ${left:.2f} is left"
                + (f"; {added}" if added else ""))

    def _control(self) -> str | None:
        return self._held_run().check_control()

    def _reserve(self, stage: str) -> str | None:
        """Under a cost limit, hold what a task of ``stage`` is expected to cost under the
        work line (``Run.reserve_cost``): the costliest of its stage taken back so far, or,
        before one, its first hold priced on its route (``costs.first_hold``), or, on a
        route with no price, everything left under the line, so it runs alone. Never
        nothing, and never a share of what is left, which always fits. ``None`` when it
        does not fit, or nothing is left; ``""`` (nothing held) without a cost limit."""
        if not self._capped:
            return ""
        run = self._held_run()
        left = run.remaining_cost_usd()
        estimate = self._estimate(stage)
        hold = None
        if left:
            hold = run.reserve_cost(left if estimate is None else estimate)
        self._short = hold is None
        if hold is None:
            self._misfit = (stage, estimate, left or 0.0)
        return hold

    def _estimate(self, stage: str) -> float | None:
        """What a task of ``stage`` holds before it starts, in dollars: the costliest of its
        stage taken back so far, or, before one, its first hold priced on its route
        (``costs.first_hold``); ``None`` on a route with no price."""
        return self.stage_costs.get(stage) or costs.first_hold(stage, self._route(stage))

    def _route(self, stage: str) -> dict[str, Any] | None:
        """The route ``stage``'s calls go to (its routed client's ``route()``; a build's
        sealed session keeps its provider and model); ``None`` when the client names none."""
        route = getattr(self._routed(stage), "route", None)
        return route() if callable(route) else None

    def _settle(self, hold: str, stage: str, workers: Sequence[str] | None) -> None:
        """Under a cost limit, learn what a task taken back cost (``Run.workers_cost`` of
        the workers its calls began; a cut one's is not a task's), and release its hold: a
        task that did not fit may now."""
        if not self._capped:
            return
        self._short = False
        run = self._held_run()
        if workers is not None:
            cost = run.workers_cost(workers)
            # A task that cost nothing (its call failed before any request) says nothing of
            # what its stage costs: it is no history, and the next one keeps its first hold.
            if cost is not None and cost > self.stage_costs.get(stage, 0.0):
                self.stage_costs[stage] = cost
        run.settle_cost(hold)

    def _at_work_line(self) -> bool:
        return self._held_run().at_work_line()

    def _halt(self, reason: str) -> str:
        run = self._held_run()
        run.stop(reason)
        return str(run.stopped or "")

    def _log(self, message: str) -> None:
        self._held_run().log(message)

    def _save(self) -> None:
        self._held_run().save_strategy_state()

    def _held_run(self) -> Run:
        if self._run is None:
            raise OuterLoopError("team: the engine's hooks act on the run strategy() drives, "
                                 "and none is running")
        return self._run

    # ── after the search ──────────────────────────────────────────────────

    def _final_evaluation(self, run: Run) -> None:
        """The seed, the best and the final candidate on test (``FinalEvaluation``, through
        the grader), unless the run cannot or should not be scored there."""
        if self.final.result.get("status") in ("done", "skipped"):
            return
        self.grader.final_evaluation(skip=self._final_eval_skip(run), save=self._save)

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
        """The search's figures -- its tasks, each stage's started (``stage_tasks``, cut ones
        included) and cut (``stage_cut``), each outcome's (``count_<outcome>``), the boards
        and the bandits' windows -- then the test evaluation's: ``test_eval`` (``done``,
        ``skipped``, ``incomplete``, ``not_run``) with ``test_eval_reason``, and the
        ``baseline_test``, ``best_test``, ``final_test`` scores and their deltas."""
        result = self.final.result
        flat = self.shape.layout == "flat"
        totals: Counter[str] = Counter()
        for each in self.islands:
            totals.update(each.board.snapshot())
        report: dict[str, Any] = {
            "tasks": self.task,
            "stage_tasks": {stage: sum(each.started(stage) for each in self.islands)
                            for stage in policy.STAGES},
            "stage_cut": {stage: sum(each.stage_cut.get(stage, 0) for each in self.islands)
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

    def strategy_state_dict(self) -> dict[str, Any]:
        """The engine's state (``engine_state.state_dict``) under this code's version, with
        the knobs a build may edit, a child's rollouts, the gate and the final evaluation.
        The knobs follow ``base_seed``, the rollouts ``last_failure`` and, under a cost limit,
        ``stage_costs`` the tasks in flight, where they stood before the engine's part moved
        out, so the journal reads byte for byte as it did."""
        own = {"base_seed": {"knobs": list(self.knobs)},
               "last_failure": {"rollout_cost": self.rollout_cost},
               # Only under a cost limit: a run without one journals what it did before.
               "inflight": {"stage_costs": dict(self.stage_costs)} if self.stage_costs else {}}
        state: dict[str, Any] = {"team_state_version": STATE_VERSION}
        for key, value in engine_state.state_dict(self).items():
            state[key] = value
            state.update(own.get(key, {}))
        return {**state, **self.gate.state_dict(), **self.final.state_dict()}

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
        engine_state.load_state_dict(self, data)
        self.knobs = [str(k) for k in data.get("knobs") or ()]
        self.rollout_cost = int(data.get("rollout_cost", 0))
        self.stage_costs = {str(k): float(v) for k, v in (data.get("stage_costs") or {}).items()}
        self.gate.load_state_dict(data)
        self.final.load_state_dict(data)
