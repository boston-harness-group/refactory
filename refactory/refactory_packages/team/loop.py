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
(``stage_costs``, from the worker receipts its calls began, ``Run.workers_cost``), or,
before one, what is left under the work line shared by the agents. So the team starts only
the tasks that fit under the line, and the next waits until a task in flight is applied
and its hold settled (``Run.settle_cost``); with none in flight, the search ends on the
line's own reason (``Run.work_line_reason``). Without a cost limit nothing is held.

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
applied (``stage_tasks``) and each outcome (``count_<outcome>``), the bandit's windows
(``build_modes``) and, per island on the islands layout (``islands``), its board, windows,
tasks and shares.

Options: ``knobs`` names the knobs the team may edit (comma-separated; default every
open text or code knob); ``agents``, ``layout`` and ``islands`` the team (above);
``stages`` the policy, and ``shares`` a fixed policy's shares (``stage:share`` pairs,
``policy.parse_shares``). Each is checked before anything is spent, and recorded
(``config.json``, the trace's ``start`` and the report's ``options``).
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from refactory_dsh.budgets import BudgetExhausted
from refactory_dsh.optim import Candidate
from refactory_dsh.outerloop import (
    BudgetStopped, FinalEvaluation, OuterLoop, OuterLoopError, Run, ValidationGate,
)
from refactory_dsh.strategy_trace import TraceRecorder
from refactory_dsh.workspace import sealed_steps

from refactory_packages.team import island as islands_, policy, workdir
from refactory_packages.team.engine import Engine, Shape
from refactory_packages.team.island import Island
from refactory_packages.team.mode_state import KnobWorkspace, RunGrader
from refactory_packages.team.problem import editable, task_files
from refactory_packages.team.scheduler import MAX_AGENTS, Agents, Ticket

#: The version of the strategy state this code writes and reads: 6 holds each island's
#: fresh builds taken per strategy (#7); 5 (the islands and the tasks in flight, #7), 4
#: (the bandit's windows, #6), 3 (the stage tasks, #5), 2 (the board, #4) and 1 (before it)
#: are refused rather than resumed without them.
STATE_VERSION = 6
#: The trace file, in the run's directory.
TRACE = "team_trace.jsonl"


class TeamLoop(Engine, OuterLoop):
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
        #: The run ``strategy`` drives: the engine's hooks act on it.
        self._run: Run | None = None
        #: Whether the run has a cost limit, so tasks hold their estimate before they
        #: start (``_reserve``); and whether one did not fit since a hold was released.
        self._capped = False
        self._short = False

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

    # ── the search ────────────────────────────────────────────────────────

    def strategy(self, run: Run) -> None:
        if not self.started:
            knobs, shape = self._check(run)
            self._fresh(run.run_seed(), shape)
            self.knobs = knobs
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
            self.stopped_by = str(run.stopped or "")
            self._decide("stop", reason=self.stopped_by, tasks=self.task)
            self._save()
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
        """Roll the seed out on train and val (``take_seed``): it is the gate's first current
        and best, and each board's first candidate; what its rollouts took is a child's
        cost."""
        self._decide("start", seed=self.base_seed, knobs=list(self.knobs),
                     options=dict(self.options))
        before = run.rollouts_spent()
        self.take_seed(run.seed())
        self.rollout_cost = run.rollouts_spent() - before
        self.started = True
        self._save()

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
            # left under it (or a spend has no price): the line's own reason.
            return run.work_line_reason() or "time or token budget"
        return "time or token budget"

    def _control(self) -> str | None:
        return self._held_run().check_control()

    def _reserve(self, stage: str) -> str | None:
        """Under a cost limit, hold what a task of ``stage`` is expected to cost under the
        work line (``Run.reserve_cost``): the costliest of its stage taken back so far, or,
        before one, what is left under the line shared by the agents. ``None`` when it does
        not fit, or nothing is left; ``""`` (nothing held) without a cost limit."""
        if not self._capped:
            return ""
        run = self._held_run()
        left = run.remaining_cost_usd()
        estimate = self.stage_costs.get(stage)
        hold = None
        if left:
            hold = run.reserve_cost(left / self.shape.agents if estimate is None else estimate)
        self._short = hold is None
        return hold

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
            if cost is not None and cost > self.stage_costs.get(stage, -1.0):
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
            # Only under a cost limit: a run without one journals what it did before.
            **({"stage_costs": dict(self.stage_costs)} if self.stage_costs else {}),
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
        self.stage_costs = {str(k): float(v) for k, v in (data.get("stage_costs") or {}).items()}
        self.gate.load_state_dict(data)
        self.final.load_state_dict(data)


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
