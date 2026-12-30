"""TeamLoop: the team strategy's skeleton, a gated loop over the core blocks.

The smallest working loop the team method (akashgit/refactory#1) grows from. It works
only through ``Run``'s public API and composes the core blocks; each round:

1. **Build.** One model call writes a new value for one of the mode's open text or code
   knobs, taken in turn, from its current value, the current candidate's train results
   and the board's build view (``build.py``; ``strategy_trace.ask``, call key
   ``("build", round, 0, 0)``). This is the placeholder the team's stages replace (#5).
2. **Attempt.** The value becomes a ``set_knob`` proposal, and ``Run.attempt`` validates it
   before anything is spent; a refusal is recorded with its reasons.
3. **Evaluate.** ``Run.evaluate_many`` rolls the child out on train (the next build's
   feedback) and on val (the gate's score), with the run's seed.
4. **Gate.** ``ValidationGate`` accepts the child only on a strictly higher val score than
   the current candidate's. An accepted child is the next round's parent. Every judged
   child is kept (``Run.keep``), accepted or not, and added to the board.

The seed is rolled out the same way first, and is the board's first candidate. The search
ends when the run's budget is spent (``Run.budget_left``: evaluations, rollouts, time or
tokens), a person stops it, or ``IDLE_ROUNDS`` rounds in a row make no candidate (a failed
or unreadable build call, or a refused proposal, spends no evaluation, so this bounds a
search that would otherwise never spend its budget). When every one of those rounds' build
calls failed, the run failed (``run_error``) and is not scored on test. Otherwise
``FinalEvaluation`` scores the seed, the best and the final candidate on test with the
run's seed (skipped, with the reason, when the parts manifest has no test part or a person
aborted).

**The board** (``board.py``) is the team's shared state. Here it holds the seed (author
``seed``, mode ``seed``) and each judged child (author ``builder-1`` until the scheduler
brings agents, #7; mode ``refine``; its parent the gate's current; the build's rationale).
It never holds a score: the build view is given each board candidate's train score from
the run (``Candidate.score``), never a val one. So a rejected child is kept too: the run
must hold every candidate the board names, through a resume, and the journal holds a
candidate only once it is kept (a resumed run counts an evaluation only of a candidate it
holds, so this also keeps its evaluation budget right). Notes, strategies and reviews
have no producer yet (#5).

Every model call and every decision goes to ``team_trace.jsonl`` (``TraceRecorder``): the
start (knobs, options), the seed's scores, each round's outcome (``build_failed``,
``build_unreadable``, ``refused`` with its reasons, or ``judged`` with the child's train
and val scores, the incumbent's and the verdict), the stop and its reason, then the final
evaluation's own decisions. The strategy state -- the gate, the board and the counters --
is journaled (``Run.save_strategy_state``) after the seed and after every round, so a
resumed run starts the next round from the gate and the board it saved, and makes the same
build request; an unfinished round is made again. A run resumed after its search ended
only finishes the final evaluation.

Options: ``agents``, ``layout``, ``stages`` and ``knobs`` are accepted, so a run or a
profile can already name them, and recorded (``config.json``, the trace's ``start`` and
the report's ``options``), but they have no effect yet: there is one builder, no board
layout, no stages, and every open text or code knob is written. The stages, the
scheduler and the build sessions give them their meaning (#5-#7).
"""

from __future__ import annotations

from typing import Any

from refactory_dsh.budgets import BudgetExhausted
from refactory_dsh.optim import Candidate, Proposal
from refactory_dsh.outerloop import (
    BudgetStopped, EvalRequest, FinalEvaluation, OuterLoop, OuterLoopError, Run, ValidationGate,
)
from refactory_dsh.strategy_trace import TraceRecorder, ask

from refactory_packages.team import build
from refactory_packages.team.board import Board
from refactory_packages.team.problem import text_knobs

#: The version of the strategy state this code writes and reads: 2 holds the board (#4);
#: 1, written before it, is refused rather than resumed with a board missing its entries.
STATE_VERSION = 2
#: The trace file, in the run's directory.
TRACE = "team_trace.jsonl"
#: Rounds in a row that make no candidate before the search ends.
IDLE_ROUNDS = 3
#: The board's author of every build, until the scheduler brings agents (#7).
BUILDER = "builder-1"


class TeamLoop(OuterLoop):
    """The team outer-loop strategy, as its skeleton (see the module docstring)."""

    name = "team"
    requires_model = True
    #: A build's proposal is a ``set_knob`` with the knob's whole new value.
    required_ops = ("set_knob",)
    text_only = ("the team writes new values for the mode's open text and code knobs with "
                 "set_knob; it never changes the graph")
    #: Accepted and recorded, with no effect yet (see the module docstring).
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
        self.final = FinalEvaluation(label="team")
        self.knobs: list[str] = []
        self.round = 0
        #: Rounds in a row with no candidate, and with a failed build call.
        self.idle = 0
        self.failed = 0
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
        # Every build call counts as a proposal round in the run report, so a run whose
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
                # A time or token budget stopped an evaluation or the build call.
                run.stop(getattr(exc, "reason", "") or str(exc))
            self.searched = True
            self.stopped_by = str(run.stopped or "")
            self._decide("stop", reason=self.stopped_by, rounds=self.round)
            self._save(run)
        self._final_evaluation(run)

    def _check(self, run: Run) -> list[str]:
        """Refuse, before anything is spent, a run this loop cannot search; the knobs a
        build may write."""
        if self.model is None:
            raise OuterLoopError("team: the build step asks a model, and the run has none")
        if not run.has_part("val"):
            raise ValueError(f"team: the validation gate needs val items, but "
                             f"{run.empty_part_reason('val')}; give the run a parts manifest "
                             "with a val part")
        knobs = text_knobs(run.seed().state)
        if not knobs:
            raise ValueError("team: a build writes an open text or code knob, and the mode "
                             "declares none")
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
            if self.failed >= IDLE_ROUNDS:
                self._run_error = (f"every build call failed in {self.failed} rounds in a row: "
                                   f"{self.last_failure}")
                run.log(f"team: {self._run_error}")
                run.stop(self._run_error)
                return
            if self.idle >= IDLE_ROUNDS:
                run.stop(f"no new candidate in {self.idle} rounds in a row")
                return
            if run.budget_left() <= 0:
                run.stop(_spent(run))
                return
            self.round += 1
            self._trace.set_epoch(self.round)
            try:
                outcome = self._round(run)
            except _Refused as exc:
                # The harness refused the round's rollouts (a rollout budget too small
                # for them): the search ends on it.
                self._decide("evaluation_refused", reason=str(exc))
                run.stop(str(exc))
                return
            self.stats[outcome] = self.stats.get(outcome, 0) + 1
            judged = outcome in ("accepted", "rejected")
            self.idle = 0 if judged else self.idle + 1
            self.failed = self.failed + 1 if outcome == "build_failed" else 0
            self._save(run)

    def _round(self, run: Run) -> str:
        """One build, attempt, evaluation and gate decision; what came of it."""
        parent = run.candidate(self.gate.current_id or "")
        if parent is None:
            raise OuterLoopError(f"team: the search does not hold the gate's current "
                                 f"candidate {self.gate.current_id!r}")
        knob = self.knobs[(self.round - 1) % len(self.knobs)]
        board = self.board.build_view(self._train_scores(run), parent=parent.id)
        raw = ask(self.model, self._trace, "build",
                  build.request(parent.state, knob, run.item_records(parent), board),
                  system=build.SYSTEM, call_key=("build", self.round, 0, 0))
        if raw is None:
            self.last_failure = self._trace.optimizer_failures[-1]
            self._decide("build_failed", parent=parent.id, knob=knob, error=self.last_failure)
            return "build_failed"
        try:
            value, rationale = build.read(raw)
        except ValueError as exc:
            self._decide("build_unreadable", parent=parent.id, knob=knob, error=str(exc))
            return "build_unreadable"
        proposal = Proposal(edit={"op": "set_knob", "name": knob, "value": value},
                            parent=parent.id, rationale=rationale)
        outcome = run.attempt(proposal, parent)
        if isinstance(outcome, list):
            self._decide("refused", parent=parent.id, knob=knob, reasons=outcome)
            return "refused"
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
        self.board.add_candidate(child.id, author=BUILDER, mode="refine", parents=(parent.id,),
                                 rationale=rationale)
        self._decide("judged", parent=parent.id, child=child.id, knob=knob, train=child.score,
                     val=verdict.score, incumbent=verdict.incumbent, accepted=verdict.accepted,
                     best=verdict.best)
        return "accepted" if verdict.accepted else "rejected"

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
        """The search's figures, then the test evaluation's: ``test_eval`` (``done``,
        ``skipped``, ``incomplete``, ``not_run``) with ``test_eval_reason``, and the
        ``baseline_test``, ``best_test``, ``final_test`` scores and their deltas."""
        result = self.final.result
        report: dict[str, Any] = {
            "rounds": self.round,
            "knobs": list(self.knobs),
            "options": dict(self.options),
            "seed": self.base_seed,
            "stopped_by": self.stopped_by or None,
            "best_val": self.gate.best_score if self.gate.best_id else None,
            "current_val": self.gate.current_score if self.gate.current_id else None,
            "test_eval": result.get("status") or "not_run",
            "board": self.board.snapshot(),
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

    def _save(self, run: Run) -> None:
        run.save_strategy_state()

    def strategy_state_dict(self) -> dict[str, Any]:
        return {
            "team_state_version": STATE_VERSION,
            "base_seed": self.base_seed,
            "knobs": list(self.knobs),
            "round": self.round,
            "idle": self.idle,
            "failed": self.failed,
            "last_failure": self.last_failure,
            "started": self.started,
            "searched": self.searched,
            "stopped_by": self.stopped_by,
            "stats": dict(self.stats),
            "run_error": self._run_error,
            "board": self.board.state_dict(),
            **self.gate.state_dict(),
            **self.final.state_dict(),
        }

    def load_strategy_state(self, data: dict[str, Any]) -> None:
        if not data:
            return
        version = data.get("team_state_version")
        if version != STATE_VERSION:
            raise ValueError(f"team: cannot resume strategy state version {version!r}; this "
                             f"code reads {STATE_VERSION}" + (
                                 " (version 1 was written before the board, "
                                 "akashgit/refactory#4: start a new run)" if version == 1 else ""))
        if "board" not in data:
            raise ValueError("team: cannot resume a strategy state without its board")
        try:
            board = Board.from_state_dict(data["board"])
        except ValueError as exc:
            raise ValueError(f"team: cannot resume the board: {exc}") from exc
        self._fresh(int(data.get("base_seed", 0)))
        self.board = board
        self.knobs = [str(k) for k in data.get("knobs") or ()]
        self.round = int(data.get("round", 0))
        self.idle = int(data.get("idle", 0))
        self.failed = int(data.get("failed", 0))
        self.last_failure = str(data.get("last_failure") or "")
        self.started = bool(data.get("started", False))
        self.searched = bool(data.get("searched", False))
        self.stopped_by = str(data.get("stopped_by") or "")
        self.stats = {str(k): int(v) for k, v in (data.get("stats") or {}).items()}
        self._run_error = str(data.get("run_error") or "")
        self.gate.load_state_dict(data)
        self.final.load_state_dict(data)


class _Refused(Exception):
    """The harness refused a round's rollouts: the search ends."""


def _spent(run: Run) -> str:
    """The budget that ended the search: evaluations and rollouts named as the default loop
    names them."""
    if run.evaluations_left() <= 0:
        return "evaluations"
    left = run.rollouts_left()
    if left is not None and left <= 0:
        return "rollouts"
    return "time or token budget"
