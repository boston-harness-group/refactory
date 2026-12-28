"""The agentic proposer: one sandboxed agent session per proposal.

``optimizer: agentic`` sits beside ``autoresearch``. Where that one writes a change in
one model call without running anything, this one gives an agent a workspace
(`optim.agentic_workspace`) holding the parent pipeline, the parent's results on the
train items, this run's history, and commands to edit the pipeline and try it on train
items it names. The agent inspects, changes, tries, and writes the change it proposes
to a file; `propose` reads that file into a typed `Proposal`. Everything after that is
the loop's, as for any proposer: validation, refusals, the wiring review, the smoke
check, the trial, the val gate, the journal.

The session is the existing worker machinery: a sealed ``scratch`` workspace
(`workspace.dispatched` with tools: a fresh folder that is the agent's HOME, where each
of its commands runs under `refactory_dsh.seal`: it reads and writes its workspace and
the operating system's programs, and nothing else: no run directory, no project, no home
directory, no network) and one completion in it (`workspace.ask`) on the run's optimizer
route, moved to the sealed route as a sealed step's is (`workspace.for_sealed_step`).
Where the seal cannot run, the run is refused before it starts (`session_refusal`). The
loop lends its checks and its train evaluation through `loop.workbench.Workbench`; this
module never evaluates anything itself.

Budgets, each a constructor option with a default (``LoopConfig.optimizer_options``):
``session_s`` (working time per session), ``max_tries`` (tries per session) and
``try_items`` (items per try). The time a try or a step run takes is the run's, not the
agent's: the session waits for it without spending its working time. A wall over the
whole session still bounds it, made from those budgets and the parent's own item times
(`Session.overall_s`). Once, when little working time is left, a command's reply says
how much. When a clock ends, the submission file as it stands is the answer.

A session that ends with edits applied and no submission that can be read gets one short
last turn (`LAST_TURN`, `LAST_TURN_S`) to submit or to withdraw. No try runs in it, and
nothing is ever submitted for it.

A change the run refuses after its session goes back to the same proposer (`repair`):
a refusal a repair may fix (`repair.repairable`) reopens a shorter session in a fresh
workspace with the refused edits applied and the exact reasons, within the repair
limits every proposer has (`Optimizer.repair_refused`: `repair.REPAIR_CALLS_PER_PROPOSAL`
per proposal, `repair.REPAIR_CALLS_PER_EPOCH` per epoch). A submission the session's own
last check refuses is handed to the loop as it is, so it is refused, recorded and sent
back the same way. A fresh proposal is still asked once per round (``asks_again``).

Nothing falls back silently. A session that fails, submits nothing, or submits a file
that cannot be read yields no proposal and raises `SessionFailed` with the reason (the
loop records a failed proposal round); a budget that ended a session is named in the
session's record. Every session is journaled (``agentic_session``) with the folder under
the run that keeps its prompt, reply, submission, applied edits and tries.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from refactory_dsh.budgets import BudgetExhausted

from . import session_memory
from .agentic_workspace import (
    ANALYSTS, EDITS, GRAPH_OP, REFERENCE, REFUSED_CHANGE, RESET, RUN_STEP, SUBMISSION, SUBMIT, TRY,
    Session, SubmissionError)
from .base import Optimizer
from .request.context import ProposalContext
from .types import Candidate, Proposal

#: The budgets' defaults: seconds per session, tries per session, items per try.
SESSION_S = 1800
MAX_TRIES = 8
TRY_ITEMS = 4

#: The node id the session's workspace and receipts are kept under.
NODE = "proposer"
#: The journal event (and optimizer-trace kind) of one session.
SESSION_EVENT = "agentic_session"

#: How often a running session's commands are answered, and how long a session whose
#: wall clock ended is given to stop before it is left behind (and said so).
POLL_S = 0.1
GRACE_S = 30.0
#: How often a running session's token use is counted toward the run's budget.
ACCOUNT_S = 2.0

#: Why a run with drafts and this proposer is refused: a draft is a whole session.
DRAFTS_REFUSAL = ("proposal_drafts above 1 asks a one-call proposer for several drafts of one "
                  "proposal; the agentic optimizer makes each proposal in one agent session "
                  "and writes no drafts, so set proposal_drafts to 1 (or use optimizer "
                  "autoresearch)")

#: What the session is asked when the strategy names no purpose of its own.
DEFAULT_TASK = ("Improve this pipeline's score on its task with one change: structural "
                "edits, knob edits, or both.")

#: The session's instructions. Generic: nothing here is about a task, a benchmark or a
#: kind of failure; the strategy's purpose for the round is passed through as the task.
INSTRUCTIONS = """# Improve a pipeline

## Your task

{task}
{start}
## Where you are

Your working directory is a workspace made for this session. It holds one pipeline
(`{mode}`, "the parent"), the parent's results on the training items, what this run
already tried, and commands to change the pipeline and to try it. `README.md` there
describes every file, command and operator: read it first.{earlier} `{reference}` there is the
edit language: the operations, how steps compose, and the format of a code step. Everything you need is in
the workspace; work only there.

## How to work

1. Look at the training items the parent fails, and at what each step did on them.
2. Form a hypothesis about why they fail.
3. Change the pipeline with `bin/{graph_op}` (a refused edit says why and changes
   nothing; `bin/{reset}` returns to the parent).
4. Try it with `bin/{try_}` on training items you choose: ones the parent fails, to see
   whether the change helps, and ones it passes, to see whether it breaks them. A try
   with no edit applied runs the parent: the baseline to compare with.
5. Check that each step you add does what it claims: on every item of your tries, read
   what it wrote and check its claims against the files themselves, and check that the
   step after it uses it. A step whose output is false, or that nothing uses, is broken
   even when the score holds: fix it or drop it.{run_step}
6. Keep what works. Drop what does not, and try something else.

## Budgets

This session has {minutes} minutes of working time; the time a try or a step run takes
is not counted. You have {max_tries} tries, each on at most {try_items} items. When a
budget ends, stop exploring and submit.

## Submitting

Write `{submission}` (its form is in `README.md`): one change, with its rationale, and
run `bin/{submit}` to have it checked; a refused submission says why, so fix it and check
it again. Write it as soon as you have a change worth judging, and rewrite it when you
find a better one: the file as it stands when the session ends is your answer. Without
it, or with one the check refuses, you propose nothing; nobody asks again. Then stop,
with one short line saying what you submitted.{learned}
"""

#: Said where the session is told of the sessions before it, and where it may leave its
#: own notes for the ones after it (``session_memory``).
EARLIER = (" `{summary}` there is what the\nsessions before this one tried, what the run made "
           "of it, and their own notes: read it\nbefore you choose what to work on.")
#: Said when the round has an analysis (`Session.analysis`).
ANALYSED = (" `{analysts}` there is what\nanalysts found in the parent's results on the "
            "training items: every finding, with how\nmany items it covers and which: "
            "read it before you choose what to work on.")
LEARNED = """

Whatever you submit, and also when you submit no change, fill the submission's
`{field}` field (in `README.md`): what you found out in this session and what you would
look at next. The sessions after this one read it."""
#: Said where the run takes "no change is worth judging" for an answer.
NO_CHANGE = """

If no change you tried is worth judging, say so instead of submitting one: that is an
answer too, and its form is in `README.md`."""


#: A reopened session's share of a session's working time and tries (`repair`).
REOPENED_SHARE = 0.5

#: Where a reopened session starts, in its instructions after its task.
REOPENED = """
## Where this session starts

A change to this pipeline was refused after the session that proposed it had ended.
{applied} `{refused}` holds its edits, what its proposer said of it, and the reasons.
The reasons, exactly as the run gave them:

{reasons}

Fix the change so that these reasons no longer hold, keeping what it is for, and submit
the fixed change. If it cannot be fixed, submit nothing and say so in one line.
"""

#: The most working time of a session's last turn, in seconds (never more than its own).
#: Said of the step run where the parent's run kept the records it needs.
RUN_STEP_OFFER = (" `bin/{run_step}` runs one code step you\n"
                  "   added alone on training items, in seconds and without spending a try, and shows\n"
                  "   what went into it and what it returned and wrote.")
LAST_TURN_S = 300.0

#: What a session that left edits applied and submitted nothing is asked, once.
LAST_TURN = """# Improve a pipeline: the last turn

Your session on the pipeline `{mode}` in this workspace is over ({how}). It left
{count} edit(s) applied (`{edits}`) and submitted no change: {why}.

You have one short turn, {minutes} minute(s) of working time, for one of two things:

- submit: write `{submission}` (its form is in `README.md`) with the change you
  propose, and run `bin/{submit}` to have it checked;
- withdraw: write no `{submission}`{notes}, and say in one line that you withdraw.

No try runs in this turn. Nothing is submitted for you: without `{submission}`, or
with one the check refuses, you propose nothing.
"""


#: What a session is told when the answer of a try of the change it submitted never
#: reached it: where it is, the try's own output, and that the submission may be kept,
#: changed or withdrawn. Once per session, in what is left of its working time and wall.
#: The least working time, and the least of its wall, a session is handed its try back with.
HAND_BACK_MIN_S = 60.0
HANDED_BACK = """# Improve a pipeline: the result of your try

Your session on the pipeline `{mode}` ended before the answer of try {number} reached
you. You are in the same workspace, as you left it. That try ran the change you
submitted (`{submission}`). It has finished; `tries/{number}/` holds its result, and
this is what its command printed:

{output}

Your submission stands as you left it. You have {minutes} minute(s) of working time and
{tries} tries left in this session. You may leave `{submission}` as it is, change it (and
run `bin/{submit}` to have it checked), or withdraw it (remove `{submission}`{notes}).
Then stop, with one short line saying which.
"""


class SessionFailed(RuntimeError):
    """A session that ended in no proposal; the message says why."""


class NothingSubmitted(SessionFailed):
    """A session that ran to its own end and left no change that can be read: the
    proposer's answer, not a fault of the platform. A run's records name it by this
    class (``proposal_failures``), so what reads them can tell the two apart."""


class AgenticOptimizer(Optimizer):
    """Run one agent session in a sealed workspace and propose the change it submits.

    The agent edits the parent pipeline, tries the change on train items it names, and
    writes one change to a file (module docstring)."""

    name = "agentic"
    uses_model = True
    uses_tools = True
    #: One session per proposal round: ``Loop.install`` does not ask for another proposal.
    #: A refused one goes back to a reopened session through `repair`.
    asks_again = False
    accepted_options = ("session_s", "max_tries", "try_items", "session_memory")

    def __init__(self, client: Any, *, k: int = 3, session_s: float = SESSION_S,
                 max_tries: int = MAX_TRIES, try_items: int = TRY_ITEMS,
                 session_memory: bool = True) -> None:
        super().__init__(k=1)  # `propose_valid` asks once too: a session is not retried
        if client is None:
            raise ValueError("the agentic optimizer needs a model client")
        for label, value, kinds in (("session_s", session_s, (int, float)),
                                    ("max_tries", max_tries, (int,)),
                                    ("try_items", try_items, (int,))):
            if isinstance(value, bool) or not isinstance(value, kinds) or value <= 0:
                raise ValueError(f"the agentic optimizer's {label} must be a positive "
                                 f"{'number' if float in kinds else 'integer'}, not {value!r}")
        if not isinstance(session_memory, bool):
            raise ValueError("the agentic optimizer's session_memory must be true or false, "
                             f"not {session_memory!r}")
        #: Whether a session is told of the sessions before it and may leave its notes.
        self.session_memory = session_memory
        self._client = client
        #: Seconds one session may run, tries it may make, items one try may name.
        self.session_s = float(session_s)
        self.max_tries = int(max_tries)
        self.try_items = int(try_items)
        #: The last session's record (`SESSION_EVENT`), for a caller that reads it.
        self.last_session: dict[str, Any] = {}
        #: The request context of the last session on each parent, for a reopened one.
        self._contexts: dict[str, ProposalContext] = {}
        #: The round's analysis (``ProposalContext.analysts`` on; `_analysed`), for the
        #: loop to journal; ``None`` when no analyst ran.
        self.last_analysis: dict[str, Any] | None = None
        self._workdir: Any = None

    def bind_model(self, model: Any, *, workdir: Any = None) -> None:
        """The run's optimizer route, with tools: the session is an agent's."""
        self._client, self._workdir = model, workdir
        self.__dict__.pop("_analyst_stage", None)

    def _analysed(self, ctx: ProposalContext) -> ProposalContext:
        """``ctx`` with the round's analysis, when the run has analysts on: the stage
        the autoresearch proposer runs before its request (its own code, on this
        optimizer's model without tools), over the parent's train records. Made once
        for all sessions of the round on a parent (keyed without the generation, which
        each session moves) and kept in the run's folder, so a session after a stop
        reuses it. A stage with a failed call is a failed round, not fewer findings."""
        from dataclasses import replace

        from .random_optimizer import AutoresearchOptimizer

        self.last_analysis = None
        if not (ctx.analysts and ctx.item_records):
            return ctx
        stage = self.__dict__.get("_analyst_stage")
        if stage is None:
            stage = self._analyst_stage = AutoresearchOptimizer(self._client)
            stage.bind_model(self._client, workdir=self._workdir)
        stage.trace_path, stage.last_analysis = self.trace_path, None
        try:
            analysis = stage._round_analysis(replace(ctx, generation=0))
        finally:
            # What a stopped stage had made and paid, for the loop to journal.
            self.last_analysis = stage.last_analysis
        self.last_analysis = analysis
        failed = [str(part["error"]) for name in ("batches", "merges")
                  for part in (analysis or {}).get(name) or () if part.get("error")]
        if failed:
            raise SessionFailed(f"the analyst stage failed ({len(failed)} call(s)), so no "
                                f"session ran: {failed[0]}")
        return replace(ctx, analysis=analysis)

    @staticmethod
    def _sealed(client: Any) -> tuple[Any, tuple[str, ...]]:
        """``client`` on the route its sealed session takes, and the session's tools: the
        shell on the dsh backend, Claude Code's own Read and Bash on ``claude_code``
        (`workspace.for_sealed_step`). Raises `workspace.WorkspaceError` when the route
        cannot run a sealed session."""
        from refactory_dsh import workspace as workspaces

        route = client.route() if callable(getattr(client, "route", None)) else {}
        tools = (workspaces.CLAUDE_CODE_TOOLS if route.get("worker_backend") == "claude_code"
                 else workspaces.SEALED_TOOLS)
        return workspaces.for_sealed_step(client, NODE, True, tools), tuple(tools)

    def session_refusal(self, client: Any) -> str:
        """Why a session cannot run sealed on ``client``'s route on this machine, or ""
        (``Loop._check_optimizer_route`` refuses the run with it): never run with less."""
        from refactory_dsh import seal
        from refactory_dsh import workspace as workspaces

        ok, why = seal.available()
        if not ok:
            return (f"the {self.name} optimizer runs its agent in a sealed workspace, and "
                    f"the seal cannot run here: {why}")
        try:
            self._sealed(client)
        except workspaces.WorkspaceError as exc:
            return f"the {self.name} optimizer runs its agent in a sealed workspace: {exc}"
        return ""

    # ── one proposal ───────────────────────────────────────────────────────
    def propose(self, ctx: ProposalContext, n: int,
                parents: Sequence[Candidate]) -> list[Proposal]:
        """One session against the parent the request names, and the change it submits.
        Raises `SessionFailed` when it submits none (module docstring)."""
        bench = self.workbench
        if bench is None:
            raise SessionFailed("the agentic optimizer works inside an outer loop, which "
                                "lends it the run's checks and train evaluation; it has none")
        if not parents:
            return []
        parent = next((p for p in parents if p.id == ctx.parent), parents[0])
        ctx = self._analysed(ctx)
        self._contexts = {**dict(list(self._contexts.items())[-7:]), parent.id: ctx}
        answer = self._run(ctx, parent)
        # ``None``: the session answered that no change is worth judging.
        return [answer] if answer is not None else []

    def ended_round(self, events: Sequence[Mapping[str, Any]],
                    parent: Candidate) -> tuple[list[Proposal], str] | None:
        """The answer of the round's session, when the journal holds it as ended: the
        change it submitted (read again from what the run kept of it), none when it
        answered that no change is worth judging, or the failure it ended on. A session
        the stop itself cut off wrote no record, and one the run's budget or a person's
        stop ended is not its answer: ``None``, the session is run again."""
        from .agentic_workspace import SubmissionError, submitted

        record = next((event for event in events if event.get("event") == SESSION_EVENT
                       and not event.get("reopened")), None)
        if record is None or record.get("cut_off") or self.workbench is None:
            return None
        if record.get("outcome") == "proposal":
            kept = self.workbench.session_file(str(record.get("session")), SUBMISSION)
            try:
                return [submitted(kept.read_text(), parent.id)], ""
            except (OSError, SubmissionError):
                return None
        if record.get("outcome") == "no_change":
            return [], ""
        return ([], str(record["failed_as"])) if record.get("failed_as") else None

    def repair(self, ctx: ProposalContext, proposal: Proposal, reasons: Sequence[str],
               parent: Candidate) -> Proposal | None:
        """A refused change goes back to the proposer: a reopened session, shorter than a
        first one (`REOPENED_SHARE` of its working time and tries), in a fresh workspace
        with the refused edits applied and the exact ``reasons``; the change it submits,
        or ``None`` when it submits none (recorded in its session record). The caller
        bounds how often (`Optimizer.repair_refused`) and validates the fix as a proposal."""
        if self.workbench is None:
            return None
        try:
            answer = self._run(self._contexts.get(parent.id, ctx), parent,
                               reopened=(proposal, [str(reason) for reason in reasons]))
        except SessionFailed:
            return None
        # The refused change again is no fix: it would only be refused again.
        return None if answer is None or _same(answer.steps, proposal.steps) else answer

    def _run(self, ctx: ProposalContext, parent: Candidate,
             reopened: tuple[Proposal, list[str]] | None = None) -> Proposal | None:
        """One session against ``parent`` (reopened on a refused change, or a first one),
        journaled and recorded however it ends; the change it submits, or ``None`` when
        it answered that no change is worth judging (where the run takes that answer)."""
        bench = self.workbench
        folder = bench.session_dir()
        share = REOPENED_SHARE if reopened is not None else 1.0
        budgets = {"session_s": self.session_s * share,
                   "max_tries": max(1, int(self.max_tries * share)),
                   "try_items": self.try_items}
        record: dict[str, Any] = {
            "session": bench.relative(folder), "parent": parent.id, "outcome": "none",
            "budgets": budgets,
            **({"reopened": {"edits": reopened[0].steps, "reasons": reopened[1]}}
               if reopened is not None else {})}
        try:
            return self._session(ctx, parent, folder, record, reopened)
        except SessionFailed as exc:
            record["reason"] = str(exc)
            # What the round is recorded as (`ended_round`, for a run that goes on).
            record["failed_as"] = f"{type(exc).__name__}: {exc}"
            raise
        except BaseException as exc:
            record.setdefault("ended", "failed")
            record["reason"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, Exception) and not isinstance(exc, BudgetExhausted):
                record["failed_as"] = record["reason"]
            else:  # the run's budget or a stop ended it: not its answer
                record["cut_off"] = True
            raise
        finally:
            self.last_session = record
            (folder / "session.json").write_text(json.dumps(record, indent=2, default=str))
            bench.journal(SESSION_EVENT, **record)
            self.record_call(kind=SESSION_EVENT, epoch=ctx.epoch, generation=ctx.generation,
                             **record)

    def _session(self, ctx: ProposalContext, parent: Candidate, folder: Path,
                 record: dict[str, Any],
                 reopened: tuple[Proposal, list[str]] | None = None) -> Proposal | None:
        from refactory_dsh import workspace as workspaces

        try:
            client, tools = self._sealed(self._client)
        except workspaces.WorkspaceError as exc:
            record["ended"] = "failed"
            raise SessionFailed(f"its session cannot run sealed: {exc}") from exc
        route = client.route() if callable(getattr(client, "route", None)) else {}
        context = client.context() if callable(getattr(client, "context", None)) else {}
        runtime_root = (context or {}).get("runtime_root")
        try:
            with workspaces.dispatched(
                    folder, NODE, "scratch", route=route, tools=tools,
                    runtime_root=Path(runtime_root) if runtime_root else None) as place:
                try:
                    return self._work(ctx, parent, folder, record, place, client, reopened)
                finally:
                    if not record.get("left_running"):
                        # What the run keeps is in ``folder``; the workspace itself goes.
                        shutil.rmtree(place.path, ignore_errors=True)
        except workspaces.WorkspaceError as exc:
            record["ended"] = "failed"
            raise SessionFailed(f"its workspace could not be prepared: {exc}") from exc

    def _turn(self, session: Session, place: Any, client: Any, prompt: str, folder: Path,
              think_s: float, tokens: dict[str, Any], *,
              until: float | None = None) -> dict[str, Any]:
        """One completion in the workspace ``place`` while the session's commands are
        answered: how it ``ended`` (``done``, ``wall``, ``budget``, ``failed``), which
        clock was ``over`` (``session_s``: its ``think_s`` of working time, the waits for
        a try or a step run not counted; ``wall``: the wall over the whole turn), its
        ``reply`` or ``error``, the run's budget when that was ``spent``, and whether
        its worker is still ``alive``. ``tokens`` is counted toward the run's budget as
        it goes (``used``, and when they were first ``seen``). ``until`` ends the turn's
        wall no later than that moment (``time.monotonic()``): a turn inside the wall of
        the one before it."""
        from refactory_dsh import workspace as workspaces

        session.begin(think_s)
        wall_s = session.overall_s()
        if until is not None and session.ends_at is not None:
            session.ends_at = min(session.ends_at, until)
            wall_s = max(0.0, session.ends_at - time.monotonic())
        cancel = threading.Event()
        if callable(getattr(client, "with_command_wall", None)):
            # Its commands wait for the run's answer (a try takes as long as the pipeline
            # does): the shell tool waits for one as long as the turn may last, so a
            # command stays in the foreground and the agent has nothing to poll. The two
            # that answer only when their run ends wait that long whatever the call asks.
            client = client.with_command_wall(int(wall_s + GRACE_S) + 1, (TRY, RUN_STEP))
        if callable(getattr(client, "with_wall", None)):
            client = client.with_wall(max(1, int(wall_s) + 1))
        if callable(getattr(client, "with_cancellation", None)):
            client = client.with_cancellation(cancel)
        answer: dict[str, Any] = {}

        def run() -> None:
            try:
                answer["reply"] = workspaces.ask(place, client, prompt, workdir=folder)
            except BaseException as exc:  # noqa: BLE001 - judged by the caller below
                answer["error"] = exc

        worker = threading.Thread(target=run, name="agentic-session", daemon=True)
        worker.start()
        ended, over = "done", ""
        counted = time.monotonic()
        spent: BaseException | None = None
        try:
            while worker.is_alive():
                if session.left() <= 0:
                    ended, over = "wall", "session_s"
                    break
                if time.monotonic() >= session.ends_at:
                    ended, over = "wall", "wall"
                    break
                if time.monotonic() - counted >= ACCOUNT_S:
                    # The session's own tokens count toward the run's budget as it goes.
                    counted = time.monotonic()
                    tokens["used"] = self.workbench.account(folder, check=False)
                    if tokens["used"]["tokens"] is not None:
                        tokens["seen"] = "during the session"
                    self.workbench.account(folder)
                session.serve()
                worker.join(POLL_S)
        except BudgetExhausted as exc:
            ended, spent = "budget", exc
        finally:
            if worker.is_alive():
                # Its time is over, the run's budget is spent, or the run is stopping: no
                # more commands, and the completion is told to stop.
                cancel.set()
                session.closed = (
                    f"the run's budget is spent ({spent})" if spent is not None else
                    f"this session's {think_s:g} working seconds are over" if over == "session_s"
                    else f"this session's {wall_s:g} seconds are over")
                until = time.monotonic() + GRACE_S
                while worker.is_alive() and time.monotonic() < until:
                    session.serve()  # each is answered that its time is over
                    worker.join(POLL_S)
        try:
            # A try still running when the turn ends is waited for: it ends at the
            # session's wall at the latest, and nothing of the session is read before.
            session.settle()
        except BudgetExhausted as exc:
            if spent is None:
                ended, spent = "budget", exc
        if spent is None and not worker.is_alive():
            # Once more now that it has ended: a worker that reports its tokens only at
            # its end (a native backend's estimate) is counted here, and a budget it
            # passed ends the run at this check.
            last = self.workbench.account(folder, check=False)
            if last["tokens"] is not None and tokens["used"]["tokens"] is None:
                tokens["seen"] = "at its end only"
            tokens["used"] = last
            try:
                self.workbench.account(folder)
            except BudgetExhausted as exc:
                ended, spent = "budget", exc
        error = answer.get("error")
        if ended == "done" and error is not None:
            ended, over = ("wall", "wall") if _timed_out(error) else ("failed", "")
        return {"ended": ended, "over": over, "reply": answer.get("reply"), "error": error,
                "spent": spent, "alive": worker.is_alive()}

    def _hand_back(self, ctx: ProposalContext, session: Session, place: Any, client: Any,
                   folder: Path, tokens: dict[str, Any], *, left_s: float,
                   wall_ends: float | None) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
        """Give the session the result of the last try of the change it submitted, when
        that result never reached its agent (`Session.unread_try`): one more turn, in what
        is left of its working time (``left_s``) and inside its wall (``wall_ends``), in
        which it may keep, change or withdraw its submission. Once per session.

        ``None`` when there is nothing to hand back: no submission, no such try, or a try
        of other edits than the ones submitted. Else what the session's record says of
        it, and the turn when one ran: the ``try``, whether its result was ``read``, and
        ``why`` not (the try failed, a budget of the session was spent, or the turn
        failed), in which case the submission stands as it was; with a turn, the working
        seconds it had (``left_s``), whether it continued the session's own
        ``conversation`` (``continued``; ``new`` where the backend cannot, and the turn's
        prompt says what it is given either way), how it ``ended``, what became of the
        ``submission`` (``kept``, ``changed``, ``withdrawn``, or ``unreadable``), and a
        try still running as it ended, whose result nobody read (``later_try_not_read``)."""
        from refactory_dsh import workers

        late = session.unread_try()
        try:
            before = session.submission()
        except SubmissionError:
            return None
        if late is None:
            return None
        summary = next(s for s in session.tries if s["try"] == late["try"])
        if not _same(summary["edits"], before.steps):
            return None
        said: dict[str, Any] = {"try": late["try"], "read": False}
        if summary.get("timed_out"):
            said["why"] = "the session's wall ended during the try"
        elif summary.get("error") or not summary.get("exit_ok"):
            said["why"] = f"the try failed: {summary.get('error') or 'its run did not end well'}"
        elif left_s < HAND_BACK_MIN_S:
            said["why"] = (f"{max(0.0, left_s):.0f} seconds of the session's working time were "
                           f"left, fewer than the {HAND_BACK_MIN_S:.0f} a turn is started with")
        elif wall_ends is not None and wall_ends - time.monotonic() < HAND_BACK_MIN_S:
            said["why"] = (f"{max(0.0, wall_ends - time.monotonic()):.0f} seconds of the "
                           f"session's wall were left, fewer than the {HAND_BACK_MIN_S:.0f} a "
                           "turn is started with")
        if "why" in said:
            return said, None
        # The same conversation where the backend can continue it (DSH's own sessions);
        # the prompt says what the turn is given either way.
        route = client.route() if callable(getattr(client, "route", None)) else {}
        earlier = (workers.last_session(folder, str(getattr(client, "_node_id", "") or ""))
                   if route.get("worker_backend") == "dsh" else None)
        continued = earlier is not None
        prompt = HANDED_BACK.format(
            mode=ctx.mode_name, number=late["try"], submission=SUBMISSION, submit=SUBMIT,
            output=late["output"].rstrip(), minutes=max(1, round(left_s / 60)),
            tries=session.max_tries - len(session.tries),
            notes=(f", or leave in it `{session_memory.LEARNED}` and no `edits`"
                   if session.memory else ""))
        (folder / "handed_back_prompt.md").write_text(prompt)
        session.answered = None
        turn = self._turn(session, place, client.with_resume(earlier) if continued else client,
                          prompt, folder, left_s, tokens, until=wall_ends)
        (folder / "handed_back_reply.md").write_text(str(turn["reply"] or ""))
        said.update(left_s=round(left_s, 1), conversation="continued" if continued else "new",
                    ended=turn["ended"])
        if turn["ended"] == "failed":
            said["why"] = f"the turn failed: {type(turn['error']).__name__}: {turn['error']}"
        else:
            try:
                after = session.submission()
                kept = "kept" if _same(after.steps, before.steps) else "changed"
            except SubmissionError:
                kept = ("withdrawn" if session.withdrew()
                        or not (place.path / SUBMISSION).exists() else "unreadable")
            said.update(read=True, submission=kept)
        later = session.unread_try()
        if later is not None:
            said["later_try_not_read"] = later["try"]
        return said, turn

    def _work(self, ctx: ProposalContext, parent: Candidate, folder: Path,
              record: dict[str, Any], place: Any, client: Any,
              reopened: tuple[Proposal, list[str]] | None = None) -> Proposal | None:
        """The session in its prepared workspace ``place``: fill it (with the refused
        change applied, for a reopened one), run the agent while answering its commands,
        keep what the run keeps, and read the submission."""
        think_s, max_tries = record["budgets"]["session_s"], record["budgets"]["max_tries"]
        session = Session(
            place.path, bench=self.workbench, parent=parent, mode_id=ctx.mode_name,
            catalogue=list(ctx.catalogue), reference=ctx.workspace_reference(),
            protected=tuple(ctx.protected),
            graders=tuple(ctx.graders), frozen=tuple(ctx.frozen),
            max_tries=max_tries, try_items=self.try_items,
            at_once=self.workbench.items_at_once(parent), memory=self.session_memory,
            no_change=self.workbench.accepts_no_change(),
            think_s=think_s, grace_s=GRACE_S, analysis=ctx.analysis)
        session.build()
        start = ""
        if reopened is not None:
            # The refused change, applied when the run's own checks let it be: the
            # pipeline the session starts from; the reasons, as the run gave them.
            refused_change, reasons = reopened
            applied = session.reopen(refused_change, reasons)
            record["reopened"]["applied"] = applied
            start = REOPENED.format(
                applied=(f"Its edits are applied here (`{EDITS}`), so `pipeline/` shows the "
                         "changed pipeline." if applied else
                         "Its edits could not be applied here, so `pipeline/` shows the "
                         "parent."),
                refused=REFUSED_CHANGE, reasons="\n".join(f"- {reason}" for reason in reasons))
        prompt = INSTRUCTIONS.format(
            task=str((ctx.strategy or {}).get("purpose") or DEFAULT_TASK), start=start,
            mode=ctx.mode_name, reference=REFERENCE, graph_op=GRAPH_OP, try_=TRY,
            run_step=RUN_STEP_OFFER.format(run_step=RUN_STEP) if session.step_records() else "",
            reset=RESET,
            earlier=((EARLIER.format(summary=session_memory.SUMMARY) if session.earlier else "")
                     + (ANALYSED.format(analysts=ANALYSTS) if session.analysis is not None
                        else "")),
            learned=((LEARNED.format(field=session_memory.LEARNED) if session.memory else "")
                     + (NO_CHANGE if session.no_change else "")),
            submission=SUBMISSION, submit=SUBMIT, minutes=max(1, round(think_s / 60)),
            max_tries=max_tries, try_items=self.try_items)
        (folder / "prompt.md").write_text(prompt)
        record["sandbox"] = place.describe()["sandbox"]
        record["budgets"]["wall_s"] = round(session.overall_s(), 1)
        tokens: dict[str, Any] = {"used": {"tokens": None, "status": "unavailable"},
                                  "seen": "never: its worker reported none"}
        started = time.monotonic()
        turn = self._turn(session, place, client, prompt, folder, think_s, tokens)
        ended, error, spent = turn["ended"], turn["error"], turn["spent"]
        waited = session.waited
        #: The session's one further turn, when it gets one: the try of its submission
        #: handed back, or the last turn of a session that left edits and no submission.
        last: dict[str, Any] | None = None
        settled = ended in ("done", "wall")
        back = self._hand_back(ctx, session, place, client, folder, tokens,
                               left_s=session.left(), wall_ends=session.ends_at) if settled else None
        if back is not None:
            record["handed_back"], last = back
            if last is not None:
                waited += session.waited
                spent = last["spent"]
        elif (settled and spent is None and not turn["alive"] and session.edits
                # A reopened session that left the refused change as it was has withdrawn.
                and not (reopened is not None and _same(session.edits, reopened[0].steps))
                # So has one whose submission holds its notes and no change.
                and not session.withdrew()):
            try:
                session.submission()
            except SubmissionError as exc:
                # Edits applied and nothing submitted: one short turn to submit or to
                # withdraw. Its tries are over, and nothing is submitted for it.
                session.last_turn = True
                asked = LAST_TURN.format(
                    mode=ctx.mode_name, count=len(session.edits), edits=EDITS, why=exc,
                    how="its working time ended" if ended == "wall" else "it ended",
                    minutes=max(1, round(min(think_s, LAST_TURN_S) / 60)),
                    notes=(f", or one holding `{session_memory.LEARNED}` and no `edits`"
                           if session.memory else "")
                    + (" (or the answer that no change is worth judging, as `README.md` "
                       "has it)" if session.no_change else ""),
                    submission=SUBMISSION, submit=SUBMIT)
                (folder / "last_turn_prompt.md").write_text(asked)
                last = self._turn(session, place, client, asked, folder,
                                  min(think_s, LAST_TURN_S), tokens)
                waited += session.waited
                spent = last["spent"]
                (folder / "last_turn_reply.md").write_text(str(last["reply"] or ""))
                record["last_turn"] = {
                    "why": str(exc), "ended": last["ended"],
                    **({"error": f"{type(last['error']).__name__}: {last['error']}"}
                       if last["error"] is not None else {})}
        used, seen = tokens["used"], tokens["seen"]
        record.update(
            ended=ended, seconds=round(time.monotonic() - started, 1),
            # Of those, the seconds it waited for a try or a step run: not its working time.
            waited_s=round(waited, 1),
            tries=len(session.tries), step_runs=len(session.step_runs),
            edits_applied=list(session.edits),
            # The session's own tokens as its worker reported them, and when the run
            # could first count them toward its budget.
            tokens=used["tokens"], token_status=used["status"], tokens_counted=seen,
            budget_hit=sorted({*([turn["over"]] if ended == "wall" else []),
                               *(["run budget"] if ended == "budget" else []),
                               *session.budget_hits}),
            **({"command_failures": list(session.failures)} if session.failures else {}),
            **({"left_running": True} if turn["alive"] or (last or {}).get("alive") else {}))
        if session.learned():
            # Its own words for the sessions after it: kept whatever it submitted.
            record[session_memory.LEARNED] = session.learned()
        (folder / "reply.md").write_text(str(turn["reply"] or ""))
        record["kept"] = session.keep(folder)
        if spent is not None:
            raise spent  # the run's own budget: the loop ends the run on it
        if ended == "failed":
            if isinstance(error, BudgetExhausted) or not isinstance(error, Exception):
                raise error  # the run's own budget, or a person's stop: the loop's to handle
            raise SessionFailed(f"the session failed: {type(error).__name__}: {error}")
        stopped = (last or {}).get("error")
        if stopped is not None and (isinstance(stopped, BudgetExhausted)
                                    or not isinstance(stopped, Exception)):
            raise stopped  # the same, in its further turn
        how = "its wall clock ended" if ended == "wall" else "the session ended"
        # A turn the provider or the wire ended is a fault, however it came back: as
        # the further turn's error, or as an error line in place of a reply. Only a
        # session that had its say can have "submitted nothing".
        fault = (f"{type(stopped).__name__}: {stopped}" if stopped is not None else
                 next((said for said in map(_fault_said, (turn["reply"], (last or {}).get("reply")))
                       if said), ""))
        used = (f" (its {max_tries} tries were spent)"
                if "max_tries" in session.budget_hits else "")
        answer = session.no_change_answer()
        if answer is not None:
            # Its answer, not a failed round: no change is judged, and nobody asks again.
            record.update(outcome="no_change", no_change=answer)
            return None
        try:
            proposal = session.submission()
        except SubmissionError as exc:
            if fault:
                record["ended"] = "failed"
                raise SessionFailed(f"the session failed: {fault}") from None
            raise NothingSubmitted(
                f"{how} and {exc}{used}"
                + ("; given a last turn to submit or withdraw, it submitted nothing"
                   if last is not None else "")) from None
        # The run's own checks, once more: what they refuse is handed to the loop as it
        # is, which refuses it, records it and sends it back as any refused change.
        refused = session.refusal(proposal)
        record.update(submitted=proposal.steps, tried=session.tried(proposal.steps),
                      submitted_is_applied=session.is_applied(proposal.steps),
                      submission_checks=session.checks)
        record["outcome"] = "proposal"
        if refused:
            record["refused"] = refused
            record["reason"] = (f"{how} and the session's last check refused its submission; "
                                "it goes to the loop as it is")
        elif ended == "wall":
            record["reason"] = "its wall clock ended; the submission as it stood was taken"
        return proposal


#: A reply that is an error line and no answer: how Claude Code and the DSH runner hand
#: back a request the provider or the wire refused, when they do not raise.
_ERROR_LINE = re.compile(
    r"\A\s*(?:api error\b|error:\s|transport:\s|connection (?:error|refused)\b|"
    r"request timed out\b|(?:read |connect )?time(?:d )?out\b)", re.I)


def _fault_said(reply: Any) -> str:
    """The provider's or the wire's failure that ``reply`` is, when a worker returned it
    as the turn's text; "" for a reply that is the session's own."""
    from refactory_dsh import model as models

    text = str(reply or "").strip()
    if not text or len(text) > 2000:
        return ""
    if _ERROR_LINE.match(text) and (
            models.failure_kind(text) == "transport" or models.is_infrastructure_failure(text)
            or re.search(r"(?<!\d)(?:408|429|5\d\d)(?!\d)|timed? ?out|refused", text, re.I)):
        return text[:500]
    return ""


def _same(one: Sequence[Any], other: Sequence[Any]) -> bool:
    """Whether two lists of edits are the same edits in the same order."""
    return (json.dumps(list(one), sort_keys=True, default=str)
            == json.dumps(list(other), sort_keys=True, default=str))


def _timed_out(error: BaseException) -> bool:
    """Whether a session's error is its wall clock ending, as the model client says it."""
    import subprocess

    from refactory_dsh import model

    return isinstance(error, (model.CompletionTimeout, model.DeclaredTimeout,
                              subprocess.TimeoutExpired))
