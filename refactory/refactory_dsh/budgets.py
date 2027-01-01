"""One durable resource ledger shared by a run and its owned workers.

Elapsed limits are checked between nodes and while owned model processes run.
Token limits are checked at provider usage boundaries: an in-flight provider
request can overshoot by that request's usage. A backend without usage telemetry
must refuse a token-limited launch; absence is never measured zero. Only DSH's own
sign that a worker failed to start, before any request, counts it as zero
(``STARTUP_FAILED``); a worker a stop ended mid-request is estimated where its node's
measured workers allow (:meth:`RunBudget.record_usage`).

A cost limit (``max_cost_usd``) is checked at the same boundaries, on the dollars
the workers' receipts come to at list prices (``prices``). A call whose price is
unknown is refused before it starts; an unknown cost is never $0, but a worker whose DSH
failed to start made no request, so it costs $0 as it counts zero tokens. Work about to
start can hold part of the limit (``RunBudget.reserve_cost``), so concurrent
starters cannot all begin when only one more fits. ``validation_reserve_usd`` keeps
part of it for final validation. Unlike the time and token reserves, its line, the limit
less the reserve, starts nothing new but cuts no call already running: such a call
finishes on the reserve, and what it spends past the line is recorded
(``past_line_usd``); only the whole limit cuts a call mid-request. A search reads that
line (``RunBudget.at_work_line``) to let its running work finish rather than cut it. A
worker a limit's own stop, refactory's own cancel, or its own timeout or the harness
backstop ends mid-request is charged an estimate from its node's measured workers
(``RunBudget.record_usage``), never the partial cost its receipt measured, so the stop
does not leave final validation an unknown cost. With nothing to estimate from, a cancel
keeps that partial cost ($0 when no request of its own had finished), marked as possibly
short, since a fork ends its sibling branches as routine work and must not stop the run.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import contextvars
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Iterable, Iterator, Mapping
import uuid

from refactory_dsh import prices


LEDGER = Path(".refactory/resource-usage.json")
ENV_LEDGER = "REFACTORY_BUDGET_LEDGER"


#: The ledger of the run whose graph this thread walks (`charging`).
_CHARGING: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "refactory_charging_ledger", default=None)


@contextmanager
def charging(budget: Any) -> Iterator[None]:
    """Inside it, a model client built with no ledger of its own is bound to ``budget``'s
    (`charged_ledger`, read by `model.DshModelClient`), so its calls are checked against
    the run's limits before each starts and charged to the run. The walker walks a graph
    inside it, so code of the run that builds its own client in the walker's process (a
    Task scorer that asks a judge, `pairwise_judge.judge_scorer`) is checked as the run's
    agents are; an op's own process has the ledger in its environment (``ENV_LEDGER``).
    A thread the walk starts runs in a copy of the walk's context. Nothing changes without
    a budget."""
    if budget is None or getattr(budget, "path", None) is None:
        yield
        return
    token = _CHARGING.set(str(budget.path))
    try:
        yield
    finally:
        _CHARGING.reset(token)


def charged_ledger() -> str | None:
    """The ledger `charging` binds new model clients to here; ``None`` outside it."""
    return _CHARGING.get()


#: What a work-phase stop adds to its reason when a validation reserve is held back:
#: the search ended there so the final scoring (``final_validation``) can spend it. A cost
#: stop says it only while what is priced is short of the whole ``max_cost_usd``; past it,
#: the work running at the line spent the reserve, and the stop says so (``RESERVE_SPENT``).
RESERVE_RETAINED = " (final validation reserve retained)"
#: The limits whose line :meth:`RunBudget.checkpoint` stops work at, as its stop names
#: them (``BudgetExhausted.limit``).
LIMITS = ("time", "tokens", "cost")
#: What ended a worker before it answered, as the model client names it
#: (``workers.account_usage``'s ``ended_by``): a limit's stop (one of ``LIMITS``) or
#: refactory's own cancel (``CANCELLED``: Ctrl-C, a fork ending its sibling branches, a
#: gate answer that took too long) ended it while it ran, so its receipt misses the
#: request in flight; or its DSH failed to start (``STARTUP_FAILED``), so it made no
#: request. Under a token limit the ledger estimates the first where it can and counts
#: the second as 0 tokens, and under a cost limit as $0 (:meth:`RunBudget.record_usage`).
CANCELLED = "cancelled"
STARTUP_FAILED = "startup_failed"
#: The bases of a worker's tokens that its receipt did not fully measure (a ledger
#: worker's ``token_basis``): what it measured before a mid-request end plus one more
#: request, the largest measured worker of its node when it measured nothing, or none at
#: all when its DSH failed to start. ``CANCELLED_UNBOUNDED`` marks a worker our own cancel
#: ended mid-request with nothing to estimate from: it keeps the partial total it
#: measured, which may be short (`cancelled_unbounded`). Under a cost limit the first two
#: are also the bases of a worker's estimated cost (a ledger worker's ``cost_basis``), and
#: ``CANCELLED_UNBOUNDED`` marks a partial cost kept the same way (`cancelled_partial`),
#: and ``STARTUP_BASIS`` a failed start's $0.
PARTIAL_BASIS = "partial + one request"
PEER_BASIS = "peer max"
STARTUP_BASIS = "startup failed before any request"
CANCELLED_UNBOUNDED = "cancelled, partial only"
#: How the cost limit's stop begins its reason.
COST_STOP = "cost budget exhausted"
#: The cost limit's stop while spend short of it has no price.
COST_UNAVAILABLE = "cost unavailable; cost-limited work cannot continue"
#: How a hold id taken without a cost limit begins: it held nothing, and settles to 0.
UNCAPPED_HOLD = "uncapped-"
#: Slack for float sums of dollars: ten holds of $0.10 fit a $1 limit.
COST_TOLERANCE = 1e-9
#: What the whole cost limit's stop adds to its reason when work running at the dollar
#: work line spent the reserve (``past_line_usd``), or part of it, so the final scoring
#: found less of it than was kept: ``.format(spent=..., reserve=...)``.
RESERVE_SPENT = " (the reserve went to work running at the line: ${spent:.2f})"
RESERVE_PART_SPENT = " (${spent:.2f} of the ${reserve:.2f} reserve went to work running at the line)"
#: What ends a worker while it runs, its receipt missing the request in flight, as a
#: cost-limited ledger counts it (``workers.account_usage``'s ``ended_by``): a limit's stop
#: (one of ``LIMITS``), refactory's own cancel (``CANCELLED``), or the call's own time
#: running out, at its timeout or its wall (``TIMED_OUT``) or at the harness backstop
#: (``BACKSTOP``). Under a cost limit such a worker is charged an estimate, never what it
#: measured (``RunBudget.record_usage``), and with nothing to estimate from its cost is
#: unknown, but for a cancel's, which keeps what it measured ($0 when it measured nothing),
#: marked (``CANCELLED_UNBOUNDED``). One ended any other way, by another refusal or a failure
#: included, keeps what it measured. A token limit estimates only a limit's stop and a
#: cancel.
TIMED_OUT = "timed_out"
BACKSTOP = "harness_backstop"
MID_REQUEST = (*LIMITS, CANCELLED, TIMED_OUT, BACKSTOP)


def cost_stop(reason: str | None) -> bool:
    """Whether ``reason`` is the cost limit's stop, as :meth:`RunBudget.checkpoint` words
    it (``COST_STOP``, with whatever it adds, or ``COST_UNAVAILABLE``): for a caller that
    has only the reason a run recorded, not the stop (``BudgetExhausted.limit``)."""
    text = str(reason or "")
    return text.startswith(COST_STOP) or text == COST_UNAVAILABLE


class BudgetExhausted(RuntimeError):
    """Required work did not fit; no success or validation is implied.

    ``limit`` names the limit (one of ``LIMITS``) when the stop is a limit reaching its
    line (:meth:`RunBudget.checkpoint`), and is ``None`` for every other refusal (usage
    or cost that is unknown, a backend without telemetry, an unpriced route). Code keys
    off it; the message is for people."""

    def __init__(self, reason: str, *, limit: str | None = None) -> None:
        super().__init__(reason)
        self.limit = limit


class _UnmeteredModel:
    """Keep deterministic use possible, but refuse an unaccountable completion."""

    def __init__(self, model: Any, budget: Any) -> None:
        self._model = model
        self._budget = budget

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def with_budget(self, budget: Any) -> Any:
        return type(self)(self._model, budget)

    def with_tool_policy(self, policy: str) -> Any:
        """The inner model with ``policy``, still behind this guard."""
        inner = getattr(self._model, "with_tool_policy", None)
        return type(self)(inner(policy) if callable(inner) else self._model, self._budget)

    def with_step_route(self, step_route: Any) -> Any:
        """The inner model on a step's own route, still behind this guard."""
        inner = getattr(self._model, "with_step_route", None)
        if not callable(inner):
            raise ValueError("the model client cannot take a step's own route")
        return type(self)(inner(step_route), self._budget)

    def for_node(self, node_id: str, role: str = "worker") -> Any:
        route = getattr(self._model, "for_node", None)
        model = route(node_id, role=role) if callable(route) else self._model
        return type(self)(model, self._budget)

    def complete(self, prompt: str, *, system: str = "", workdir: Any = None, **workspace: Any) -> str:
        self._budget.require_usage_capability(False)
        priced = getattr(self._budget, "require_priced_route", None)
        if callable(priced):
            priced(None)
        raise BudgetExhausted("custom model lacks shared token accounting")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Identical resource controls for the direct authoring entry points."""
    parser.add_argument("--max-elapsed-s", type=float, default=None, help="shared elapsed seconds, including nested work and validation")
    parser.add_argument("--max-tokens", type=int, default=None, help="shared tokens; requires provider usage telemetry")
    parser.add_argument("--validation-reserve-s", type=float, default=0, help="elapsed seconds retained for required final validation")
    parser.add_argument("--validation-reserve-tokens", type=int, default=0, help="tokens retained for required final validation")
    parser.add_argument("--warn-tokens", type=int, default=None,
                        help="per-step token warning threshold; emits a run_warning once per step (does not stop the run)")


def arguments(args: argparse.Namespace) -> dict[str, Any] | None:
    limits = ResourceLimits.from_dict(vars(args))
    return limits.to_dict() if limits.configured else None


def cancelled_unbounded(snapshot: dict[str, Any] | None) -> int:
    """How many workers of a ledger snapshot our own cancel ended mid-request with nothing
    to estimate their tokens from (``CANCELLED_UNBOUNDED``): each counts the partial
    total it measured, which may be short."""
    workers = (snapshot or {}).get("workers") or {}
    return sum(1 for entry in workers.values() if entry.get("token_basis") == CANCELLED_UNBOUNDED)


def cancelled_partial(snapshot: Mapping[str, Any] | None) -> tuple[frozenset[str], frozenset[str]]:
    """The workers of a ledger snapshot our own cancel ended mid-request with nothing to
    estimate from (``CANCELLED_UNBOUNDED``): those whose tokens are the partial total they
    measured (``token_basis``, as `cancelled_unbounded` counts them), and those whose cost
    is the partial cost they measured (``cost_basis``). Each may be short by the request
    that was in flight."""
    workers = (snapshot or {}).get("workers") or {}

    def marked(basis: str) -> frozenset[str]:
        return frozenset(w for w, entry in workers.items() if entry.get(basis) == CANCELLED_UNBOUNDED)

    return marked("token_basis"), marked("cost_basis")


@dataclass(frozen=True)
class ResourceLimits:
    max_elapsed_s: float | None = None
    max_tokens: int | None = None
    validation_reserve_s: float = 0
    validation_reserve_tokens: int = 0
    warn_tokens: int | None = None
    #: US dollars the run may spend at list prices (``prices``); unset, nothing is priced.
    max_cost_usd: float | None = None
    #: The part of ``max_cost_usd`` work leaves to final validation; set only with it. Its
    #: line refuses new calls, and calls running there finish on it (``checkpoint``).
    validation_reserve_usd: float | None = None

    def __post_init__(self) -> None:
        for name in ("max_elapsed_s", "max_tokens"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive or unset")
        cost = self.max_cost_usd
        if cost is not None and (isinstance(cost, bool) or not isinstance(cost, (int, float))
                                 or not math.isfinite(cost) or cost <= 0):
            raise ValueError("max_cost_usd must be a positive number of dollars or unset")
        for name in ("validation_reserve_s", "validation_reserve_tokens"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("max_tokens", "validation_reserve_tokens"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or int(value) != value):
                raise ValueError(f"{name} must be an integer")
        if self.warn_tokens is not None and (isinstance(self.warn_tokens, bool)
                or int(self.warn_tokens) != self.warn_tokens or self.warn_tokens <= 0):
            raise ValueError("warn_tokens must be a positive integer or unset")
        if self.max_elapsed_s is not None and self.validation_reserve_s >= self.max_elapsed_s:
            raise ValueError("validation_reserve_s must be less than max_elapsed_s")
        if self.max_tokens is not None and self.validation_reserve_tokens >= self.max_tokens:
            raise ValueError("validation_reserve_tokens must be less than max_tokens")
        reserve = self.validation_reserve_usd
        if reserve is not None:
            if (isinstance(reserve, bool) or not isinstance(reserve, (int, float))
                    or not math.isfinite(reserve) or reserve < 0):
                raise ValueError("validation_reserve_usd must be a finite nonnegative number of "
                                 "dollars or unset")
            if cost is None:
                raise ValueError("validation_reserve_usd is part of a cost limit; set max_cost_usd "
                                 "with it")
            if reserve >= cost:
                raise ValueError("validation_reserve_usd must be less than max_cost_usd")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ResourceLimits:
        return cls(**{name: values[name] for name in cls.__dataclass_fields__ if name in values})

    @property
    def configured(self) -> bool:
        return (self.max_elapsed_s is not None or self.max_tokens is not None
                or self.warn_tokens is not None or self.max_cost_usd is not None)

    def to_dict(self) -> dict[str, Any]:
        """The limits as a ledger, a run file or a report records them. ``max_cost_usd`` and
        ``validation_reserve_usd`` are left out while unset, so a run without a cost limit
        records what it did before the limit existed, and an older ledger's limits still
        compare equal."""
        values = asdict(self)
        for name in ("max_cost_usd", "validation_reserve_usd"):
            if values[name] is None:
                del values[name]
        return values


class RunBudget:
    """Cross-process, idempotent accounting; all descendants use the same path.

    A provider receipt's worker_id identifies one cumulative usage total. Report
    individual child totals or an inclusive parent total, never both. Calling
    record_usage repeatedly for one worker replaces its total rather than adding
    it again. A lock covers read/modify/write; the JSON replacement is atomic.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser().resolve()

    @classmethod
    def create(cls, workdir: Path, limits: ResourceLimits | dict[str, Any] | None = None) -> RunBudget:
        """A fresh owner must not silently inherit an old, possibly paused ledger."""
        ledger = cls(Path(workdir) / LEDGER)
        if isinstance(limits, dict):
            limits = ResourceLimits.from_dict(limits)
        with ledger._locked() as state:
            if state:
                raise ValueError("this directory already has a resource ledger; use a new run directory or explicit resume")
            state.update({"schema": 1, "limits": (limits or ResourceLimits()).to_dict(),
                          "started_at": time.time(), "elapsed_before_s": 0.0,
                          "workers": {}, "phase": "work", "exhausted": False,
                          "reason": None})
        return ledger

    @classmethod
    def open(cls, workdir: Path, limits: ResourceLimits | dict[str, Any] | None = None) -> RunBudget:
        ledger = cls(Path(workdir) / LEDGER)
        if isinstance(limits, dict):
            limits = ResourceLimits.from_dict(limits)
        with ledger._locked() as state:
            if not state:
                state.update({"schema": 1, "limits": (limits or ResourceLimits()).to_dict(),
                              "started_at": time.time(), "elapsed_before_s": 0.0,
                              "workers": {}, "phase": "work", "exhausted": False,
                              "reason": None})
            elif limits is not None and state["limits"] != limits.to_dict():
                raise ValueError("run resource limits are immutable; extend them explicitly before resume")
        return ledger

    @classmethod
    def from_path(cls, path: str | Path) -> RunBudget:
        ledger = cls(Path(path))
        if not ledger.path.is_file():
            raise ValueError(f"resource ledger does not exist: {ledger.path}")
        return ledger

    @classmethod
    def inherited(cls, model: Any = None) -> RunBudget | None:
        budget = getattr(model, "_budget", None)
        if budget is not None:
            return budget
        context = model.context() if callable(getattr(model, "context", None)) else {}
        path = context.get("budget_ledger") or os.environ.get(ENV_LEDGER)
        return cls.from_path(path) if path else None

    @contextmanager
    def _locked(self) -> Iterator[dict[str, Any]]:
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                state = json.loads(self.path.read_text()) if self.path.exists() else {}
                yield state
                pending = self.path.with_suffix(f".{os.getpid()}.tmp")
                pending.write_text(json.dumps(self._summary(state), indent=2, sort_keys=True) + "\n")
                pending.replace(self.path)
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    @property
    def limits(self) -> ResourceLimits:
        return ResourceLimits.from_dict(self.snapshot()["limits"])

    @staticmethod
    def _summary(state: dict[str, Any]) -> dict[str, Any]:
        workers = list(state.get("workers", {}).values())
        known = [entry for entry in workers if entry.get("tokens") is not None]
        unavailable = any(entry.get("tokens") is None for entry in workers)
        # No provider completion yet is not a measured zero-token completion.
        status = ("unavailable" if not workers or unavailable else
                  "estimated" if any(entry["status"] == "estimated" for entry in known) else "measured")
        elapsed = float(state.get("elapsed_before_s", 0))
        if state.get("started_at") is not None:
            elapsed += max(0, time.time() - state["started_at"])
        costs = [entry.get("estimated_cost_usd") for entry in workers]
        return {
            **state, "elapsed_s": round(elapsed, 6),
            "tokens": sum(entry["tokens"] for entry in known) if workers and not unavailable else None,
            "known_tokens": sum(entry["tokens"] for entry in known),
            "token_status": status,
            "estimated_cost_usd": sum(costs) if costs and all(cost is not None for cost in costs) else None,
            "cost_status": "estimated" if costs and all(cost is not None for cost in costs) else "unavailable",
            "enforcement": "elapsed: node boundaries and owned process polling; tokens: usage boundaries, one in-flight request per worker may overshoot"
                           + ("; cost: the same boundaries, at list prices, unpriced calls refused"
                              if state.get("limits", {}).get("max_cost_usd") is not None else ""),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._locked() as state:
            return self._summary(state)

    def remaining_s(self, phase: str | None = None) -> float | None:
        state = self.snapshot()
        maximum = state["limits"].get("max_elapsed_s")
        if maximum is None:
            return None
        reserve = state["limits"].get("validation_reserve_s", 0) if (phase or state["phase"]) != "final_validation" else 0
        return max(0, maximum - reserve - state["elapsed_s"])

    def set_validation_owner(self, owner: str) -> None:
        if owner not in ("graph", "search"):
            raise ValueError("validation owner must be graph or search")
        with self._locked() as state:
            state["validation_owner"] = owner

    @contextmanager
    def retain_validation_reserve(self) -> Iterator[None]:
        """Nested evaluation cannot promote an enclosing run's resource phase."""
        with self._locked() as state:
            state["validation_holds"] = int(state.get("validation_holds", 0)) + 1
        try:
            yield
        finally:
            with self._locked() as state:
                state["validation_holds"] = max(0, int(state.get("validation_holds", 0)) - 1)

    def checkpoint_node(self, phase: str | None = None, *, spends: bool = True) -> None:
        """A candidate's internal validator cannot spend search holdout reserve. ``spends``
        as :meth:`checkpoint` takes it: a node that calls no model passes ``False``."""
        state = self.snapshot()
        if state.get("validation_owner", "graph") == "search" or state.get("validation_holds", 0):
            phase = None
        self.checkpoint(phase, spends=spends)

    def checkpoint(self, phase: str | None = None, *, running: bool = False,
                   spends: bool = True) -> None:
        """Raise :class:`BudgetExhausted` when a limit is reached, and record why.

        In the work phase each limit stops at its line, the limit less its validation
        reserve. ``running`` says the caller checks work already running (a model call in
        flight, or one that has just answered): the dollar work line does not cut it, and
        only the whole ``max_cost_usd`` does, so a call running when the priced total
        crosses the line finishes on the reserve and is measured in full. The line still
        refuses every start (a check without ``running``), and is recorded as reached, and
        whether it is the dollar work line alone that stops work (:meth:`at_work_line`).
        The time and token lines cut running work as before.

        ``spends`` says whether the work checked can spend dollars. Only a model call
        does, so work that calls no model (a sealed program run, a scoring whose graph
        has no node that calls a model, an op) passes ``False``, and the cost limit never
        refuses it: neither its stop nor an unknown cost raises, though both are recorded
        as for any check. The time and token limits refuse it as before. A model call made
        inside such work is checked again by its own client, as every call is."""
        reason = limit = None
        cost_reason = False
        at_line = False
        with self._locked() as state:
            if phase is not None:
                if phase not in ("work", "final_validation"):
                    raise ValueError("resource phase must be work or final_validation")
                state["phase"] = phase
            # Track last active time for downtime gap detection (F18).
            state["_last_active"] = time.time()
            summary = self._summary(state)
            limits = state["limits"]
            work = state["phase"] != "final_validation"
            time_limit = limits.get("max_elapsed_s")
            token_limit = limits.get("max_tokens")
            if time_limit is not None and summary["elapsed_s"] >= time_limit - (limits.get("validation_reserve_s", 0) if work else 0):
                reason = "elapsed-time budget exhausted" + (RESERVE_RETAINED if work and limits.get("validation_reserve_s") else "")
                limit = "time"
            if token_limit is not None:
                if state.get("workers") and summary["token_status"] == "unavailable":
                    reason = "token usage unavailable; token-limited work cannot continue"
                    limit = None
                elif summary["known_tokens"] >= token_limit - (limits.get("validation_reserve_tokens", 0) if work else 0):
                    reason = "token budget exhausted" + (RESERVE_RETAINED if work and limits.get("validation_reserve_tokens") else "")
                    limit = "tokens"
            # What stops work that calls no model: the time and token limits only.
            other, other_limit = reason, limit
            cost_limit = limits.get("max_cost_usd")
            if cost_limit is not None:
                # What is priced already reaching the limit exhausts it, whatever else is
                # unknown (an unknown cost only adds): a worker this stop ends mid-request
                # with no measured worker of its node to estimate it by has no price
                # (`_stop_estimate`), and must not turn the reason into "cost unavailable".
                priced = self._priced(state)
                reserve = (limits.get("validation_reserve_usd") or 0) if work else 0
                if priced >= cost_limit - reserve:
                    # Past the dollar work line, under the whole limit, every cost known
                    # and stopped by nothing else: running work goes on (``running``).
                    at_line = (bool(reserve) and reason is None and priced < cost_limit
                               and summary["cost_status"] != "unavailable")
                    reason = COST_STOP + self._reserve_said(state, priced, reserve)
                    limit = "cost"
                    cost_reason = True
                elif state.get("workers") and summary["cost_status"] == "unavailable":
                    reason = COST_UNAVAILABLE
                    limit = None
                    cost_reason = True
            state["exhausted"] = reason is not None
            state["reason"] = reason
            if at_line:
                state["at_work_line"] = True
            else:
                state.pop("at_work_line", None)
        if not spends and cost_reason:
            # Work that calls no model spends no dollars: only the time or token limit,
            # if either is reached too, refuses it.
            reason, limit = other, other_limit
        if reason and not (running and at_line):
            raise BudgetExhausted(reason, limit=limit)

    def at_work_line(self) -> bool:
        """Whether the last check found the dollar work line alone stopping work: the
        priced total past ``max_cost_usd`` less ``validation_reserve_usd``, short of the
        whole limit, with no other limit reached and every cost known. Then no call may
        start, and the calls running finish on the reserve (:meth:`checkpoint`). False
        without a cost limit or a dollar reserve, in final validation, and once a later
        check finds the whole limit reached (running work spent the reserve). Read from
        what the check recorded, never from its reason's words."""
        return bool(self.snapshot().get("at_work_line"))

    @classmethod
    def _reserve_said(cls, state: dict[str, Any], priced: float, reserve: float) -> str:
        """What the cost limit's stop adds about the validation reserve: ``RESERVE_RETAINED``
        while a reserve is held back and what is priced is short of the whole limit; else
        what work running at the line spent of it (:meth:`_spent_at_line`). One rule, so
        every stop of the same ledger says the same."""
        if reserve and priced < state["limits"]["max_cost_usd"]:
            return RESERVE_RETAINED
        return cls._spent_at_line(state)

    @staticmethod
    def _spent_at_line(state: dict[str, Any]) -> str:
        """What the whole cost limit's stop adds when work running at the dollar work line
        spent the reserve (``RESERVE_SPENT``) or part of it (``RESERVE_PART_SPENT``); else
        nothing."""
        spent = sum(entry.get("past_line_usd") or 0 for entry in state.get("workers", {}).values())
        held = state["limits"].get("validation_reserve_usd") or 0
        if spent <= 0 or not held:
            return ""
        return (RESERVE_SPENT if spent >= held - COST_TOLERANCE else RESERVE_PART_SPENT).format(
            spent=spent, reserve=held)

    def bind_model(self, model: Any) -> Any:
        """Attach the accounting protocol or guard unsupported costly calls."""
        if model is None:
            return None
        if callable(getattr(model, "with_budget", None)):
            return model.with_budget(self)
        limits = self.limits
        return (_UnmeteredModel(model, self)
                if limits.max_tokens is not None or limits.max_cost_usd is not None else model)

    def require_usage_capability(self, available: bool) -> None:
        if self.limits.max_tokens is not None and not available:
            with self._locked() as state:
                state["exhausted"] = True
                state["reason"] = "backend has no token telemetry; token-limited launch refused"
            raise BudgetExhausted("backend has no token telemetry; token-limited launch refused")

    def require_priced_route(self, route: Mapping[str, Any] | None) -> None:
        """Refuse, before it spends, a call a cost-limited run could not price: a route
        with no price (``prices.unpriced``), or ``None`` for a client that keeps no
        worker receipts. Without a cost limit nothing is checked."""
        if self.limits.max_cost_usd is None:
            return
        why = prices.unpriced(route)
        if why:
            reason = f"{why}; cost-limited launch refused"
            with self._locked() as state:
                state["exhausted"] = True
                state["reason"] = reason
            raise BudgetExhausted(reason)

    def record_usage(self, worker_id: str, tokens: int | None, *, estimated_cost_usd: float | None = None,
                     status: str = "measured", node_id: str = "",
                     receipt: Mapping[str, Any] | None = None, ended_by: str | None = None) -> None:
        """Replace ``worker_id``'s usage total.

        Under a cost limit a worker ``receipt`` is priced (``prices.receipt_cost``, ``None``
        when it cannot be) in place of ``estimated_cost_usd``; without one it is not, and the
        ledger records what it did before the limit existed. The limit is read in the same
        locked step.

        Under a token limit, read in the same locked step, a measured entry also keeps the
        most one of the worker's requests is known to have used
        (:meth:`_largest_request_tokens`), and ``ended_by`` says what ended a worker
        before it answered:

        - a limit's stop (one of ``LIMITS``) ended it while it ran, so its receipt misses
          the request in flight: its tokens are estimated from its node's measured workers
          (:meth:`_token_estimate`), or are unknown when nothing measured bounds them, never
          the partial total it measured (the run is ending at the limit anyway);
        - refactory's own cancel (``CANCELLED``) ended it while it ran: estimated the same
          way. With nothing to estimate from it keeps what the caller gave, as it did
          before estimates existed, since a fork ends its sibling branches as routine work
          and must not stop the run; a measured partial total is marked as possibly short
          (``CANCELLED_UNBOUNDED``);
        - its DSH failed to start (``STARTUP_FAILED``): its usage is unknown only because
          it made no request, so it counts 0 tokens, measured.

        The entry says which (``token_basis``). Without a token limit its tokens are what
        the caller gave, whatever ended the worker.

        Under a cost limit the entry also keeps the most one of the worker's requests is
        known to have cost (``largest_request_usd``, :meth:`_largest_request`), and a worker
        ended while it ran (``ended_by`` one of ``MID_REQUEST``: a limit's stop, refactory's
        own cancel, or its own timeout or the harness backstop) misses the request in flight
        in its receipt, so its cost is estimated from its node's measured workers
        (:meth:`_stop_estimate`), read in the same locked step, and is unknown when nothing
        bounds it; never the partial cost it measured. A cancel with nothing to estimate from
        is the exception, as under a token limit: it keeps the partial cost it measured, $0
        when no request of its own had finished (:meth:`_partial_kept`), marked as possibly
        short by the request in flight (``CANCELLED_UNBOUNDED``), so a fork's routine cancels
        never stop the run. A worker whose DSH failed to start (``STARTUP_FAILED``) made no
        request, so it costs $0 (``STARTUP_BASIS``), as it counts 0 tokens, rather than an
        unknown that stops the run. The entry says which (``cost_basis``).
        What the worker spent beyond the dollar work line is kept too (``past_line_usd``,
        :meth:`_past_line`): the part of the reserve work running at the line took."""
        if not worker_id or status not in ("measured", "estimated", "unavailable"):
            raise ValueError("usage needs a worker identity and measured/estimated/unavailable status")
        if tokens is not None and (isinstance(tokens, bool) or int(tokens) != tokens or tokens < 0):
            raise ValueError("tokens must be a nonnegative integer or unavailable")
        if estimated_cost_usd is not None and (not math.isfinite(estimated_cost_usd) or estimated_cost_usd < 0):
            raise ValueError("estimated cost must be nonnegative or unavailable")
        with self._locked() as state:
            capped = state.get("limits", {}).get("max_cost_usd") is not None
            if receipt is not None and capped:
                estimated_cost_usd = prices.receipt_cost(receipt)
            entries = state.setdefault("workers", {})
            previous = entries.get(worker_id) or {}
            priced_before = sum(other.get("estimated_cost_usd") or 0 for other in entries.values())
            entry: dict[str, Any] = {
                "tokens": tokens, "status": status if tokens is not None else "unavailable",
                "estimated_cost_usd": estimated_cost_usd,
            }
            limited = state.get("limits", {}).get("max_tokens") is not None
            if limited:
                largest = self._largest_request_tokens(entries.get(worker_id) or {}, entry)
                if largest is not None:
                    entry["largest_request_tokens"] = largest
            if capped:
                largest = self._largest_request(previous, estimated_cost_usd)
                if largest is not None:
                    entry["largest_request_usd"] = largest
            entries[worker_id] = entry
            if node_id:
                state.setdefault("node_workers", {})[worker_id] = node_id
            if limited and ended_by == STARTUP_FAILED and tokens is None:
                entry.update(tokens=0, status="measured", token_basis=STARTUP_BASIS)
            elif limited and ended_by in (*LIMITS, CANCELLED):
                estimate = self._token_estimate(state, worker_id, node_id)
                if estimate is not None:
                    entry.update(tokens=estimate[0], status="estimated", token_basis=estimate[1])
                elif ended_by in LIMITS:
                    entry.update(tokens=None, status="unavailable")
                elif tokens is not None:
                    entry["token_basis"] = CANCELLED_UNBOUNDED
            if capped and ended_by == STARTUP_FAILED and entry["estimated_cost_usd"] is None:
                # It made no request: ``workers.account_usage`` passes a failed start only
                # while its receipt shows none.
                entry.update(estimated_cost_usd=0.0, cost_basis=STARTUP_BASIS)
            elif capped and receipt is not None and ended_by in MID_REQUEST:
                # Never what it measured, which misses the request in flight: an estimate
                # on its basis, or unknown; but a cancel with nothing to estimate from
                # keeps what it measured, marked.
                estimate = self._stop_estimate(state, worker_id, node_id, receipt)
                if estimate is not None:
                    entry["estimated_cost_usd"], entry["cost_basis"] = estimate
                elif ended_by == CANCELLED and (kept := self._partial_kept(entry, receipt)) is not None:
                    entry["estimated_cost_usd"], entry["cost_basis"] = kept, CANCELLED_UNBOUNDED
                else:
                    entry["estimated_cost_usd"] = None
            if capped:
                past = self._past_line(state, previous, entry, priced_before)
                if past:
                    entry["past_line_usd"] = past

    @staticmethod
    def _past_line(state: dict[str, Any], previous: Mapping[str, Any], entry: Mapping[str, Any],
                   priced_before: float) -> float | None:
        """The dollars a worker has spent beyond the dollar work line (``max_cost_usd`` less
        ``validation_reserve_usd``) in the work phase: of each rise of its cost, the part
        that took the run's priced total past the line. Each rise is the worker's own, so
        workers that finish together past the line are told apart, and their parts add up
        to what the run spent beyond it. ``None`` while it spent nothing there, and always
        without a reserve or in final validation, whose scoring the reserve is for."""
        kept = previous.get("past_line_usd")
        limits = state["limits"]
        reserve = limits.get("validation_reserve_usd") or 0
        if not reserve or state.get("phase") == "final_validation":
            return kept
        rise = (entry.get("estimated_cost_usd") or 0) - (previous.get("estimated_cost_usd") or 0)
        line = limits["max_cost_usd"] - reserve
        past = min(rise, priced_before + rise - line) if rise > 0 else 0
        return (kept or 0) + past if past > 0 else kept

    @staticmethod
    def _largest_request_tokens(previous: dict[str, Any], entry: dict[str, Any]) -> int | None:
        """The most one of a worker's requests is known to have used: the most its measured
        total rose between two of its recordings. The model client records a running worker
        at each poll, a tenth of a second apart, so one rise is one request or several, and
        never less than the largest of them."""
        largest = previous.get("largest_request_tokens")
        if entry["status"] != "measured":
            return largest
        before = previous.get("tokens") if previous.get("status") == "measured" and not previous.get("token_basis") else 0
        rise = entry["tokens"] - (before or 0)
        return max(largest or 0, rise) if rise > 0 else largest

    @staticmethod
    def _token_estimate(state: dict[str, Any], worker_id: str, node_id: str) -> tuple[int, str] | None:
        """The tokens a worker ended mid-request is charged, and their basis; ``None`` (its
        usage is unknown) when nothing measured bounds them.

        Only the measured workers of its own node bound it: another node's work can differ
        from it by orders of magnitude, and a worker with no node has only its own
        requests. A worker that measured requests before the end is charged those and one
        more, as large as its node's largest measured request (``PARTIAL_BASIS``). One
        that measured nothing (no total, or 0) is charged its node's largest other measured
        worker (``PEER_BASIS``)."""
        entries = state["workers"]
        group = {worker_id} | ({other for other, node in (state.get("node_workers") or {}).items()
                                if node == node_id} if node_id else set())
        measured = {other: entries[other] for other in sorted(group) if other in entries
                    and entries[other].get("status") == "measured" and not entries[other].get("token_basis")}
        so_far = entries[worker_id]["tokens"]
        if so_far:
            requests = [peer["largest_request_tokens"] for peer in measured.values() if "largest_request_tokens" in peer]
            return (so_far + max(requests), PARTIAL_BASIS) if requests else None
        peers = [peer["tokens"] for other, peer in measured.items() if other != worker_id]
        return (max(peers), PEER_BASIS) if peers else None

    @staticmethod
    def _largest_request(previous: Mapping[str, Any], cost: float | None) -> float | None:
        """The most one of a worker's requests is known to have cost: the most its priced
        total rose between two of its recordings. The model client records the worker each
        time it polls, a tenth of a second apart, so a rise is one request, or several,
        never less than the costliest of them."""
        largest = previous.get("largest_request_usd")
        if cost is None:
            return largest
        before = 0.0 if previous.get("cost_basis") else (previous.get("estimated_cost_usd") or 0.0)
        if cost - before > 0:
            largest = max(largest or 0.0, cost - before)
        return largest

    @staticmethod
    def _stop_estimate(state: dict[str, Any], worker_id: str, node_id: str,
                       receipt: Mapping[str, Any]) -> tuple[float, str] | None:
        """What a worker ended mid-request (``MID_REQUEST``) is charged, and on what
        basis; ``None`` (its cost is unknown) when nothing measured bounds it.

        Only workers of its own node bound it, never another node's (a build session and a
        solve rollout differ by orders of magnitude); a worker with no node has only its
        own requests. A worker that measured requests before the end is charged those
        plus one more, as costly as the costliest request its node measured
        (``PARTIAL_BASIS``). One that measured nothing is charged as much as the costliest
        measured worker of its node (``PEER_BASIS``). A measured usage that has no price
        stays unknown."""
        entries = state["workers"]
        entry = entries[worker_id]
        group = {worker_id} | ({other for other, node in (state.get("node_workers") or {}).items()
                                if node == node_id} if node_id else set())
        measured = [entries[other] for other in sorted(group) if other in entries
                    and not entries[other].get("cost_basis")
                    and entries[other].get("estimated_cost_usd") is not None]
        usage = receipt.get("usage") or {}
        if usage.get("status") == "measured":
            requests = [peer["largest_request_usd"] for peer in measured
                        if peer.get("largest_request_usd") is not None]
            if entry["estimated_cost_usd"] is None or not requests:
                return None
            return entry["estimated_cost_usd"] + max(requests), PARTIAL_BASIS
        if usage.get("tokens") is not None or usage.get("incomplete_nested_usage"):
            return None
        peers = [peer["estimated_cost_usd"] for peer in measured if peer is not entry]
        return (max(peers), PEER_BASIS) if peers else None

    @staticmethod
    def _partial_kept(entry: Mapping[str, Any], receipt: Mapping[str, Any]) -> float | None:
        """What a worker refactory cancelled mid-request with nothing to estimate from keeps:
        the cost its receipt measured, or $0 when it measured nothing, since none of its own
        requests had finished (the worker observer writes usage as each one does); ``None``
        when it has tokens it cannot price."""
        if entry["estimated_cost_usd"] is not None:
            return entry["estimated_cost_usd"]
        usage = receipt.get("usage") or {}
        if usage.get("status") != "measured" and usage.get("tokens") is None \
                and not usage.get("incomplete_nested_usage"):
            return 0.0
        return None

    def reserve_cost(self, usd: float) -> str | None:
        """Hold ``usd`` of the cost limit for work about to start; ``None`` when it does
        not fit, so the caller does not start it.

        A hold fits when what is spent, what other holds keep and ``usd`` together stay
        within ``max_cost_usd``, less ``validation_reserve_usd`` outside final validation
        (``_cost_ceiling``). The check and the hold are one locked step, so concurrent
        callers (threads or processes) cannot all start when only one more fits. With no
        cost limit every hold fits and nothing is recorded. An exhausted ledger, or spend
        whose price is unknown, fits nothing. Hand the id to :meth:`settle_cost` when the
        work ends."""
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or not math.isfinite(usd) or usd < 0:
            raise ValueError("a cost hold must be a finite nonnegative number of dollars")
        with self._locked() as state:
            limit = self._cost_ceiling(state)
            if limit is None:
                return f"{UNCAPPED_HOLD}{uuid.uuid4().hex}"
            committed = self._committed_cost(state)
            if state.get("exhausted") or committed is None or committed + usd > limit + COST_TOLERANCE:
                return None
            hold = uuid.uuid4().hex
            state.setdefault("cost_holds", {})[hold] = float(usd)
            return hold

    def settle_cost(self, hold: str) -> float:
        """Release a hold when its work ends, and return the dollars released.

        What the work spent is already in the ledger, from its receipts
        (``workers.account_usage``), so releasing the whole hold gives back exactly the
        part the work did not use. While the work runs its spend counts both there and
        in its hold, which errs toward stopping early, never toward overspending. A hold
        settles once; an unknown one is refused."""
        if isinstance(hold, str) and hold.startswith(UNCAPPED_HOLD):
            return 0.0
        with self._locked() as state:
            holds = state.get("cost_holds") or {}
            if hold not in holds:
                raise ValueError(f"no such cost hold: {hold!r} (already settled, or cleared on resume)")
            released = holds.pop(hold)
            if not holds:
                state.pop("cost_holds", None)
            return released

    def work_line_reason(self) -> str | None:
        """The reason the cost limit refuses work with at its work line, as
        :meth:`checkpoint` says it: ``COST_STOP``, with ``RESERVE_RETAINED`` when a dollar
        reserve is held back and what is priced is short of the whole limit, or with what
        work running at the line spent of the reserve once it is not; or
        ``COST_UNAVAILABLE`` while what is priced is short of the line and a spend has no
        price (then no hold fits either). A caller that will not start work because its
        hold does not fit (:meth:`reserve_cost`) ends on it, and a search reads it again
        once the work it cut is charged. ``None`` without a cost limit."""
        state = self.snapshot()
        limits = state["limits"]
        if limits.get("max_cost_usd") is None:
            return None
        reserve = limits.get("validation_reserve_usd") or 0
        priced = self._priced(state)
        if (priced < limits["max_cost_usd"] - reserve and state.get("workers")
                and state["cost_status"] == "unavailable"):
            return COST_UNAVAILABLE
        return COST_STOP + self._reserve_said(state, priced, reserve)

    def workers_cost(self, worker_ids: Iterable[str]) -> float | None:
        """What the ledger charges ``worker_ids`` together, measured or estimated
        (``cost_basis``); ``None`` when one of them has no price or is not in the ledger."""
        ids = list(worker_ids)
        entries = self.snapshot().get("workers", {})
        costs = [(entries.get(worker) or {}).get("estimated_cost_usd") for worker in ids]
        return None if any(cost is None for cost in costs) else float(sum(costs))

    def remaining_cost_usd(self) -> float | None:
        """Dollars a new hold may still take; ``None`` with no cost limit, 0 when the
        spend so far cannot be priced."""
        with self._locked() as state:
            limit = self._cost_ceiling(state)
            if limit is None:
                return None
            committed = self._committed_cost(state)
            return 0.0 if committed is None else max(0.0, limit - committed)

    @staticmethod
    def _priced(state: dict[str, Any]) -> float:
        """The dollars priced so far, measured or estimated; an unknown cost adds nothing."""
        return sum(entry.get("estimated_cost_usd") or 0 for entry in state.get("workers", {}).values())

    @staticmethod
    def _cost_ceiling(state: dict[str, Any]) -> float | None:
        """The dollars spend and holds may come to now: ``max_cost_usd``, less
        ``validation_reserve_usd`` outside final validation (as ``remaining_s`` keeps
        ``validation_reserve_s``); ``None`` with no cost limit."""
        limits = state["limits"]
        limit = limits.get("max_cost_usd")
        if limit is None:
            return None
        if state.get("phase") == "final_validation":
            return limit
        return limit - (limits.get("validation_reserve_usd") or 0)

    @classmethod
    def _committed_cost(cls, state: dict[str, Any]) -> float | None:
        """Spent plus held; ``None`` when a worker's spend has no price."""
        summary = cls._summary(state)
        if state.get("workers") and summary["cost_status"] == "unavailable":
            return None
        return (summary["estimated_cost_usd"] or 0.0) + sum((state.get("cost_holds") or {}).values())

    def node_tokens(self, node_id: str) -> int:
        """Sum tokens for all workers belonging to the given node_id."""
        with self._locked() as state:
            total = 0
            for worker_id, node in state.get("node_workers", {}).items():
                if node == node_id:
                    entry = state.get("workers", {}).get(worker_id, {})
                    tokens = entry.get("tokens")
                    if isinstance(tokens, (int, float)) and tokens >= 0:
                        total += int(tokens)
            return total

    def warn_if_exceeded(self, node_id: str, node_tokens: int) -> None:
        """Emit a run_warning once per step when it crosses warn_tokens."""
        should_warn = False
        warn_tokens = None
        with self._locked() as state:
            warn_tokens = state.get("limits", {}).get("warn_tokens")
            if warn_tokens is None or node_tokens < warn_tokens:
                return
            warned = set(state.get("warned_nodes", []))
            if node_id in warned:
                return
            warned.add(node_id)
            state["warned_nodes"] = sorted(warned)
            should_warn = True
        # Emit outside the lock to avoid holding it during I/O.
        if should_warn:
            # Find the run directory from the budget's own ledger path.
            workdir = self.path.parent.parent
            from refactory_dsh import live
            live.emit(workdir, "run_warning", node_id=node_id, state="warning",
                      summary=f"step {node_id} reached {node_tokens:,} tokens (threshold: {warn_tokens:,})")

    def record_stop(self, kind: str) -> None:
        """Record when and how the run stopped.

        Called from ``pause()`` with ``kind="clean"`` on a graceful stop.
        A crash or kill leaves no record, which ``resume()`` detects.
        """
        with self._locked() as state:
            state["stop_kind"] = kind
            state["stop_at"] = time.time()

    def pause(self) -> None:
        """Stop charging idle time after the owning run ends or pauses."""
        with self._locked() as state:
            state["elapsed_before_s"] = self._summary(state)["elapsed_s"]
            state["started_at"] = None
        self.record_stop("clean")

    def resume(self, limits: ResourceLimits | None = None) -> None:
        """Retain consumption; only an explicit caller may change the allocation.

        Downtime handling uses recorded facts instead of a heuristic threshold:

        - **Clean stop** (``stop_kind == "clean"``): ``pause()`` already froze
          elapsed time, so no adjustment is needed.
        - **Kill/crash** (``stop_kind`` absent, ``started_at`` still set): charge
          time up to the last heartbeat (``_last_active``) and not the gap after
          it.  ``elapsed_before_s`` is set to elapsed-as-of-heartbeat and
          ``started_at`` is reset to now.
        """
        with self._locked() as state:
            if limits is not None:
                state["limits"] = limits.to_dict()
            # Handle downtime based on recorded stop facts.
            stop_kind = state.get("stop_kind")
            if stop_kind == "clean":
                # pause() already froze elapsed_before_s and cleared started_at.
                # Nothing to adjust.
                pass
            elif state.get("started_at") is not None:
                # Kill/crash: started_at still set (pause was not called).
                # Charge time only up to the last heartbeat.
                last_active = state.get("_last_active")
                if last_active is not None:
                    started = state["started_at"]
                    # Elapsed before this session + time from start to last heartbeat.
                    elapsed_before = float(state.get("elapsed_before_s") or 0.0)
                    elapsed_before += max(0.0, last_active - started)
                    state["elapsed_before_s"] = elapsed_before
                    state["started_at"] = time.time()
            # Clear stop record for this session.
            state.pop("stop_kind", None)
            state.pop("stop_at", None)
            # A hold belongs to work of the session that took it; none of it runs now.
            state.pop("cost_holds", None)
            if state.get("started_at") is None:
                state["started_at"] = time.time()
            state["exhausted"] = False
            state["reason"] = None
        try:
            self.checkpoint()
        except BudgetExhausted:
            self.pause()
            raise


def cost_estimates(resources: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The workers of a ledger snapshot whose cost is an estimate (``cost_basis``
    ``PARTIAL_BASIS`` or ``PEER_BASIS``; a partial cost kept, `cancelled_partial`, is not):
    each one's id, node, basis and dollars, as a report lists them. Empty without a cost
    limit, where nothing is estimated."""
    entries = (resources or {}).get("workers") or {}
    nodes = (resources or {}).get("node_workers") or {}
    return [{"worker_id": worker_id, "node_id": nodes.get(worker_id, ""),
             "basis": entry["cost_basis"], "usd": entry["estimated_cost_usd"]}
            for worker_id, entry in sorted(entries.items())
            if entry.get("cost_basis") in (PARTIAL_BASIS, PEER_BASIS)]


def reserve_spent_at_line(resources: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """What work running at the dollar work line took of the reserve, from a ledger
    snapshot (``past_line_usd``), as a report lists it so a person can size the reserve:
    the total, the reserve, and each worker's id, node and dollars. ``None`` when no work
    ran past the line, as in every run without a cost limit."""
    entries = (resources or {}).get("workers") or {}
    nodes = (resources or {}).get("node_workers") or {}
    workers = [{"worker_id": worker_id, "node_id": nodes.get(worker_id, ""), "usd": entry["past_line_usd"]}
               for worker_id, entry in sorted(entries.items()) if entry.get("past_line_usd")]
    if not workers:
        return None
    return {"usd": sum(worker["usd"] for worker in workers),
            "reserve_usd": ((resources or {}).get("limits") or {}).get("validation_reserve_usd"),
            "workers": workers}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read/check a shared run resource ledger")
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--phase", choices=("work", "final_validation"))
    args = parser.parse_args(argv)
    budget = RunBudget.from_path(args.ledger)
    try:
        if args.check:
            budget.checkpoint_node(args.phase)
    except BudgetExhausted as exc:
        print(json.dumps({"status": "budget_exhausted", "error": str(exc), "resources": budget.snapshot()}))
        return 2
    print(json.dumps(budget.snapshot()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
