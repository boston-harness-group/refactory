"""The baselines: a random edit, and a model that reads the gradient.

Both implement the same contract, ``propose`` returning typed edits, so the
engine and the validating loop are identical for either. The difference is only
where the ideas come from, which is what makes the two comparable.
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import replace
from typing import Any, Callable, Sequence

from refactory_dsh.nn import edits as nn_edits

from . import evidence
from .evidence import keeping
from .base import (
    READER_CONCURRENCY, UNREADABLE_PROPOSAL, Candidate, DraftSet, Optimizer, Proposal,
    ProposalContext,
    considered_text, trajectory_groups, unreadable_proposal,
)
from .types import Draft

_TOOL_CALL_CORRECTION = (
    "You have no tools in this call and cannot read files or run commands; "
    "everything you need is in this message. Answer now with the requested format.")


class _ToolCallGuard:
    """Wraps a client to detect and retry tool-call markup in text-only calls."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def complete(self, prompt: str, **kwargs: Any) -> str:
        from refactory_dsh.agent_json import invented_tool_calls

        reply = self._inner.complete(prompt, **kwargs)
        if not reply or not invented_tool_calls(reply):
            return reply
        retry_reply = self._inner.complete(
            prompt + "\n\n" + reply + "\n\n" + _TOOL_CALL_CORRECTION, **kwargs)
        return retry_reply

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def text_only(model: Any) -> Any:
    """``model`` with ``tool_policy="none"`` and a tool-call markup guard.

    Every optimizer call -- the proposal and each reader -- is a prompt in and JSON
    out. On an agentic route (``claude_code``) the model would otherwise get tools in a
    working directory next to the run's records. The run's own client is left alone.
    When the model writes fake tool-call markup instead of JSON, the call is retried
    once with a correction; a second occurrence is returned as-is for the caller's
    own error handling.
    """
    with_policy = getattr(model, "with_tool_policy", None)
    inner = with_policy("none") if callable(with_policy) else model
    return _ToolCallGuard(inner)


def _client_has_tools(client: Any) -> bool:
    """Whether ``client`` can give the model tools (not wrapped by `text_only`)."""
    if not callable(getattr(client, "with_tool_policy", None)):
        return False
    return getattr(client, "_tool_policy", "") != "none"


_NO_TOOLS = (" You have no tools, cannot read files or run commands; everything you need"
             " is in this message.")


#: How many times one optimizer call is attempted, and how long the loop waits after a
#: failed attempt: SkillOpt's Claude backend (``retries=3``; ``min(2 ** attempt, 15)``
#: seconds after each failed attempt, claude_backend.py:314-324), as the SkillOpt port
#: (``refactory_packages/skillopt/trace.py`` ``ask``) retries it.
CALL_ATTEMPTS = 3


def retry_delay(attempt: int) -> float:
    """Seconds waited after failed attempt ``attempt`` (from 0): 1, 2, 4."""
    return min(2 ** attempt, 15)


#: How a retry waits (tests replace it).
_sleep = time.sleep
#: How often a retry's wait looks for a stop (`AutoresearchOptimizer._wait`).
STOP_POLL_S = 0.25


def _fatal() -> tuple[type[BaseException], ...]:
    """What ends a call at once, never retried: a spent budget, a cancelled run, a
    missing model choice."""
    from concurrent.futures import CancelledError

    from refactory_dsh.budgets import BudgetExhausted
    from refactory_dsh.model import ModelChoiceError

    return (BudgetExhausted, CancelledError, ModelChoiceError)


#: A reader's role: go through one group of whole trajectories and report patterns.
READER_SYSTEM = (
    "You read an AI pipeline's trajectories on evaluation items and report what you find. "
    + evidence.CLAIMS + " You reply with JSON only."
)
#: What a reader's item shows (`base._trajectory` without the steps' settings).
READER_FORM = ("its verdict, the expected answer, the prediction and the grader's reason, its "
               "input, the steps the harness completed as code, each named once with how "
               "often (`" + evidence.COMPLETED + ":`), and every model step's reply in the "
               "order they ran, each step's first run in the request headed by how it runs (`"
               + evidence.RAN_AS + ":` a model's reply, the tools its graph gave it and its "
               "real tool calls where the harness records them).")
READER_ANSWER = """Write one JSON object and nothing else:

{"failure_patterns": [{"pattern": "<what goes wrong, in one sentence>",
                       "step": "<the step it starts in, or \"unclear\">",
                       "items": ["<item id>", ...],
                       "evidence": ["<a short verbatim quote from a trajectory>", ...]}],
 "success_patterns": [{"pattern": "<what the passing items do right>", "step": "...",
                       "items": [...], "evidence": [...]}]}

Rules:
- Every pattern names the items it covers and quotes them; no pattern without evidence.
- Cover every item answered wrong; group items that fail the same way.
- Do not propose changes: say what happens, not what to do.
"""


def _elite(parents: Sequence[Candidate], ctx: ProposalContext) -> Sequence[Candidate]:
    """The top ``ctx.elite``: exactly what the loop passed before the pool widened.

    The loop hands a proposer the whole evaluated population now, so a policy-based
    optimizer can select for itself. An optimizer with no policy of its own still
    wants the elite, and this reproduces `Loop.leaderboard` rather than approximating
    it: the same filter (a candidate with no score is not a parent), the same
    ordering (score descending, **id as the tie-break**), and the same fallback when
    nothing has scored yet. Getting any of those subtly wrong changes which parents
    are bred from, which changes the search, which is how a duplicate stopped being
    refused one layer earlier than it should have been.
    """
    val = dict(getattr(ctx, "val_scores", None) or {})
    if val:
        # Under the validation gate the elite is the best on val, a tie by the higher
        # train score, then the order handed over (the loop's pool order). A candidate
        # whose train run failed still has a val score, so the incumbent stays a
        # parent even then.
        ranked = sorted(
            (candidate for candidate in parents if candidate.id in val),
            key=lambda candidate: (-val[candidate.id],
                                   -(candidate.score if candidate.score is not None
                                     else float("-inf"))),
        )
        if ranked:
            return ranked[: max(1, ctx.elite)]
    ranked = sorted(
        (candidate for candidate in parents if candidate.score is not None),
        key=lambda candidate: (-(candidate.score or 0.0), candidate.id),
    )
    if not ranked:
        # `Loop.select_parents` falls back to the population, in its own order.
        return list(parents)[: max(1, ctx.elite)]
    return ranked[: max(1, ctx.elite)]


class RandomOptimizer(Optimizer):
    """Sample edits uniformly from the enabled catalogue.

    Structural edits need blocks to insert, so a mode that declares none is only
    reachable through its parameters. The sampler says so by returning fewer
    proposals rather than by inventing an operation.
    """

    name = "random"
    #: Spend every other proposal on the mode's ``preferred_edits``. Off: the loop's
    #: proposal context never carried them before the mode's guidance was wired to the
    #: model proposer, so this prior has never run in a real loop, and turning it on
    #: moves every seeded random-optimizer result (the tutorial's documented numbers
    #: among them).
    author_prior = False

    def __init__(self, *, k: int = 3, seed: int = 0) -> None:
        super().__init__(k=k)
        self.seed = seed

    def rng(self, ctx: ProposalContext, n: int) -> random.Random:
        """A stream derived from the seed and the generation, not carried forward.

        Derived rather than accumulated so a proposal sequence is a pure function of
        the run's configuration and how far it has got. That is what lets a run be
        resumed and reproduce what an uninterrupted run would have done, and it costs
        nothing: a carried stream has no value beyond being reproducible.
        """
        return random.Random(f"{self.seed}:{ctx.generation}:{ctx.epoch}:{n}")

    def propose(
        self, ctx: ProposalContext, n: int, parents: Sequence[Candidate]
    ) -> list[Proposal]:
        if not parents:
            return []
        # `parents` is the evaluated population since issue #32, so that a policy-based
        # optimizer can select from it. This one has no parent policy: it takes the
        # elite the loop used to hand it, which keeps its proposals what they always
        # were and stops widening the pool from silently changing every run.
        parents = _elite(parents, ctx)
        rng = self.rng(ctx, n)
        preferred = ([name for name in ctx.preferred_edits if name in set(nn_edits.enabled(ctx.preset))]
                     if self.author_prior else [])
        proposals: list[Proposal] = []
        for index in range(max(1, n)):
            parent = parents[index % len(parents)]
            edit = None
            if preferred and index % 2 == 0:
                # Every other proposal goes to what the author suggested. A prior,
                # not a restriction: the sampler still covers the catalogue.
                edit = self._preferred_edit(rng.choice(preferred), parent, ctx, rng)
            if edit is None:
                edit = nn_edits.random_edit(
                    parent.state,
                    preset=ctx.preset,
                    insertable=ctx.insertable,
                    rng=rng,
                    operators=True,
                )
            if edit is None:
                continue
            proposals.append(
                Proposal(edit=edit, parent=parent.id, rationale="sampled at random")
            )
        return proposals


    def _preferred_edit(
        self, op: str, parent: Candidate, ctx: ProposalContext, rng: random.Random
    ) -> dict[str, Any] | None:
        """A random edit restricted to one operation, or ``None`` if none fits."""
        for _ in range(20):
            edit = nn_edits.random_edit(
                parent.state,
                preset="broad",
                insertable=ctx.insertable,
                rng=rng,
                operators=True,
            )
            if edit is not None and edit.get("op") == op:
                return edit
        return None


def checked_patterns(payload: Any, items: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    """A reader's patterns with every cited item id checked against the group it read.

    A reader sees only its own group, so an id outside it is a slip (a val id, a
    misremembered one) and must not reach the proposal call as evidence: it is dropped
    from ``items`` and kept under ``not_in_group``, which the request says.
    """
    group = {str(item) for item in items}
    out: dict[str, list[dict[str, Any]]] = {}
    for kind in ("failure_patterns", "success_patterns"):
        patterns: list[dict[str, Any]] = []
        for pattern in (payload.get(kind) if isinstance(payload, dict) else None) or ():
            if not isinstance(pattern, dict):
                continue
            cited = [str(i) for i in pattern.get("items") or ()]
            patterns.append({**pattern, "items": [i for i in cited if i in group],
                             "not_in_group": [i for i in cited if i not in group]})
        out[kind] = patterns
    return out


class AutoresearchOptimizer(Optimizer):
    """Ask a model to read the traces and propose the next update.

    The prompt carries the write surface, the edit catalogue, the insertable
    blocks, the leaderboard and the evidence, and — on a retry — the reasons the
    previous attempt was refused. Telling the model exactly what was wrong is what
    makes the loop converge in one or two attempts instead of five.
    """

    name = "autoresearch"
    uses_model = True

    def __init__(self, client: Any, *, k: int = 3, system: str = "") -> None:
        super().__init__(k=k)
        if client is None:
            raise ValueError("the autoresearch optimizer needs a model client")
        self._client = text_only(client)
        self._completion_options: dict[str, Any] = {}
        self._system = system or (
            "You are the optimizer of a search over workflows. You reply with JSON only."
        )
        if not _client_has_tools(self._client):
            self._system += _NO_TOOLS
        #: This round's analysis (``ProposalContext.analysts`` on; `_analyse`), for the
        #: loop to journal; ``None`` when no analyst ran.
        self.last_analysis: dict[str, Any] | None = None

    def bind_model(self, model: Any, *, workdir: Any = None) -> None:
        import inspect
        self._client = text_only(model)
        base = "You are the optimizer of a search over workflows. You reply with JSON only."
        if not _client_has_tools(self._client):
            base += _NO_TOOLS
        self._system = base
        # Keep the original minimal ModelClient protocol compatible. DSH supports
        # an owned workspace, so its proposer receipts belong to this search.
        if workdir is not None and "workdir" in inspect.signature(model.complete).parameters:
            self._completion_options = {"workdir": workdir}

    def _read(self, ctx: ProposalContext, groups: list[list[tuple[str, str]]]
              ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Readers go through the item groups, concurrently: their findings, and the
        groups that could not be read. A group read before (a retry after a refusal)
        is not read again."""
        from concurrent.futures import ThreadPoolExecutor
        import hashlib

        cache: dict[str, dict[str, Any]] = getattr(self, "_reader_cache", {})
        self._reader_cache = cache
        # Kept in the run directory too, so a resumed run reuses what it paid for. The
        # key is the group's whole text: the edited candidate's records for exactly
        # these items.
        from pathlib import Path
        store = (Path(self.trace_path).parent / "reader_findings"
                 if self.trace_path is not None else None)
        steps = ", ".join(f"`{n.get('id')}`" for n in ctx.nodes) or "(not listed)"

        def read(index: int, group: list[tuple[str, str]]) -> tuple[dict | None, dict | None]:
            items = [item for item, _block in group]
            how: set[tuple[str, str]] = set()  # how a step runs, said once (`said_once`)
            body = "\n\n".join(evidence.said_once(block, how) for _item, block in group)
            key = hashlib.sha256(body.encode()).hexdigest()
            if key in cache:
                return cache[key], None
            if store is not None and (store / f"{key}.json").exists():
                try:
                    saved = json.loads((store / f"{key}.json").read_text())
                    cache[key] = {**saved, **checked_patterns(saved, items), "group": index}
                    return cache[key], None
                except (OSError, json.JSONDecodeError):
                    pass
            prompt = (f"# Reading trajectories -- group {index} of {len(groups)}\n\n"
                      f"Mode: `{ctx.mode_name}`. The pipeline's steps: {steps}.\n\n"
                      f"Below are {len(items)} train item(s) of the candidate being edited, "
                      f"each in full: {READER_FORM}\n\n"
                      f"{body}\n\n## Answer\n{READER_ANSWER}")
            call = {"kind": "reader", "epoch": ctx.epoch, "generation": ctx.generation,
                    "group": index, "items": items, "system": READER_SYSTEM, "prompt": prompt}
            try:
                reply = self._client.complete(prompt, system=READER_SYSTEM,
                                              **self._completion_options)
                payload = reply_object(reply)
            except Exception as exc:
                self.record_call(**call, reply=locals().get("reply"), error=f"{type(exc).__name__}: {exc}")
                return None, {"group": index, "items": items, "error": f"{type(exc).__name__}: {exc}"}
            found = {"group": index, "items": items, **checked_patterns(payload, items)}
            self.record_call(**call, reply=reply, error=None,
                             patterns=len(found["failure_patterns"]) + len(found["success_patterns"]))
            cache[key] = found
            if store is not None:
                try:
                    store.mkdir(parents=True, exist_ok=True)
                    (store / f"{key}.json").write_text(json.dumps(found, default=str))
                except OSError:
                    pass
            return found, None

        with ThreadPoolExecutor(max_workers=max(1, min(READER_CONCURRENCY, len(groups)))) as pool:
            results = list(pool.map(lambda pair: read(*pair), enumerate(groups, 1)))
        findings = [found for found, _failed in results if found is not None]
        failures = [failed for _found, failed in results if failed is not None]
        return findings, failures

    def _complete(self, call: dict[str, Any], text: str, system: str, gate: Any = None
                  ) -> tuple[str | None, str | None, bool, int]:
        """One optimizer call, retried as SkillOpt retries it (``CALL_ATTEMPTS``): the
        reply, or ``None`` and the last error; whether the provider refused the prompt as
        longer than the model's context; and how many attempts were made. Any exception
        from an attempt is a failed attempt, recorded in the trace (with its ``attempt``,
        from 1) and followed by a wait of ``retry_delay``. A spent budget, a cancelled run
        or a missing model choice raise at once (`_fatal`). A context overflow is not
        tried again at the same length: the caller retries it shorter. A reply is never
        retried, however unusable: reading it is the caller's. ``gate`` (a semaphore)
        bounds the calls in flight, not the waits."""
        from contextlib import nullcontext

        from . import analysts

        error = None
        for attempt in range(1, CALL_ATTEMPTS + 1):
            try:
                with gate if gate is not None else nullcontext():
                    reply = self._client.complete(text, system=system, **self._completion_options)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                self.record_call(**call, attempt=attempt, reply=None, error=error)
                if isinstance(exc, _fatal()):
                    raise
                if analysts.context_overflow(error):
                    return None, error, True, attempt
                self._wait(retry_delay(attempt - 1))
                continue
            return reply, None, False, attempt
        return None, error, False, CALL_ATTEMPTS

    def _ask_proposal(self, call: dict[str, Any], question: str
                      ) -> tuple[str, dict[str, Any], str, int]:
        """The proposal call, retried as SkillOpt retries its calls (``CALL_ATTEMPTS``,
        waiting ``retry_delay`` after each failed attempt, stop-aware: `_wait`): an
        attempt fails when the call raises, or when its reply holds no JSON object at
        all (empty, or prose only), and each failed attempt is traced with its
        ``attempt`` (each was a paid call). Returns the reply, its answer object, why
        that object is not valid JSON (``""`` when it is) and the attempt that answered.
        A reply whose object is broken is an answer, not a failed attempt: the loop
        refuses it and asks again with why (`propose`). A spent budget, a cancelled run
        or a missing model choice raise at once (`_fatal`), and a prompt longer than the
        model's context is not asked again at the same length. When every attempt
        fails, the last error is raised: the round then counts as a failed one
        (``Loop.propose``). Tool-call markup is caught and retried by the shared
        ``_ToolCallGuard`` in ``text_only()``."""
        from . import analysts

        prompt = question
        for attempt in range(1, CALL_ATTEMPTS + 1):
            text: str | None = None
            try:
                text = self._client.complete(prompt, system=self._system,
                                             **self._completion_options)
                payload, malformed = answer_json(text)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                self.record_call(**call, attempt=attempt, reply=text, proposals=0, error=error)
                if (isinstance(exc, _fatal()) or analysts.context_overflow(error)
                        or attempt == CALL_ATTEMPTS):
                    raise
                self._wait(retry_delay(attempt - 1))
                continue
            return str(text), payload, malformed, attempt
        raise AssertionError("unreachable")  # pragma: no cover

    def _wait(self, seconds: float) -> None:
        """A retry's wait, cut short by a stop: the client's own cancellation scopes
        (``DshModelClient.with_cancellation``) or the loop's ``stop_check`` (a person's
        stop request), checked every ``STOP_POLL_S``: a person's stop raises ``RunStopped``
        (the search then ends as a stop), a cancelled scope ``CancelledError``; either way
        the call is not attempted again. With neither, ``_sleep``."""
        from concurrent.futures import CancelledError

        from .base import RunStopped

        events = tuple(getattr(self._client, "_cancellations", ()) or ())
        check = getattr(self, "stop_check", None)
        if not events and not callable(check):
            _sleep(seconds)
            return
        left = float(seconds)
        while True:
            if callable(check) and check():
                raise RunStopped("a person asked the run to stop during an optimizer call's "
                                 "retry wait; not attempted again")
            if any(event.is_set() for event in events):
                raise CancelledError("the optimizer call was cancelled during its retry "
                                     "wait; not attempted again")
            if left <= 0:
                return
            step = min(left, STOP_POLL_S)
            if events:
                events[-1].wait(step)
            else:
                _sleep(step)
            left -= step

    def _review_steps(self, ctx: ProposalContext) -> list[dict[str, Any]]:
        """Each added step (``ctx.added_steps``) with a reviewer's verdict on whether its
        output holds work its inputs lacked: one call per step that recorded text output,
        up to ``STEP_REVIEW_STEPS``, concurrently, each recorded (kind ``step_review``)
        and cached like the readers' findings, in memory and in the run directory, so a
        retry or a resumed run pays for none again. A failed call is recorded and the
        step is shown with ``review_error``; it never fails the proposal."""
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path

        from . import feedback
        from .base import objective_text

        cache: dict[str, dict[str, Any]] = self.__dict__.setdefault("_review_cache", {})
        store = (Path(self.trace_path).parent / "step_reviews"
                 if self.trace_path is not None else None)
        reviewable = [index for index, entry in enumerate(ctx.added_steps)
                      if entry.get("samples")][: feedback.STEP_REVIEW_STEPS]

        def review(index: int) -> tuple[int, dict[str, Any]]:
            entry = ctx.added_steps[index]
            measured = objective_text(ctx.objective)
            policy = f"What the run's score measures:\n{measured}" if measured else ""
            prompt = feedback.review_prompt(entry, ctx.mode_name, policy=policy)
            key = feedback.review_key(prompt)
            if key in cache:
                return index, {"review": cache[key]}
            if store is not None and (store / f"{key}.json").exists():
                try:
                    saved = feedback.stored_review((store / f"{key}.json").read_text())
                except OSError:
                    saved = None
                if saved is not None:
                    cache[key] = saved
                    return index, {"review": saved}
            parse = (feedback.parse_decision_review if entry.get("decision")
                     else feedback.parse_review)

            def attempt(text: str, retry: bool) -> tuple[Any, str | None, bool]:
                """The review, or its error and whether the model call itself (not the
                reading of its reply) failed as longer than the model's context. The
                call is retried as every optimizer call is (`_complete`)."""
                call = {"kind": "step_review", "epoch": ctx.epoch,
                        "generation": ctx.generation, "step": entry.get("step"),
                        "candidate": entry.get("candidate"),
                        "items": [s.get("item") for s in entry.get("samples") or ()],
                        "system": feedback.STEP_REVIEW_SYSTEM, "prompt": text,
                        **({"context_retry": True} if retry else {})}
                reply, error, overflow, made = self._complete(
                    call, text, feedback.STEP_REVIEW_SYSTEM)
                if reply is None:
                    return None, error, overflow
                try:
                    found = parse(reply_object(reply))
                except Exception as exc:  # a failed review is shown as such, never fatal
                    error = f"{type(exc).__name__}: {exc}"
                    self.record_call(**call, attempt=made, reply=reply, error=error)
                    return None, error, False
                self.record_call(**call, attempt=made, reply=reply, error=None,
                                 verdict=found["verdict"])
                return found, None, False

            found, error, overflow = attempt(prompt, False)
            if found is None and overflow:
                # Once, at half the length the provider refused, as an analyst is retried;
                # not at all when the request cannot be made shorter.
                smaller = feedback.review_prompt(entry, ctx.mode_name,
                                                 room=max(1, len(prompt) // 2), policy=policy)
                if len(smaller) < len(prompt):
                    found, error, _overflow = attempt(smaller, True)
                else:
                    error = (f"{error}; the request could not be made shorter, so it was not "
                             "tried again")
            if found is None:
                return index, {"review_error": error}
            cache[key] = found
            if store is not None:
                try:
                    store.mkdir(parents=True, exist_ok=True)
                    (store / f"{key}.json").write_text(json.dumps(found))
                except OSError:
                    pass
            return index, {"review": found}

        reviewed: dict[int, dict[str, Any]] = {}
        if reviewable:
            with ThreadPoolExecutor(max_workers=max(1, min(READER_CONCURRENCY,
                                                           len(reviewable)))) as pool:
                reviewed = dict(pool.map(review, reviewable))
        return [{**entry, **reviewed.get(index, {})}
                for index, entry in enumerate(ctx.added_steps)]

    def _model_id(self) -> str:
        """The optimizer route's model, for the analyst caches' keys: an answer from
        one model is not reused for another."""
        route = getattr(self._client, "route", None)
        try:
            found = route() if callable(route) else {}
        except Exception:  # a client that cannot say is keyed by its type alone
            found = {}
        found = found if isinstance(found, dict) else {}
        return json.dumps({key: found.get(key) for key in
                           ("worker_backend", "provider", "model", "effort")} | {
                              "client": type(self._client).__name__}, sort_keys=True)

    def _ask(self, ctx: ProposalContext, system: str, prompt: str, fields: dict[str, Any],
             parse: Any, counts: dict[str, int], rebuild: Any = None,
             missing: str = 'the answer has no "findings" list'
             ) -> tuple[Any, str | None, bool, bool]:
        """One analyst-stage call (`_analyse`, and the memory call, `write_memory`):
        ``parse(payload)`` of the reply, or ``None`` and why (``missing`` when ``parse``
        finds nothing), whether it was retried after a context overflow, and whether
        it was answered from the cache (nothing paid now). Cached by
        the optimizer's model and the call's whole text, in memory and in the run
        directory (``analyst_findings/``); a call is recorded in the optimizer trace with
        what it found. At most ``analysts.CONCURRENCY`` calls of a stage are in flight
        at once, merges included. A failed call is attempted again as SkillOpt retries
        it (`_complete`: up to ``CALL_ATTEMPTS``, waiting ``retry_delay``); an
        unreadable reply is not. A call the provider refuses as longer than the model's
        context (`analysts.context_overflow`) is retried with ``rebuild(room)``, the
        same request within half the failed prompt's length, unless that is no shorter;
        its answer is cached under
        the original call, so a retry or a resumed run pays for neither again. A spent
        budget, a cancelled run or a missing model choice stop the proposal (as the
        SkillOpt port's ``ask``); any other failure is recorded and returned, never
        raised."""
        import hashlib
        import threading
        from pathlib import Path

        from . import analysts

        cache: dict[str, str] = self.__dict__.setdefault("_analyst_cache", {})
        lock = self.__dict__.setdefault("_analyst_lock", threading.Lock())
        gate = self.__dict__.setdefault("_analyst_gate",
                                        threading.BoundedSemaphore(analysts.CONCURRENCY))
        store = (Path(self.trace_path).parent / "analyst_findings"
                 if self.trace_path is not None else None)
        key = hashlib.sha256(f"{self._model_id()}\n{system}\n{prompt}".encode()).hexdigest()
        held = cache.get(key)
        if held is None and store is not None and (store / f"{key}.json").exists():
            try:
                held = json.loads((store / f"{key}.json").read_text())
            except (OSError, json.JSONDecodeError):
                held = None
        if isinstance(held, dict) and isinstance(held.get("reply"), str):
            found = parse(reply_object(held["reply"]))
            if found is not None:
                with lock:
                    counts["cached"] += 1
                cache[key] = held
                retried = bool(held.get("context_retry"))
                if retried and rebuild is not None:
                    rebuild(max(1, len(prompt) // 2))  # the retried request's own record
                return found, None, retried, True

        def attempt(text: str, retry: bool) -> tuple[Any, str | None, str | None, bool]:
            """The call's findings, error and reply, and whether the model call itself
            (not the reading of its reply) failed as longer than the model's context."""
            call = {**fields, "epoch": ctx.epoch, "generation": ctx.generation,
                    "system": system, "prompt": text,
                    **({"context_retry": True} if retry else {})}
            try:
                reply, error, overflow, made = self._complete(call, text, system, gate=gate)
            except BaseException:
                with lock:
                    counts["calls"] += 1
                raise
            with lock:
                counts["calls"] += made
            if reply is None:
                # Only a failed model call can say the prompt did not fit: an unreadable
                # reply's error quotes the reply, whose prose may name a context window.
                return None, error, None, overflow
            try:
                found = parse(reply_object(reply))
                if found is None:
                    raise ValueError(missing)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                self.record_call(**call, attempt=made, reply=reply, error=error)
                return None, error, None, False
            self.record_call(**call, attempt=made, reply=reply, error=None, findings=found)
            return found, None, reply, False

        found, error, reply, overflow = attempt(prompt, False)
        retried = False
        if found is None and rebuild is not None and overflow:
            # Once, at half the length the provider refused, re-clipped the same way;
            # not at all when the request cannot be made shorter.
            smaller = rebuild(max(1, len(prompt) // 2))
            if len(smaller) < len(prompt):
                retried = True
                found, error, reply, _overflow = attempt(smaller, True)
            else:
                error = (f"{error}; the request could not be made shorter, so it was not "
                         "tried again")
        if found is None:
            return None, error, retried, False
        # The answer, under the original call's key: the same call made again (a retry,
        # a resumed run) is answered from here, retried or not.
        held = {"reply": reply, **({"context_retry": True} if retried else {})}
        cache[key] = held
        if store is not None:
            try:
                store.mkdir(parents=True, exist_ok=True)
                (store / f"{key}.json").write_text(json.dumps(held))
            except OSError:
                pass
        return found, None, retried, False

    # What its renderings read again is kept for the pass only (`evidence.keeping`).
    @keeping()
    def write_memory(self, *, epoch: int, generation: int,
                     build: Callable[[int], tuple[str, dict[str, int]]]) -> dict[str, Any]:
        """The epoch's memory pass (`optim.memory`): ``build(room)`` makes the single
        request within ``room`` characters and says what it clipped. When it fits
        ``MEMORY_ROOM`` whole (or ``build`` cannot split, having no ``parts``), one call
        of the optimizer's model, SkillOpt's, traced (kind ``memory``), retried and
        cached as an analyst call is (`_ask`), retried at half size after a context
        overflow. When it does not fit, the evidence is split, never cut
        (`memory.MemoryRequest`, `_write_memory_split`). Returns ``{"note" ({"text",
        "reasoning"}) or None, "error", "context_retry", "cached", "calls",
        "clipped_items", "clipped_chars", "prompt_chars"}`` (and ``"parts"`` when split);
        a spent budget, a cancelled run or a missing model choice raise."""
        from . import memory

        split = getattr(build, "parts", None)
        parts = split(self._room(memory.MEMORY_ROOM)) if callable(split) else None
        if parts:
            return self._write_memory_split(epoch=epoch, generation=generation,
                                            request=build, parts=parts)
        prompt, clip = build(self._room(memory.MEMORY_ROOM))
        clip = dict(clip)
        counts = {"calls": 0, "cached": 0}

        def smaller(room: int) -> str:
            text, used = build(room)
            clip.update(used)
            return text

        mem_system = memory.MEMORY_SYSTEM
        if not _client_has_tools(self._client):
            mem_system += _NO_TOOLS
        found, error, retried, cached = self._ask(
            ProposalContext(epoch=epoch, generation=generation), mem_system, prompt,
            {"kind": "memory"}, memory.parse_note, counts, rebuild=smaller,
            missing='the answer has no "memory" note')
        return {"note": found, "error": error, "context_retry": retried, "cached": cached,
                "calls": counts["calls"], "clipped_items": int(clip.get("items") or 0),
                "clipped_chars": int(clip.get("chars") or 0), "prompt_chars": len(prompt)}

    def _write_memory_split(self, *, epoch: int, generation: int, request: Any,
                            parts: list[list[Any]]) -> dict[str, Any]:
        """A memory pass too long for one call: one comparison call per part (kind
        ``memory_compare``, concurrently, at most ``analysts.CONCURRENCY`` in flight),
        each reading its pairs whole and writing observations, then one synthesis call
        (kind ``memory``) that writes the note from them all. Every call is retried,
        cached and traced as an analyst call is (`_ask`), so a resumed pass pays only for
        the calls it did not finish: the synthesis request holds every observation, so
        it is answered from the cache only when every comparison answered the same. A
        failed comparison fails the pass (no synthesis on part of the evidence), as a
        failed single call does. A person's stop, or a call that stops the pass (a spent
        budget, a cancelled run), starts no further comparison call (`_guarded`)."""
        from concurrent.futures import ThreadPoolExecutor

        from . import analysts, memory

        ctx = ProposalContext(epoch=epoch, generation=generation)
        counts = {"calls": 0, "cached": 0}
        total = len(parts)

        def compare(numbered: tuple[int, list[Any]]) -> dict[str, Any]:
            number, part = numbered
            items = [str(entry["id"]) for entry in part]
            prompt, clip = request.compare_prompt(part, number, total, self._room(memory.MEMORY_ROOM))
            clip = dict(clip)

            def smaller(room: int) -> str:
                text, used = request.compare_prompt(part, number, total, room)
                clip.update(used)
                return text

            cmp_system = memory.COMPARE_SYSTEM
            if not _client_has_tools(self._client):
                cmp_system += _NO_TOOLS
            found, error, retried, cached = self._ask(
                ctx, cmp_system, prompt,
                {"kind": "memory_compare", "part": number, "parts": total, "items": items},
                memory.parse_observations, counts, rebuild=smaller,
                missing='the answer has no "observations" list')
            return {"part": number, "items": items, "observations": found, "error": error,
                    "context_retry": retried, "cached": cached,
                    "clipped_items": int(clip.get("items") or 0),
                    "clipped_chars": int(clip.get("chars") or 0), "prompt_chars": len(prompt)}

        with ThreadPoolExecutor(max_workers=max(1, min(analysts.CONCURRENCY, total))) as pool:
            results = list(pool.map(self._guarded(compare), enumerate(parts, 1)))
        out: dict[str, Any] = {
            "parts": total,
            "clipped_items": sum(r["clipped_items"] for r in results),
            "clipped_chars": sum(r["clipped_chars"] for r in results),
            "compare_chars": [r["prompt_chars"] for r in results]}
        failed = [r for r in results if r["error"]]
        if failed:
            return {**out, "note": None, "calls": counts["calls"],
                    "context_retry": any(r["context_retry"] for r in results),
                    "cached": all(r["cached"] for r in results), "prompt_chars": 0,
                    "error": f"comparison part {failed[0]['part']} of {total} failed: "
                             f"{failed[0]['error']}"}
        prompt, cuts = request.synthesis_prompt(results, self._room(memory.MEMORY_ROOM))
        cuts = dict(cuts)

        def smaller(room: int) -> str:
            # The retried request's cuts are the ones the synthesis read.
            text, used = request.synthesis_prompt(results, room)
            cuts.update(used)
            return text

        syn_system = memory.SYNTHESIS_SYSTEM
        if not _client_has_tools(self._client):
            syn_system += _NO_TOOLS
        found, error, retried, cached = self._ask(
            ctx, syn_system, prompt, {"kind": "memory", "parts": total},
            memory.parse_note, counts, rebuild=smaller,
            missing='the answer has no "memory" note')
        return {**out, "note": found, "error": error, "calls": counts["calls"],
                "context_retry": retried or any(r["context_retry"] for r in results),
                "cached": cached and all(r["cached"] for r in results),
                "prompt_chars": len(prompt),
                **({"synthesis_cuts": cuts} if any(cuts.values()) else {})}

    def _guarded(self, work: Callable[[Any], Any]) -> Callable[[Any], Any]:
        """``work`` for one call of a stage's pool, not started once a person has asked
        the run to stop (``stop_check``: `RunStopped`) or once an earlier call of the
        same pool raised (a spent budget, a cancelled run, a stop): that error is
        raised again, so calls still queued are never made."""
        import threading

        from .base import RunStopped

        halted: list[BaseException] = []
        lock = threading.Lock()

        def run(arg: Any) -> Any:
            with lock:
                if halted:
                    raise halted[0]
            check = getattr(self, "stop_check", None)
            if callable(check) and check():
                exc: BaseException = RunStopped(
                    "a person asked the run to stop; the stage's remaining optimizer calls "
                    "were not started")
                with lock:
                    halted.append(exc)
                raise exc
            try:
                return work(arg)
            except BaseException as exc:
                with lock:
                    halted.append(exc)
                raise

        return run

    def _room(self, fixed: int, chars_per_token: float | None = None) -> int:
        """``fixed`` (a call's room on a large-window model), capped by this optimizer's
        model's own window (`analysts.window_room`, at ``chars_per_token`` when given):
        a request sized to fit it, not to fill it, so a small-window model gets room to
        answer."""
        from . import analysts

        room = (analysts.window_room(self._client) if chars_per_token is None
                else analysts.window_room(self._client, chars_per_token))
        return min(fixed, room) if room else fixed

    # What its renderings read again is kept for the round only (`evidence.keeping`).
    @keeping()
    def _round_analysis(self, ctx: ProposalContext) -> dict[str, Any] | None:
        """The analysis of this proposal step, made once: keyed by the epoch, the
        generation, the edited candidate, its train records, the stage's settings and
        the optimizer's model (`analysts.round_key`), so a retry in the same step reuses
        it and pays for no call (the memory note it read is the epoch's, the same for
        every attempt). Kept in memory and in
        ``analyst_findings/round-<key>.json``, so a resumed run reuses it too."""
        from pathlib import Path

        from . import analysts

        key = analysts.round_key(ctx, self._model_id())
        held = self.__dict__.get("_held_analysis")
        if held is not None and held[0] == key:
            return held[1]
        store = (Path(self.trace_path).parent / "analyst_findings" / f"round-{key}.json"
                 if self.trace_path is not None else None)
        if store is not None and store.exists():
            try:
                saved = json.loads(store.read_text())
            except (OSError, json.JSONDecodeError):
                saved = None
            if isinstance(saved, dict) and saved.get("key") == key:
                # Made and journaled by an earlier process: nothing was paid now, so no
                # call of it counts as retried or clipped now either.
                analysis = {**saved, "cached": saved.get("cached", 0) + saved.get("calls", 0),
                            "calls": 0,
                            **{part: [{**entry, "cached": True} for entry in saved.get(part) or ()]
                               for part in ("batches", "merges")}}
                self._held_analysis = (key, analysis)
                return analysis
        analysis = self._analyse(ctx, key)
        if analysis is not None:
            self._held_analysis = (key, analysis)
            failed = (any(b.get("error") for b in analysis["batches"])
                      or any(m.get("error") for m in analysis["merges"]))
            # A step with a failed call is kept for its retries, not for a resumed run,
            # which tries the failed calls again (the others from their own cache).
            if store is not None and not failed:
                try:
                    store.parent.mkdir(parents=True, exist_ok=True)
                    store.write_text(json.dumps(analysis, default=str))
                except OSError:
                    pass
        return analysis

    def _analyse(self, ctx: ProposalContext, key: str = "") -> dict[str, Any] | None:
        """The analyst stage (`optim.analysts`, ``ctx.analysts``): failure and success
        analysts over batches of the edited candidate's train items, concurrently, then
        the failure-first merge into one ranked list. ``None`` without items. When a
        call stops the stage (a spent budget), ``last_analysis`` holds what it made and
        paid so far, with the ``error``, for the loop to journal, and the error is
        raised."""
        from concurrent.futures import ThreadPoolExecutor

        from . import analysts

        conf = analysts.settings(**{k: v for k, v in ctx.analysts.items()
                                    if k in ("group_size", "merge_batch_size", "max_batches")})
        failures, successes = analysts.split(ctx.item_records, int(ctx.epoch))
        if not failures and not successes:
            return None
        pipeline = analysts.pipeline_text(ctx)
        analyst_room = self._room(analysts.ANALYST_ROOM, analysts.ANALYST_CHARS_PER_TOKEN)
        # Batches of up to group_size, each closed early rather than cut when the next
        # item whole would not fit the call's room: every item whole, in one batch.
        plan, left = analysts.batches(failures, successes, group_size=conf["group_size"],
                                      max_batches=conf["max_batches"],
                                      fits=analysts.packer(ctx, pipeline, failures, successes,
                                                           room=analyst_room))
        totals = {kind: sum(1 for k, _i, _g in plan if k == kind) for kind in analysts.KINDS}
        analysed = {str(r.get("id")) for _k, _i, group in plan for r in group}
        counts = {"calls": 0, "cached": 0}
        merges: list[dict[str, Any]] = []
        done: list[dict[str, Any]] = []

        def made(findings: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
            return {"key": key, "epoch": ctx.epoch, "generation": ctx.generation,
                    "candidate": ctx.parent, **conf,
                    "batches": [{k: v for k, v in b.items() if k != "found"} for b in done],
                    "merges": sorted(merges, key=lambda m: (m["step"], m["level"], m["batch"])),
                    "not_analysed": left, "findings": list(findings), **counts, **extra}

        def analyse(batch: tuple[str, int, list[dict[str, Any]]]) -> dict[str, Any]:
            kind, index, group = batch
            items = [str(r.get("id")) for r in group]
            prompt, clip = analysts.analyst_batch(ctx, kind, index, totals[kind], group,
                                                  pipeline, room=analyst_room)

            def smaller(room: int) -> str:
                # The same batch re-clipped within ``room``; its clipping is the one
                # the analyst read, so it is the one recorded.
                text, clip_used = analysts.analyst_batch(ctx, kind, index, totals[kind],
                                                         group, pipeline, room=room)
                clip.update(clip_used)
                return text

            found, error, retried, cached = self._ask(
                ctx, analysts.system(kind), prompt,
                {"kind": f"analyst_{kind}", "group": index, "items": items},
                lambda payload: analysts.parse_findings(payload, kind, items), counts,
                rebuild=smaller)
            return {"kind": kind, "index": index, "items": items, "found": found or [],
                    "findings": len(found or ()), "clipped": clip["items"],
                    "clipped_chars": clip["chars"],
                    **({"context_retry": True} if retried else {}),
                    **({"cached": True} if cached else {}),
                    "error": error}

        def merge_lists(step: str, lists: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
            """SkillOpt's hierarchical merge (``aggregate.py``): lists without findings
            are dropped, one list is not merged, and each level merges batches of
            ``merge_batch_size``; an unreadable merge keeps every input finding."""
            current = [found for found in lists if found]
            level = 0
            while len(current) > 1:
                level += 1
                size = conf["merge_batch_size"]
                chunks = [current[i:i + size] for i in range(0, len(current), size)]

                def merge(numbered: tuple[int, list[list[dict[str, Any]]]],
                          level: int = level) -> list[dict[str, Any]]:
                    number, chunk = numbered
                    if len(chunk) == 1:
                        return chunk[0]
                    found, error, retried, cached = self._ask(
                        ctx, analysts.merge_system(step),
                        analysts.merge_prompt(ctx, step, chunk, level, pipeline),
                        {"kind": f"analyst_merge_{step}", "level": level, "batch": number,
                         "lists": len(chunk)},
                        lambda payload: analysts.parse_findings(payload, step, sorted(analysed),
                                                                limit=None), counts,
                        rebuild=lambda room: analysts.fit_merge_prompt(ctx, step, chunk, level,
                                                                       room))
                    merges.append({"step": step, "level": level, "batch": number,
                                   "lists": len(chunk), "fallback": found is None,
                                   **({"context_retry": True} if retried else {}),
                                   **({"cached": True} if cached else {}),
                                   "error": error})
                    return found if found is not None else [f for part in chunk for f in part]

                with ThreadPoolExecutor(max_workers=max(1, min(analysts.CONCURRENCY,
                                                               len(chunks)))) as pool:
                    current = list(pool.map(self._guarded(merge), enumerate(chunks, 1)))
            return current[0] if current else []

        try:
            with ThreadPoolExecutor(max_workers=max(1, min(analysts.CONCURRENCY,
                                                           len(plan)))) as pool:
                done[:] = list(pool.map(self._guarded(analyse), plan))
            contrast_findings: list[dict[str, Any]] = []
            if ctx.flip_items:
                result = analysts.contrast_batch(ctx, ctx.flip_items, pipeline)
                if result is not None:
                    prompt, clip = result
                    items = [str(fi["item"]) for fi in ctx.flip_items]
                    found, error, retried, cached = self._ask(
                        ctx, analysts.CONTRAST_SYSTEM, prompt,
                        {"kind": "analyst_contrast", "items": items},
                        lambda payload: analysts.parse_findings(payload, "failure", items),
                        counts)
                    done.append({"kind": "contrast", "index": 1, "items": items,
                                 "found": found or [], "findings": len(found or ()),
                                 "clipped": clip["items"], "clipped_chars": clip["chars"],
                                 **({"context_retry": True} if retried else {}),
                                 **({"cached": True} if cached else {}),
                                 "error": error})
                    contrast_findings = found or []
            with ThreadPoolExecutor(max_workers=2) as pool:
                failure_side, success_side = pool.map(
                    lambda kind: merge_lists(kind, [b["found"] for b in done
                                                    if b["kind"] == kind]
                                             + ([contrast_findings] if kind == "failure"
                                                and contrast_findings else [])),
                    analysts.KINDS)
            if failure_side and success_side:
                found, error, retried, cached = self._ask(
                    ctx, analysts.merge_system("final"),
                    analysts.merge_prompt(ctx, "final", [failure_side, success_side], 0,
                                          pipeline),
                    {"kind": "analyst_merge_final", "level": 0, "batch": 1, "lists": 2},
                    lambda payload: analysts.parse_findings(payload, "failure",
                                                            sorted(analysed), limit=None),
                    counts,
                    rebuild=lambda room: analysts.fit_merge_prompt(
                        ctx, "final", [failure_side, success_side], 0, room))
                merges.append({"step": "final", "level": 0, "batch": 1, "lists": 2,
                               "fallback": found is None,
                               **({"context_retry": True} if retried else {}),
                               **({"cached": True} if cached else {}),
                               "error": error})
                # SkillOpt's fallback: the failure findings first, then the success ones.
                ranked = found if found is not None else [*failure_side, *success_side]
            else:
                ranked = failure_side or success_side
        except BaseException as exc:
            # What was made and paid before the stop, for the loop to journal.
            self.last_analysis = made([], error=f"{type(exc).__name__}: {exc}")
            raise
        return made(ranked)

    def repair(self, ctx: ProposalContext, proposal: Proposal, reasons: Sequence[str],
               parent: Candidate) -> Proposal | None:
        """The slim repair call (`optim.repair`): the refused proposal, its reasons and
        what fixing its mechanics needs, not the whole request; the fixed proposal."""
        return _repair(self, ctx, proposal, reasons, parent)

    def revise(self, ctx: ProposalContext, proposal: Proposal, reasons: Sequence[str],
               parent: Candidate) -> Proposal | None:
        """One slim call (`optim.revision`): the proposal refused for
        overfitting, and the pipeline context; the revised proposal."""
        return _revise_idea(self, ctx, proposal, reasons, parent)

    def review_wiring(self, ctx: ProposalContext, proposal: Proposal, warnings: Sequence[str],
                      parent: Candidate) -> Proposal | None:
        """One slim call (`repair.wiring_request`): the proposal, the wiring warnings its
        edit adds and what changing its wiring needs; the proposal with its wiring changed,
        or ``None`` when it keeps it (or the call fails)."""
        return _review_wiring(self, ctx, proposal, warnings, parent)

    def propose_drafts(
        self, ctx: ProposalContext, k: int, n: int, parents: Sequence[Candidate]
    ) -> DraftSet:
        """One model call with K self-ranked drafts.

        Calls ``propose(ctx, n, parents)`` and returns a ``DraftSet`` whose
        *chosen* entries are the ``Proposal`` objects ``propose`` returned
        (identity-preserved, placeholders included).  The remaining parsed
        drafts are appended for the ranker and the trace.
        """
        self._last_draft_set = None
        proposals = self.propose(ctx, n, parents)
        chosen_drafts = tuple(Draft(proposal=p, rank=0) for p in proposals)
        extra: tuple[Draft, ...] = ()
        if self._last_draft_set is not None and self._last_draft_set.drafts:
            proposed_edits = [p.edit for p in proposals]
            extra = tuple(d for d in self._last_draft_set.drafts
                          if d.proposal.edit not in proposed_edits)
        all_drafts = chosen_drafts + extra
        return DraftSet(
            drafts=all_drafts,
            chosen=tuple(range(len(chosen_drafts))),
            ranking_reasoning=(self._last_draft_set.ranking_reasoning
                               if self._last_draft_set else ""),
            mode="self",
            requested=k,
            warning=(self._last_draft_set.warning
                     if self._last_draft_set else ""),
        )

    def propose(
        self, ctx: ProposalContext, n: int, parents: Sequence[Candidate]
    ) -> list[Proposal]:
        self.last_analysis = None
        if ctx.added_steps:
            ctx = replace(ctx, added_steps=self._review_steps(ctx))
        if ctx.analysts and ctx.item_records:
            # The analysts read every item in full and their ranked findings take the
            # readers' place, as SkillOpt's analysts are its only reading of the traces.
            self.last_analysis = self._round_analysis(ctx)
            ctx = replace(ctx, analysis=self.last_analysis)
        groups = trajectory_groups(ctx.item_records, ctx.evidence_budget) if ctx.item_records else []
        if len(groups) > 1 and ctx.analysis is None:
            findings, failures = self._read(ctx, groups)
            ctx = replace(ctx, reader_findings=findings, reader_failures=failures)
        suffix = (f"\n\nPropose at most {max(1, n)} update(s). "
                  "Reply with the JSON object described under 'Answer' and nothing else.")
        # The request's room (``PROPOSAL_ROOM``, capped by the model's window: `_room`) is
        # the whole call's: the system prompt and this closing line come off it before the
        # context fits itself in.
        if ctx.request_room:
            ctx = replace(ctx, request_room=self._room(ctx.request_room))
        ctx = replace(ctx, proposals=max(1, n), request_room=(
            max(1, ctx.request_room - len(self._system or "") - len(suffix))
            if ctx.request_room else 0))

        def proposal_call(ctx: ProposalContext, question: str, **extra: Any) -> dict[str, Any]:
            return {"kind": "proposal", "epoch": ctx.epoch, "generation": ctx.generation,
                    "system": self._system, "prompt": question, **extra,
                    **({"parent": ctx.parent} if ctx.parent else {}),
                    **({"prior_in_round": len(ctx.prior_proposals)}
                       if ctx.prior_proposals else {}),
                    # What the request left out of items' texts (item, step, chars): ours
                    # to read; the request itself says only "[… N chars omitted]".
                    **({"omissions": list(ctx.omissions)} if ctx.omissions else {})}

        from . import analysts

        question = f"{ctx.render()}{suffix}"
        call = proposal_call(ctx, question)
        try:
            answer = self._ask_proposal(call, question)
        except Exception as exc:
            # Refused as longer than the model's context, though within its room (a
            # smaller window, denser text): asked once more at half its length, as the
            # analysts' calls are (`_ask`). The items' texts give way: the items in full
            # and the last edit's blocks (`ProposalContext.render`), each cut to fit or
            # named, whatever their sizes.
            if (isinstance(exc, _fatal())
                    or not analysts.context_overflow(f"{type(exc).__name__}: {exc}")):
                raise
            smaller = replace(ctx, request_room=max(1, len(question) // 2 - len(suffix)),
                              shown_items_room=0)
            shorter = f"{smaller.render()}{suffix}"
            if len(shorter) >= len(question):
                raise  # nothing gave way: the same request would be refused again
            ctx, question = smaller, shorter
            call = proposal_call(ctx, question, context_retry=True)
            answer = self._ask_proposal(call, question)
        text, payload, malformed, attempt = answer
        call["attempt"] = attempt
        if malformed:
            # Nothing of a broken answer is read: an object nested in it is a fragment
            # (D-s42 epoch 5 read the first edit of a two-proposal answer as the whole
            # answer, dropped the other proposal and the diagnosis, and counted nothing
            # unreadable). One refused stand-in per proposal asked for, so the loop
            # counts them and asks again, with why, while it has attempts left.
            self.last_diagnosis = self.last_considered = ""
            drafts_hint = ""
            if ctx.proposal_drafts > 1 and "cut off" in malformed:
                drafts_hint = (f"; your answer was too long — write fewer drafts "
                               f"(or none) so the proposals fit in the output")
            why = (f"your whole answer was not valid JSON ({malformed}), so nothing in it "
                   "was read: none of its proposals, nor its diagnosis"
                   f"; answer again with one valid JSON object{drafts_hint}")
            unreadable = [Proposal(edit={UNREADABLE_PROPOSAL: why}) for _ in range(max(1, n))]
            self.record_call(**call, reply=text, proposals=0, unreadable=len(unreadable),
                             diagnosis="", considered="", error=f"malformed answer: {malformed}")
            return unreadable
        # need_traces follow-up: when analysts ran and the proposer asks for item traces,
        # send them in one follow-up turn and take the final answer from that turn.
        need_traces = payload.get("need_traces") if isinstance(payload, dict) else None
        if (isinstance(need_traces, list) and need_traces and ctx.analysis is not None
                and ctx.item_records):
            asked = [str(item_id) for item_id in need_traces[:3]]
            self.record_call(**call, reply=text, proposals=0, error=None,
                             diagnosis=str(payload.get("diagnosis", "") or ""),
                             considered=considered_text(payload.get("considered")),
                             need_traces=asked)
            from .request.items import render_traces_for_items

            # The follow-up is the same conversation, not a new one: the original request
            # (pipeline, summary, findings, operations, answer format), the first reply,
            # then the traces. Sent alone, the traces left the model without the
            # pipeline or the answer format, and its reply had no proposals (a real
            # replay: four unreadable entries, a per-item issue list as the diagnosis).
            traces_text = (f"{question}\n\n## Your first reply\n\n{text.strip()}\n\n"
                           f"{render_traces_for_items(asked, ctx.item_records)}")
            follow_call = {"kind": "proposal_traces", "epoch": ctx.epoch,
                           "generation": ctx.generation, "system": self._system,
                           "prompt": traces_text, "need_traces": asked,
                           **({"parent": ctx.parent} if ctx.parent else {})}
            try:
                text, payload, malformed, attempt = self._ask_proposal(follow_call, traces_text)
            except Exception:
                # The follow-up failed; fall through with the original answer.
                payload = payload  # noqa: PLW0127
                malformed = ""
            else:
                call = follow_call
                call["attempt"] = attempt
                if malformed:
                    self.last_diagnosis = self.last_considered = ""
                    why = (f"your follow-up answer was not valid JSON ({malformed})")
                    unreadable = [Proposal(edit={UNREADABLE_PROPOSAL: why})
                                  for _ in range(max(1, n))]
                    self.record_call(**call, reply=text, proposals=0,
                                     unreadable=len(unreadable), error=f"malformed: {malformed}")
                    return unreadable

        self.last_diagnosis = str(payload.get("diagnosis", "") or "")
        self.last_considered = considered_text(payload.get("considered"))

        # --- always parse proposals normally ---
        parent_ids = {parent.id for parent in parents}
        # A proposal that names no parent belongs to the pipeline the request showed
        # ("The pipeline you may edit" is ``ctx.parent``'s). Left unset, the loop
        # applied it to the first parent it was handed, which without the validation
        # gate is the seed: edits written for the leader landed on the seed.
        described = ctx.parent if ctx.parent in parent_ids else None

        proposals: list[Proposal] = []
        # An entry with no usable edit is refused, not dropped: the loop counts it and
        # the next request says why. Listed first, so a batch filled by the readable
        # ones cannot skip it.
        unreadable: list[Proposal] = []
        listed, missing = _answered_proposals(payload)
        if missing:
            unreadable.append(unreadable_proposal(payload, missing))
        for raw in listed:
            steps, why = _proposal_edits(raw)
            if not steps:
                unreadable.append(unreadable_proposal(raw, why))
                continue
            parent = raw.get("parent")
            proposals.append(
                Proposal(
                    edits=tuple(steps),
                    rationale=str(raw.get("rationale", "") or ""),
                    prediction=str(raw.get("prediction", "") or ""),
                    confidence=_confidence(raw.get("confidence")),
                    parent=parent if parent in parent_ids else described,
                    addresses=str(raw.get("addresses", "") or ""),
                    flow_change=str(raw.get("flow_change", "") or ""),
                )
            )

        # --- drafts extraction (proposal_drafts > 1): trace only ---
        draft_set = _extract_drafts(payload, ctx.proposal_drafts, proposals)
        self._last_draft_set = draft_set

        proposals = [*unreadable, *proposals[: max(1, n)]]
        self.record_call(**call, reply=text, proposals=len(proposals) - len(unreadable),
                         unreadable=len(unreadable),
                         diagnosis=self.last_diagnosis, considered=self.last_considered,
                         error=None,
                         **({"draft_set": draft_set.to_dict()} if draft_set else {}))
        return proposals


def _repair(optimizer: AutoresearchOptimizer, ctx: ProposalContext, proposal: Proposal,
            reasons: Sequence[str], parent: Candidate) -> Proposal | None:
    """`AutoresearchOptimizer.repair`: one slim repair call (`repair.repair_request`),
    recorded in the trace (kind ``repair``); the fixed proposal, or ``None`` when the
    call fails or the answer carries no fixed edits."""
    from . import repair

    text = repair.repair_request(
        proposal, reasons, parent.state, catalogue=ctx.catalogue, code_nodes=ctx.code_nodes,
        person_gates=ctx.person_gates, protected=ctx.protected, max_edits=ctx.max_edits)
    call = {"kind": "repair", "epoch": ctx.epoch, "generation": ctx.generation,
            "parent": parent.id, "refused": list(reasons), "system": optimizer._system,
            "prompt": text}
    reply, error, _overflow, made = optimizer._complete(call, text, optimizer._system)
    if reply is None:
        return None
    try:
        payload, malformed = answer_json(reply)
    except Exception as exc:  # an unreadable answer is a failed repair, never fatal
        payload, malformed = {}, f"{type(exc).__name__}: {exc}"
    fixed, why = (None, f"malformed answer: {malformed}") if malformed else \
        repair.repaired_proposal(payload, proposal)
    optimizer.record_call(**call, attempt=made, reply=reply, error=None if fixed else why,
                          proposals=1 if fixed else 0)
    return fixed


def _review_wiring(optimizer: AutoresearchOptimizer, ctx: ProposalContext, proposal: Proposal,
                   warnings: Sequence[str], parent: Candidate) -> Proposal | None:
    """`AutoresearchOptimizer.review_wiring`: one slim call (`repair.wiring_request`),
    recorded in the trace (kind ``wiring_review``). Its ``why`` is kept in
    ``last_wiring_answer``; an answer with no edits keeps the change."""
    from . import repair

    optimizer.last_wiring_answer = ""
    text = repair.wiring_request(
        proposal, warnings, parent.state, catalogue=ctx.catalogue, code_nodes=ctx.code_nodes,
        person_gates=ctx.person_gates, protected=ctx.protected, max_edits=ctx.max_edits)
    call = {"kind": "wiring_review", "epoch": ctx.epoch, "generation": ctx.generation,
            "parent": parent.id, "warnings": list(warnings), "system": optimizer._system,
            "prompt": text}
    reply, error, _overflow, made = optimizer._complete(call, text, optimizer._system)
    if reply is None:
        return None
    try:
        payload, malformed = answer_json(reply)
    except Exception as exc:  # an unreadable answer keeps the change, never fatal
        payload, malformed = {}, f"{type(exc).__name__}: {exc}"
    payload = payload if isinstance(payload, dict) else {}
    optimizer.last_wiring_answer = str(payload.get("why") or "").strip()
    fixed, why = (None, f"malformed answer: {malformed}") if malformed else \
        repair.repaired_proposal(payload, proposal)
    optimizer.record_call(**call, attempt=made, reply=reply,
                          error=None if fixed or not malformed else why,
                          kept=fixed is None, proposals=1 if fixed else 0)
    return fixed


def _revise_idea(optimizer: AutoresearchOptimizer, ctx: ProposalContext, proposal: Proposal,
                 reasons: Sequence[str], parent: Candidate) -> Proposal | None:
    """`AutoresearchOptimizer.revise`: one slim call (`revision.revision_request`),
    recorded in the trace (kind ``revision``); the revised proposal, or ``None``
    when the call fails or carries no revised edits."""
    from . import revision

    text = revision.revision_request(
        proposal, reasons, parent.state, catalogue=ctx.catalogue, code_nodes=ctx.code_nodes,
        person_gates=ctx.person_gates, protected=ctx.protected, max_edits=ctx.max_edits)
    call = {"kind": "revision", "epoch": ctx.epoch, "generation": ctx.generation,
            "parent": parent.id, "refused": list(reasons), "system": optimizer._system,
            "prompt": text}
    reply, error, _overflow, made = optimizer._complete(call, text, optimizer._system)
    if reply is None:
        return None
    try:
        payload, malformed = answer_json(reply)
    except Exception as exc:
        payload, malformed = {}, f"{type(exc).__name__}: {exc}"
    revised, why = (None, f"malformed answer: {malformed}") if malformed else \
        revision.revised_proposal(payload, proposal)
    optimizer.record_call(**call, attempt=made, reply=reply, error=None if revised else why,
                          proposals=1 if revised else 0)
    return revised


def _rank_value(value: Any) -> int:
    """Parse a rank like ``_confidence`` does: tolerant of non-numeric values."""
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _extract_drafts(payload: dict[str, Any], k: int,
                    used_proposals: list["Proposal"] | None = None) -> "DraftSet | None":
    """Extract the ``drafts`` section from a proposal reply when ``proposal_drafts > 1``.

    Returns a :class:`DraftSet` for the optimizer trace or ``None`` when K == 1.
    The ``used_proposals`` are the proposals actually used (from the ``proposals``
    field); the DraftSet records what was used and warns when the rank-1 draft
    disagrees with the used proposal.

    A malformed drafts section is recorded with a warning; the caller always uses
    the reply's ``proposals`` field regardless."""
    from .types import Draft, DraftSet, Proposal

    if k <= 1:
        return None
    raw_drafts = payload.get("drafts") if isinstance(payload, dict) else None
    ranking_reasoning = str(payload.get("ranking_reasoning", "") or "") if isinstance(payload, dict) else ""
    if not isinstance(raw_drafts, list):
        return DraftSet(ranking_reasoning=ranking_reasoning, requested=k, mode="self",
                        warning="drafts section missing or not a list; using proposals as given")
    drafts: list[Draft] = []
    for entry in raw_drafts[:k]:
        if not isinstance(entry, dict):
            continue
        raw = entry.get("draft", {})
        if not isinstance(raw, dict):
            raw = {}
        steps, _why = _proposal_edits(raw)
        drafts.append(Draft(
            proposal=Proposal(
                edits=tuple(steps) if steps else (),
                edit=raw.get("edit", {}) if not steps else {},
                rationale=str(raw.get("rationale", "") or ""),
                prediction=str(raw.get("prediction", "") or ""),
                confidence=_confidence(raw.get("confidence")),
                parent=str(raw.get("parent", "") or "") or None,
                addresses=str(raw.get("addresses", "") or ""),
                flow_change=str(raw.get("flow_change", "") or ""),
            ),
            critique=str(entry.get("critique", "") or ""),
            rank=_rank_value(entry.get("rank")),
        ))
    if not drafts:
        return DraftSet(ranking_reasoning=ranking_reasoning, requested=k, mode="self",
                        warning="drafts section present but empty or unreadable")

    # Record which *draft* indices match the used proposals (by edit equality).
    used = used_proposals or []
    chosen_indices = tuple(
        i for i, d in enumerate(drafts)
        if any(d.proposal.edit == p.edit for p in used)
    )

    # Check for disagreement: the rank-1 draft's edit vs the used proposal's edit.
    warning = ""
    rank1 = [d for d in drafts if d.rank == 1]
    if rank1 and used:
        rank1_edit = rank1[0].proposal.edit
        used_edit = used[0].edit
        if rank1_edit != used_edit:
            warning = ("rank-1 draft edit differs from proposals field; "
                       "using proposals as the model's chosen answer")

    return DraftSet(drafts=tuple(drafts), chosen=chosen_indices,
                    ranking_reasoning=ranking_reasoning, mode="self", requested=k,
                    warning=warning)


def _parse_edit(edit: Any) -> dict[str, Any] | None:
    if isinstance(edit, str):
        try:
            edit = json.loads(edit)
        except json.JSONDecodeError:
            return None
    return edit if isinstance(edit, dict) and "op" in edit else None


#: The keys of an answered proposal that are about the proposal, not its edit.
PROPOSAL_FIELDS = ("rationale", "prediction", "confidence", "parent", "addresses",
                   "flow_change")
#: The keys that hold an answered proposal's edit (``_proposal_edits``).
EDIT_KEYS = ("edit", "edits", "edit_json")


def _answered_proposals(payload: dict[str, Any]) -> tuple[list[Any], str]:
    """The proposal entries of an answer, and why there are none when it has no
    ``proposals`` list: its ``proposals`` (one object counts as one entry), else a
    single ``proposal``, else the answer itself when it is one proposal (an edit
    written at its top level, or an ``edit``/``edits`` beside the diagnosis). An empty
    ``proposals`` list is an answer that proposes nothing, not a malformed one."""
    if "proposals" in payload or "proposal" in payload:
        listed = payload["proposals"] if "proposals" in payload else payload["proposal"]
        if not listed:
            return [], ""
        return (list(listed) if isinstance(listed, (list, tuple)) else [listed]), ""
    if "op" in payload or any(key in payload for key in EDIT_KEYS):
        return [payload], ""
    return [], 'the answer has no "proposals" list'


def _op_fields(op: Any) -> tuple[str, ...] | None:
    """The fields the catalogue's ``op`` takes, or ``None`` for an op it does not have."""
    for entry in nn_edits.catalogue("broad"):
        if entry["op"] == op:
            return tuple(entry["fields"])
    return None


def _proposal_edits(raw: Any) -> tuple[list[dict[str, Any]], str]:
    """The edits one answered proposal carries, in order, or none and why: its
    ``edits`` list (a compound proposal), else its single ``edit``, else -- an edit
    written at the proposal's top level (``{"op": ..., "rationale": ...}``) -- the
    fields its op takes (``_op_fields``). An entry that is not an edit
    drops the whole proposal: applying the rest would score something the model did
    not propose. More edits than the run allows are kept, so the loop refuses them
    with the reason (``E-too-many-edits``) the next request shows."""
    if not isinstance(raw, dict):
        return [], f"a proposal is a JSON object, not {type(raw).__name__}"
    listed = raw.get("edits")
    if isinstance(listed, list) and listed:
        steps = [_parse_edit(edit) for edit in listed]
        bad = [index for index, step in enumerate(steps, 1) if step is None]
        if bad:
            return [], (f"entry {bad[0]} of its {len(steps)} edits is not an edit object "
                        "naming its op")
        return steps, ""  # type: ignore[return-value]
    if "op" in raw and not any(key in raw for key in EDIT_KEYS):
        # Only what the op takes: a proposal-level key ("id", "diagnosis") left in
        # would be read as the edit's own (an "id" naming a node to remove). An op the
        # catalogue lacks keeps its fields less the proposal's, for E-op to name.
        fields = _op_fields(raw["op"])
        return [{key: value for key, value in raw.items()
                 if (key == "op" or key in fields if fields is not None
                     else key not in PROPOSAL_FIELDS)}], ""
    single = _parse_edit(raw.get("edit") or raw.get("edit_json"))
    if single is not None:
        return [single], ""
    if any(key in raw for key in EDIT_KEYS):
        return [], "its edit is not an edit object naming its op"
    return [], "it carries no edit (no \"edit\", \"edits\" or \"op\")"


def _confidence(value: Any) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


#: A fenced block of a reply: its opening and its closing fence each start a line. A
#: fence quoted inside a JSON string never starts a line (a JSON string holds no raw
#: newline), so an answer that says "a single ```python``` block" is not cut there and
#: no object nested in it is taken for the answer. The answer may start on the opening
#: fence's line (```json{...); a fence written mid-line, or closing on the JSON's own
#: line, is not counted, and the whole reply is read instead.
_FENCED = re.compile(r"^[ \t]*```[\w+.#-]*[ \t]*(.*?)^[ \t]*```", re.DOTALL | re.MULTILINE)


def _fenced_blocks(text: str) -> list[str]:
    """The contents of ``text``'s fenced blocks, in order (`_FENCED`)."""
    return _FENCED.findall(text)


def extract_json(text: str) -> dict[str, Any]:
    """The first JSON object in ``text``, fenced or bare.

    A model's answer is prose with an object in it often enough that refusing
    anything but a bare object would waste most of the tokens it just spent.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("the model returned nothing")
    fenced = _fenced_blocks(text)
    for chunk in [*fenced, text]:
        found = _first_object(chunk)
        if found is not None:
            return found
    raise ValueError(f"no JSON object in the model's answer: {text[:400]!r}")


def reply_object(text: str) -> dict[str, Any]:
    """The JSON object a reader's, a step review's or the integrity judge's reply answers
    with: the first top-level object of the first fenced block that has one (a fence
    starts a line, `_fenced_blocks`), else of the reply (`_top_object`: by its own braces, strings skipped; never one nested inside
    another). A top-level span that starts like a JSON object and does not parse refuses
    the reply only when no earlier top-level object parsed, with the parser's message
    and where (the line, column and the text there): so an object nested inside a broken
    answer is never read as the answer, a broken fragment after a valid answer (an
    example in prose) does not undo it, and nothing is repaired. The proposer's answer
    has its own rules (`answer_json`). No object at all raises as `extract_json` does."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("the model returned nothing")
    for chunk in _fenced_blocks(text):
        found, _problem = _top_object(chunk)
        if found is not None:
            return found
    found, problem = _top_object(text)
    if found is not None:
        return found
    if problem:
        raise ValueError(f"the answer's JSON object is not valid JSON: {problem}")
    raise ValueError(f"no JSON object in the model's answer: {text[:400]!r}")


def _top_object(text: str) -> tuple[dict[str, Any] | None, str]:
    """``text``'s first top-level JSON object and ``""``; or ``None`` and why, when a
    span that starts like a JSON object is broken (or never closed) before any object
    parses; or ``(None, "")`` when there is none. Braces in prose (``{a, b}``) are
    skipped."""
    start = text.find("{")
    while start != -1:
        end = _object_end(text, start)
        looks_json = _JSON_START.match(text, start) is not None
        if end is None:
            if looks_json:
                return None, (f"its object opened at character {start + 1} is never closed "
                              f"(cut off? it ends: …{' '.join(text[-120:].split())})")
            start = text.find("{", start + 1)
            continue
        try:
            loaded = json.loads(text[start:end + 1])
        except json.JSONDecodeError as exc:
            if looks_json:
                at = start + exc.pos
                return None, (f"{exc.msg} at line {exc.lineno} column {exc.colno}, here: "
                              f"…{' '.join(text[max(start, at - 120):at].split())} ⟨HERE⟩ "
                              f"{' '.join(text[at:at + 60].split())}…")
        else:
            if isinstance(loaded, dict):
                return loaded, ""
        start = text.find("{", end + 1)
    return None, ""


def answer_json(text: str) -> tuple[dict[str, Any], str]:
    """A proposer's answer object and ``""``; or ``{}`` and why the answer's object is
    not valid JSON (the parser's message, where, and the text there). Unlike
    `extract_json`, an object nested inside a broken one is never taken for the answer:
    it is a fragment of it (one edit of one proposal). The whole reply is read first,
    its top-level objects by their own braces (strings skipped, so a code fence inside
    a prompt the answer proposes cannot end it); the answer is the object with a
    ``proposals`` list (`_is_answer`), as the answer format says, wherever it is (a
    fenced one too). Only when no such object parses is the reply read as a top-level
    array of proposal objects: every one of its last such array (`_top_array`), or
    refused whole; with such an array, no object inside or after it is ever read alone
    as the answer. When
    the reply's object is broken, a fenced object is read only when it is a whole
    answer: an example edit fenced before a cut-off answer is not the answer, and
    neither is an example array. No JSON object at all raises ``ValueError``, as
    `extract_json` does."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("the model returned nothing")
    found, problem = _outermost_object(text)
    if _is_answer(found):
        return found, ""  # type: ignore[return-value]
    for chunk in _fenced_blocks(text):
        try:
            loaded = json.loads(chunk.strip())
        except json.JSONDecodeError:
            continue
        if _is_answer(loaded):
            return loaded, ""
    listed, refused = _top_array(text)
    if listed is not None:
        return {"proposals": listed}, ""
    if refused:
        return {}, refused
    if found is not None:
        return found, ""
    if problem:
        return {}, problem
    raise ValueError(f"no JSON object in the model's answer: {text[:400]!r}")


#: How a JSON object starts: a brace, then a key. Braces in prose (``{a, b}``) do not.
_JSON_START = re.compile(r"\{\s*(\"|\})")
#: How a top-level array of objects starts: a bracket, then a brace, then a key (prose
#: such as ``[{op, knob}]`` does not).
_ARRAY_START = re.compile(r"\[\s*\{\s*\"")


def _answer_keyed(loaded: Any) -> bool:
    """Whether an object carries an answer's key in any form (``proposals`` not a list,
    or a single ``proposal``): read as the answer, its proposals normalised by
    `_answered_proposals`, as the answer format's looser shapes always were."""
    return isinstance(loaded, dict) and any(key in loaded for key in ("proposals", "proposal"))


def _is_answer(loaded: Any) -> bool:
    """Whether a JSON value is a whole answer: an object with a ``proposals`` list."""
    return isinstance(loaded, dict) and isinstance(loaded.get("proposals"), list)


def _top_spans(text: str) -> list[tuple[str, int, int | None]]:
    """The reply's top-level JSON spans, in order, none inside another: ``("array" |
    "object", start, end)`` for each array of objects (`_ARRAY_START`) and each object
    (`_JSON_START`) outside them; ``end`` is ``None`` for one never closed, the last."""
    spans: list[tuple[str, int, int | None]] = []
    at = 0
    while True:
        found = [m for m in (_ARRAY_START.search(text, at), _JSON_START.search(text, at)) if m]
        if not found:
            return spans
        match = min(found, key=lambda m: m.start())
        kind = "array" if text[match.start()] == "[" else "object"
        end = _object_end(text, match.start(), *(("[", "]") if kind == "array" else ("{", "}")))
        spans.append((kind, match.start(), end))
        if end is None:
            return spans
        at = end + 1


def _top_array(text: str) -> tuple[list[dict[str, Any]] | None, str]:
    """The proposals of a reply whose JSON is a top-level array of objects (``[{...},
    {...}]``, bare or fenced): every entry of its LAST such array (a draft list before a
    final one is a draft), or none and why it cannot be read. ``(None, "")`` when the
    reply has no such array. A JSON object after the last array leaves the answer
    unclear, so the reply is refused rather than read as that object, or as one entry of
    the array (an object inside an array is never the answer here)."""
    spans = _top_spans(text)
    arrays = [span for span in spans if span[0] == "array"]
    if not arrays:
        return None, ""
    _kind, start, end = arrays[-1]
    if end is None:
        return None, (f"its top-level array opened at character {start + 1} is never "
                      f"closed (cut off? it ends: …{' '.join(text[-120:].split())})")
    after = [span for span in spans if span[0] == "object" and span[1] > end]
    if after:
        _k, at, closed = after[0]
        if closed is None:
            return None, (f"its object opened at character {at + 1} is never closed (cut "
                          f"off? it ends: …{' '.join(text[-120:].split())})")
        return None, (f"a JSON object (at character {at + 1}) follows its top-level list of "
                      "proposals, so which one is the answer is unclear; nothing was read. "
                      'Write one object with a "proposals" list')
    try:
        loaded = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        return None, (f"its top-level array is not valid JSON ({exc.msg} at line {exc.lineno} "
                      f"column {exc.colno})")
    if not loaded or not all(isinstance(entry, dict) for entry in loaded):
        return None, ("its top-level array holds something other than proposal objects; "
                      'write one object with a "proposals" list')
    return list(loaded), ""


def _outermost_object(text: str) -> tuple[dict[str, Any] | None, str]:
    """The answer among ``text``'s top-level ``{...}`` objects (scanned by their own
    braces, never into one), and why there is none.

    The last one carrying a ``proposals`` list is the answer; without one, the last one
    carrying a ``proposals`` or ``proposal`` key in any form (`_answer_keyed`: an answer
    written loosely, never an earlier prose example before it); without either, the first
    object, unless a span that starts like a JSON object failed to parse: then the
    answer is broken and no lone fragment after it (an edit, a proposal) is read. An
    object left open ends the scan (everything after it is inside it). Braces in prose
    (``{a, b}``) are skipped."""
    first: dict[str, Any] | None = None
    answer: dict[str, Any] | None = None
    keyed: dict[str, Any] | None = None
    problem = ""
    start = text.find("{")
    while start != -1:
        end = _object_end(text, start)
        looks_json = _JSON_START.match(text, start) is not None
        if end is None:
            if not looks_json:
                start = text.find("{", start + 1)
                continue
            problem = problem or (f"its object opened at character {start + 1} is never "
                                  f"closed (cut off? it ends: …{' '.join(text[-120:].split())})")
            break
        try:
            loaded = json.loads(text[start:end + 1])
        except json.JSONDecodeError as exc:
            if looks_json:
                at = start + exc.pos
                problem = problem or (
                    f"{exc.msg} at line {exc.lineno} column {exc.colno}, here: "
                    f"…{' '.join(text[max(start, at - 120):at].split())} ⟨HERE⟩ "
                    f"{' '.join(text[at:at + 60].split())}…")
        else:
            if isinstance(loaded, dict):
                first = loaded if first is None else first
                if _is_answer(loaded):
                    answer = loaded
                elif _answer_keyed(loaded):
                    keyed = loaded
        start = text.find("{", end + 1)
    if answer is not None:
        return answer, ""
    # A loosely written answer never stands in for a broken one: an example object
    # carrying ``proposal`` must not replace a real answer that was cut off.
    if keyed is not None and not problem:
        return keyed, ""
    if problem:
        return None, problem
    return first, ""


def _object_end(text: str, start: int, opens: str = "{", closes: str = "}") -> int | None:
    """The index of the ``}`` closing the ``{`` at ``start`` (strings skipped), or
    ``None`` when it is never closed; ``opens``/``closes`` ``[``/``]`` for an array."""
    depth = 0
    in_string = escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opens:
            depth += 1
        elif char == closes:
            depth -= 1
            if depth == 0:
                return index
    return None


def _first_object(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        loaded = json.loads(text[start : index + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(loaded, dict):
                        return loaded
                    break
        start = text.find("{", start + 1)
    return None
