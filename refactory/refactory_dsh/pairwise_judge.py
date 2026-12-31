"""Pairwise judging against a rubric: a model compares two candidates at a time.

One engine for every caller that wants a model's opinion of which of two texts meets a
rubric better: the ``judge`` draft ranker (`optim.ranking.JudgeRanker`), a Task scorer
that compares an item's reply with a reference (:func:`judge_scorer`), and a strategy's
own selection, which calls :class:`PairwiseJudge` directly.

**Comparisons.** :meth:`PairwiseJudge.rank` compares every pair of candidates (a round
robin, in input order). Each pair is asked ``repeats`` times, and each repeat asks twice,
once with each candidate shown first: ``(a, b)``, then ``(b, a)``. The judge answers
``A``, ``B`` or ``tie``.

**Aggregation.** Each answer is a vote: the candidate it names gets 1 point and the other
0; a tie gives each 0.5. A repeat counts only when both of its positions answered: a call
that failed (no reply after the retries, or a reply with no readable verdict) leaves its
repeat out whole, so a judge's preference for a position never decides a pair through a
failed call. A pair's share for ``a`` is a's points over the pair's counted votes, and it
prefers ``a`` above 0.5, ``b`` below, and neither at exactly 0.5 (``tie``; ``None`` when
no repeat counted). A candidate's score is its points over its counted votes across all
its pairs (its win share, 0 to 1; ``None`` with none), and the ranking is by score,
highest first, equal scores in input order. So a judge that always names position A,
whatever it is shown, scores every candidate 0.5 and changes no order.

**Accounting.** Every call goes through :func:`strategy_trace.ask`, the call GEPA's
reflection and SkillOpt's analysts make: on the client the caller gives, which a run
binds to its ``RunBudget`` (so each call is charged where every other call is), retried
as those calls are, each attempt one ``model_call`` line of the caller's
``TraceRecorder`` with its call key ``[step_type, round, pair, call]``. A spent budget, a
cancellation or a missing model choice ends the ranking at once (re-raised, never a
failed vote). After the calls the ranking is one ``decision`` line, ``<step_type>_ranking``.

**Routes.** :func:`judge_client` gives the judge its own route through the run's route
maps, with no tools: role ``judge``, node ``judge`` for train (and a caller that names no
part) and node ``judge_val`` for val and test, which are held out. A profile's
``role_routes: {"judge": ...}`` picks the judge's model, and ``node_routes:
{"judge_val": ...}`` a different one for held-out scoring; with neither the judge runs on
the route it was given.

**A hidden rubric** (``hidden=True``) reaches only the judge's calls: the trace records
each call with the rubric replaced by its digest, the judge is told not to quote it, and
the ranking's record carries only the digest (as it always does).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "Comparison",
    "JUDGE_NODE",
    "JUDGE_ROLE",
    "JUDGE_TRACE",
    "JudgeError",
    "PairOutcome",
    "PairwiseJudge",
    "Ranking",
    "VAL_JUDGE_NODE",
    "judge_client",
    "judge_scorer",
]

#: The role every judge call runs as (`for_node`), so ``role_routes`` can route it.
JUDGE_ROLE = "judge"
#: The node a train judgement runs as, and one whose caller names no part.
JUDGE_NODE = "judge"
#: The node a val or test judgement runs as: held out, so a profile can route it to
#: another model than the one the search was shaped by.
VAL_JUDGE_NODE = "judge_val"
#: The trace file a caller with no trace of its own writes, in its run's folder.
JUDGE_TRACE = "judge_trace.jsonl"

#: The judge's answers, as it may spell them.
_WINNERS = {"a": "A", "b": "B", "tie": "tie"}
#: The most of a judge's reason a record keeps.
_REASON_CHARS = 1000

SYSTEM = (
    "You judge two candidates, A and B, against a rubric, and say which one meets it "
    "better, or that they meet it equally well. Judge by the rubric alone: which candidate "
    "is shown first, how long it is and how confident it sounds are not reasons. You have "
    "no tools and cannot read files or run commands; everything you need is in the "
    'message. Reply with one JSON object and nothing else: {"winner": "A" | "B" | "tie", '
    '"reason": "<one or two sentences>"}.'
)
_PRIVATE = " The rubric is private: do not quote or paraphrase it in your reason."


class JudgeError(RuntimeError):
    """A judgement that could not be made: every comparison failed."""


def judge_client(model: Any, part: str | None = None) -> Any:
    """``model`` on the judge's route, with no tools (`optim.random_optimizer.text_only`):
    role ``judge`` and node ``judge``, or node ``judge_val`` for a held-out part (``val``,
    ``test``). A client without ``for_node`` (a scripted one) is used as it is."""
    from refactory_dsh.optim.random_optimizer import text_only

    node = JUDGE_NODE if part in (None, "", "train") else VAL_JUDGE_NODE
    route = getattr(model, "for_node", None)
    return text_only(route(node, role=JUDGE_ROLE) if callable(route) else model)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Comparison:
    """One judge call: the candidates it showed first (A) and second (B), and its answer.
    ``winner`` is a candidate id, ``None`` for a tie or a failed call (``error``)."""

    pair: int
    repeat: int
    first: str
    second: str
    winner: str | None = None
    tie: bool = False
    reason: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"pair": self.pair, "repeat": self.repeat, "first": self.first,
                               "second": self.second, "winner": self.winner, "tie": self.tie,
                               "reason": self.reason}
        if self.error is not None:
            out["error"] = self.error
        return out


@dataclass(frozen=True)
class PairOutcome:
    """One pair's aggregate: ``share`` is ``a``'s points over the pair's counted votes,
    ``preferred`` the candidate it favours, ``"tie"`` at exactly 0.5, ``None`` with no
    counted repeat. ``dropped`` counts the repeats a failed call left out."""

    a: str
    b: str
    share: float | None
    preferred: str | None
    votes: int
    dropped: int

    def to_dict(self) -> dict[str, Any]:
        return {"a": self.a, "b": self.b, "share": self.share, "preferred": self.preferred,
                "votes": self.votes, "dropped": self.dropped}


@dataclass(frozen=True)
class Ranking:
    """A round robin's result: ``order`` best first, each candidate's ``scores`` (its win
    share, ``None`` with no counted vote), every pair's outcome and every call."""

    order: tuple[str, ...]
    scores: Mapping[str, float | None]
    pairs: tuple[PairOutcome, ...]
    comparisons: tuple[Comparison, ...]
    repeats: int
    rubric_sha256: str
    hidden: bool = False

    @property
    def failed(self) -> int:
        """How many calls gave no verdict."""
        return sum(1 for c in self.comparisons if c.error is not None)

    def to_dict(self) -> dict[str, Any]:
        return {"order": list(self.order), "scores": dict(self.scores),
                "pairs": [p.to_dict() for p in self.pairs],
                "comparisons": [c.to_dict() for c in self.comparisons],
                "repeats": self.repeats, "calls": len(self.comparisons), "failed": self.failed,
                "rubric_sha256": self.rubric_sha256, "hidden": self.hidden}


class _Hiding:
    """The caller's trace, with the hidden rubric written as its digest in every call's
    text; anything else goes to the trace as it is."""

    def __init__(self, trace: Any, secret: str, shown: str) -> None:
        self._trace, self._secret, self._shown = trace, secret, shown

    def _hide(self, text: str | None) -> str | None:
        return None if text is None else text.replace(self._secret, self._shown)

    def record_model_call(self, step_type: str, system: str, user: str, output: str | None,
                          **fields: Any) -> None:
        self._trace.record_model_call(step_type, self._hide(system), self._hide(user),
                                      self._hide(output), **fields)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._trace, name)


class PairwiseJudge:
    """Compare candidates two at a time against ``rubric`` (see the module docs).

    ``client`` is the judge's model (:func:`judge_client` gives it its route); ``trace``
    the caller's ``TraceRecorder``; ``context``, when given, is shown above the
    candidates (what they are for); ``step_type`` names the calls in the trace."""

    def __init__(self, client: Any, rubric: str, *, trace: Any, repeats: int = 1,
                 hidden: bool = False, context: str = "", step_type: str = "judge") -> None:
        if not isinstance(rubric, str) or not rubric.strip():
            raise ValueError("a pairwise judge needs a rubric")
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError("repeats must be a positive integer")
        if trace is None:
            raise ValueError("a pairwise judge records every call: give it a trace")
        self.client = client
        self.rubric = rubric
        self.repeats = repeats
        self.hidden = bool(hidden)
        self.context = context or ""
        self.step_type = step_type
        self.trace = trace
        self.rubric_sha256 = _digest(rubric)
        self._calls = (_Hiding(trace, rubric, f"[hidden rubric, sha256 {self.rubric_sha256[:12]}]")
                       if self.hidden else trace)
        self.system = SYSTEM + (_PRIVATE if self.hidden else "")

    def prompt(self, first: str, second: str) -> str:
        """The message of one call: the rubric, the context, then A and B."""
        parts = ["# Compare two candidates against the rubric", "## Rubric", self.rubric.strip()]
        if self.context.strip():
            parts += ["## Context", self.context.strip()]
        parts += ["## Candidate A", f"<candidate>\n{first}\n</candidate>",
                  "## Candidate B", f"<candidate>\n{second}\n</candidate>",
                  "Which candidate meets the rubric better? Reply with the JSON object only."]
        return "\n\n".join(parts) + "\n"

    def _call(self, first: tuple[str, str], second: tuple[str, str], *, pair: int,
              repeat: int, order: int, round: int) -> Comparison:
        from refactory_dsh.agent_json import parse_agent_json
        from refactory_dsh.strategy_trace import ask

        key = (self.step_type, round, pair, order)
        failures = len(getattr(self.trace, "optimizer_failures", ()) or ())
        reply = ask(self.client, self._calls, self.step_type,
                    self.prompt(first[1], second[1]), system=self.system, call_key=key)
        made = {"pair": pair, "repeat": repeat, "first": first[0], "second": second[0]}
        if reply is None:
            seen = list(getattr(self.trace, "optimizer_failures", ()) or ())[failures:]
            return Comparison(**made, error="no reply" + (f": {seen[-1]}" if seen else ""))
        try:
            answer = parse_agent_json(reply, expect=("winner",))
            said = _WINNERS[str(answer["winner"]).strip().lower()]
        except (ValueError, KeyError) as exc:
            return Comparison(**made, error=f"unreadable verdict: {exc}"[:_REASON_CHARS])
        reason = str(answer.get("reason") or "")[:_REASON_CHARS]
        winner = first[0] if said == "A" else second[0] if said == "B" else None
        return Comparison(**made, winner=winner, tie=said == "tie", reason=reason)

    def compare(self, a: tuple[str, str], b: tuple[str, str], *, pair: int = 0,
                round: int = 0) -> tuple[PairOutcome, list[Comparison]]:
        """Judge ``a`` against ``b`` (each ``(id, text)``): ``repeats`` times, each in both
        positions, ``a`` first."""
        calls: list[Comparison] = []
        points = 0.0
        votes = dropped = 0
        for repeat in range(1, self.repeats + 1):
            both = [self._call(a, b, pair=pair, repeat=repeat, order=2 * repeat - 2, round=round),
                    self._call(b, a, pair=pair, repeat=repeat, order=2 * repeat - 1, round=round)]
            calls += both
            if any(c.error is not None for c in both):
                dropped += 1
                continue
            for c in both:
                points += 0.5 if c.tie else 1.0 if c.winner == a[0] else 0.0
            votes += 2
        share = points / votes if votes else None
        preferred = (None if share is None else a[0] if share > 0.5 else
                     b[0] if share < 0.5 else "tie")
        return PairOutcome(a[0], b[0], share, preferred, votes, dropped), calls

    def rank(self, candidates: Mapping[str, str], *, round: int = 0) -> Ranking:
        """Rank ``candidates`` (``{id: text}``, in order) by a round robin of
        :meth:`compare`. ``round`` goes into each call key."""
        ids = list(candidates)
        points = dict.fromkeys(ids, 0.0)
        votes = dict.fromkeys(ids, 0)
        pairs: list[PairOutcome] = []
        calls: list[Comparison] = []
        index = 0
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                outcome, made = self.compare((a, candidates[a]), (b, candidates[b]),
                                             pair=index, round=round)
                index += 1
                pairs.append(outcome)
                calls += made
                if outcome.share is not None:
                    points[a] += outcome.share * outcome.votes
                    points[b] += (1 - outcome.share) * outcome.votes
                    votes[a] += outcome.votes
                    votes[b] += outcome.votes
        scores = {c: (points[c] / votes[c] if votes[c] else None) for c in ids}
        order = sorted(ids, key=lambda c: (scores[c] is None, -(scores[c] or 0.0), ids.index(c)))
        ranking = Ranking(tuple(order), scores, tuple(pairs), tuple(calls), self.repeats,
                          self.rubric_sha256, self.hidden)
        self.trace.record_decision(f"{self.step_type}_ranking", round=round, **ranking.to_dict())
        return ranking


def judge_scorer(rubric: str, *, reference: str | Callable[[dict[str, Any]], Any],
                 repeats: int = 1, hidden: bool = False,
                 context: str | Callable[[dict[str, Any]], str] = "",
                 client: Any = None, trace: Any = None) -> Callable[..., Any]:
    """A Task scorer (``tasks.Task(dataset, scorer=judge_scorer(...))``) that asks the
    judge whether an item's reply meets ``rubric`` better than its reference.

    ``reference`` is the item field holding the text to compare with (a gold answer, a
    baseline's output), or a function of the item that returns it; ``context`` likewise
    (what the item asked, shown above both). The score is the reply's win share against
    the reference (1: preferred in every comparison, 0.5: as good, 0: never), and the item
    passes above 0.5. A judgement in which every comparison failed raises
    :class:`JudgeError`, so the item is recorded as failed with why, never as a 0.

    The judge runs on the route :func:`judge_client` gives for the item's part (the
    scorer takes ``part`` from ``tasks.Task.verify``), from ``client``: a model client, a
    function that returns one, or ``None`` for the run's own (`model.DshModelClient`,
    which takes the route, the route maps and the budget ledger the runtime gives the
    item's grading). Each call is traced in ``trace``, by default
    ``<the item's pass>/.refactory/judge_trace.jsonl``, written as the pass is graded,
    after every step of the pass has run.
    """
    from refactory_dsh.strategy_trace import TraceRecorder

    def scorer(item: dict[str, Any], output: Any, *, part: str | None = None) -> Any:
        from refactory_dsh.tasks import TaskError, Verdict

        given = reference(item) if callable(reference) else item.get(reference)
        if given is None:
            raise TaskError(f"item {item.get('id')!r} has no reference for the judge to compare with")
        model = client() if callable(client) and not callable(getattr(client, "complete", None)) else client
        if model is None:
            from refactory_dsh.model import DshModelClient

            model = DshModelClient()
        recorder = trace
        if recorder is None:
            workspace = getattr(output, "workspace", None)
            if workspace is None:
                raise TaskError("a judge scorer records every call: give it a trace, or "
                                "score through tasks.Task.verify, which gives the workspace")
            recorder = TraceRecorder(Path(workspace) / ".refactory" / JUDGE_TRACE)
        held_out = part not in (None, "", "train")
        judge = PairwiseJudge(judge_client(model, part), rubric, trace=recorder, repeats=repeats,
                              hidden=hidden, context=context(item) if callable(context) else context,
                              step_type=VAL_JUDGE_NODE if held_out else JUDGE_NODE)
        ranking = judge.rank({"reply": output.reply, "reference": str(given)})
        share = ranking.scores["reply"]
        if share is None:
            raise JudgeError(f"the judge gave no verdict on item {item.get('id')!r}: "
                             f"{ranking.failed} call(s) failed")
        return Verdict(score=share, passed=share > 0.5, prediction=output.reply)

    return scorer
