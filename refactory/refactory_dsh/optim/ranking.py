"""Draft ranking: choosing among K draft proposals.

A `DraftRanker` takes a `DraftSet` from any source and fills the ranks.
The ranking step is in the loop (`loop.propose.rank_drafts`), where it
sees the round's `ProposalContext` and the `Run`: a future ranker that
evaluates each draft on a minibatch needs both.

Built-in:
  ``SelfRanker`` ("self") — the proposer's own choice.
  ``JudgeRanker`` ("judge") — a separate judge compares the drafts two at a time
  against a rubric (`refactory_dsh.pairwise_judge`).

Planned (not built here):
  Consistency ranking: pick the draft most consistent with independently sampled others.
  Minibatch evaluation: run each draft on a small train sample and keep the best.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

from .types import Draft, DraftSet
from .request.context import ProposalContext


class DraftRanker:
    """Choose the best *n* proposals from a set of ranked drafts.

    ``rank`` receives the round's ``ProposalContext``, so a future judge
    sees the same evidence the proposer saw.
    """

    name: str = "ranker"
    #: Whether ``rank`` asks a model: a run without one refuses such a ranker at start.
    uses_model: bool = False

    def rank(
        self, ctx: ProposalContext, drafts: DraftSet, n: int
    ) -> DraftSet:
        """Return *drafts* with every draft's rank filled (1 = best),
        ``chosen`` = the top-*n* indices, ``ranking_reasoning``, and
        ``mode`` = this ranker's name."""
        raise NotImplementedError

    def bind_model(self, model: Any, *, workdir: Any = None) -> None:
        """Rankers that call a model override this."""


class SelfRanker(DraftRanker):
    """The proposer's own choice: marked ``chosen`` first, then by rank, then
    source order."""

    name = "self"

    def rank(
        self, ctx: ProposalContext, drafts: DraftSet, n: int
    ) -> DraftSet:
        if not drafts.drafts:
            return DraftSet(mode=self.name, requested=drafts.requested)

        if drafts.chosen:
            chosen = tuple(i for i in drafts.chosen[:n] if i < len(drafts.drafts))
            if chosen:
                return DraftSet(
                    drafts=drafts.drafts, chosen=chosen,
                    ranking_reasoning=drafts.ranking_reasoning,
                    mode=self.name, requested=drafts.requested,
                    warning=drafts.warning,
                )

        if any(d.rank > 0 for d in drafts.drafts):
            indexed = sorted(
                enumerate(drafts.drafts),
                key=lambda pair: (pair[1].rank or len(drafts.drafts) + 1),
            )
            chosen = tuple(i for i, _ in indexed[: max(1, n)])
            return DraftSet(
                drafts=drafts.drafts, chosen=chosen,
                ranking_reasoning=drafts.ranking_reasoning,
                mode=self.name, requested=drafts.requested,
                warning=drafts.warning,
            )

        chosen = tuple(range(min(max(1, n), len(drafts.drafts))))
        return DraftSet(
            drafts=drafts.drafts, chosen=chosen,
            ranking_reasoning=drafts.ranking_reasoning,
            mode=self.name, requested=drafts.requested,
            warning=drafts.warning,
        )


def _proposer_order(drafts: DraftSet) -> list[int]:
    """Every draft's index in the proposer's own order: what it marked ``chosen``, then
    by the ranks it gave, then source order (`SelfRanker`'s order, made whole)."""
    count = len(drafts.drafts)
    marked = [i for i in drafts.chosen if 0 <= i < count]
    rest = sorted((i for i in range(count) if i not in marked),
                  key=lambda i: (drafts.drafts[i].rank or count + 1, i))
    return list(dict.fromkeys(marked)) + rest


class JudgeRanker(DraftRanker):
    """A separate judge compares the drafts two at a time against ``rubric``
    (`pairwise_judge.PairwiseJudge`: both positions, ``repeats`` times, ties allowed),
    on the optimizer's route with the judge's own route maps (role and node ``judge``),
    and the best by win share are chosen. The judge sees the mode's name and guidance,
    the run's best score and each draft's edits, rationale and prediction -- never the
    proposer's own ranking or critique. Equal shares keep the proposer's order, so a
    judge with no preference leaves its choice. When every comparison fails the
    proposer's choice stands, with a warning.

    Every call is charged to the run's budget (the route ``bind_model`` is given is the
    one the run metered) and traced in ``<run>/judge_trace.jsonl``. A package changes
    the rubric, the repeats or ``hidden`` by subclassing under another name
    (``Package.rankers``)."""

    name = "judge"
    uses_model = True
    rubric = ("Which proposed change to the workflow is more likely to raise its score on "
              "its task while keeping what already works? Prefer a change that targets a "
              "failure the workflow shows over a speculative one, and one whose prediction "
              "can be checked. Judge the change itself, not how confidently it is described.")
    repeats = 1
    hidden = False
    #: The most of the mode's guidance the judge is shown.
    GUIDANCE_CHARS = 2000

    def __init__(self) -> None:
        self._client: Any = None
        self._trace: Any = None

    def bind_model(self, model: Any, *, workdir: Any = None) -> None:
        """The judge's client on ``model``'s route (`pairwise_judge.judge_client`), and its
        trace in ``workdir`` (the run's folder)."""
        from refactory_dsh.pairwise_judge import JUDGE_TRACE, judge_client
        from refactory_dsh.strategy_trace import TraceRecorder

        self._client = judge_client(model) if model is not None else None
        self._trace = TraceRecorder(Path(workdir) / JUDGE_TRACE) if workdir is not None else None

    @staticmethod
    def draft_text(draft: Draft) -> str:
        """What the judge is shown of one draft."""
        proposal = draft.proposal
        lines = ["Edits: " + json.dumps(proposal.steps, sort_keys=True, default=str)]
        for label, value in (("Rationale", proposal.rationale),
                             ("Prediction", proposal.prediction),
                             ("Addresses", proposal.addresses),
                             ("Flow change", proposal.flow_change)):
            if str(value or "").strip():
                lines.append(f"{label}: {value}")
        return "\n".join(lines)

    def context(self, ctx: ProposalContext) -> str:
        """What the drafts are for: the mode, its guidance and the run's best score."""
        lines = [f"Each candidate is a proposed change to the workflow {ctx.mode_name or '(unnamed)'}."]
        if (ctx.guidance or "").strip():
            lines.append("About the workflow: " + ctx.guidance.strip()[:self.GUIDANCE_CHARS])
        if ctx.best_score is not None:
            lines.append(f"Its best score so far: {ctx.best_score:.4g} (higher is better).")
        return "\n".join(lines)

    def rank(self, ctx: ProposalContext, drafts: DraftSet, n: int) -> DraftSet:
        from refactory_dsh.pairwise_judge import PairwiseJudge

        order = _proposer_order(drafts)
        if len(order) < 2:
            return dataclasses.replace(SelfRanker().rank(ctx, drafts, n), mode=self.name)
        if self._client is None or self._trace is None:
            raise RuntimeError("the judge ranker has no model to judge with: the run binds "
                               "it to the optimizer's route (bind_model)")
        judge = PairwiseJudge(self._client, self.rubric, trace=self._trace,
                              repeats=self.repeats, hidden=self.hidden, context=self.context(ctx))
        labels = {f"draft {i + 1}": i for i in order}
        ranking = judge.rank({label: self.draft_text(drafts.drafts[i]) for label, i in labels.items()},
                             round=ctx.generation)
        if all(score is None for score in ranking.scores.values()):
            mine = SelfRanker().rank(ctx, drafts, n)
            return dataclasses.replace(mine, mode=self.name, warning=(
                f"the judge gave no verdict ({ranking.failed} call(s) failed); "
                "the proposer's own choice stands"))
        ranked = [labels[label] for label in ranking.order]
        position = {index: place + 1 for place, index in enumerate(ranked)}
        reasoning = ", ".join(
            f"{label} {ranking.scores[label]:.2f}" if ranking.scores[label] is not None
            else f"{label} unjudged" for label in ranking.order)
        return DraftSet(
            drafts=tuple(dataclasses.replace(d, rank=position[i]) for i, d in enumerate(drafts.drafts)),
            chosen=tuple(ranked[: max(1, n)]),
            ranking_reasoning=(f"judge win shares ({ranking.repeats} repeat(s), "
                               f"{len(ranking.comparisons)} call(s), {ranking.failed} failed): "
                               + reasoning),
            mode=self.name, requested=drafts.requested, warning=drafts.warning,
        )


# ---------------------------------------------------------------------------
# Registry — follows the parent_picker pattern exactly
# ---------------------------------------------------------------------------

RANKER_REGISTRY: dict[str, type[DraftRanker]] = {}

RANKER_REGISTRY["self"] = SelfRanker
RANKER_REGISTRY["judge"] = JudgeRanker


def resolve_ranker(name: str, project: Path | None = None) -> type[DraftRanker]:
    """The class selected by ``name``: the library's own first, then the packages'
    (through ``Package.rankers``).  Fails loud on an unknown name."""
    if name in RANKER_REGISTRY:
        return RANKER_REGISTRY[name]
    from refactory_dsh import registry

    found, refused, refused_names = registry.survey("rankers", project)
    if name in found:
        return found[name][0]  # type: ignore[return-value]
    if name in refused_names:
        raise registry.PackageError(
            f"ranker {name!r} is not available: {refused[refused_names[name]]}")
    known = sorted(set(RANKER_REGISTRY) | set(found))
    raise ValueError(f"unknown proposal_ranker {name!r}; known: {known}")


def ranker_names(project: Path | None = None) -> list[str]:
    """Every selectable ranker: the library's own and the packages'."""
    from refactory_dsh import registry

    found = registry.contributed("rankers", project)
    return sorted(set(RANKER_REGISTRY) | set(found))
