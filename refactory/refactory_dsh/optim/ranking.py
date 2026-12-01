"""Draft ranking: choosing among K draft proposals.

A `DraftRanker` takes a `DraftSet` from any source and fills the ranks.
The ranking step is in the loop (`loop.propose.rank_drafts`), where it
sees the round's `ProposalContext` and the `Run`: a future ranker that
evaluates each draft on a minibatch needs both.

Built-in:
  ``SelfRanker`` ("self") — the proposer's own choice.

Planned (not built here):
  A separate judge model that sees the round's evidence.
  Consistency ranking: pick the draft most consistent with independently sampled others.
  Minibatch evaluation: run each draft on a small train sample and keep the best.
"""

from __future__ import annotations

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


# ---------------------------------------------------------------------------
# Registry — follows the parent_picker pattern exactly
# ---------------------------------------------------------------------------

RANKER_REGISTRY: dict[str, type[DraftRanker]] = {}

RANKER_REGISTRY["self"] = SelfRanker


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
