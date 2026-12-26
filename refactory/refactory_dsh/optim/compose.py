"""A parent picker paired with any proposer: where to search, and what to write.

The five parent policies (:mod:`refactory_dsh.optim.policies`) choose which candidate
to breed from; run alone they write random edits. :class:`PickedParent` keeps the
choice and hands the writing to another optimizer -- the model proposer, the random
sampler, or any :class:`~refactory_dsh.optim.base.Optimizer`:

    PickedParent(MapElitesSelector(seed=0), AutoresearchOptimizer(client))

Selection stays inside an optimizer, as issue #32 settled: the pair *is* one
optimizer, and the loop hands it the evaluated population as it hands any other.

One parent per proposal call. With ``batch_size`` *N* > 1 and a model proposer, the
loop makes *N* sequential calls each with its own picker-chosen parent and per-parent
context, so each slot explores a different niche.  ``choose_parent`` is called per
slot; the picker's reason reaches each call's request.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

from .base import Candidate, Optimizer, Proposal, ProposalContext
from .types import Draft, DraftSet
from .policies import ParentSelector

#: Attributes the loop sets on its optimizer that the proposer is the one to honour.
_FORWARDED = ("trace_path", "max_edits", "allow_code_nodes", "new_step_tools", "grader_secrets",
              # so the proposer's trace records which round each call belongs to
              "proposal_rounds",
              # what a retry's wait checks for a person's stop (`_wait`)
              "stop_check",
              # what a proposer that tries its change works with (`optim.agentic`)
              "workbench")


class PickedParent(Optimizer):
    """``picker`` chooses the parent each step; ``proposer`` writes the edits."""

    def __init__(self, picker: ParentSelector, proposer: Optimizer) -> None:
        if not isinstance(picker, ParentSelector):
            raise ValueError(f"{picker!r} is not a parent picker (a ParentSelector)")
        if isinstance(proposer, (ParentSelector, PickedParent)):
            raise ValueError(
                f"the {proposer.name} optimizer picks parents itself; pair a parent "
                "picker with a proposer (random, autoresearch, ...)")
        object.__setattr__(self, "picker", picker)
        object.__setattr__(self, "proposer", proposer)
        super().__init__(k=proposer.k)
        self.name = f"{proposer.name}+{picker.name}"
        self.uses_model = bool(getattr(proposer, "uses_model", False))
        self.uses_tools = bool(getattr(proposer, "uses_tools", False))
        self.asks_again = bool(getattr(proposer, "asks_again", True))
        self._picked: tuple[tuple[int, int], str] | None = None

    # The loop sets these on its optimizer; the proposer is what reads them.
    def __setattr__(self, key: str, value: Any) -> None:
        if key in _FORWARDED and "proposer" in self.__dict__:
            setattr(self.proposer, key, value)
        object.__setattr__(self, key, value)

    @property
    def last_diagnosis(self) -> str:  # type: ignore[override]
        return str(getattr(self.proposer, "last_diagnosis", "") or "")

    @last_diagnosis.setter
    def last_diagnosis(self, value: str) -> None:
        if "proposer" in self.__dict__:
            self.proposer.last_diagnosis = value

    @property
    def last_considered(self) -> str:  # type: ignore[override]
        return str(getattr(self.proposer, "last_considered", "") or "")

    @last_considered.setter
    def last_considered(self, value: str) -> None:
        if "proposer" in self.__dict__:
            self.proposer.last_considered = value

    @property
    def last_analysis(self) -> dict[str, Any] | None:
        return getattr(self.proposer, "last_analysis", None)

    @last_analysis.setter
    def last_analysis(self, value: dict[str, Any] | None) -> None:
        if "proposer" in self.__dict__ and hasattr(self.proposer, "last_analysis"):
            self.proposer.last_analysis = value

    def bind_model(self, model: Any, *, workdir: Any = None) -> None:
        self.proposer.bind_model(model, workdir=workdir)

    def __getattr__(self, name: str) -> Any:
        # The memory call (`optim.memory`) is the proposer's: a proposer without one
        # (the random sampler) leaves the pair without one too.
        if name == "write_memory" and "proposer" in self.__dict__:
            return getattr(self.proposer, "write_memory")
        raise AttributeError(name)

    def can_move(self, knob: Any, current: Any) -> bool:
        return self.proposer.can_move(knob, current)

    def review_wiring(self, ctx: ProposalContext, proposal: Any, warnings: Sequence[str],
                      parent: Candidate) -> Any:
        """The proposer's (`Optimizer.review_wiring`): it wrote the edit, so it is shown
        the wiring warnings it adds, whichever parent the picker chose."""
        fixed = self.proposer.review_wiring(ctx, proposal, warnings, parent)
        self.last_wiring_answer = str(getattr(self.proposer, "last_wiring_answer", "") or "")
        return fixed

    def choose_parent(
        self, ctx: ProposalContext, parents: Sequence[Candidate]
    ) -> Candidate | None:
        """The picker's choice for this step, remembered for the step's rounds."""
        if not parents:
            return None
        chosen = self.picker.select(ctx, 1, parents)
        if not chosen:
            return None
        self._picked = ((ctx.epoch, ctx.generation), chosen[0].id)
        return chosen[0]

    def _resolve_parent(
        self, ctx: ProposalContext, parents: Sequence[Candidate]
    ) -> tuple[ProposalContext, Candidate | None]:
        """Pick the parent and return ``(ctx, parent)``; ``parent`` is ``None``
        when no candidate qualifies."""
        by_id = {parent.id: parent for parent in parents}
        named = str(ctx.strategy.get("parent") or "")
        if named in by_id:
            parent = by_id[named]
            decision = {**ctx.strategy,
                        "parent_picker": f"not used this round: the strategy chose "
                                         f"candidate {parent.id}, so {self.picker.name} did not"}
            return replace(ctx, parent=parent.id, strategy=decision, val_item_scores={}), parent
        parent = by_id.get(ctx.parent or "")
        if parent is None and self._picked and self._picked[0] == (ctx.epoch, ctx.generation):
            parent = by_id.get(self._picked[1])
        if parent is None:
            parent = self.choose_parent(ctx, parents)
        if parent is None:
            return ctx, None
        decision = {**ctx.strategy,
                    "parent_picker": f"{self.picker.name} chose candidate {parent.id}: "
                                     f"{self.picker.reason(parent)}"}
        return replace(ctx, parent=parent.id, strategy=decision, val_item_scores={}), parent

    def propose(
        self, ctx: ProposalContext, n: int, parents: Sequence[Candidate]
    ) -> list[Proposal]:
        if not parents:
            return []
        ctx, parent = self._resolve_parent(ctx, parents)
        if parent is None:
            return []
        proposals = self.proposer.propose(ctx, n, [parent]) or []
        return [replace(proposal, parent=parent.id) for proposal in proposals]

    def propose_drafts(
        self, ctx: ProposalContext, k: int, n: int, parents: Sequence[Candidate]
    ) -> DraftSet:
        if not parents:
            return DraftSet(requested=k)
        ctx, parent = self._resolve_parent(ctx, parents)
        if parent is None:
            return DraftSet(requested=k)
        ds = self.proposer.propose_drafts(ctx, k, n, [parent])
        stamped = tuple(
            Draft(proposal=replace(d.proposal, parent=parent.id), rank=d.rank)
            for d in ds.drafts
        )
        return DraftSet(drafts=stamped, chosen=ds.chosen,
                        ranking_reasoning=ds.ranking_reasoning,
                        mode=ds.mode, requested=ds.requested,
                        warning=ds.warning)
