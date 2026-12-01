"""One revision attempt after an overfit or copy refusal.

When a proposal is refused for verbatim copying (``E-copy``) or for
overfitting / answer leaking (``E-integrity`` with ``train_overfit`` or
``answer_leak``), the proposer gets one chance to revise the idea.  The
revision goes through every check the original proposal did.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

#: E-integrity categories the proposer may revise (not grader_exploit, etc.).
REVISABLE_INTEGRITY = ("train_overfit", "answer_leak")
#: Revision calls for one refused proposal.
REVISION_CALLS_PER_PROPOSAL = 1
#: Revision calls in one epoch, over every refused proposal.
REVISION_CALLS_PER_EPOCH = 3


def _code(reason: str) -> str:
    return str(reason).split(" ", 1)[0].rstrip(":")


def _integrity_categories(reason: str) -> list[str]:
    """Category names from an ``E-integrity`` refusal string.

    Format: ``E-integrity: ... (cat1, cat2): ...``
    """
    match = re.search(r"\(([^)]+)\)", reason)
    if not match:
        return []
    return [c.strip() for c in match.group(1).split(",")]


def revisable(reasons: Sequence[str]) -> bool:
    """Whether the refusal is one the proposer may revise: ``E-copy``, or
    ``E-integrity`` whose categories are all in `REVISABLE_INTEGRITY`."""
    if not reasons:
        return False
    for reason in reasons:
        code = _code(reason)
        if code == "E-copy":
            continue
        if code == "E-integrity":
            cats = _integrity_categories(reason)
            if not cats or not all(c in REVISABLE_INTEGRITY for c in cats):
                return False
        else:
            return False
    return True


def revision_request(
    proposal: Any,
    reasons: Sequence[str],
    parent_state: Mapping[str, Any],
    *,
    catalogue: Sequence[Mapping[str, Any]],
    code_nodes: bool = False,
    person_gates: bool = False,
    protected: Sequence[str] = (),
    max_edits: int = 1,
) -> str:
    """The revision request: the refused proposal, why its idea was refused,
    and the pipeline context — like `repair.repair_request` but for an idea
    that overfits or copies, not a form that is mechanically wrong."""
    from .repair import _slim_request

    return _slim_request(
        proposal,
        parent_state,
        title="# Revise a refused proposal",
        intro=(
            "The proposal below was refused because what it adds overfits to the "
            "training data or copies item text verbatim. The idea itself is the "
            "problem, not how the edits are written. Revise it: keep any part that "
            "would help on new, unseen items of the same task, and replace the part "
            "that is specific to particular training items — their wording, their "
            "numbers, their answers — with a general rule or instruction. Do not "
            "embed any item's input text. If the whole idea depends on specifics "
            "that cannot be generalised, answer with an empty `edits` list and say "
            "why."
        ),
        heading="## Your refused proposal",
        reasons_heading="## Why it was refused",
        reasons=reasons,
        answer=(
            '{"edits": [<the revised edits, in order>], '
            '"rationale": "<what the revised proposal does and why it helps in '
            'general>", "why": "<what you changed to avoid the refusal>"}'
        ),
        catalogue=catalogue,
        code_nodes=code_nodes,
        person_gates=person_gates,
        protected=protected,
        max_edits=max_edits,
    )


def revised_proposal(
    payload: Mapping[str, Any], original: Any
) -> tuple[Any | None, str]:
    """The revised proposal from a revision answer, with the revised rationale
    and the original's parent; or ``None`` and why there is none."""
    from .base import Proposal
    from .random_optimizer import _proposal_edits

    steps, why = _proposal_edits(dict(payload))
    if not steps:
        said = str(payload.get("why") or "").strip()
        return None, f"no revised edits ({said})" if said else f"no revised edits: {why}"
    rationale = str(payload.get("rationale") or "").strip()
    return Proposal(
        edits=tuple(steps),
        rationale=rationale or getattr(original, "rationale", ""),
        prediction=getattr(original, "prediction", ""),
        confidence=getattr(original, "confidence", 0.0),
        parent=getattr(original, "parent", None),
    ), ""
