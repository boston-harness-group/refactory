"""Revision attempt after an overfit refusal."""
from __future__ import annotations

from refactory_dsh.optim.revision import (
    REVISABLE_INTEGRITY,
    REVISION_CALLS_PER_EPOCH,
    _integrity_categories,
    revisable,
    revised_proposal,
)


# ── revisable() ────────────────────────────────────────────────────────

def test_unknown_code_not_revisable():
    reasons = ["E-unknown: some other refusal code"]
    assert not revisable(reasons)


def test_e_integrity_train_overfit_is_revisable():
    reasons = [
        "E-integrity: an integrity review judged what this change adds suspect: "
        "it may rely on how the data, grader or environment happen to be built "
        "(train_overfit): fitted to item wording"
    ]
    assert revisable(reasons)


def test_e_integrity_answer_leak_is_revisable():
    reasons = [
        "E-integrity: an integrity review judged what this change adds an exploit "
        "(answer_leak): hard-coded answer"
    ]
    assert revisable(reasons)


def test_e_integrity_grader_exploit_not_revisable():
    reasons = [
        "E-integrity: an integrity review judged what this change adds an exploit "
        "(grader_exploit): gaming the grader"
    ]
    assert not revisable(reasons)


def test_e_integrity_mixed_categories_not_revisable():
    reasons = [
        "E-integrity: an integrity review judged what this change adds suspect: "
        "it may rely on how the data, grader or environment happen to be built "
        "(train_overfit, grader_exploit): fitted and gaming"
    ]
    assert not revisable(reasons)


def test_e_noop_not_revisable():
    reasons = ["E-noop: the edit produces the same state as the parent"]
    assert not revisable(reasons)


def test_e_duplicate_not_revisable():
    reasons = ["E-duplicate: this state is candidate c1, already accepted"]
    assert not revisable(reasons)


def test_mechanics_code_not_revisable():
    reasons = ["E-shape: the edit is not a valid JSON object"]
    assert not revisable(reasons)


def test_empty_reasons_not_revisable():
    assert not revisable([])


# ── _integrity_categories() ────────────────────────────────────────────

def test_parse_single_category():
    reason = (
        "E-integrity: an integrity review judged what this change adds suspect: "
        "it may rely on how the data, grader or environment happen to be built "
        "(train_overfit): fitted to wording"
    )
    assert _integrity_categories(reason) == ["train_overfit"]


def test_parse_multiple_categories():
    reason = (
        "E-integrity: an integrity review judged what this change adds suspect "
        "(answer_leak, train_overfit): leaked and fitted"
    )
    cats = _integrity_categories(reason)
    assert "answer_leak" in cats
    assert "train_overfit" in cats


def test_parse_no_categories():
    reason = "E-integrity: an integrity review judged what this change adds suspect"
    assert _integrity_categories(reason) == []


# ── revised_proposal() ────────────────────────────────────────────────

def test_revised_proposal_with_edits():
    from refactory_dsh.optim.base import Proposal

    original = Proposal(
        edits=({"op": "set_knob", "knob": "k", "value": "old"},),
        rationale="old idea", prediction="p", confidence=0.8, parent="parent-1",
    )
    payload = {
        "edits": [{"op": "set_knob", "knob": "k", "value": "new general rule"}],
        "rationale": "revised general rule",
        "why": "removed item-specific text",
    }
    revised, why = revised_proposal(payload, original)
    assert revised is not None
    assert why == ""
    assert revised.rationale == "revised general rule"
    assert revised.parent == "parent-1"
    assert revised.confidence == 0.8


def test_revised_proposal_empty_edits():
    from refactory_dsh.optim.base import Proposal

    original = Proposal(edits=({"op": "set_knob", "knob": "k", "value": "old"},),
                         rationale="old", prediction="", confidence=0.0, parent=None)
    payload = {"edits": [], "why": "cannot generalise"}
    revised, why = revised_proposal(payload, original)
    assert revised is None
    assert "cannot generalise" in why


def test_revised_proposal_keeps_original_rationale_when_none_given():
    from refactory_dsh.optim.base import Proposal

    original = Proposal(edits=({"op": "set_knob", "knob": "k", "value": "old"},),
                         rationale="original idea", prediction="p", confidence=0.5, parent="p")
    payload = {"edits": [{"op": "set_knob", "knob": "k", "value": "new"}]}
    revised, _ = revised_proposal(payload, original)
    assert revised is not None
    assert revised.rationale == "original idea"


# ── revise_refused() cap ───────────────────────────────────────────────

def test_revision_cap_per_epoch():
    """At most REVISION_CALLS_PER_EPOCH revisions in one epoch."""
    from refactory_dsh.optim.base import Candidate, Optimizer, Proposal, ProposalContext

    class ReviseAlways(Optimizer):
        name = "revise-always"
        def revise(self, ctx, proposal, reasons, parent):
            return Proposal(edits=({"op": "set_knob", "knob": "k", "value": "revised"},),
                            rationale="r", prediction="p", confidence=0.0, parent=parent.id)

    opt = ReviseAlways(k=1)
    ctx = ProposalContext(epoch=1, generation=1, mode_name="default")
    parent = Candidate(id="p", parent=None, state={"knobs": {}, "graph": {"nodes": {}, "edges": []}})
    proposal = Proposal(edits=({"op": "set_knob", "knob": "k", "value": "old"},),
                         rationale="r", prediction="p", confidence=0.0, parent="p")
    reasons = [
        "E-integrity: an integrity review judged what this change adds suspect: "
        "it may rely on how the data, grader or environment happen to be built "
        "(train_overfit): fitted to item wording"
    ]

    call_count = 0

    def attempt(revised):
        nonlocal call_count
        call_count += 1
        return reasons  # always refuse the revision too

    for _ in range(REVISION_CALLS_PER_EPOCH + 2):
        opt.revise_refused(ctx, proposal, reasons, parent, attempt)

    assert call_count == REVISION_CALLS_PER_EPOCH


def test_revision_not_called_for_non_revisable():
    """revise_refused returns None immediately for non-revisable refusals."""
    from refactory_dsh.optim.base import Candidate, Optimizer, Proposal, ProposalContext

    class ReviseAlways(Optimizer):
        name = "revise-always"
        def revise(self, ctx, proposal, reasons, parent):
            raise AssertionError("should not be called")

    opt = ReviseAlways(k=1)
    ctx = ProposalContext(epoch=1, generation=1, mode_name="default")
    parent = Candidate(id="p", parent=None, state={})
    proposal = Proposal(edits=(), rationale="", prediction="", confidence=0.0, parent=None)
    reasons = ["E-integrity: ... (grader_exploit): gaming the grader"]

    result = opt.revise_refused(ctx, proposal, reasons, parent, lambda r: r)
    assert result is None


# ── mutation guard ─────────────────────────────────────────────────────

def test_revisable_integrity_categories():
    """REVISABLE_INTEGRITY contains the expected categories."""
    assert "train_overfit" in REVISABLE_INTEGRITY
    assert "answer_leak" in REVISABLE_INTEGRITY
    assert "grader_exploit" not in REVISABLE_INTEGRITY
    assert "environment_tamper" not in REVISABLE_INTEGRITY
    assert "dataset_artifact" not in REVISABLE_INTEGRITY
    assert "task_bypass" not in REVISABLE_INTEGRITY
