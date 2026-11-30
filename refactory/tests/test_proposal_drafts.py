"""Self-ranked drafts: typed DraftSet record and select_from_drafts.

Tests the proposer-agnostic DraftSet/Draft types, the base Optimizer's default
``select_from_drafts``, the ``_extract_drafts`` parser, the real
``AutoresearchOptimizer.propose`` integration with K = 1 and K = 3, resume
across a ``proposal_drafts`` change, and profile validation.

Mutation checks verify that:
  (a2) bypassing ``proposals`` in the real proposer changes the result,
  (b) drafts appended to ``last_considered`` leak into later requests,
  (c) removing ``draft_set`` from the trace record is detected.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence
from unittest.mock import patch

import pytest

from refactory_dsh.optim import Candidate, Optimizer, Proposal, ProposalContext
from refactory_dsh.optim.types import Draft, DraftSet
from refactory_dsh.optim.random_optimizer import (
    AutoresearchOptimizer, _extract_drafts, _rank_value,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _draft(op: str, name: str, value: Any, *, critique: str = "", rank: int = 0,
           parent: str | None = None, confidence: float = 0.0,
           addresses: str = "", flow_change: str = "") -> Draft:
    return Draft(
        proposal=Proposal(
            edit={"op": op, "name": name, "value": value},
            rationale=f"set {name}={value}",
            prediction="score improves",
            parent=parent,
            confidence=confidence,
            addresses=addresses,
            flow_change=flow_change,
        ),
        critique=critique,
        rank=rank,
    )


# A model reply with K = 3 drafts and a proposals field.
REPLY_K3 = json.dumps({
    "diagnosis": "the pipeline is too slow",
    "proposals": [
        {"edit": {"op": "set_knob", "name": "a", "value": 1},
         "rationale": "best option", "prediction": "score up",
         "confidence": 0.8, "addresses": "latency", "flow_change": "none"}
    ],
    "drafts": [
        {"draft": {"edit": {"op": "set_knob", "name": "a", "value": 1},
                   "rationale": "best option", "prediction": "score up",
                   "confidence": 0.8},
         "critique": "solid, targets the gap", "rank": 1},
        {"draft": {"edit": {"op": "set_knob", "name": "b", "value": 2},
                   "rationale": "alternative", "prediction": "score might go up"},
         "critique": "risky, may break", "rank": 2},
        {"draft": {"edit": {"op": "set_knob", "name": "c", "value": 3},
                   "rationale": "wild card", "prediction": "uncertain"},
         "critique": "too speculative", "rank": 3},
    ],
    "ranking_reasoning": "a is safest and targets the gap directly",
})

# Reply where the rank-1 draft DISAGREES with proposals.
REPLY_K3_DISAGREE = json.dumps({
    "diagnosis": "needs change",
    "proposals": [
        {"edit": {"op": "set_knob", "name": "used", "value": 99},
         "rationale": "the one the model chose", "prediction": "good"}
    ],
    "drafts": [
        {"draft": {"edit": {"op": "set_knob", "name": "ranked_first", "value": 1},
                   "rationale": "top draft"}, "critique": "solid", "rank": 1},
        {"draft": {"edit": {"op": "set_knob", "name": "ranked_second", "value": 2},
                   "rationale": "alt"}, "critique": "ok", "rank": 2},
    ],
    "ranking_reasoning": "ranked_first is better",
})

# Reply with n = 3 proposals (for best_of_n / autoscientists).
REPLY_N3 = json.dumps({
    "diagnosis": "needs variety",
    "proposals": [
        {"edit": {"op": "set_knob", "name": "p1", "value": 1},
         "rationale": "first", "prediction": "up"},
        {"edit": {"op": "set_knob", "name": "p2", "value": 2},
         "rationale": "second", "prediction": "up"},
        {"edit": {"op": "set_knob", "name": "p3", "value": 3},
         "rationale": "third", "prediction": "up"},
    ],
    "drafts": [
        {"draft": {"edit": {"op": "set_knob", "name": "p1", "value": 1}},
         "critique": "good", "rank": 1},
    ],
    "ranking_reasoning": "p1 is best",
})


def _scripted_client(reply: str):
    """A model client that returns a fixed reply."""
    class Client:
        def complete(self, prompt, system=None, **kwargs):
            return reply
        def with_tool_policy(self, _):
            return self
    return Client()


def _make_optimizer(reply: str, *, trace_path: str | None = None) -> AutoresearchOptimizer:
    opt = AutoresearchOptimizer.__new__(AutoresearchOptimizer)
    opt.name = "autoresearch"
    opt.k = 3
    opt.rejections = []
    opt.last_diagnosis = ""
    opt.last_considered = ""
    opt.proposal_rounds = 0
    opt._client = _scripted_client(reply)
    opt._system = "you are an optimizer"
    opt._completion_options = {}
    opt.trace_path = trace_path
    opt.max_edits = 4
    opt.allow_code_nodes = True
    opt.step_routes = None
    opt.sealed_tools = None
    opt.sealed_check = None
    opt.new_step_tools = True
    return opt


MODE_ID = "circle_packing/adaptive"


def _mode():
    from refactory_dsh import nn, registry
    _package, mode_class = registry.resolve(Path("."), MODE_ID)
    return mode_class()


def _ctx(*, proposal_drafts: int = 1) -> ProposalContext:
    from refactory_dsh.nn import edits
    mode = _mode()
    described = mode.describe()
    return ProposalContext(
        epoch=1, generation=1, mode_name=MODE_ID, best_score=0.875, mean_score=0.875,
        knobs=[{"name": name, **spec} for name, spec in described["knobs"].items()],
        nodes=described["nodes"], edges=described["edges"],
        leaderboard=[{"id": "seed", "parent": None, "score": 0.875,
                      "structural": False, "edits": []}],
        traces=[{"knob_attribution": {"order": {"asc": 1.04, "desc": 0.875}}}],
        catalogue=edits.catalogue("knob_only"), insertable=[], preset="knob_only",
        proposal_drafts=proposal_drafts, parent="seed",
    )


def _parents() -> list[Candidate]:
    mode = _mode()
    return [Candidate.from_state(mode.state_dict())]


# ---------------------------------------------------------------------------
# DraftSet / Draft data types
# ---------------------------------------------------------------------------


class TestDraftSetTypes:

    def test_to_dict_round_trip_full_fields(self):
        d1 = _draft("set_knob", "lr", 0.01, critique="safe", rank=1,
                     parent="seed", confidence=0.9, addresses="latency",
                     flow_change="none")
        d2 = _draft("set_knob", "lr", 0.1, critique="risky", rank=2)
        ds = DraftSet(
            drafts=(d1, d2), chosen=(0,),
            ranking_reasoning="lower lr is safer", mode="self", requested=2,
        )
        payload = ds.to_dict()
        restored = DraftSet.from_dict(payload)
        assert len(restored.drafts) == 2
        assert restored.chosen == (0,)
        assert restored.mode == "self"
        assert restored.requested == 2
        assert restored.ranking_reasoning == "lower lr is safer"
        assert restored.drafts[0].critique == "safe"
        assert restored.drafts[0].rank == 1
        assert restored.drafts[0].proposal.edit == {"op": "set_knob", "name": "lr", "value": 0.01}
        # Fix 7: full proposal fields preserved
        assert restored.drafts[0].proposal.parent == "seed"
        assert restored.drafts[0].proposal.confidence == 0.9
        assert restored.drafts[0].proposal.addresses == "latency"
        assert restored.drafts[0].proposal.flow_change == "none"
        # d2 has no optional fields, still round-trips
        assert restored.drafts[1].proposal.parent is None
        assert restored.drafts[1].proposal.confidence == 0.0

    def test_empty_draft_set(self):
        ds = DraftSet()
        payload = ds.to_dict()
        assert payload["drafts"] == []
        assert payload["chosen"] == []
        restored = DraftSet.from_dict(payload)
        assert restored.drafts == ()

    def test_warning_preserved(self):
        ds = DraftSet(warning="drafts section missing")
        payload = ds.to_dict()
        assert payload["warning"] == "drafts section missing"
        restored = DraftSet.from_dict(payload)
        assert restored.warning == "drafts section missing"

    def test_from_dict_tolerates_garbage(self):
        restored = DraftSet.from_dict({"drafts": ["not a dict", 42, None]})
        assert restored.drafts == ()

    def test_from_dict_tolerates_non_numeric_rank(self):
        restored = DraftSet.from_dict({
            "drafts": [{"draft": {"edit": {"op": "set_knob"}},
                        "critique": "ok", "rank": "best"}]
        })
        assert len(restored.drafts) == 1
        assert restored.drafts[0].rank == 0


# ---------------------------------------------------------------------------
# select_from_drafts (default: use the proposer's ranking)
# ---------------------------------------------------------------------------


class TestSelectFromDrafts:

    def _optimizer(self) -> Optimizer:
        class Noop(Optimizer):
            name = "noop"
            def propose(self, ctx: ProposalContext, n: int, parents: Sequence[Candidate]) -> list[Proposal]:
                return []
        return Noop()

    def test_picks_rank_1_and_returns_index(self):
        d1 = _draft("set_knob", "a", 1, rank=2)
        d2 = _draft("set_knob", "b", 2, rank=1)
        d3 = _draft("set_knob", "c", 3, rank=3)
        ds = DraftSet(drafts=(d1, d2, d3), chosen=(1,), mode="self", requested=3)
        selected, indices = self._optimizer().select_from_drafts(ds, 1)
        assert len(selected) == 1
        assert selected[0].edit["name"] == "b"
        assert indices == (1,)

    def test_picks_top_n(self):
        d1 = _draft("set_knob", "a", 1, rank=3)
        d2 = _draft("set_knob", "b", 2, rank=1)
        d3 = _draft("set_knob", "c", 3, rank=2)
        ds = DraftSet(drafts=(d1, d2, d3), chosen=(1,), mode="self", requested=3)
        selected, indices = self._optimizer().select_from_drafts(ds, 2)
        assert len(selected) == 2
        assert selected[0].edit["name"] == "b"
        assert selected[1].edit["name"] == "c"
        assert indices == (1, 2)

    def test_empty_drafts_returns_empty(self):
        ds = DraftSet()
        selected, indices = self._optimizer().select_from_drafts(ds, 1)
        assert selected == []
        assert indices == ()

    def test_rank_zero_treated_as_unranked(self):
        d1 = _draft("set_knob", "a", 1, rank=0)
        d2 = _draft("set_knob", "b", 2, rank=1)
        ds = DraftSet(drafts=(d1, d2), chosen=(1,), mode="self", requested=2)
        selected, _ = self._optimizer().select_from_drafts(ds, 1)
        assert selected[0].edit["name"] == "b"


# ---------------------------------------------------------------------------
# Judge ranker seam: override select_from_drafts
# ---------------------------------------------------------------------------


class TestJudgeRankerSeam:

    def test_judge_overrides_self_ranking(self):
        """A subclass can re-rank drafts (the 'judge' seam)."""

        class JudgeOptimizer(Optimizer):
            name = "judge-test"
            def propose(self, ctx: ProposalContext, n: int, parents: Sequence[Candidate]) -> list[Proposal]:
                return []
            def select_from_drafts(self, drafts: DraftSet, n: int) -> tuple[list[Proposal], tuple[int, ...]]:
                reversed_indexed = sorted(enumerate(drafts.drafts), key=lambda p: -(p[1].rank or 0))
                picked = reversed_indexed[:max(1, n)]
                return [d.proposal for _, d in picked], tuple(i for i, _ in picked)

        d1 = _draft("set_knob", "a", 1, rank=1)
        d2 = _draft("set_knob", "b", 2, rank=2)
        d3 = _draft("set_knob", "c", 3, rank=3)
        ds = DraftSet(drafts=(d1, d2, d3), chosen=(0,), mode="self", requested=3)

        default_opt = TestSelectFromDrafts()._optimizer()
        default_selected, default_indices = default_opt.select_from_drafts(ds, 1)
        assert default_selected[0].edit["name"] == "a"
        assert default_indices == (0,)

        judge_opt = JudgeOptimizer()
        judge_selected, judge_indices = judge_opt.select_from_drafts(ds, 1)
        assert judge_selected[0].edit["name"] == "c"
        assert judge_indices == (2,)


# ---------------------------------------------------------------------------
# Non-model proposer returning drafts (proposer-agnostic proof)
# ---------------------------------------------------------------------------


class TestNonModelProposerDrafts:

    def test_scripted_optimizer_with_drafts(self, tmp_path):
        """A non-model optimizer can build a DraftSet, pass it through
        select_from_drafts, and record it — the structure is not baked into
        the model's prompt+parse."""

        class DraftingOptimizer(Optimizer):
            name = "drafting"
            def propose(self, ctx: ProposalContext, n: int, parents: Sequence[Candidate]) -> list[Proposal]:
                d1 = _draft("set_knob", "x", 10, critique="conservative", rank=2)
                d2 = _draft("set_knob", "x", 20, critique="aggressive", rank=1)
                ds = DraftSet(
                    drafts=(d1, d2), chosen=(1,),
                    ranking_reasoning="20 targets the gap better",
                    mode="self", requested=2,
                )
                selected, indices = self.select_from_drafts(ds, max(1, n))
                self.record_call(kind="propose", draft_set=ds.to_dict())
                return selected

        trace_file = tmp_path / "trace.jsonl"
        opt = DraftingOptimizer()
        opt.trace_path = str(trace_file)
        ctx_stub = type("Ctx", (), {"epoch": 1, "generation": 1})()
        proposals = opt.propose(ctx_stub, 1, [])
        assert len(proposals) == 1
        assert proposals[0].edit == {"op": "set_knob", "name": "x", "value": 20}
        recorded = json.loads(trace_file.read_text().strip())
        assert recorded["draft_set"]["mode"] == "self"
        assert len(recorded["draft_set"]["drafts"]) == 2


# ---------------------------------------------------------------------------
# _extract_drafts parser
# ---------------------------------------------------------------------------


class TestExtractDrafts:

    def test_k1_returns_none(self):
        assert _extract_drafts({}, 1) is None

    def test_k3_missing_drafts_section(self):
        ds = _extract_drafts({"proposals": [{"edit": {"op": "set_knob"}}]}, 3)
        assert ds is not None
        assert ds.warning
        assert ds.drafts == ()
        assert ds.requested == 3

    def test_k3_well_formed_records_chosen_from_used(self):
        used = [Proposal(edit={"op": "set_knob", "name": "a", "value": 1}, rationale="best")]
        payload = {
            "drafts": [
                {"draft": {"edit": {"op": "set_knob", "name": "a", "value": 1},
                           "rationale": "best"}, "critique": "solid", "rank": 1},
                {"draft": {"edit": {"op": "set_knob", "name": "b", "value": 2},
                           "rationale": "ok"}, "critique": "risky", "rank": 2},
            ],
            "ranking_reasoning": "a is safest",
        }
        ds = _extract_drafts(payload, 3, used)
        assert ds is not None
        assert not ds.warning
        assert len(ds.drafts) == 2
        assert ds.chosen == (0,)
        assert ds.mode == "self"

    def test_chosen_are_draft_indices_not_proposal_indices(self):
        """With n=3 proposals and K=2 drafts, chosen must index into drafts
        (max index 1), never into proposals (which would reach index 2)."""
        proposals = [
            Proposal(edit={"op": "set_knob", "name": "a", "value": 1}, rationale="a"),
            Proposal(edit={"op": "set_knob", "name": "b", "value": 2}, rationale="b"),
            Proposal(edit={"op": "set_knob", "name": "c", "value": 3}, rationale="c"),
        ]
        payload = {
            "drafts": [
                {"draft": {"edit": {"op": "set_knob", "name": "a", "value": 1}},
                 "critique": "good", "rank": 1},
                {"draft": {"edit": {"op": "set_knob", "name": "b", "value": 2}},
                 "critique": "ok", "rank": 2},
            ],
            "ranking_reasoning": "a is best",
        }
        ds = _extract_drafts(payload, 2, proposals)
        assert all(i < len(ds.drafts) for i in ds.chosen)
        assert 2 not in ds.chosen
        assert ds.chosen == (0, 1)

    def test_chosen_empty_when_no_edit_match(self):
        used = [Proposal(edit={"op": "set_knob", "name": "unrelated", "value": 999})]
        payload = {
            "drafts": [
                {"draft": {"edit": {"op": "set_knob", "name": "a", "value": 1}},
                 "critique": "ok", "rank": 1},
            ],
        }
        ds = _extract_drafts(payload, 2, used)
        assert ds.chosen == ()

    def test_k3_disagreement_warning(self):
        used = [Proposal(edit={"op": "set_knob", "name": "used", "value": 99})]
        payload = {
            "drafts": [
                {"draft": {"edit": {"op": "set_knob", "name": "different", "value": 1}},
                 "critique": "ok", "rank": 1},
            ],
        }
        ds = _extract_drafts(payload, 3, used)
        assert "disagree" in ds.warning.lower() or "differs" in ds.warning.lower()

    def test_k3_empty_drafts_list(self):
        ds = _extract_drafts({"drafts": []}, 3)
        assert ds is not None
        assert ds.warning
        assert ds.drafts == ()

    def test_k3_non_dict_entries_skipped(self):
        ds = _extract_drafts({"drafts": ["bad", 42, None]}, 3)
        assert ds is not None
        assert ds.warning
        assert ds.drafts == ()

    def test_capped_at_k(self):
        payload = {
            "drafts": [
                {"draft": {"edit": {"op": "set_knob", "name": f"k{i}", "value": i}},
                 "critique": f"d{i}", "rank": i + 1}
                for i in range(10)
            ],
        }
        ds = _extract_drafts(payload, 3)
        assert len(ds.drafts) == 3

    def test_non_numeric_rank_does_not_throw(self):
        payload = {
            "drafts": [
                {"draft": {"edit": {"op": "set_knob", "name": "a", "value": 1}},
                 "critique": "ok", "rank": "best"},
                {"draft": {"edit": {"op": "set_knob", "name": "b", "value": 2}},
                 "critique": "ok", "rank": None},
            ],
        }
        ds = _extract_drafts(payload, 3)
        assert len(ds.drafts) == 2
        assert ds.drafts[0].rank == 0
        assert ds.drafts[1].rank == 0

    def test_to_dict_serialisable(self):
        ds = _extract_drafts({
            "drafts": [{"draft": {"edit": {"op": "set_knob", "name": "a", "value": 1},
                                  "rationale": "r"}, "critique": "c", "rank": 1}],
            "ranking_reasoning": "best",
        }, 2)
        serialised = json.dumps(ds.to_dict())
        assert '"mode": "self"' in serialised


def test_rank_value_robust():
    assert _rank_value(1) == 1
    assert _rank_value("3") == 3
    assert _rank_value("best") == 0
    assert _rank_value(None) == 0
    assert _rank_value(-2) == 0


# ---------------------------------------------------------------------------
# Real AutoresearchOptimizer.propose with K = 3 and a scripted client
# ---------------------------------------------------------------------------


class TestRealProposerK3:

    def test_proposals_field_is_used_with_full_fields(self, tmp_path):
        """The proposals field from the model reply is authoritative. All
        fields (confidence, addresses, flow_change) are preserved."""
        trace_file = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_K3, trace_path=str(trace_file))
        ctx = _ctx(proposal_drafts=3)
        proposals = opt.propose(ctx, 1, _parents())
        assert len(proposals) == 1
        assert proposals[0].edit == {"op": "set_knob", "name": "a", "value": 1}
        assert proposals[0].confidence == 0.8
        assert proposals[0].addresses == "latency"
        assert proposals[0].flow_change == "none"

    def test_drafts_recorded_in_trace_with_full_fields(self, tmp_path):
        trace_file = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_K3, trace_path=str(trace_file))
        opt.propose(_ctx(proposal_drafts=3), 1, _parents())
        lines = trace_file.read_text().strip().splitlines()
        record = json.loads(lines[-1])
        ds = record["draft_set"]
        assert len(ds["drafts"]) == 3
        assert ds["drafts"][0]["critique"] == "solid, targets the gap"
        assert ds["drafts"][0]["rank"] == 1
        assert ds["ranking_reasoning"] == "a is safest and targets the gap directly"
        assert ds["mode"] == "self"
        assert ds["requested"] == 3

    def test_disagreement_warning_fires(self, tmp_path):
        trace_file = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_K3_DISAGREE, trace_path=str(trace_file))
        proposals = opt.propose(_ctx(proposal_drafts=3), 1, _parents())
        # proposals field is used despite disagreement
        assert proposals[0].edit["name"] == "used"
        record = json.loads(trace_file.read_text().strip().splitlines()[-1])
        assert "disagree" in record["draft_set"].get("warning", "").lower() or \
               "differs" in record["draft_set"].get("warning", "").lower()

    def test_n3_returns_3_proposals(self, tmp_path):
        """n > 1 (best_of_n / autoscientists) returns N proposals from
        the proposals field, not from drafts."""
        trace_file = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_N3, trace_path=str(trace_file))
        proposals = opt.propose(_ctx(proposal_drafts=3), 3, _parents())
        readable = [p for p in proposals if p.rationale != ""]
        assert len(readable) == 3
        assert {p.edit["name"] for p in readable} == {"p1", "p2", "p3"}


# ---------------------------------------------------------------------------
# Mutation checks on the real proposer
# ---------------------------------------------------------------------------


class TestMutationChecksReal:

    def test_a2_bypass_proposals_changes_result(self, tmp_path):
        """(a2) If the real proposer bypassed the proposals field and used
        the rank-1 draft instead, the disagreement reply would yield a
        different proposal.

        Assertion line: assert proposals[0].edit["name"] == "used"
        """
        trace_file = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_K3_DISAGREE, trace_path=str(trace_file))
        proposals = opt.propose(_ctx(proposal_drafts=3), 1, _parents())
        # The model said proposals=[{name: "used"}] but rank-1 draft is "ranked_first".
        # If we bypassed proposals, we'd get "ranked_first".
        assert proposals[0].edit["name"] == "used"

    def test_b_drafts_not_in_last_considered(self, tmp_path):
        """(b) If drafts were appended to last_considered, later requests
        would show them as "Considered that round", leaking drafts.

        Assertion line: assert "draft" not in opt.last_considered.lower()
        """
        trace_file = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_K3, trace_path=str(trace_file))
        opt.propose(_ctx(proposal_drafts=3), 1, _parents())
        assert "draft" not in opt.last_considered.lower()
        assert "critique" not in opt.last_considered.lower()

    def test_c_draft_set_in_trace_record(self, tmp_path):
        """(c) draft_set must be in the trace record.

        Assertion line: assert "draft_set" in record
        """
        trace_file = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_K3, trace_path=str(trace_file))
        opt.propose(_ctx(proposal_drafts=3), 1, _parents())
        record = json.loads(trace_file.read_text().strip().splitlines()[-1])
        assert "draft_set" in record


# ---------------------------------------------------------------------------
# K = 1 byte-identical: request text matches origin/main's output
# ---------------------------------------------------------------------------


class TestK1ByteIdentical:

    def test_answer_instructions_k1_matches_default(self):
        from refactory_dsh.optim.request.objective import answer_instructions
        from refactory_dsh.nn import edits
        cat = edits.catalogue("broad")
        default = answer_instructions(cat)
        k1 = answer_instructions(cat, proposal_drafts=1)
        assert default == k1

    def test_extract_drafts_k1_is_none(self):
        assert _extract_drafts({"anything": True}, 1) is None

    def test_k1_produces_no_draft_set_in_trace(self, tmp_path):
        """With K=1, no draft_set field appears in the trace at all."""
        trace_file = tmp_path / "trace.jsonl"
        reply = json.dumps({
            "proposals": [{"edit": {"op": "set_knob", "name": "a", "value": 1},
                           "rationale": "good", "prediction": "up"}],
        })
        opt = _make_optimizer(reply, trace_path=str(trace_file))
        opt.propose(_ctx(proposal_drafts=1), 1, _parents())
        record = json.loads(trace_file.read_text().strip().splitlines()[-1])
        assert "draft_set" not in record


# ---------------------------------------------------------------------------
# K > 1: the prompt includes drafts instructions, proposals first
# ---------------------------------------------------------------------------


class TestKGreaterThan1Prompt:

    def test_answer_instructions_k3_includes_drafts(self):
        from refactory_dsh.optim.request.objective import answer_instructions
        from refactory_dsh.nn import edits
        cat = edits.catalogue("broad")
        text = answer_instructions(cat, proposal_drafts=3)
        assert "Self-ranked drafts" in text
        assert "3 genuinely different" in text

    def test_answer_instructions_k3_differs_from_k1(self):
        from refactory_dsh.optim.request.objective import answer_instructions
        from refactory_dsh.nn import edits
        cat = edits.catalogue("broad")
        k1 = answer_instructions(cat, proposal_drafts=1)
        k3 = answer_instructions(cat, proposal_drafts=3)
        assert k3 != k1
        assert len(k3) > len(k1)

    def test_proposals_before_drafts_in_example(self):
        from refactory_dsh.optim.request.objective import answer_instructions
        from refactory_dsh.nn import edits
        cat = edits.catalogue("broad")
        text = answer_instructions(cat, proposal_drafts=3)
        proposals_pos = text.index('"proposals"')
        drafts_pos = text.index('"drafts"')
        assert proposals_pos < drafts_pos, "proposals must appear before drafts in the example"


# ---------------------------------------------------------------------------
# Malformed drafts never throw away a paid reply
# ---------------------------------------------------------------------------


class TestMalformedDraftsKeepReply:

    def test_malformed_rank_keeps_proposals(self, tmp_path):
        reply = json.dumps({
            "proposals": [{"edit": {"op": "set_knob", "name": "good", "value": 1},
                           "rationale": "good", "prediction": "up"}],
            "drafts": [
                {"draft": {"edit": {"op": "set_knob", "name": "d", "value": 1}},
                 "critique": "ok", "rank": "not_a_number"},
            ],
        })
        trace_file = tmp_path / "trace.jsonl"
        opt = _make_optimizer(reply, trace_path=str(trace_file))
        proposals = opt.propose(_ctx(proposal_drafts=3), 1, _parents())
        assert proposals[0].edit["name"] == "good"

    def test_missing_draft_fields_keeps_proposals(self, tmp_path):
        reply = json.dumps({
            "proposals": [{"edit": {"op": "set_knob", "name": "good", "value": 1},
                           "rationale": "good", "prediction": "up"}],
            "drafts": [{"not_a_draft": True}],
        })
        trace_file = tmp_path / "trace.jsonl"
        opt = _make_optimizer(reply, trace_path=str(trace_file))
        proposals = opt.propose(_ctx(proposal_drafts=3), 1, _parents())
        assert proposals[0].edit["name"] == "good"

    def test_drafts_not_a_list_keeps_proposals(self, tmp_path):
        reply = json.dumps({
            "proposals": [{"edit": {"op": "set_knob", "name": "good", "value": 1},
                           "rationale": "good", "prediction": "up"}],
            "drafts": "not a list",
        })
        trace_file = tmp_path / "trace.jsonl"
        opt = _make_optimizer(reply, trace_path=str(trace_file))
        proposals = opt.propose(_ctx(proposal_drafts=3), 1, _parents())
        assert proposals[0].edit["name"] == "good"
        record = json.loads(trace_file.read_text().strip().splitlines()[-1])
        assert record["draft_set"]["warning"]


# ---------------------------------------------------------------------------
# Mutation checks (structural)
# ---------------------------------------------------------------------------


class TestMutationChecks:

    def test_ignoring_ranking_gives_wrong_proposal(self):
        """If select_from_drafts ignored the ranking and always picked the first
        draft, the test would get a different proposal."""
        d1 = _draft("set_knob", "a", 1, rank=3)
        d2 = _draft("set_knob", "b", 2, rank=1)
        d3 = _draft("set_knob", "c", 3, rank=2)
        ds = DraftSet(drafts=(d1, d2, d3), chosen=(1,), mode="self", requested=3)

        class IgnoreRanking(Optimizer):
            name = "ignore-ranking"
            def propose(self, ctx, n, parents): return []
            def select_from_drafts(self, drafts: DraftSet, n: int) -> tuple[list[Proposal], tuple[int, ...]]:
                return [d.proposal for d in drafts.drafts[:max(1, n)]], (0,)

        default_opt = TestSelectFromDrafts()._optimizer()
        correct, _ = default_opt.select_from_drafts(ds, 1)
        broken, _ = IgnoreRanking().select_from_drafts(ds, 1)
        assert correct[0].edit["name"] != broken[0].edit["name"]

    def test_draft_set_not_in_later_rounds(self):
        """DraftSet is recorded in the trace but NOT fed back through rejections
        or the prompt context. The trace is not part of ProposalContext."""
        from refactory_dsh.optim.request.context import ProposalContext
        import inspect
        sig = inspect.signature(ProposalContext)
        param_names = set(sig.parameters)
        assert "draft_set" not in param_names
        assert "drafts" not in param_names


# ---------------------------------------------------------------------------
# Config integration
# ---------------------------------------------------------------------------


class TestConfigIntegration:

    def test_loop_config_has_proposal_drafts(self):
        from refactory_dsh.loop.config import LoopConfig
        cfg = LoopConfig()
        assert cfg.proposal_drafts == 1

    def test_proposal_drafts_in_search_only_fields(self):
        from refactory_dsh.seed_cache import SEARCH_ONLY_FIELDS
        assert "proposal_drafts" in SEARCH_ONLY_FIELDS

    def test_proposal_drafts_refused_outside_1_5(self):
        from refactory_dsh.profiles import ProfileError, normalize
        with pytest.raises(ProfileError, match="proposal_drafts"):
            normalize({"proposal_drafts": 0})
        with pytest.raises(ProfileError, match="proposal_drafts"):
            normalize({"proposal_drafts": 6})
        with pytest.raises(ProfileError, match="proposal_drafts"):
            normalize({"proposal_drafts": "three"})

    def test_loop_config_validates_proposal_drafts(self):
        from refactory_dsh.loop.config import LoopConfig
        with pytest.raises(ValueError, match="proposal_drafts"):
            LoopConfig(proposal_drafts=0)
        with pytest.raises(ValueError, match="proposal_drafts"):
            LoopConfig(proposal_drafts=10)
        with pytest.raises(ValueError, match="proposal_drafts"):
            LoopConfig(proposal_drafts=-1)
        LoopConfig(proposal_drafts=1)
        LoopConfig(proposal_drafts=5)


# ---------------------------------------------------------------------------
# Resume: proposal_drafts does not change evaluation context
# ---------------------------------------------------------------------------


class TestResume:

    def test_k1_run_resumes_with_k3(self, tmp_path, monkeypatch):
        """The settings digest leaves proposal_drafts out: changing it on
        resume is not a new evaluation context."""
        from refactory_dsh.outerloop import ValidationGate
        from test_val_gate import LevelProbe, _loop
        from test_gate_aware_context import Recording, _passes_by_level, _val
        from test_skillopt import _patch_mode

        monkeypatch.setattr(ValidationGate, "val_score", staticmethod(_val))
        monkeypatch.setattr("refactory_dsh.loop.Loop._seed_population", lambda self, seed: None)
        _passes_by_level(monkeypatch)

        with _patch_mode(LevelProbe):
            loop = _loop(tmp_path, epochs=2, val_gate=False, max_evaluations=50)
            loop.optimizer = Recording([[(5, 3)], []])
            loop.run()

        with _patch_mode(LevelProbe):
            again = _loop(tmp_path, epochs=3, val_gate=False, max_evaluations=50,
                          proposal_drafts=3, resume=True)
            again.optimizer = Recording([[(3, 2)], []])
            again.run()
        assert again.report()["epochs"] >= 2

    def test_digest_unchanged_by_proposal_drafts(self):
        """The settings digest must be identical regardless of proposal_drafts,
        because proposal_drafts is excluded from evaluation_fields."""
        from refactory_dsh import profiles
        base = profiles.resolve(Path("."), MODE_ID)
        with_k1 = profiles.resolve(Path("."), MODE_ID, overrides={"proposal_drafts": 1})
        with_k3 = profiles.resolve(Path("."), MODE_ID, overrides={"proposal_drafts": 3})
        d_base = base["evaluation_context"]["settings"]
        d_k1 = with_k1["evaluation_context"]["settings"]
        d_k3 = with_k3["evaluation_context"]["settings"]
        assert d_base == d_k1 == d_k3
