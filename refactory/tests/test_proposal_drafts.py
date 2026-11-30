"""Self-ranked drafts: typed DraftSet record and select_from_drafts.

Tests the proposer-agnostic DraftSet/Draft types, the base Optimizer's default
``select_from_drafts``, the ``_extract_drafts`` parser, and the AutoresearchOptimizer
integration (K = 1 byte-identical, K > 1 scripted).

Mutation checks verify that ignoring the ranking or leaking drafts into later
rounds fails the test.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Sequence

import pytest

from refactory_dsh.optim import Candidate, Optimizer, Proposal, ProposalContext
from refactory_dsh.optim.types import Draft, DraftSet
from refactory_dsh.optim.random_optimizer import _extract_drafts


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _draft(op: str, name: str, value: Any, *, critique: str = "", rank: int = 0) -> Draft:
    return Draft(
        proposal=Proposal(
            edit={"op": op, "name": name, "value": value},
            rationale=f"set {name}={value}",
            prediction="score improves",
        ),
        critique=critique,
        rank=rank,
    )


# ---------------------------------------------------------------------------
# DraftSet / Draft data types
# ---------------------------------------------------------------------------


class TestDraftSetTypes:

    def test_to_dict_round_trip(self):
        d1 = _draft("set_knob", "lr", 0.01, critique="safe", rank=1)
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

    def test_picks_rank_1(self):
        d1 = _draft("set_knob", "a", 1, rank=2)
        d2 = _draft("set_knob", "b", 2, rank=1)
        d3 = _draft("set_knob", "c", 3, rank=3)
        ds = DraftSet(drafts=(d1, d2, d3), chosen=(1,), mode="self", requested=3)
        selected = self._optimizer().select_from_drafts(ds, 1)
        assert len(selected) == 1
        assert selected[0].edit["name"] == "b"

    def test_picks_top_n(self):
        d1 = _draft("set_knob", "a", 1, rank=3)
        d2 = _draft("set_knob", "b", 2, rank=1)
        d3 = _draft("set_knob", "c", 3, rank=2)
        ds = DraftSet(drafts=(d1, d2, d3), chosen=(1,), mode="self", requested=3)
        selected = self._optimizer().select_from_drafts(ds, 2)
        assert len(selected) == 2
        assert selected[0].edit["name"] == "b"
        assert selected[1].edit["name"] == "c"

    def test_empty_drafts_returns_empty(self):
        ds = DraftSet()
        selected = self._optimizer().select_from_drafts(ds, 1)
        assert selected == []

    def test_rank_zero_treated_as_unranked(self):
        d1 = _draft("set_knob", "a", 1, rank=0)
        d2 = _draft("set_knob", "b", 2, rank=1)
        ds = DraftSet(drafts=(d1, d2), chosen=(1,), mode="self", requested=2)
        selected = self._optimizer().select_from_drafts(ds, 1)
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
            def select_from_drafts(self, drafts: DraftSet, n: int) -> list[Proposal]:
                reversed_drafts = sorted(drafts.drafts, key=lambda d: -(d.rank or 0))
                return [d.proposal for d in reversed_drafts[:max(1, n)]]

        d1 = _draft("set_knob", "a", 1, rank=1)
        d2 = _draft("set_knob", "b", 2, rank=2)
        d3 = _draft("set_knob", "c", 3, rank=3)
        ds = DraftSet(drafts=(d1, d2, d3), chosen=(0,), mode="self", requested=3)

        default_opt = TestSelectFromDrafts()._optimizer()
        default_selected = default_opt.select_from_drafts(ds, 1)
        assert default_selected[0].edit["name"] == "a"

        judge_opt = JudgeOptimizer()
        judge_selected = judge_opt.select_from_drafts(ds, 1)
        assert judge_selected[0].edit["name"] == "c"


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
                selected = self.select_from_drafts(ds, max(1, n))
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
# _extract_drafts (AutoresearchOptimizer's parser)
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

    def test_k3_well_formed(self):
        payload = {
            "drafts": [
                {"draft": {"edit": {"op": "set_knob", "name": "a", "value": 1},
                           "rationale": "best"}, "critique": "solid", "rank": 1},
                {"draft": {"edit": {"op": "set_knob", "name": "b", "value": 2},
                           "rationale": "ok"}, "critique": "risky", "rank": 2},
                {"draft": {"edit": {"op": "set_knob", "name": "c", "value": 3},
                           "rationale": "meh"}, "critique": "weak", "rank": 3},
            ],
            "ranking_reasoning": "a is safest",
        }
        ds = _extract_drafts(payload, 3)
        assert ds is not None
        assert not ds.warning
        assert len(ds.drafts) == 3
        assert ds.drafts[0].critique == "solid"
        assert ds.drafts[0].rank == 1
        assert ds.drafts[0].proposal.edit["name"] == "a"
        assert ds.ranking_reasoning == "a is safest"
        assert ds.mode == "self"
        assert ds.chosen == (0,)
        assert ds.requested == 3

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

    def test_k3_partial_entries(self):
        payload = {
            "drafts": [
                {"draft": {"edit": {"op": "set_knob", "name": "a", "value": 1}},
                 "critique": "ok", "rank": 1},
                "not a dict",
            ],
        }
        ds = _extract_drafts(payload, 3)
        assert ds is not None
        assert len(ds.drafts) == 1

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

    def test_to_dict_serialisable(self):
        payload = {
            "drafts": [
                {"draft": {"edit": {"op": "set_knob", "name": "a", "value": 1},
                           "rationale": "r"}, "critique": "c", "rank": 1},
            ],
            "ranking_reasoning": "best",
        }
        ds = _extract_drafts(payload, 2)
        serialised = json.dumps(ds.to_dict())
        assert '"mode": "self"' in serialised


# ---------------------------------------------------------------------------
# K = 1 byte-identical: the prompt and the parse path are unchanged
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

    def test_proposal_context_default_drafts_is_1(self):
        from refactory_dsh.optim.request.context import ProposalContext
        ctx = ProposalContext.__new__(ProposalContext)
        assert getattr(ctx, "proposal_drafts", 1) == 1


# ---------------------------------------------------------------------------
# K > 1: the prompt includes drafts instructions
# ---------------------------------------------------------------------------


class TestKGreaterThan1Prompt:

    def test_answer_instructions_k3_includes_drafts(self):
        from refactory_dsh.optim.request.objective import answer_instructions
        from refactory_dsh.nn import edits
        cat = edits.catalogue("broad")
        text = answer_instructions(cat, proposal_drafts=3)
        assert "Self-ranked drafts" in text
        assert "3 genuinely different" in text
        assert "drafts" in text

    def test_answer_instructions_k3_differs_from_k1(self):
        from refactory_dsh.optim.request.objective import answer_instructions
        from refactory_dsh.nn import edits
        cat = edits.catalogue("broad")
        k1 = answer_instructions(cat, proposal_drafts=1)
        k3 = answer_instructions(cat, proposal_drafts=3)
        assert k3 != k1
        assert len(k3) > len(k1)


# ---------------------------------------------------------------------------
# Mutation checks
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
            def select_from_drafts(self, drafts: DraftSet, n: int) -> list[Proposal]:
                return [d.proposal for d in drafts.drafts[:max(1, n)]]

        default_opt = TestSelectFromDrafts()._optimizer()
        correct = default_opt.select_from_drafts(ds, 1)
        broken = IgnoreRanking().select_from_drafts(ds, 1)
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

    def test_proposal_drafts_accepts_values_beyond_cap(self):
        from refactory_dsh.loop.config import LoopConfig
        cfg = LoopConfig(proposal_drafts=10)
        assert cfg.proposal_drafts == 10
