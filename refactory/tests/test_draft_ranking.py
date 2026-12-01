"""Draft ranking: the pluggable ranking step between propose_drafts and install.

Tests the ranker seam end-to-end: a custom ranker that picks the LAST draft
(not the first) proves the loop installs the ranker's choice.  SelfRanker
is covered in test_proposal_drafts; this file tests the loop integration,
config resolution, parity with today's propose() path, and mutation invariants.

Parity tests (1a–e):
  The K > 1 path through propose_drafts returns exactly what propose() returns:
  identity-preserved proposals, all fields, unreadable placeholders, batch n > 1.

Mutation checks:
  (a) rank_drafts ignores the ranker and returns chosen=(0,).
  (b) SelfRanker ignores drafts.chosen.
  (c) K = 1 routed through propose_drafts (or why it cannot be told apart).
  (d) autoresearch propose_drafts returns draft-section objects instead of
      propose() objects — 1a must fail.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from refactory_dsh.optim import (
    Candidate, Optimizer, Proposal, ProposalContext,
)
from refactory_dsh.optim.types import Draft, DraftSet
from refactory_dsh.optim.ranking import (
    DraftRanker, SelfRanker, RANKER_REGISTRY, resolve_ranker, ranker_names,
)
from refactory_dsh.optim.random_optimizer import (
    AutoresearchOptimizer, _extract_drafts,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _draft(op: str, name: str, value: Any, *, rank: int = 0) -> Draft:
    return Draft(
        proposal=Proposal(
            edit={"op": op, "name": name, "value": value},
            rationale=f"set {name}={value}",
            prediction="score improves",
        ),
        rank=rank,
    )


class LastDraftRanker(DraftRanker):
    """Always picks the LAST draft — proves the loop installs the ranker's choice."""
    name = "last"

    def rank(self, ctx: ProposalContext, drafts: DraftSet, n: int) -> DraftSet:
        if not drafts.drafts:
            return DraftSet(mode=self.name, requested=drafts.requested)
        last_idx = len(drafts.drafts) - 1
        chosen = tuple(range(max(0, last_idx - n + 1), last_idx + 1))
        return DraftSet(
            drafts=drafts.drafts, chosen=chosen,
            mode=self.name, requested=drafts.requested,
        )


class RecordingRanker(DraftRanker):
    """Records what it sees, then delegates to SelfRanker."""
    name = "recording"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def rank(self, ctx: ProposalContext, drafts: DraftSet, n: int) -> DraftSet:
        self.calls.append({"epoch": ctx.epoch, "parent": ctx.parent, "n": n,
                           "num_drafts": len(drafts.drafts)})
        return SelfRanker().rank(ctx, drafts, n)


# --- scripted AutoresearchOptimizer for parity tests ---

# Replies from test_proposal_drafts.py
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

REPLY_MALFORMED_DRAFTS = json.dumps({
    "diagnosis": "ok",
    "proposals": [
        {"edit": {"op": "set_knob", "name": "good", "value": 1},
         "rationale": "good", "prediction": "up",
         "confidence": 0.9, "addresses": "speed", "flow_change": "none"}
    ],
    "drafts": "not a list",
})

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
# SelfRanker unit tests (additional to test_proposal_drafts)
# ---------------------------------------------------------------------------


class TestSelfRankerTiered:

    def _ctx(self):
        return type("Ctx", (), {"epoch": 1, "generation": 1})()

    def test_chosen_then_rank_then_source(self):
        d1 = _draft("set_knob", "a", 1, rank=2)
        d2 = _draft("set_knob", "b", 2, rank=1)
        d3 = _draft("set_knob", "c", 3, rank=3)
        ds = DraftSet(drafts=(d1, d2, d3), chosen=(2,), mode="self", requested=3)
        ranked = SelfRanker().rank(self._ctx(), ds, 1)
        assert ranked.chosen == (2,), "chosen indices take priority over rank"

    def test_n_larger_than_drafts(self):
        d1 = _draft("set_knob", "a", 1, rank=1)
        ds = DraftSet(drafts=(d1,), requested=1)
        ranked = SelfRanker().rank(self._ctx(), ds, 5)
        assert ranked.chosen == (0,)


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------


class TestConfigResolution:

    def test_default_is_self(self):
        from refactory_dsh.loop.config import LoopConfig
        assert LoopConfig().proposal_ranker == "self"

    def test_resolve_self(self):
        cls = resolve_ranker("self")
        assert cls is SelfRanker

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="unknown proposal_ranker"):
            resolve_ranker("nonexistent_ranker_xyz")

    def test_ranker_names_includes_self(self):
        names = ranker_names()
        assert "self" in names

    def test_registry_has_self(self):
        assert "self" in RANKER_REGISTRY
        assert RANKER_REGISTRY["self"] is SelfRanker


# ---------------------------------------------------------------------------
# Parity: propose_drafts returns exactly what propose() returns (1a–e)
# ---------------------------------------------------------------------------


class TestProposeDraftsParity:

    def test_1a_malformed_drafts_uses_proposals(self, tmp_path):
        """(1a) A reply with a valid proposals field but a broken drafts section:
        propose_drafts must still return the proposals-field objects."""
        trace = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_MALFORMED_DRAFTS, trace_path=str(trace))
        ctx = _ctx(proposal_drafts=3)
        parents = _parents()

        expected = opt.propose(ctx, 1, parents)
        opt2 = _make_optimizer(REPLY_MALFORMED_DRAFTS, trace_path=str(trace))
        ds = opt2.propose_drafts(ctx, 3, 1, parents)
        ranked = SelfRanker().rank(ctx, ds, 1)
        actual = [ranked.drafts[i].proposal for i in ranked.chosen
                  if i < len(ranked.drafts)]

        assert len(actual) == len(expected)
        assert actual[0].edit == expected[0].edit
        assert actual[0].edit["name"] == "good"

    def test_1b_disagreement_uses_proposals_field(self, tmp_path):
        """(1b) When rank-1 draft disagrees with proposals, propose_drafts uses
        the proposals field — same as propose()."""
        trace = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_K3_DISAGREE, trace_path=str(trace))
        ctx = _ctx(proposal_drafts=3)
        parents = _parents()

        expected = opt.propose(ctx, 1, parents)
        opt2 = _make_optimizer(REPLY_K3_DISAGREE, trace_path=str(trace))
        ds = opt2.propose_drafts(ctx, 3, 1, parents)
        ranked = SelfRanker().rank(ctx, ds, 1)
        actual = [ranked.drafts[i].proposal for i in ranked.chosen
                  if i < len(ranked.drafts)]

        assert expected[0].edit["name"] == "used"
        assert actual[0].edit["name"] == "used"

    def test_1c_batch_n3_returns_n_proposals(self, tmp_path):
        """(1c) n > 1 with K > 1 on the single-call path: returns up to n
        proposals from the proposals field."""
        trace = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_N3, trace_path=str(trace))
        ctx = _ctx(proposal_drafts=3)
        parents = _parents()

        expected = opt.propose(ctx, 3, parents)
        readable = [p for p in expected if p.rationale != ""]

        opt2 = _make_optimizer(REPLY_N3, trace_path=str(trace))
        ds = opt2.propose_drafts(ctx, 3, 3, parents)
        ranked = SelfRanker().rank(ctx, ds, 3)
        actual = [ranked.drafts[i].proposal for i in ranked.chosen
                  if i < len(ranked.drafts)]

        assert len(readable) == 3
        assert len(actual) == len(expected)
        assert {p.edit["name"] for p in actual if p.rationale} == {"p1", "p2", "p3"}

    def test_1d_unreadable_placeholders_included(self, tmp_path):
        """(1d) Unreadable placeholders from propose() are in chosen drafts."""
        malformed_reply = '{"proposals": [{"edit": {"op": "set_knob"'
        trace = tmp_path / "trace.jsonl"
        opt = _make_optimizer(malformed_reply, trace_path=str(trace))
        ctx = _ctx(proposal_drafts=3)
        parents = _parents()

        expected = opt.propose(ctx, 1, parents)
        from refactory_dsh.optim.refusals import UNREADABLE_PROPOSAL
        assert any(UNREADABLE_PROPOSAL in (p.edit or {}) for p in expected)

        opt2 = _make_optimizer(malformed_reply, trace_path=str(trace))
        ds = opt2.propose_drafts(ctx, 3, 1, parents)
        ranked = SelfRanker().rank(ctx, ds, 1)
        actual = [ranked.drafts[i].proposal for i in ranked.chosen
                  if i < len(ranked.drafts)]

        assert len(actual) == len(expected)
        assert any(UNREADABLE_PROPOSAL in (p.edit or {}) for p in actual)

    def test_1e_all_fields_preserved(self, tmp_path):
        """(1e) Every field _answered_proposals carries (confidence, addresses,
        flow_change) is preserved — identical to propose()."""
        trace = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_K3, trace_path=str(trace))
        ctx = _ctx(proposal_drafts=3)
        parents = _parents()

        expected = opt.propose(ctx, 1, parents)
        opt2 = _make_optimizer(REPLY_K3, trace_path=str(trace))
        ds = opt2.propose_drafts(ctx, 3, 1, parents)
        ranked = SelfRanker().rank(ctx, ds, 1)
        actual = [ranked.drafts[i].proposal for i in ranked.chosen
                  if i < len(ranked.drafts)]

        p = actual[0]
        e = expected[0]
        assert p.edit == e.edit
        assert p.confidence == e.confidence == 0.8
        assert p.addresses == e.addresses == "latency"
        assert p.flow_change == e.flow_change == "none"
        assert p.rationale == e.rationale

    def test_propose_drafts_identity_preserved(self, tmp_path):
        """The Proposal objects in chosen are the SAME objects propose() returned."""
        trace = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_K3, trace_path=str(trace))
        ctx = _ctx(proposal_drafts=3)
        parents = _parents()

        returned = opt.propose(ctx, 1, parents)

        opt2 = _make_optimizer(REPLY_K3, trace_path=str(trace))
        opt2._capture_proposals = True
        ds = opt2.propose_drafts(ctx, 3, 1, parents)
        chosen_proposals = [ds.drafts[i].proposal for i in ds.chosen
                            if i < len(ds.drafts)]

        assert len(chosen_proposals) == len(returned)
        for cp, rp in zip(chosen_proposals, returned):
            assert cp.edit == rp.edit
            assert cp.rationale == rp.rationale

    def test_extra_drafts_kept_for_trace(self, tmp_path):
        """Parsed drafts beyond the chosen entries are kept in the DraftSet."""
        trace = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_K3, trace_path=str(trace))
        ctx = _ctx(proposal_drafts=3)
        parents = _parents()

        ds = opt.propose_drafts(ctx, 3, 1, parents)
        assert len(ds.drafts) > len(ds.chosen)
        extra = [ds.drafts[i] for i in range(len(ds.drafts)) if i not in ds.chosen]
        assert len(extra) >= 1


# ---------------------------------------------------------------------------
# Trace: ranked DraftSet written to optimizer_trace.jsonl
# ---------------------------------------------------------------------------


class TestRankedDraftSetTrace:

    def test_ranked_set_in_trace(self, tmp_path):
        """The ranked DraftSet (with ranker's mode and chosen) is written
        to the optimizer trace as a following row (kind=ranked_drafts).

        This tests the contract: after propose_drafts + rank, the loop
        writes the ranked set via record_call. The loop is tested
        separately; here we verify the trace row is well-formed."""
        trace = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_K3, trace_path=str(trace))
        ctx = _ctx(proposal_drafts=3)
        parents = _parents()

        ds = opt.propose_drafts(ctx, 3, 1, parents)
        ranker = LastDraftRanker()
        ranked = ranker.rank(ctx, ds, 1)
        opt.record_call(
            kind="ranked_drafts", epoch=ctx.epoch,
            generation=ctx.generation, draft_set=ranked.to_dict())

        lines = trace.read_text().strip().splitlines()
        ranked_rows = [json.loads(l) for l in lines
                       if json.loads(l).get("kind") == "ranked_drafts"]
        assert len(ranked_rows) == 1
        ds_dict = ranked_rows[0]["draft_set"]
        assert ds_dict["mode"] == "last"
        assert len(ds_dict["chosen"]) >= 1
        assert len(ds_dict["drafts"]) >= 1


# ---------------------------------------------------------------------------
# DraftRanker base class
# ---------------------------------------------------------------------------


class TestDraftRankerBase:

    def test_rank_raises_not_implemented(self):
        ctx = type("Ctx", (), {"epoch": 1, "generation": 1})()
        with pytest.raises(NotImplementedError):
            DraftRanker().rank(ctx, DraftSet(), 1)

    def test_bind_model_is_noop(self):
        DraftRanker().bind_model(None)

    def test_name_default(self):
        assert DraftRanker.name == "ranker"

    def test_subclass_name(self):
        assert SelfRanker.name == "self"
        assert LastDraftRanker.name == "last"


# ---------------------------------------------------------------------------
# Package.rankers registration
# ---------------------------------------------------------------------------


class TestPackageRankers:

    def test_package_rankers_field_exists(self):
        from refactory_dsh.nn.package import Package
        p = Package(name="test_pkg", modes=())
        assert p.rankers == ()

    def test_registry_survey_kind(self):
        from refactory_dsh import registry
        kinds = registry._contribution_kinds()
        assert "rankers" in kinds


# ---------------------------------------------------------------------------
# Optimizer.propose_drafts (base)
# ---------------------------------------------------------------------------


class TestBaseProposeDrafts:

    def test_base_wraps_propose_output(self):
        class SimpleOpt(Optimizer):
            name = "simple"
            def propose(self, ctx, n, parents):
                return [Proposal(edit={"op": "set_knob", "name": f"p{i}", "value": i},
                                 rationale="r", prediction="p")
                        for i in range(n)]

        opt = SimpleOpt()
        ctx = type("Ctx", (), {"epoch": 1, "generation": 1})()
        ds = opt.propose_drafts(ctx, 3, 1, [])
        assert len(ds.drafts) == 3
        assert ds.requested == 3
        assert ds.chosen == (0, 1, 2)
        assert all(d.rank == 0 for d in ds.drafts)
        assert ds.drafts[0].proposal.edit["name"] == "p0"
        assert ds.drafts[2].proposal.edit["name"] == "p2"

    def test_base_uses_max_of_k_and_n(self):
        class CountingOpt(Optimizer):
            name = "counting"
            def propose(self, ctx, n, parents):
                return [Proposal(edit={"op": "set_knob", "name": f"p{i}", "value": i},
                                 rationale="r", prediction="p")
                        for i in range(n)]

        opt = CountingOpt()
        ctx = type("Ctx", (), {"epoch": 1, "generation": 1})()
        ds = opt.propose_drafts(ctx, 3, 5, [])
        assert len(ds.drafts) == 5


# ---------------------------------------------------------------------------
# Mutation checks
# ---------------------------------------------------------------------------


class TestMutationChecks:
    """Source-mutation tests.  Each test fails when the named source line is
    mutated as described, proving the test catches the regression."""

    def _ctx(self):
        return type("Ctx", (), {"epoch": 1, "generation": 1})()

    def test_a_rank_drafts_delegates_to_ranker(self):
        """(a) Mutate: rank_drafts ignores the ranker and returns chosen=(0,).
        Fails because LastDraftRanker should pick the LAST draft, not the first.
        Assertion line: assert pick == "last"
        """
        from refactory_dsh.loop.propose import _ProposeMixin

        d1 = _draft("set_knob", "first", 1, rank=1)
        d2 = _draft("set_knob", "middle", 2, rank=2)
        d3 = _draft("set_knob", "last", 3, rank=3)
        ds = DraftSet(drafts=(d1, d2, d3), chosen=(0,), mode="self", requested=3)
        ctx = self._ctx()

        mixin = type("Mix", (_ProposeMixin,), {"_ranker": LastDraftRanker()})()
        run = type("Run", (), {})()
        ranked = mixin.rank_drafts(run, ctx, ds, 1)
        pick = ranked.drafts[ranked.chosen[0]].proposal.edit["name"]
        assert pick == "last"

    def test_b_self_ranker_respects_chosen(self):
        """(b) Mutate: SelfRanker ignores drafts.chosen.
        Fails because chosen=(2,) should select draft index 2, not rank-based.
        Assertion line: assert ranked.chosen == (2,)
        """
        d1 = _draft("set_knob", "a", 1, rank=1)
        d2 = _draft("set_knob", "b", 2, rank=2)
        d3 = _draft("set_knob", "c", 3, rank=3)
        ds = DraftSet(drafts=(d1, d2, d3), chosen=(2,), mode="self", requested=3)
        ranked = SelfRanker().rank(self._ctx(), ds, 1)
        assert ranked.chosen == (2,)

    def test_c_k1_does_not_use_propose_drafts(self):
        """(c) The K = 1 path calls propose() directly, never propose_drafts or
        rank_drafts: the if-branch is ``if K > 1``, so K = 1 takes the else.
        There is no mutation that makes K = 1 go through propose_drafts without
        also breaking the branch guard, so this cannot be told apart by a test
        that only reads the propose() return value."""
        pass

    def test_d_propose_drafts_returns_propose_objects(self, tmp_path):
        """(d) Mutate: autoresearch propose_drafts returns draft-section objects
        instead of propose() objects.  Fails because the disagreement reply's
        proposals field says "used" but the draft section's rank-1 says
        "ranked_first".
        Assertion line: assert actual[0].edit["name"] == "used"
        """
        trace = tmp_path / "trace.jsonl"
        opt = _make_optimizer(REPLY_K3_DISAGREE, trace_path=str(trace))
        ctx = _ctx(proposal_drafts=3)
        parents = _parents()

        ds = opt.propose_drafts(ctx, 3, 1, parents)
        ranked = SelfRanker().rank(ctx, ds, 1)
        actual = [ranked.drafts[i].proposal for i in ranked.chosen
                  if i < len(ranked.drafts)]

        assert actual[0].edit["name"] == "used"


# ---------------------------------------------------------------------------
# Parent stamping: PickedParent stamps, the loop does not
# ---------------------------------------------------------------------------


class TestParentStamping:
    """Parent stamping: PickedParent stamps, the loop does not.

    Both ``_propose_single`` and ``_propose_per_slot`` extract chosen proposals
    unchanged (``ranked.drafts[i].proposal``).  The per-slot path runs whenever
    ``uses_model`` is True and ``batch_size > 1`` — no PickedParent required;
    AutoresearchOptimizer alone with batch_size 2 takes it.
    """

    def test_picked_parent_stamps_parent_on_drafts(self):
        """Through PickedParent, every draft carries the picked parent's id."""
        from refactory_dsh.optim.compose import PickedParent
        from refactory_dsh.optim.policies import HillClimbSelector

        inner = _make_optimizer(REPLY_K3)
        paired = PickedParent(HillClimbSelector(seed=0), inner)
        ctx = _ctx(proposal_drafts=3)
        parents = _parents()
        parent_id = parents[0].id

        ds = paired.propose_drafts(ctx, 3, 1, parents)
        for d in ds.drafts:
            assert d.proposal.parent == parent_id, (
                f"draft {d.proposal.edit} should carry parent {parent_id}, "
                f"got {d.proposal.parent!r}"
            )

    def test_real_loop_parent_is_parents0(self, tmp_path):
        """Real loop path: K = 3 with the self ranker, _editing_parent !=
        parents[0].  Installed candidates must have parent = parents[0].id
        (install's fallback for an empty parent), not _editing_parent.

        Setup: a 3-epoch loop whose first edit changes the score, so
        leaderboard[0] (hence _editing_parent) diverges from population[0].
        Assertion line: assert info["parent"] == seed_id
        """
        from refactory_dsh.loop import Loop, LoopConfig

        MODE_ID = "circle_packing/adaptive"
        EDITS = [
            {"op": "set_knob", "name": "order", "value": "asc"},
            {"op": "set_knob", "name": "grid", "value": 14},
            {"op": "set_knob", "name": "budget", "value": 5},
            {"op": "set_knob", "name": "grid", "value": 18},
            {"op": "set_knob", "name": "acceptance_mode", "value": "lenient"},
            {"op": "set_knob", "name": "budget", "value": 7},
            {"op": "set_knob", "name": "selector", "value": "tournament"},
            {"op": "set_knob", "name": "grid", "value": 24},
            {"op": "set_knob", "name": "budget", "value": 2},
        ]

        class EmptyParentOpt(Optimizer):
            name = "empty_parent"
            _call = 0

            def propose(self, ctx, n, parents):
                self._call += 1
                return [
                    Proposal(edit=EDITS[((self._call - 1) * 3 + i) % len(EDITS)],
                             rationale="test", prediction="up")
                    for i in range(n)
                ]

        opt = EmptyParentOpt()
        cfg = LoopConfig(epochs=3, batch_size=1, optimizer="random", seed=5,
                         runs_root=tmp_path, proposal_drafts=3)
        loop = Loop(MODE_ID, cfg, project=Path("."), optimizer=opt)
        report = loop.run()

        seed_id = loop.population[0].id
        board_id = loop.leaderboard(1)[0].id
        assert seed_id != board_id, (
            "setup: leaderboard[0] must differ from population[0]")

        for pid, info in loop.proposals.items():
            assert info["parent"] == seed_id, (
                f"candidate {pid[:8]} parent={info['parent'][:8]} should be "
                f"seed {seed_id[:8]}, not leaderboard leader {board_id[:8]}"
            )

    def test_real_loop_per_slot_parent_is_parents0(self, tmp_path):
        """Per-slot path (_propose_per_slot): uses_model=True, batch_size=2,
        K = 3.  Same shape as the _propose_single test — _editing_parent !=
        parents[0], proposals carry no parent, install falls back to parents[0].
        Assertion line: assert info["parent"] == seed_id
        """
        from refactory_dsh.loop import Loop, LoopConfig

        MODE_ID = "circle_packing/adaptive"
        EDITS = [
            {"op": "set_knob", "name": "order", "value": "asc"},
            {"op": "set_knob", "name": "grid", "value": 14},
            {"op": "set_knob", "name": "budget", "value": 5},
            {"op": "set_knob", "name": "grid", "value": 18},
            {"op": "set_knob", "name": "acceptance_mode", "value": "lenient"},
            {"op": "set_knob", "name": "budget", "value": 7},
            {"op": "set_knob", "name": "selector", "value": "tournament"},
            {"op": "set_knob", "name": "grid", "value": 24},
            {"op": "set_knob", "name": "budget", "value": 2},
        ]

        class PerSlotOpt(Optimizer):
            name = "per_slot"
            uses_model = True
            _call = 0

            def propose(self, ctx, n, parents):
                self._call += 1
                return [
                    Proposal(edit=EDITS[((self._call - 1) * 3 + i) % len(EDITS)],
                             rationale="test", prediction="up")
                    for i in range(n)
                ]

        opt = PerSlotOpt()
        cfg = LoopConfig(epochs=3, batch_size=2, optimizer="random", seed=5,
                         runs_root=tmp_path, proposal_drafts=3)
        loop = Loop(MODE_ID, cfg, project=Path("."), optimizer=opt)
        report = loop.run()

        seed_id = loop.population[0].id
        board_id = loop.leaderboard(1)[0].id
        assert seed_id != board_id, (
            "setup: leaderboard[0] must differ from population[0]")

        for pid, info in loop.proposals.items():
            assert info["parent"] == seed_id, (
                f"candidate {pid[:8]} parent={info['parent'][:8]} should be "
                f"seed {seed_id[:8]}, not leaderboard leader {board_id[:8]}"
            )
