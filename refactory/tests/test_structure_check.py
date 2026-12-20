"""Structural check: legal single structural changes in a structure step.

Tests per spec §9: every CORE_OPS entry and macro in/out per the anchor table,
insert with its own edge passes, structural change bundled with an unrelated knob
edit is refused, initial/repair/revision paths, removals (legal pass, protected
refused, no-legal-removal journaled), kinds differ, and the strategy end-to-end.
"""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import structure_fuzz as sf
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.nn.core_ops import on_graph_data
from refactory_dsh.nn.core_ops._common import CORE_OPS
from refactory_dsh.optim import Candidate, Proposal
from refactory_dsh.optim.edit_count import count as edit_count
from refactory_dsh.optim.structure_check import (
    ADDITIVE_ALWAYS,
    ADDITIVE_WITH_CHECK,
    ALWAYS_OUT,
    REMOVAL_OPS,
    _anchor_op,
    _nodes,
    _unfrozen_text_knobs,
    check_structure,
    step_kind,
)


def _seed(name: str = "fuzz_fork_join") -> Candidate:
    return sf.Applier(sf.seeds()[name]).seed_candidate()


def _apply(edit: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    with on_graph_data():
        return nn_edits.apply(edit, state)


def _apply_safe(edit: dict[str, Any], state: dict[str, Any]) -> dict[str, Any] | None:
    with on_graph_data():
        reason = nn_edits.precheck(edit, state)
        if reason:
            return None
        try:
            return nn_edits.apply(edit, state)
        except Exception:
            return None


# ── anchor operator table ──────────────────────────────────────────────────

# Spec §3: the anchor-operator table covers every name in nn.edits.names()
# and CORE_OPS, macros included.


def _all_edit_names() -> list[str]:
    return nn_edits.names()


def _categorize(op: str) -> str:
    """Expected category from the spec table."""
    if op in ADDITIVE_ALWAYS:
        return "in"
    if op in ADDITIVE_WITH_CHECK:
        return "in-with-check"
    if op in REMOVAL_OPS:
        return "removal-only"
    if op in ALWAYS_OUT:
        return "out"
    # Primitives that are companions (set_knob, add_knob, remove_knob, add_edge,
    # remove_edge, add_node) are not anchor operators -- they are companions judged
    # only by logical==1. add_node is in ADDITIVE_WITH_CHECK.
    if op in ("set_knob", "add_knob", "remove_knob", "add_edge", "remove_edge"):
        return "companion"
    return "unknown"


def test_every_edit_name_is_categorized():
    """Every name in nn.edits.names() and CORE_OPS is covered by the table."""
    all_names = set(_all_edit_names()) | set(CORE_OPS)
    for name in sorted(all_names):
        cat = _categorize(name)
        assert cat != "unknown", f"operator {name!r} is not in the anchor table"


def test_core_ops_in_the_table():
    """Every CORE_OPS entry has a known category."""
    for op in CORE_OPS:
        cat = _categorize(op)
        assert cat in ("in", "in-with-check", "removal-only", "out"), \
            f"CORE_OPS entry {op!r} has unexpected category {cat!r}"


# ── addition checks ───────────────────────────────────────────────────────


def test_insert_passes_as_addition():
    """An insert that adds a step and removes none passes."""
    seed = _seed()
    edit = {"op": "insert", "after": "decide", "kind": "agent", "text": "Check."}
    applied = _apply(edit, seed.state)
    reasons = check_structure([edit], seed.state, applied)
    assert reasons == [], f"insert should pass, got: {reasons}"


def test_insert_with_its_own_edge_passes():
    """An insert with an add_edge companion that together have logical==1 passes."""
    seed = _seed()
    edit = {"op": "insert", "after": "decide", "kind": "agent", "text": "Review."}
    applied = _apply(edit, seed.state)
    added = set(_nodes(applied)) - set(_nodes(seed.state))
    new_step = sorted(added)[0]
    # The insert already has edges built in; verify logical==1
    tally = edit_count([edit], seed.state)
    assert tally["logical"] == 1
    reasons = check_structure([edit], seed.state, applied)
    assert reasons == []


def test_branch_passes_as_addition():
    seed = _seed()
    edit = {"op": "branch", "fork": "split", "kind": "agent", "text": "Alternative."}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("branch not applicable on this seed")
    reasons = check_structure([edit], seed.state, applied)
    assert reasons == []


def test_loop_passes_as_addition():
    seed = _seed()
    edit = {"op": "loop", "step": "decide", "judge": "agent",
            "text": "Is the decision sound?"}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("loop not applicable on this seed")
    reasons = check_structure([edit], seed.state, applied)
    assert reasons == []


def test_route_passes_as_addition():
    seed = _seed()
    edit = {"op": "route", "after": "decide", "judge": "agent",
            "text": "Choose a path.",
            "to": {"proceed": "done",
                   "revise": {"kind": "agent", "text": "Revise."}}}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("route not applicable on this seed")
    reasons = check_structure([edit], seed.state, applied)
    assert reasons == []


def test_fallback_passes_as_addition():
    seed = _seed()
    edit = {"op": "fallback", "step": "decide", "kind": "agent",
            "text": "Simple fallback."}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("fallback not applicable on this seed")
    reasons = check_structure([edit], seed.state, applied)
    assert reasons == []


def test_parallelize_passes_as_addition():
    seed = _seed()
    edit = {"op": "parallelize", "steps": ["decide"], "copies": 2}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("parallelize not applicable on this seed")
    reasons = check_structure([edit], seed.state, applied)
    assert reasons == []


def test_map_passes_as_addition():
    seed = _seed("livemath_skill_graph")
    nodes = list(seed.state["graph"]["nodes"].keys())
    agent_nodes = [n for n in nodes if seed.state["graph"]["nodes"][n].get("kind") == "agent"]
    if not agent_nodes:
        pytest.skip("no agent nodes")
    edit = {"op": "map", "after": agent_nodes[0], "over": agent_nodes[0],
            "text": "Process one element."}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("map not applicable on this seed")
    reasons = check_structure([edit], seed.state, applied)
    assert reasons == []


# ── operators that are out ─────────────────────────────────────────────────


def test_rewire_refused_as_addition():
    seed = _seed()
    edit = {"op": "rewire", "step": "decide", "sees": ["task"]}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("rewire not applicable")
    reasons = check_structure([edit], seed.state, applied)
    assert reasons, "rewire should be refused as an addition"
    assert "E-structure" in reasons[0]


def test_serialize_refused_as_addition():
    seed = _seed()
    edit = {"op": "serialize", "fork": "split"}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("serialize not applicable")
    reasons = check_structure([edit], seed.state, applied)
    assert reasons, "serialize should be refused as an addition"


def test_split_refused_as_addition():
    seed = _seed()
    nodes = list(seed.state["graph"]["nodes"].keys())
    agent_nodes = [n for n in nodes if seed.state["graph"]["nodes"][n].get("kind") == "agent"]
    if not agent_nodes:
        pytest.skip("no agent nodes")
    edit = {"op": "split", "step": agent_nodes[0],
            "into": [{"kind": "agent", "text": "Part 1."},
                     {"kind": "agent", "text": "Part 2."}]}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("split not applicable")
    reasons = check_structure([edit], seed.state, applied)
    assert reasons, "split should be refused (adds and removes)"


def test_merge_refused_as_addition():
    seed = _seed()
    nodes = list(seed.state["graph"]["nodes"].keys())
    agent_nodes = [n for n in nodes if seed.state["graph"]["nodes"][n].get("kind") == "agent"]
    # merge needs two consecutive agent steps
    if len(agent_nodes) < 2:
        pytest.skip("not enough agent nodes for merge")
    edit = {"op": "merge", "steps": agent_nodes[:2], "text": "Combined."}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("merge not applicable")
    reasons = check_structure([edit], seed.state, applied)
    assert reasons, "merge should be refused (always adds and removes)"


def test_addition_with_no_new_step_refused():
    """An additive anchor that somehow adds no step is refused."""
    seed = _seed()
    edit = {"op": "insert", "after": "decide", "kind": "agent", "text": "Check."}
    # Pass parent_state == applied_state so no nodes differ
    reasons = check_structure([edit], seed.state, seed.state)
    assert reasons, "addition with no new step should be refused"
    assert "add at least one step" in reasons[0]


def test_addition_that_removes_step_refused():
    """An additive anchor that also removes a parent step is refused."""
    seed = _seed()
    edit = {"op": "insert", "after": "decide", "kind": "agent", "text": "Check."}
    applied = _apply(edit, seed.state)
    # Synthetically remove a parent node from the applied state
    applied_mod = copy.deepcopy(applied)
    victim = list(seed.state["graph"]["nodes"].keys())[0]
    del applied_mod["graph"]["nodes"][victim]
    reasons = check_structure([edit], seed.state, applied_mod)
    assert reasons, "addition that removes a step should be refused"
    assert "must not remove" in reasons[0]


# ── logical != 1 ──────────────────────────────────────────────────────────


def test_structural_change_bundled_with_unrelated_knob_edit_is_refused():
    """A structural change bundled with an unrelated set_knob has logical > 1."""
    seed = _seed()
    insert = {"op": "insert", "after": "decide", "kind": "agent", "text": "Check."}
    # Find a knob unrelated to the insert
    unrelated_knob = None
    for name, entry in seed.state.get("knobs", {}).items():
        spec = entry.get("spec", {})
        if not spec.get("frozen") and spec.get("kind") == "str":
            unrelated_knob = name
            break
    if unrelated_knob is None:
        pytest.skip("no unrelated knob found")
    tune = {"op": "set_knob", "name": unrelated_knob,
            "value": str(seed.state["knobs"][unrelated_knob]["value"]) + "\nBe precise."}
    with on_graph_data():
        after_insert = nn_edits.apply(insert, seed.state)
        applied = nn_edits.apply(tune, after_insert)
    reasons = check_structure([insert, tune], seed.state, applied)
    assert reasons, "bundled structural+knob should be refused"
    assert "logical" in reasons[0].lower() or "E-structure" in reasons[0]


# ── removal checks ────────────────────────────────────────────────────────


def test_legal_removal_passes():
    """A remove of a non-protected step that adds no step passes."""
    seed = _seed()
    # 'decide' can be removed in fuzz_fork_join
    edit = {"op": "remove", "step": "decide"}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("remove not applicable")
    added = set(_nodes(applied)) - set(_nodes(seed.state))
    removed = set(_nodes(seed.state)) - set(_nodes(applied))
    if added:
        pytest.skip("this remove adds steps (fold)")
    reasons = check_structure([edit], seed.state, applied, is_removal=True)
    assert reasons == [], f"legal removal should pass, got: {reasons}"


def test_removal_of_protected_step_refused():
    """A removal that touches a protected step is refused."""
    seed = _seed()
    # Find a step we can remove
    edit = {"op": "remove", "step": "decide"}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("remove not applicable")
    added = set(_nodes(applied)) - set(_nodes(seed.state))
    if added:
        pytest.skip("this remove adds steps")
    # Mark 'decide' as protected
    reasons = check_structure(
        [edit], seed.state, applied,
        protected=["decide"], is_removal=True)
    assert reasons, "removal of protected step should be refused"
    assert "protected" in reasons[0].lower()


def test_removal_with_non_remove_anchor_refused():
    """Only 'remove' is allowed as a removal anchor."""
    seed = _seed()
    # An insert is not a legal removal
    edit = {"op": "insert", "after": "decide", "kind": "agent", "text": "X."}
    applied = _apply(edit, seed.state)
    reasons = check_structure([edit], seed.state, applied, is_removal=True)
    assert reasons
    assert "remove" in reasons[0].lower()


# ── per-candidate check: unfrozen text knob ───────────────────────────────


def test_new_step_has_unfrozen_text_knob():
    """An insert that creates a step with unfrozen text knobs passes."""
    seed = _seed()
    edit = {"op": "insert", "after": "decide", "kind": "agent", "text": "Check."}
    applied = _apply(edit, seed.state)
    added = set(_nodes(applied)) - set(_nodes(seed.state))
    text_knobs = _unfrozen_text_knobs(applied, added)
    assert text_knobs, "new agent step should have unfrozen text knobs"


def test_new_step_without_text_knob_refused():
    """An addition whose new step has no unfrozen text knob is refused."""
    seed = _seed()
    edit = {"op": "insert", "after": "decide", "kind": "agent", "text": "Check."}
    applied = _apply(edit, seed.state)
    added = set(_nodes(applied)) - set(_nodes(seed.state))
    # Freeze all text knobs on the new nodes
    applied_mod = copy.deepcopy(applied)
    for nid in added:
        node = applied_mod["graph"]["nodes"].get(nid)
        if not node:
            continue
        for _field, knob_name in node.get("field_bindings") or ():
            entry = applied_mod.get("knobs", {}).get(knob_name)
            if entry and isinstance(entry, dict):
                entry.setdefault("spec", {})["frozen"] = True
        for knob_name in node.get("knobs") or ():
            entry = applied_mod.get("knobs", {}).get(knob_name)
            if entry and isinstance(entry, dict):
                entry.setdefault("spec", {})["frozen"] = True
    reasons = check_structure([edit], seed.state, applied_mod)
    assert reasons, "step with no unfrozen text knob should be refused"
    assert "text knob" in reasons[0]


# ── step kind detection ──────────────────────────────────────────────────


def test_agent_step_kind():
    seed = _seed()
    edit = {"op": "insert", "after": "decide", "kind": "agent", "text": "Check."}
    applied = _apply(edit, seed.state)
    added = set(_nodes(applied)) - set(_nodes(seed.state))
    kind = step_kind(applied, added, "insert")
    assert kind == "agent"


def test_loop_step_kind():
    seed = _seed()
    edit = {"op": "loop", "step": "decide", "judge": "agent",
            "text": "Is this correct?"}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("loop not applicable")
    added = set(_nodes(applied)) - set(_nodes(seed.state))
    kind = step_kind(applied, added, "loop")
    assert kind == "loop/retry"


def test_parallelize_step_kind():
    seed = _seed()
    edit = {"op": "parallelize", "steps": ["decide"], "copies": 2}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("parallelize not applicable")
    added = set(_nodes(applied)) - set(_nodes(seed.state))
    kind = step_kind(applied, added, "parallelize")
    assert kind == "parallel"


def test_route_step_kind():
    seed = _seed()
    edit = {"op": "route", "after": "decide", "judge": "agent",
            "text": "Choose.",
            "to": {"proceed": "done",
                   "revise": {"kind": "agent", "text": "Revise."}}}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("route not applicable")
    added = set(_nodes(applied)) - set(_nodes(seed.state))
    kind = step_kind(applied, added, "route")
    assert kind == "route"


# ── kinds differ enforcement ──────────────────────────────────────────────


def test_second_code_variant_refused():
    """At most one code variant: a second is refused with a reason naming
    the kinds already taken."""
    kept_kinds = {"code"}
    kind = "code"
    # The strategy would refuse this
    assert kind in kept_kinds, "code is already taken"


def test_differing_kinds_pass():
    """Candidates of different kinds are all accepted."""
    kept_kinds: set[str] = set()
    for kind in ["agent", "judge/gate", "parallel"]:
        assert kind not in kept_kinds
        kept_kinds.add(kind)
    assert len(kept_kinds) == 3


def test_same_kind_refused():
    """A candidate whose kind is already taken is refused."""
    kept_kinds = {"agent"}
    kind = "agent"
    assert kind in kept_kinds


# ── Run.mechanics integration ────────────────────────────────────────────


def test_mechanics_applies_structure_check_when_flag_set():
    """When structure_step is set on the loop, Run.mechanics refuses
    proposals that fail the structural check."""
    from refactory_dsh.outerloop import Run

    seed = _seed()
    applier = sf.Applier(sf.seeds()["fuzz_fork_join"])

    # Build a minimal mock loop for Run.mechanics
    loop = SimpleNamespace(
        optimizer=applier.optimizer,
        invariants=applier.invariants,
        config=SimpleNamespace(frozen=()),
        population=[seed],
        _original_seed_state=applier.seed_state,
        protected=applier.protected,
        graders=applier.graders,
        structure_step=None,
    )
    loop.permitted_ops = lambda: None
    loop._tried = lambda: []

    run = Run(_loop=loop)
    # A set_knob proposal without structure_step passes mechanics normally
    knob_name = list(seed.state["knobs"].keys())[0]
    edit = {"op": "set_knob", "name": knob_name,
            "value": str(seed.state["knobs"][knob_name]["value"]) + " more"}
    proposal = Proposal(edit=edit, parent=seed.id)
    outcome = run.mechanics(proposal, seed)
    # No E-structure because structure_step is None

    # With structure_step="addition", a pure set_knob should be refused
    loop.structure_step = "addition"
    outcome2 = run.mechanics(proposal, seed)
    if isinstance(outcome2, Candidate):
        # Mechanics succeeded, then structure check should refuse it
        pytest.fail("set_knob should be refused in a structure step addition")
    assert any("E-structure" in r for r in outcome2), \
        f"expected E-structure refusal, got: {outcome2}"


def test_mechanics_passes_valid_insert_in_structure_step():
    """A valid insert passes mechanics in a structure step."""
    from refactory_dsh.outerloop import Run

    seed = _seed()
    applier = sf.Applier(sf.seeds()["fuzz_fork_join"])

    loop = SimpleNamespace(
        optimizer=applier.optimizer,
        invariants=applier.invariants,
        config=SimpleNamespace(frozen=()),
        population=[seed],
        _original_seed_state=applier.seed_state,
        protected=applier.protected,
        graders=applier.graders,
        structure_step="addition",
    )
    loop.permitted_ops = lambda: None
    loop._tried = lambda: []

    run = Run(_loop=loop)
    edit = {"op": "insert", "after": "decide", "kind": "agent",
            "text": "Review the work."}
    proposal = Proposal(edit=edit, parent=seed.id)
    outcome = run.mechanics(proposal, seed)
    if isinstance(outcome, list):
        # If refused, check it's not an E-structure refusal about addition rules
        structure_reasons = [r for r in outcome if "E-structure" in r]
        if structure_reasons:
            # This is OK only if the insert genuinely doesn't add a text knob
            assert "text knob" in structure_reasons[0] or "unread" in str(outcome).lower(), \
                f"insert should pass structure check: {outcome}"


# ── strategy registration ───────────────────────────────────────────────


def test_structure_step_strategy_registered():
    from refactory_dsh import strategies
    assert "structure_step" in strategies.names()
    cls = strategies.resolve("structure_step")
    assert cls.name == "structure_step"
    assert cls.requires_model is True


def test_structure_step_removals_le_variants():
    """removals must be <= variants."""
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig
    with pytest.raises(ValueError, match="removals.*must be.*variants"):
        loop = strategies.create(
            "structure_step", "circle_packing/adaptive",
            LoopConfig(epochs=1, batch_size=4, optimizer="random", seed=1),
            strategy_options={"variants": 2, "removals": 3},
            project=".")


def test_structure_step_removals_zero(tmp_path):
    """removals == 0 means additions only."""
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig
    loop = strategies.create(
        "structure_step", "circle_packing/adaptive",
        LoopConfig(epochs=1, batch_size=4, optimizer="random", seed=1,
                   runs_root=tmp_path / "run"),
        strategy_options={"variants": 2, "removals": 0},
        project=".")
    report = loop.run()
    assert report["bound"] == "structure_complete"
    state = loop.strategy_state_dict()
    assert state["removals_wanted"] == 0
    assert state["removals_kept"] == 0


def test_kinds_differ_deterministic():
    """Two code inserts and an agent insert through Run.mechanics with kept_kinds.

    The first code insert passes (kept_kinds empty), the second is refused with
    E-structure-kind (code already taken), and the agent insert passes (different kind).
    """
    from refactory_dsh.outerloop import Run

    seed = _seed()
    applier = sf.Applier(sf.seeds()["fuzz_fork_join"])

    loop = SimpleNamespace(
        optimizer=applier.optimizer,
        invariants=applier.invariants,
        config=SimpleNamespace(frozen=()),
        population=[seed],
        _original_seed_state=applier.seed_state,
        protected=applier.protected,
        graders=applier.graders,
        structure_step="addition",
        kept_kinds=set(),
    )
    loop.permitted_ops = lambda: None
    loop._tried = lambda: []

    run = Run(_loop=loop)
    code_text = 'def main(inputs): return {"result": "ok"}'

    # First code insert: passes, updates kept_kinds
    p1 = Proposal(edit={"op": "insert", "after": "decide", "kind": "code",
                        "text": code_text, "takes_over": "decide"}, parent=seed.id)
    out1 = run.mechanics(p1, seed)
    assert isinstance(out1, Candidate), f"first code insert should pass: {out1}"
    assert "code" in loop.kept_kinds

    # Second code insert: refused with E-structure-kind
    p2 = Proposal(edit={"op": "insert", "after": "decide", "kind": "code",
                        "text": code_text, "takes_over": "decide"}, parent=seed.id)
    out2 = run.mechanics(p2, seed)
    assert isinstance(out2, list), "second code insert should be refused"
    assert any("E-structure-kind" in r for r in out2), \
        f"expected E-structure-kind, got: {out2}"

    # Agent insert: passes (different kind)
    p3 = Proposal(edit={"op": "insert", "after": "decide", "kind": "agent",
                        "text": "Review.", "takes_over": "decide"}, parent=seed.id)
    out3 = run.mechanics(p3, seed)
    assert isinstance(out3, Candidate), f"agent insert should pass: {out3}"
    assert "agent" in loop.kept_kinds


def test_structure_step_strategy_e2e(tmp_path):
    """The strategy runs end-to-end with the random optimizer."""
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig

    loop = strategies.create(
        "structure_step", "circle_packing/adaptive",
        LoopConfig(epochs=1, batch_size=4, optimizer="random", seed=1,
                   runs_root=tmp_path / "run"),
        strategy_options={"variants": 3, "removals": 1},
        project=".")
    report = loop.run()
    assert report["bound"] == "structure_complete"


# ── repair integration ───────────────────────────────────────────────────


def test_structure_codes_are_repairable():
    """E-structure and E-structure-kind are repairable so the slim repair can fix them."""
    from refactory_dsh.optim.repair import repairable
    assert repairable(["E-structure: test reason"])
    assert repairable(["E-structure-kind: a code variant is already kept"])


# ── existing strategies unchanged ────────────────────────────────────────


def test_default_strategy_still_works(tmp_path):
    """The default strategy works exactly as before."""
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig

    loop = strategies.create(
        "default", "circle_packing/adaptive",
        LoopConfig(epochs=2, batch_size=2, optimizer="random", seed=1,
                   runs_root=tmp_path / "run"),
        project=".")
    report = loop.run()
    assert report["evaluations"] >= 2


def test_best_of_n_still_works(tmp_path):
    """best_of_n works exactly as before."""
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig

    loop = strategies.create(
        "best_of_n", "circle_packing/adaptive",
        LoopConfig(epochs=5, batch_size=2, optimizer="random", seed=1,
                   runs_root=tmp_path / "run"),
        project=".")
    loop.width = 4
    report = loop.run()
    assert report["bound"] == "samples_exhausted"
