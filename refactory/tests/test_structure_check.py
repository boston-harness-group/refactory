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
    seed = _seed("fuzz_data_pass")
    nodes = seed.state["graph"]["nodes"]
    agent_nodes = [n for n in nodes if nodes[n].get("kind") == "agent"]
    assert agent_nodes, "fuzz_data_pass should have an agent node"
    edit = {"op": "fallback", "step": agent_nodes[0], "kind": "agent",
            "text": "Simple fallback."}
    applied = _apply_safe(edit, seed.state)
    assert applied is not None, "fallback should apply on fuzz_data_pass"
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


def test_merge_in_always_out():
    """Merge is in ALWAYS_OUT so it would be refused as an addition anchor."""
    from refactory_dsh.optim.structure_check import ALWAYS_OUT
    assert "merge" in ALWAYS_OUT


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


def test_second_code_variant_refused_by_check_structure():
    """check_structure refuses a second code variant with E-structure-kind."""
    seed = _seed()
    code_text = 'def main(inputs): return {"result": "ok"}'
    edit = {"op": "insert", "after": "decide", "kind": "code",
            "text": code_text, "takes_over": "decide"}
    applied = _apply(edit, seed.state)
    reasons = check_structure([edit], seed.state, applied,
                              kept_kinds=frozenset({"code"}))
    assert reasons, "second code variant should be refused"
    assert "E-structure-kind" in reasons[0]


def test_differing_kinds_pass_check_structure():
    """Candidates of different kinds pass check_structure sequentially."""
    seed = _seed()
    kept: set[str] = set()
    for kind_name in ("agent", "code"):
        if kind_name == "agent":
            edit = {"op": "insert", "after": "decide", "kind": "agent",
                    "text": "Check.", "takes_over": "decide"}
        else:
            edit = {"op": "insert", "after": "decide", "kind": "code",
                    "text": 'def main(inp): return {"r": 1}',
                    "takes_over": "decide"}
        applied = _apply(edit, seed.state)
        reasons = check_structure([edit], seed.state, applied,
                                  kept_kinds=frozenset(kept))
        assert reasons == [], f"{kind_name} should pass: {reasons}"
        added = set(_nodes(applied)) - set(_nodes(seed.state))
        kept.add(step_kind(applied, added, _anchor_op([edit], edit_count([edit], seed.state))))


def test_same_kind_refused_by_check_structure():
    """check_structure refuses a duplicate kind."""
    seed = _seed()
    edit = {"op": "insert", "after": "decide", "kind": "agent",
            "text": "Check.", "takes_over": "decide"}
    applied = _apply(edit, seed.state)
    reasons = check_structure([edit], seed.state, applied,
                              kept_kinds=frozenset({"agent"}))
    assert reasons, "duplicate agent should be refused"
    assert "E-structure-kind" in reasons[0]


# ── Run.mechanics integration ────────────────────────────────────────────


def test_mechanics_applies_structure_check_when_flag_set():
    """When structure_step is set on the loop, Run.mechanics refuses
    proposals that fail the structural check."""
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
        structure_step=None,
    )
    loop.permitted_ops = lambda: None
    loop._tried = lambda: []

    run = Run(_loop=loop)
    knob_name = list(seed.state["knobs"].keys())[0]
    edit = {"op": "set_knob", "name": knob_name,
            "value": str(seed.state["knobs"][knob_name]["value"]) + " more"}
    proposal = Proposal(edit=edit, parent=seed.id)
    run.mechanics(proposal, seed)

    loop.structure_step = "addition"
    outcome2 = run.mechanics(proposal, seed)
    if isinstance(outcome2, Candidate):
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
        kept_kinds=frozenset(),
    )
    loop.permitted_ops = lambda: None
    loop._tried = lambda: []

    run = Run(_loop=loop)
    edit = {"op": "insert", "after": "decide", "kind": "agent",
            "text": "Review the work.", "takes_over": "decide"}
    proposal = Proposal(edit=edit, parent=seed.id)
    outcome = run.mechanics(proposal, seed)
    assert isinstance(outcome, Candidate), f"valid insert should pass: {outcome}"


def test_mechanics_kinds_differ_refuses_duplicate():
    """Mechanics refuses a second candidate of the same kind via check_structure."""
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
        kept_kinds=frozenset({"agent"}),
    )
    loop.permitted_ops = lambda: None
    loop._tried = lambda: []

    run = Run(_loop=loop)
    edit = {"op": "insert", "after": "decide", "kind": "agent",
            "text": "Review.", "takes_over": "decide"}
    proposal = Proposal(edit=edit, parent=seed.id)
    outcome = run.mechanics(proposal, seed)
    assert isinstance(outcome, list), "duplicate agent should be refused"
    assert any("E-structure-kind" in r for r in outcome)


def test_mechanics_removal_passes_with_is_removal():
    """A valid removal passes mechanics when structure_step='removal'."""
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
        structure_step="removal",
        kept_kinds=None,
    )
    loop.permitted_ops = lambda: None
    loop._tried = lambda: []

    run = Run(_loop=loop)
    edit = {"op": "remove", "step": "decide"}
    applied = _apply_safe(edit, seed.state)
    if applied is None:
        pytest.skip("remove not applicable")
    added = set(_nodes(applied)) - set(_nodes(seed.state))
    if added:
        pytest.skip("this remove adds steps")
    proposal = Proposal(edit=edit, parent=seed.id)
    outcome = run.mechanics(proposal, seed)
    assert isinstance(outcome, Candidate), f"valid removal should pass: {outcome}"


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
        strategies.create(
            "structure_step", "circle_packing/adaptive",
            LoopConfig(epochs=1, batch_size=4, optimizer="random", seed=1),
            strategy_options={"variants": 2, "removals": 3},
            project=".")


# ── real Loop tests with scripted proposer ──────────────────────────────

# Uses the combo_mode infrastructure from test_search_combo: the combo mode
# has prep(op) → solve(agent) → finish(op), and the scripted model proposes
# structural inserts that the strategy's mechanics check and keep pipeline
# validates.

def _patched_combo():
    from combo_mode import Combo
    from test_loop import _patch_mode
    return _patch_mode(Combo)


def _combo_loop(tmp_path, *, variants=2, removals=0, model=None, seed=1,
                run=True, **options):
    """Create and optionally run a structure_step Loop with the combo mode."""
    from combo_mode import Combo
    from test_loop import _patch_mode
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig

    with _patch_mode(Combo):
        config = LoopConfig(
            epochs=1, batch_size=4, optimizer="autoresearch", seed=seed,
            runs_root=tmp_path / "run", holdout=0.0, max_evaluations=20,
            strategy="structure_step",
        )
        loop = strategies.create(
            "structure_step", "fake/combo", config,
            strategy_options={"variants": variants, "removals": removals, **options},
            project=".", model=model,
        )
        if run:
            loop.run()
    return loop


import json
import re


class StructureModel:
    """A scripted model for structure_step tests that proposes known structural edits."""

    def __init__(self, edits_sequence=None):
        self.edits_sequence = list(edits_sequence or [])
        self._call = 0
        self.requests: list[str] = []

    def for_node(self, node_id, role=None):
        view = object.__new__(StructureModel)
        view.__dict__ = self.__dict__.copy()
        view.node = node_id
        view._root = getattr(self, "_root", self)
        return view

    def with_tool_policy(self, policy):
        return self

    def with_wall(self, wall):
        return self

    def with_budget(self, budget):
        return self

    def context(self):
        return {}

    def route(self):
        return {"worker_backend": "dsh"}

    def complete(self, prompt, *, system="", **_):
        root = getattr(self, "_root", self)
        if prompt.startswith("# Update request"):
            root.requests.append(prompt)
            idx = root._call
            root._call += 1
            if idx < len(root.edits_sequence):
                proposals = root.edits_sequence[idx]
            else:
                proposals = []
            return json.dumps({"diagnosis": "scripted", "proposals": proposals})
        if prompt.startswith("# Reading trajectories"):
            return json.dumps({"failure_patterns": [], "success_patterns": []})
        item = re.search(r"Item ([a-z])(\d+)", prompt)
        if item:
            return f"OK:{item.group(1)}{item.group(2)}"
        return "NO"


# Each added step rewrites ``answer.txt``, which the step after ``solve`` reads: a step
# whose output nothing reads is refused at edit time.
AGENT_INSERT = {"edit": {"op": "insert_after", "target": "solve",
                "node": {"id": "extra_check", "kind": "agent",
                         "writes": ["answer.txt"],
                         "reads": ["answer.txt"],
                         "prompt_template": "Check {{question}}",
                         "system_prompt_template": "You verify.",
                         "tool_policy": "none"}},
                "rationale": "add agent step"}
CODE_INSERT = {"edit": {"op": "insert_after", "target": "solve",
               "node": {"id": "digest", "kind": "op",
                        "call": "refactory_dsh.snippet:run",
                        "reads": ["answer.txt"], "writes": ["answer.txt"],
                        "code": ("def main(inp):\n    return {'files': {'answer.txt': "
                                 "inp['files'].get('answer.txt', '').strip()}}\n")}},
               "rationale": "add code step"}
REMOVAL = {"edit": {"op": "remove", "step": "finish"},
           "rationale": "simplify"}


A2_INSERT = copy.deepcopy(AGENT_INSERT)
A2_INSERT["edit"]["node"]["id"] = "second_check"


def _smoked_ids(loop) -> set[str]:
    return {e["id"] for e in _journal(loop) if e.get("event") == "smoke"}


def _journal(loop) -> list[dict]:
    return [json.loads(line) for line in (loop.root / "journal.jsonl").read_text().splitlines()]


def test_structure_step_keeps_one_candidate_per_kind_and_a_removal(tmp_path):
    """Two agent inserts in the first answer: one slot takes only the first; the second
    agent insert is refused as a repeated kind; a code step and a removal are kept.
    Every kept candidate is in the population, smoked, and journaled with its kind."""
    model = StructureModel([[AGENT_INSERT, A2_INSERT], [A2_INSERT], [CODE_INSERT], [REMOVAL]])
    loop = _combo_loop(tmp_path, variants=3, removals=1, model=model, neutral_rules=False)
    state = loop.strategy_state_dict()
    kinds = sorted(k["kind"] for k in state["kept"])
    assert kinds == ["agent", "code", "removal"], state
    assert (state["additions_kept"], state["removals_kept"]) == (2, 1)
    kept = {k["candidate"] for k in state["kept"]}
    assert kept <= {c.id for c in loop.population}
    assert kept <= _smoked_ids(loop)
    assert any(r.reasons[0].startswith("E-structure-kind: a agent variant")
               for r in loop.rejections)
    assert not state["no_legal_removal"]
    assert loop.population[0].state != next(
        c for c in loop.population if c.id in kept).state


# ── the neutral rules: one change per operator and place, stated as facts ──

#: An agent step again, by another operator.
BEFORE_INSERT = {"edit": {"op": "insert", "after": "solve", "id": "other_check",
                          "takes_over": "solve"}, "rationale": "another agent step"}
#: The old rule's words: none of them is in a request under the neutral rules.
OLD_WORDS = ("Kinds already taken", "different kind", "At most one code step",
             "one new step, with the edges")


def test_a_change_is_refused_only_for_the_operator_place_and_kind_of_one_kept():
    """`check_structure` with the changes kept. `insert` with `after`, `insert_after`
    and an `insert` with `before` that land on one edge are one operator at one place.
    There, a step of the kind already kept is refused, whatever its id or text; a step
    of another kind passes; so does the same kind at another place."""
    from refactory_dsh.optim.structure_check import change_place

    seed = _seed()  # ... right_a -> right_b -> merge ...
    def insert(kind: str, **where: str) -> dict:
        return {"op": "insert", "kind": kind, "id": f"new_{kind}",
                "text": "Check." if kind == "agent" else 'def main(inp): return {"r": 1}',
                **where}

    def place(edit: dict) -> dict:
        return change_place([edit], seed.state, _apply(edit, seed.state))

    after = place(insert("agent", after="right_a"))
    assert (after["op"], after["at"], after["kind"]) == (
        "insert", [["right_a"], ["right_b"]], ["agent"])
    assert after["said"] == "`insert` (after `right_a` and before `right_b`, adding agent)"
    before = place(insert("agent", before="right_b"))
    assert (before["op"], before["at"], before["kind"]) == (after["op"], after["at"], after["kind"])
    by_other_operator = {"op": "insert_after", "target": "right_a",
                         "node": {"id": "n2", "kind": "agent", "prompt_template": "Check."}}
    assert place(by_other_operator)["at"] == after["at"]
    assert place(by_other_operator)["op"] == "insert"
    kept = [{**after, "candidate": "c1"}]

    def refused(edit: dict) -> list[str]:
        return check_structure([edit], seed.state, _apply(edit, seed.state), kept_places=kept)

    (reason,) = refused({**insert("agent", before="right_b"), "id": "other", "text": "Other."})
    assert reason == (
        "E-structure-place: this round already keeps a change by `insert` (after "
        "`right_a` and before `right_b`, adding agent): candidate `c1`. A change by the same "
        "operator at the same place that adds the same kind of step as one already kept "
        "is refused")
    assert refused(by_other_operator)[0].startswith("E-structure-place")
    assert refused(insert("code", after="right_a")) == [], "another kind at the same place"
    assert refused(insert("agent", after="setup")) == [], "the same kind at another place"


def test_the_place_is_where_the_step_lands_whatever_field_named_it():
    """`add_node` names its place in ``position``: one that lands on the edge an insert
    landed on is at that insert's place, and one that lands elsewhere is not, so it is
    not refused as a repeat. A loop on a step is at one place whatever it ``sees``."""
    from refactory_dsh.optim.structure_check import change_place

    seed = _seed()

    def place(edit: dict) -> dict:
        return change_place([edit], seed.state, _apply(edit, seed.state))

    def node(name: str) -> dict:
        return {"id": name, "kind": "agent", "prompt_template": "Check."}

    insert = place({"op": "insert", "kind": "agent", "id": "n1", "text": "Check.",
                    "after": "right_a"})
    here = place({"op": "add_node", "node": node("n2"), "position": {"after": "right_a"}})
    there = place({"op": "add_node", "node": node("n3"), "position": {"after": "setup"}})
    assert here["at"] == insert["at"] == [["right_a"], ["right_b"]]
    assert there["at"] != here["at"] and there["at"][0] == ["setup"]
    assert (here["op"], there["op"]) == ("add_node", "add_node")
    kept = [{**here, "candidate": "c1"}]
    edit = {"op": "add_node", "node": node("n4"), "position": {"after": "setup"}}
    assert check_structure([edit], seed.state, _apply(edit, seed.state), kept_places=kept) == []
    edit = {"op": "add_node", "node": node("n5"), "position": {"after": "right_a"}}
    assert check_structure([edit], seed.state, _apply(edit, seed.state),
                           kept_places=kept)[0].startswith("E-structure-place")

    loop = {"op": "loop", "step": "decide", "judge": "agent", "text": "Is it sound?"}
    seeing = {**loop, "text": "Is it sound, given the task?", "sees": ["task"]}
    first, second = place(loop), place(seeing)
    assert (first["op"], first["at"], first["kind"]) == (second["op"], second["at"], second["kind"])
    assert first["at"][0] == ["decide"] and "decide" in first["at"][1]
    (reason,) = check_structure([seeing], seed.state, _apply(seeing, seed.state),
                                kept_places=[{**first, "candidate": "c2"}])
    assert reason.startswith("E-structure-place: this round already keeps a change by `loop`")


def test_a_judge_s_kind_is_that_of_what_answers_it():
    """A gate a loop or a route adds counts by its judge: an agent's, code, or a
    callable; a fork and its join are not counted."""
    from refactory_dsh import snippet
    from refactory_dsh.optim.structure_check import _added_kinds

    def kinds(**nodes: dict) -> list[str]:
        return _added_kinds({"graph": {"nodes": {}}}, {"graph": {"nodes": nodes}})

    assert kinds(g={"kind": "gate", "gate_kind": "agent"}) == ["agent"]
    assert kinds(g={"kind": "gate", "gate_kind": "fn", "evaluator": snippet.GATE}) == ["code"]
    assert kinds(g={"kind": "gate", "gate_kind": "fn", "evaluator": "pkg.mod:judge"}) == ["callable"]
    assert kinds(f={"kind": "fork"}, j={"kind": "join"}, a={"kind": "agent"}) == ["agent"]
    assert kinds(o={"kind": "op", "call": "pkg.mod:step"}, c={"kind": "op", "code": "x"}) == [
        "code", "op"]


def test_neutral_rules_refuse_only_the_same_kind_at_the_same_place(tmp_path):
    """The default. Three slots: an agent step after `solve` is kept; a second agent
    step there is refused; the same slot's next answer, an agent step there by
    `insert` with `after`, is refused too (one operator, one place); then a code step
    there is kept. The requests state what the checks allow, name the kept changes as
    facts, and ask for no kind."""
    model = StructureModel([[AGENT_INSERT], [A2_INSERT], [BEFORE_INSERT], [CODE_INSERT],
                            [CODE_INSERT]] + [[A2_INSERT]] * 12)
    loop = _combo_loop(tmp_path, variants=3, removals=0, model=model)
    state = loop.strategy_state_dict()
    assert [(k["kind"], k["anchor"]) for k in state["kept"]] == [
        ("agent", "insert_after"), ("code", "insert_after")], state
    first, second = (k["candidate"] for k in state["kept"])
    where = ("`insert` (after `solve`, handing on to no step of the parent, adding {kind}): "
             "candidate `{id}`.")
    refused = [r.reasons[0] for r in loop.rejections]
    assert len(refused) >= 3
    assert all(reason.startswith("E-structure-place: this round already keeps a change by "
                                 + where.format(kind="agent", id=first))
               for reason in refused[:2]), refused
    # The third slot: the code step again is the state already kept, then agent steps.
    assert refused[2].startswith("E-duplicate") and "E-structure-kind" not in "".join(refused)
    assert [r.edit.get("op") for r in loop.rejections][:2] == ["insert_after", "insert"]
    assert not [r for r in model.requests if any(word in r for word in OLD_WORDS)]
    allowed = ("Propose exactly one structural change that adds to the pipeline: one logical "
               "change, by any operator this run allows for it. It adds at least one step and "
               "removes none of the parent's, and a step it adds has at least one text knob of "
               "its own that is not frozen.")
    flat = [" ".join(r.split()) for r in model.requests]
    assert all(allowed in r for r in flat)
    assert "Kept so far in this round" not in flat[0]
    assert (f"Kept so far in this round: `insert` (after `solve`, handing on to no step of "
            f"the parent, adding agent), candidate `{first}`. A change by the same operator "
            "at the same place that adds the same kind of step as one already kept is "
            "refused; `insert`, `insert_after` and `insert_before` count as one "
            "operator.") in flat[1]
    assert f"adding code), candidate `{second}`" in flat[-1]


def test_neutral_rules_is_a_checked_option(tmp_path):
    with pytest.raises(ValueError, match="neutral_rules must be true or false"):
        _combo_loop(tmp_path, model=StructureModel([]), run=False, neutral_rules="no")


def test_structure_step_refuses_a_knob_only_change(tmp_path):
    """A set_knob-only proposal is not a structural change."""
    knob_edit = {"edit": {"op": "set_knob", "name": "solve__system_prompt",
                          "value": "Better."}, "rationale": "knob"}
    model = StructureModel([[knob_edit]] * 12)
    loop = _combo_loop(tmp_path, variants=1, removals=0, model=model)
    assert loop.strategy_state_dict()["additions_kept"] == 0
    assert any(r.reasons[0].startswith("E-structure") for r in loop.rejections)


def test_structure_step_refuses_an_addition_in_the_removal_phase(tmp_path):
    """The removal phase takes only a removal: an agent insert offered there is refused."""
    model = StructureModel([[CODE_INSERT]] + [[AGENT_INSERT]] * 12)
    loop = _combo_loop(tmp_path, variants=2, removals=1, model=model)
    state = loop.strategy_state_dict()
    assert (state["additions_kept"], state["removals_kept"]) == (1, 0), state
    assert [k["kind"] for k in state["kept"]] == ["code"]


def test_structure_step_requests_are_bounded_and_carry_the_guidance(tmp_path):
    """A proposer that repeats one agent insert: the second addition slot and the
    removal slot each end after install's own bounded retries, and every request
    shows the structure guidance and the one-change purpose."""
    from refactory_dsh.optim.feedback import STRUCTURE_GUIDANCE

    model = StructureModel([[AGENT_INSERT]] * 40)
    loop = _combo_loop(tmp_path, variants=3, removals=1, model=model, neutral_rules=False)
    state = loop.strategy_state_dict()
    assert (state["additions_kept"], state["removals_kept"]) == (1, 0), state
    per_slot = loop.config.attempts + 1
    assert len(model.requests) <= 1 + 2 * per_slot + 1 * per_slot, len(model.requests)
    assert all(STRUCTURE_GUIDANCE[:80] in r for r in model.requests)
    assert all("Propose exactly one" in r for r in model.requests)
    assert any("Kinds already taken: agent" in r for r in model.requests)


def test_structure_step_isolated_from_prior_runs_and_unswept(tmp_path):
    """prior_runs 0 and no swept starting population, under the random optimizer with
    a batch of 4 (whose default sweep would add non-structural candidates)."""
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig

    loop = strategies.create(
        "structure_step", "circle_packing/adaptive",
        LoopConfig(epochs=1, batch_size=4, optimizer="random", seed=1,
                   runs_root=tmp_path / "run"),
        project=".")
    loop.run()
    assert loop.config.prior_runs == 0
    recorded = json.loads((loop.root / "config.json").read_text())
    assert recorded["prior_runs"] == 0 and recorded["structure_guidance"] is True
    kept = {k["candidate"] for k in loop.strategy_state_dict()["kept"]}
    assert {c.id for c in loop.population[1:]} == kept


def test_structure_step_scores_only_its_parent(tmp_path):
    """The step scores the parent on train once (repair evidence) and nothing else:
    the kept candidates are scored by the tuning runs, not here."""
    model = StructureModel([[AGENT_INSERT], [CODE_INSERT], [REMOVAL]])
    loop = _combo_loop(tmp_path, variants=3, removals=1, model=model)
    assert loop.evaluations == 1
    assert not [e for e in _journal(loop) if e.get("event") == "part_result"]


def test_structure_step_runs_no_post_training_evaluation_under_a_val_gate(
        tmp_path, monkeypatch):
    """A run with val items gates by default; the structure step still scores nothing
    at its end (no last-batch val gating, no test scoring): the tuning runs do."""
    from refactory_dsh.outerloop import Run

    loop = _combo_loop(tmp_path, variants=1, removals=0,
                       model=StructureModel([[AGENT_INSERT]]), run=False)
    loop.config.val_gate = True
    called = []
    monkeypatch.setattr(type(loop), "_finish_gated_search",
                        lambda self, run: called.append(run))
    monkeypatch.setattr(type(loop), "_unevaluated", lambda self: ["pending"])
    loop.finish_strategy(Run(_loop=loop))
    assert called == []


def _gated_structure_run(tmp_path, monkeypatch, strategy=None):
    """A structure step whose ranking is empty, as under the val gate on the lab (its
    kept candidates are smoked, never gated): it names no winner."""
    from combo_mode import Combo
    from test_loop import _patch_mode
    from refactory_dsh.strategies import StructureStep

    if strategy is not None:
        monkeypatch.setattr(StructureStep, "strategy", strategy)
    monkeypatch.setattr(StructureStep, "leaderboard", lambda self, limit=None: [])
    loop = _combo_loop(tmp_path, variants=1, removals=0,
                       model=StructureModel([[AGENT_INSERT]]), run=False)
    with _patch_mode(Combo):
        loop.run()
    return json.loads((loop.root / "report.json").read_text())


def test_a_structure_step_that_reaches_its_end_succeeds(tmp_path, monkeypatch):
    """It hands on kept candidates, not a winner: `refactory optimize` exits 0."""
    report = _gated_structure_run(tmp_path, monkeypatch)
    assert report["best"] is None
    assert report["exit_ok"] is True and report["error"] is None, report["error"]


def test_a_structure_step_that_ends_elsewhere_fails(tmp_path, monkeypatch):
    report = _gated_structure_run(tmp_path, monkeypatch,
                                  strategy=lambda self, run: run.stop("budget_cut"))
    assert report["exit_ok"] is False
    assert "budget_cut" in report["error"]


def test_no_legal_removal_is_decided_in_code(tmp_path):
    """With every step protected, no removal is asked for and the state says so;
    without, a removal is legal."""
    from refactory_dsh.strategies import StructureStep

    seed = _seed()
    every = tuple(_nodes(seed.state))
    assert StructureStep._has_legal_removal(seed, ())
    assert not StructureStep._has_legal_removal(seed, every)


def test_structure_step_asks_for_no_removal_when_none_is_legal(tmp_path):
    """Combo's only removable step protected: the state says no legal removal and no
    removal request is sent."""
    model = StructureModel([[REMOVAL]] * 12)
    loop = _combo_loop(tmp_path, variants=1, removals=1, model=model, run=False)
    loop.protected = ("finish",)
    with _patched_combo():
        loop.run()
    state = loop.strategy_state_dict()
    assert state["no_legal_removal"] and state["removals_kept"] == 0
    assert model.requests == []


def test_mechanics_refuses_removing_a_protected_step():
    """Run.mechanics gives the run's protected steps to the structural check."""
    from refactory_dsh.outerloop import Run

    seed = _seed()
    applier = sf.Applier(sf.seeds()["fuzz_fork_join"])
    loop = SimpleNamespace(
        optimizer=applier.optimizer, invariants=applier.invariants,
        config=SimpleNamespace(frozen=()), population=[seed],
        _original_seed_state=applier.seed_state, protected=applier.protected,
        graders=applier.graders, structure_step="removal", kept_kinds=None)
    loop.permitted_ops = lambda: None
    loop._tried = lambda: []
    proposal = Proposal(edit={"op": "remove", "step": "decide"}, parent=seed.id)
    assert isinstance(Run(_loop=loop).mechanics(proposal, seed), Candidate)
    loop.protected = (*applier.protected, "decide")
    outcome = Run(_loop=loop).mechanics(proposal, seed)
    assert isinstance(outcome, list) and "protected" in " ".join(outcome), outcome


def test_a_removal_that_adds_a_step_is_refused():
    from refactory_dsh.optim.structure_check import _check_removal

    assert _check_removal("remove", {"new"}, {"old"}, (), {}, {})
    assert _check_removal("remove", set(), {"old"}, (), {}, {}) == []


@pytest.mark.parametrize("op", sorted(ALWAYS_OUT | REMOVAL_OPS))
def test_an_out_operator_that_adds_a_step_is_refused_as_an_addition(op):
    """The table, not the graph diff, refuses these: the applied graph is a legal
    insert's, only the anchor's name differs."""
    from refactory_dsh.optim.structure_check import _check_addition

    seed = _seed()
    edit = {"op": "insert", "after": "decide", "kind": "agent", "text": "X."}
    applied = _apply(edit, seed.state)
    added = set(_nodes(applied)) - set(_nodes(seed.state))
    assert _check_addition("insert", added, set(), applied, {}, [edit], seed.state) == []
    assert _check_addition(op, added, set(), applied, {}, [edit], seed.state)


def test_a_new_step_bound_only_to_a_parent_knob_has_nothing_to_tune():
    seed = _seed()
    edit = {"op": "insert", "after": "decide", "kind": "agent", "text": "X."}
    applied = _apply(edit, seed.state)
    added = set(_nodes(applied)) - set(_nodes(seed.state))
    own = _unfrozen_text_knobs(applied, added, seed.state)
    assert own
    # The same step, its knobs already the parent's: nothing new to tune.
    assert _unfrozen_text_knobs(applied, added, applied) == []


def test_check_structure_refuses_a_new_step_that_only_lists_a_parent_knob():
    """The addition check passes the parent's state, so a new step whose only text knob
    is one the parent already had has nothing new to tune."""
    seed = _seed()
    edit = {"op": "insert", "after": "decide", "kind": "agent", "text": "X."}
    applied = _apply(edit, seed.state)
    assert check_structure([edit], seed.state, applied) == []
    added = set(_nodes(applied)) - set(_nodes(seed.state))
    knobs = set(_unfrozen_text_knobs(applied, added))
    parent = copy.deepcopy(seed.state)
    parent.setdefault("knobs", {}).update({k: applied["knobs"][k] for k in knobs})
    assert any("no unfrozen text knob" in r for r in check_structure([edit], parent, applied))


def test_a_plain_op_step_is_a_code_step_not_an_agent():
    state = {"graph": {"nodes": {"p": {"kind": "op", "call": "x:y"}}}}
    assert step_kind(state, {"p"}) == "code"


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


_PLATFORM_CASES = {
    "loop": ({"op": "loop", "step": "decide", "judge": "agent", "text": "Is it sound?"},
             {"sees": []}, {"sees": ["left"]}),
    "route": ({"op": "route", "after": "decide", "judge": "agent", "text": "Choose.",
               "to": {"proceed": "done"}},
              {"sees": [], "to": {"proceed": "done",
                                  "revise": {"kind": "agent", "text": "Revise.", "sees": []}}},
              {"sees": ["left"],
               "to": {"proceed": "done",
                      "revise": {"kind": "agent", "text": "Revise.", "sees": ["left"]}}}),
    "insert": ({"op": "insert", "kind": "agent", "text": "Check.", "after": "right_a"},
               {"sees": []}, {"sees": ["right_a"]}),
}


@pytest.mark.parametrize("name", sorted(_PLATFORM_CASES))
def test_a_step_the_platform_adds_is_no_part_of_the_kind(name):
    """The kind of a change is that of the steps the proposal added. The same change
    repeated with a ``sees`` that makes the platform lay an input step of its own has
    the same kind, so it is refused next to the kept one, whichever of the two was kept."""
    from refactory_dsh.optim.structure_check import change_place, platform_step

    seed = _seed()
    base, bare, seeing = _PLATFORM_CASES[name]
    bare, seeing = {**base, **bare}, {**base, **seeing}

    def laid(edit: dict) -> list[str]:
        applied = _nodes(_apply(edit, seed.state))
        return sorted(n for n in applied if n not in _nodes(seed.state)
                      and platform_step(applied[n]))

    def place(edit: dict) -> dict:
        return change_place([edit], seed.state, _apply(edit, seed.state))

    assert laid(bare) == [] and laid(seeing), "only the second makes the platform add a step"
    first, second = place(bare), place(seeing)
    assert (first["op"], first["at"], first["kind"]) == (second["op"], second["at"], second["kind"])
    assert "op" not in first["kind"] and first["said"] == second["said"]
    for kept, edit in ((first, seeing), (second, bare)):
        (reason,) = check_structure([edit], seed.state, _apply(edit, seed.state),
                                    kept_places=[{**kept, "candidate": "c1"}])
        assert reason.startswith(f"E-structure-place: this round already keeps a change by `{name}`")


def test_a_different_change_at_a_kept_place_still_passes():
    """What the proposal itself adds still tells changes apart: a code judge beside a kept
    agent judge and a code step beside a kept agent step pass, whether the kept one came
    with the platform's input step or without; a step that calls the proposal's own
    function counts as the proposal's."""
    from refactory_dsh.optim.structure_check import _added_kinds, change_place, platform_step

    seed = _seed()

    def place(edit: dict) -> dict:
        return change_place([edit], seed.state, _apply(edit, seed.state))

    def passes(edit: dict, kept: dict) -> bool:
        return check_structure([edit], seed.state, _apply(edit, seed.state),
                               kept_places=[{**kept, "candidate": "c1"}]) == []

    loop = {"op": "loop", "step": "decide", "judge": "agent", "text": "Is it sound?"}
    by_code = {"op": "loop", "step": "decide", "judge": "code",
               "text": "def main(inp):\n    return {'verdict': 'pass'}\n"}
    for kept in (place(loop), place({**loop, "sees": []})):
        assert place(by_code)["at"] == kept["at"] and place(by_code)["kind"] == ["code"]
        assert passes(by_code, kept)

    agent = {"op": "insert", "kind": "agent", "id": "n1", "text": "Check.", "after": "right_a"}
    own = {"op": "add_node", "position": {"after": "right_a"},
           "node": {"id": "n2", "kind": "op", "call": "structure_fuzz_graphs:step",
                    "reads": ["right_a.txt"], "writes": ["n2.txt"]}}
    assert place(own)["kind"] == ["op"], "a step calling the proposal's function is its own"
    assert place(own)["at"] == place(agent)["at"]
    code = {"op": "insert", "kind": "code", "id": "n3", "after": "right_a",
            "text": "def main(inp):\n    return {'files': {}}\n"}
    assert place(code)["kind"] == ["code"] and place(code)["at"] == place(agent)["at"]
    for kept in (place(agent), place({**agent, "sees": []})):
        assert passes(code, kept)
        assert passes({**agent, "id": "n4", "after": "setup"}, kept), "the same kind elsewhere"
    assert not passes({**code, "id": "n5"}, place(code))

    from refactory_dsh.nn import operators
    assert platform_step({"kind": "op", "call": operators.COLLECT_CALL})
    assert platform_step({"kind": "op", "call": operators.MAP_CALL})
    assert not platform_step({"kind": "op", "call": "structure_fuzz_graphs:step"})
    assert not platform_step({"kind": "agent"}) and not platform_step({"kind": "op", "code": "x"})
    assert _added_kinds({"graph": {"nodes": {}}}, {"graph": {"nodes": {
        "a": {"kind": "agent"}, "h": {"kind": "op", "call": operators.FILE_TEXT_CALL}}}}) == ["agent"]
