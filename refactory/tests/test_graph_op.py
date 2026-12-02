"""Tests for ``refactory_dsh.graph_op``: applying structural operators to packages.

Covers: loop+route, insert, parallelize, fallback applied to a fixture mode;
unsound ops refused; frozen and protected rules; .origin.json recording;
mutation-check that validation is applied.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import registry
from refactory_dsh.graph_op import GraphOpError, apply_graph_op, _frozen_knobs
from refactory_dsh.nn import Graph, Knob, Mode, Node
from refactory_dsh.optim.base import Optimizer
from refactory_dsh.optim.types import Candidate, Proposal

from test_skillopt import TASK_REF


# ── fixture mode ──────────────────────────────────────────────────────────


class FixtureMode(Mode):
    """A mode with agent steps suitable for structural operator tests."""

    name = "fixture"

    @classmethod
    def declare(cls) -> dict[str, Knob]:
        return {
            "level": Knob(default=5, kind="int", lo=0, hi=9, description="a level"),
            "frozen_knob": Knob(default="locked", kind="str", frozen=True,
                                description="a frozen knob"),
        }

    def build(self) -> Graph:
        graph = Graph()
        graph.add(Node("data", "data", subgraph_entry="work",
                        subgraph_exit="review",
                        task_ref=TASK_REF, writes=("current_item.json",),
                        produces=("item_scores",)))
        graph.add(Node("work", "agent",
                        prompt_template="Do the work.",
                        reads=("current_item.json",),
                        writes=("output.txt",), produces=("result",),
                        knobs=("level", "frozen_knob")))
        graph.add(Node("review", "op", call="loop_ops:record_item",
                        reads=("output.txt",),
                        writes=("review.txt",), produces=("review",)))
        graph.add(Node("finish", "op", call="loop_ops:write_best",
                        writes=("done.json",), produces=("done",)))
        graph.connect("work", "review")
        graph.connect("data", "finish")
        return graph

    def protected_nodes(self) -> tuple[str, ...]:
        return ("finish",)

    def score(self, run: Any) -> float:
        return 0.5


@contextlib.contextmanager
def _patch_registry(mode_class: type[Mode], package_name: str = "test_pkg"):
    original = registry.resolve
    registry.resolve = lambda project, identifier: (None, mode_class)
    try:
        yield
    finally:
        registry.resolve = original


# ── direct attempt tests (no disk, via Optimizer.attempt) ─────────────────


def _attempt(mode: Mode, edit: dict[str, Any]) -> Candidate | list[str]:
    state = mode.state_dict()
    parent = Candidate.from_state(state)
    proposal = Proposal(edit=edit)
    frozen = _frozen_knobs(state)
    optimizer = Optimizer()
    optimizer.answered_gates = True
    return optimizer.attempt(
        proposal, parent, mode.invariants(), True, frozen, [parent.id],
        seed_state=state, protected=mode.protected_nodes(),
        graders=mode.grader_nodes(), record=False,
    )


def test_insert_adds_a_step():
    """insert adds a new agent step after an existing one."""
    mode = FixtureMode()
    result = _attempt(mode, {
        "op": "insert", "after": "work", "kind": "agent",
        "text": "Double-check the output.",
        "takes_over": "work",
    })
    assert isinstance(result, Candidate), f"refused: {result}"
    graph = Graph.from_state(result.state["graph"])
    agent_ids = [n for n in graph.nodes if graph.nodes[n].kind == "agent"]
    assert len(agent_ids) >= 2


def test_loop_adds_a_judge():
    """loop wraps a step with a judge gate."""
    mode = FixtureMode()
    result = _attempt(mode, {
        "op": "loop", "step": "work", "judge": "agent",
        "text": "Is the output correct? Say proceed or reloop.",
    })
    assert isinstance(result, Candidate), f"refused: {result}"
    graph = Graph.from_state(result.state["graph"])
    gates = [n for n in graph.nodes if graph.nodes[n].kind == "gate"]
    assert len(gates) >= 1


def test_route_adds_a_routing_judge():
    """route adds a judge that picks a branch."""
    mode = FixtureMode()
    result = _attempt(mode, {
        "op": "route", "after": "work", "judge": "agent",
        "text": "Choose proceed or revise.",
        "to": {"proceed": "review",
               "revise": {"kind": "agent", "text": "Fix the work.",
                          "takes_over": "work"}},
    })
    assert isinstance(result, Candidate), f"refused: {result}"
    graph = Graph.from_state(result.state["graph"])
    gate_ids = [n for n in graph.nodes if graph.nodes[n].kind == "gate"]
    assert len(gate_ids) >= 1


def test_parallelize_refused_for_tools_step():
    """parallelize refuses an agent step that uses tools (validation applied)."""
    mode = FixtureMode()
    result = _attempt(mode, {
        "op": "parallelize", "steps": ["work"], "copies": 2,
    })
    assert isinstance(result, list), "should have been refused"
    assert any("tools" in r.lower() or "E-precondition" in r for r in result)


def test_fallback_adds_a_fallback():
    """fallback adds a step that runs when the primary fails."""
    mode = FixtureMode()
    result = _attempt(mode, {
        "op": "fallback", "step": "work", "kind": "agent",
        "text": "A simpler approach to the same output.",
    })
    assert isinstance(result, Candidate), f"refused: {result}"
    graph = Graph.from_state(result.state["graph"])
    agent_ids = [n for n in graph.nodes if graph.nodes[n].kind == "agent"]
    assert len(agent_ids) >= 2
    assert any("fallback" in nid for nid in agent_ids)


def test_loop_then_route_produces_valid_state():
    """Applying loop then route sequentially yields a valid state dict.

    This is the runtime parity test: the state must pass validation, which both
    the walker and the spine enforce before running.
    """
    from refactory_dsh.graph_op import attempt_op
    from refactory_dsh.nn.validate import validate_state

    mode = FixtureMode()
    state = mode.state_dict()

    loop_edit = {"op": "loop", "step": "work", "judge": "agent",
                 "text": "Is the output correct? Say proceed or reloop."}
    result = attempt_op(state, loop_edit)
    assert isinstance(result, Candidate), f"loop refused: {result}"
    state_after_loop = result.state

    route_edit = {"op": "route", "after": "work", "judge": "agent",
                  "text": "Pick the branch.",
                  "to": {"proceed": "review",
                         "revise": {"kind": "agent", "text": "Fix it.",
                                    "takes_over": "work"}}}
    result2 = attempt_op(state_after_loop, route_edit)
    assert isinstance(result2, Candidate), f"route refused: {result2}"

    final_state = result2.state
    graph = Graph.from_state(final_state["graph"])
    gates = [n for n in graph.nodes if graph.nodes[n].kind == "gate"]
    assert len(gates) >= 2, "loop + route should add at least two gates"
    agents = [n for n in graph.nodes if graph.nodes[n].kind == "agent"]
    assert len(agents) >= 2, "route should add an agent branch"

    issues = validate_state(final_state, resolve_calls=False)
    assert issues == [], f"state after loop+route has validation issues: {issues}"


# ── refusal tests ─────────────────────────────────────────────────────────


def test_unsound_op_is_refused_with_reason():
    """An operator with invalid args is refused, naming the reason."""
    mode = FixtureMode()
    result = _attempt(mode, {
        "op": "insert", "after": "nonexistent_step", "kind": "agent",
        "text": "This should fail.",
    })
    assert isinstance(result, list), "should have been refused"
    assert any("nonexistent" in r.lower() or "E-" in r for r in result)


def test_unknown_operator_refused():
    """An operator not in CORE_OPS is refused by GraphOpError."""
    with pytest.raises(GraphOpError, match="not a core operator"):
        with _patch_registry(FixtureMode):
            apply_graph_op("test_pkg/fixture", "teleport", {}, dry_run=True)


def test_frozen_knob_is_protected():
    """An edit that changes a frozen knob is refused by Optimizer.attempt."""
    mode = FixtureMode()
    result = _attempt(mode, {
        "op": "set_knob", "name": "frozen_knob", "value": "changed",
    })
    assert isinstance(result, list), "should have been refused"
    assert any("frozen" in r.lower() or "E-frozen" in r for r in result)


def test_protected_node_cannot_be_removed():
    """Removing a protected node is refused via apply_graph_op."""
    with pytest.raises(GraphOpError, match="(?i)protected"):
        with _patch_registry(FixtureMode):
            apply_graph_op("test_pkg/fixture", "remove",
                           {"step": "finish"}, dry_run=True)


# ── mutation check: validation is really applied ──────────────────────────


def test_validation_catches_dangling_edge():
    """Inserting after a nonexistent node is refused by apply_graph_op."""
    with pytest.raises(GraphOpError):
        with _patch_registry(FixtureMode):
            apply_graph_op("test_pkg/fixture", "insert", {
                "after": "nonexistent_node", "kind": "agent",
                "text": "No such node.",
            }, dry_run=True)


# ── apply_graph_op integration tests (with disk) ─────────────────────────


def _valid_insert():
    return {"after": "work", "kind": "agent", "text": "Check it.",
            "takes_over": "work"}


def test_apply_graph_op_dry_run_does_not_write(tmp_path, monkeypatch):
    """dry_run returns the new state but writes nothing."""
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    pkg_dir = tmp_path / "test_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("pass\n")
    (pkg_dir / "mode.py").write_text("pass\n")

    monkeypatch.setattr(registry, "resolve",
                        lambda project, ident: (None, FixtureMode))
    result = apply_graph_op("test_pkg/fixture", "insert",
                            _valid_insert(), dry_run=True, project=tmp_path)

    assert result["dry_run"] is True
    assert "state" in result
    assert not (pkg_dir / ".origin.json").exists()


def test_apply_graph_op_writes_state_and_origin(tmp_path, monkeypatch):
    """A non-dry-run apply writes _graphop_<mode>.json and .origin.json."""
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    pkg_dir = tmp_path / "test_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("pass\n")
    (pkg_dir / "mode.py").write_text("pass\n")

    monkeypatch.setattr(registry, "resolve",
                        lambda project, ident: (None, FixtureMode))
    result = apply_graph_op("test_pkg/fixture", "insert",
                            _valid_insert(), dry_run=False, project=tmp_path)

    assert result["dry_run"] is False
    state_file = pkg_dir / "_graphop_fixture.json"
    assert state_file.exists(), "state overlay file not created"
    saved = json.loads(state_file.read_text())
    assert "graph" in saved
    assert (pkg_dir / "mode.py").read_text() == "pass\n", "mode.py must not be overwritten"

    origin = json.loads((pkg_dir / ".origin.json").read_text())
    assert origin["revision_of"] == "test_pkg/fixture"
    assert "graph_ops" in origin
    assert len(origin["graph_ops"]) == 1
    assert origin["graph_ops"][0]["op"] == "insert"


def test_origin_accumulates_ops(tmp_path, monkeypatch):
    """.origin.json accumulates multiple graph-op entries and always updates revision_of."""
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    pkg_dir = tmp_path / "test_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("pass\n")
    (pkg_dir / "mode.py").write_text("pass\n")
    (pkg_dir / ".origin.json").write_text(json.dumps({
        "revision_of": "old_pkg/old_mode",
        "graph_ops": [
            {"op": "insert", "after": "x", "kind": "agent", "text": "earlier"},
        ],
    }))

    monkeypatch.setattr(registry, "resolve",
                        lambda project, ident: (None, FixtureMode))
    apply_graph_op("test_pkg/fixture", "loop", {
        "step": "work", "judge": "agent",
        "text": "Check it.",
    }, dry_run=False, project=tmp_path)

    origin = json.loads((pkg_dir / ".origin.json").read_text())
    assert origin["revision_of"] == "test_pkg/fixture", "revision_of must update on every edit"
    assert len(origin["graph_ops"]) == 2
    assert origin["graph_ops"][0]["op"] == "insert"
    assert origin["graph_ops"][1]["op"] == "loop"


def test_unsound_op_leaves_package_unchanged(tmp_path, monkeypatch):
    """A refused op writes nothing to the package directory."""
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    pkg_dir = tmp_path / "test_pkg"
    pkg_dir.mkdir()
    original_mode = "original content\n"
    (pkg_dir / "__init__.py").write_text("pass\n")
    (pkg_dir / "mode.py").write_text(original_mode)

    monkeypatch.setattr(registry, "resolve",
                        lambda project, ident: (None, FixtureMode))
    with pytest.raises(GraphOpError):
        apply_graph_op("test_pkg/fixture", "insert", {
            "after": "nonexistent", "kind": "agent", "text": "fail",
        }, dry_run=False, project=tmp_path)

    assert (pkg_dir / "mode.py").read_text() == original_mode
    assert not (pkg_dir / ".origin.json").exists()


# ── mutation check: validation IS enforced via attempt ────────────────────


def test_attempt_validates_not_just_precheck():
    """Full validation through apply_graph_op: a valid insert succeeds and
    produces a graph with the new step; an unsound insert is refused."""
    with _patch_registry(FixtureMode):
        result = apply_graph_op("test_pkg/fixture", "insert", {
            "after": "work", "kind": "agent",
            "text": "Check the output.", "takes_over": "work",
        }, dry_run=True)
    graph = Graph.from_state(result["state"]["graph"])
    agent_ids = [n for n in graph.nodes if graph.nodes[n].kind == "agent"]
    assert len(agent_ids) >= 2, "valid insert should add a step"

    with pytest.raises(GraphOpError):
        with _patch_registry(FixtureMode):
            apply_graph_op("test_pkg/fixture", "insert", {
                "after": "nonexistent", "kind": "agent", "text": "fail",
            }, dry_run=True)


# ── two ops on a real package: mode.py stays intact ─────────────────────────


def test_two_ops_do_not_overwrite_mode_py(tmp_path, monkeypatch):
    """Apply two ops to a package via apply_graph_op.
    mode.py must be untouched and all modes (RandomWalk, FixedStep) importable.
    Uses FixtureMode to have agent steps, copies counting_pack to verify mode.py survival."""
    import shutil

    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    pkg_src = Path(__file__).resolve().parent.parent / "refactory_packages" / "counting_pack"
    pkg_dst = tmp_path / "counting_pack"
    shutil.copytree(pkg_src, pkg_dst, ignore=shutil.ignore_patterns("__pycache__"))
    original_mode_py = (pkg_dst / "mode.py").read_text()

    monkeypatch.setattr(registry, "resolve",
                        lambda project, ident: (None, FixtureMode))

    result1 = apply_graph_op("counting_pack/fixture", "loop", {
        "step": "work", "judge": "agent",
        "text": "Is the output correct? Say proceed or reloop.",
    }, project=tmp_path)
    assert "state" in result1

    result2 = apply_graph_op("counting_pack/fixture", "insert", {
        "after": "work", "kind": "agent",
        "text": "Double-check the work.", "takes_over": "work",
    }, project=tmp_path)
    assert "state" in result2

    assert (pkg_dst / "mode.py").read_text() == original_mode_py, \
        "mode.py was overwritten — all other modes would be destroyed"
    assert (pkg_dst / "_graphop_fixture.json").exists(), \
        "state overlay file not created"

    from importlib import import_module, reload
    mod = import_module("refactory_packages.counting_pack.mode")
    reload(mod)
    assert hasattr(mod, "RandomWalk"), "RandomWalk class must survive"
    assert hasattr(mod, "FixedStep"), "FixedStep class must survive"

    final = json.loads((pkg_dst / "_graphop_fixture.json").read_text())
    graph = Graph.from_state(final["graph"])
    gates = [n for n in graph.nodes if graph.nodes[n].kind == "gate"]
    assert len(gates) >= 1, "loop should have added a gate"
    agents = [n for n in graph.nodes if graph.nodes[n].kind == "agent"]
    assert len(agents) >= 2, "insert should have added an agent"


def test_apply_graph_op_passes_invariants_and_protected():
    """apply_graph_op forwards the mode's invariants and protected nodes.
    A valid insert succeeds; removing a protected node is refused."""
    with _patch_registry(FixtureMode):
        result = apply_graph_op("test_pkg/fixture", "insert", {
            "after": "work", "kind": "agent",
            "text": "Check the work.", "takes_over": "work",
        }, dry_run=True)
    assert "state" in result, "valid insert should succeed through apply_graph_op"

    with pytest.raises(GraphOpError, match="(?i)protected"):
        with _patch_registry(FixtureMode):
            apply_graph_op("test_pkg/fixture", "remove",
                           {"step": "finish"}, dry_run=True)


# ── skeleton: build_seed_state + apply_operator_plan ───────────────────────


def test_skeleton_seed_with_data_node_has_data_and_work():
    """build_seed_state with a task_ref creates data → work."""
    from refactory_dsh.skeleton import build_seed_state

    state = build_seed_state(task_ref=TASK_REF, data_node=True)
    graph = Graph.from_state(state["graph"])
    assert "data" in graph.nodes
    assert "work" in graph.nodes
    assert graph.nodes["data"].kind == "data"
    assert graph.nodes["work"].kind == "agent"


def test_skeleton_seed_without_data_node_has_work_only():
    """build_seed_state without task or data node creates just work."""
    from refactory_dsh.skeleton import build_seed_state

    state = build_seed_state()
    graph = Graph.from_state(state["graph"])
    assert "work" in graph.nodes
    assert "data" not in graph.nodes


def test_skeleton_apply_loop_and_route_produces_valid_graph():
    """A skeleton with loop + route judge yields a valid state dict."""
    from refactory_dsh.skeleton import build_seed_state, apply_operator_plan
    from refactory_dsh.nn.validate import validate_state

    seed = build_seed_state(task_ref=TASK_REF, data_node=True)
    ops_simple = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Is the output correct? Say proceed or reloop."},
    ]
    state, applied, refused = apply_operator_plan(seed, ops_simple)
    assert len(applied) == 1
    assert len(refused) == 0
    graph = Graph.from_state(state["graph"])
    gates = [n for n in graph.nodes if graph.nodes[n].kind == "gate"]
    assert len(gates) >= 1, "loop should add a gate"
    issues = validate_state(state, resolve_calls=False)
    assert issues == [], f"skeleton state has validation issues: {issues}"


def test_skeleton_refused_ops_are_reported():
    """Operators that fail validation appear in the refused list."""
    from refactory_dsh.skeleton import build_seed_state, apply_operator_plan

    seed = build_seed_state()
    ops = [
        {"op": "insert", "after": "nonexistent", "kind": "agent",
         "text": "Should fail."},
    ]
    state, applied, refused = apply_operator_plan(seed, ops)
    assert len(applied) == 0
    assert len(refused) == 1
    assert "nonexistent" in str(refused[0]["reasons"]).lower() or any("E-" in r for r in refused[0]["reasons"])


def test_skeleton_partial_success_reports_both():
    """A mix of valid and invalid ops yields partial results."""
    from refactory_dsh.skeleton import build_seed_state, apply_operator_plan

    seed = build_seed_state(task_ref=TASK_REF, data_node=True)
    ops = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Is the output correct?"},
        {"op": "insert", "after": "nonexistent", "kind": "agent",
         "text": "Should fail."},
    ]
    state, applied, refused = apply_operator_plan(seed, ops)
    assert len(applied) == 1
    assert len(refused) == 1


def _fake_ctx(tmp_path, task_ref="", data_node=False):
    class FakeCtx:
        workdir = tmp_path
        class facts:
            @staticmethod
            def get(key):
                return task_ref if key == "task_ref" and task_ref else None
        @staticmethod
        def knob(name, default=None):
            if name == "data_node":
                return data_node
            return default
    return FakeCtx()


def test_build_skeleton_op_writes_state_file(tmp_path):
    """build_skeleton reads operator-plan.json and writes skeleton-state.json."""
    from refactory_dsh.skeleton import (
        build_skeleton, OPERATOR_PLAN_FILE, SKELETON_STATE_FILE,
    )

    plan = [{"op": "loop", "step": "work", "judge": "agent",
             "text": "Check it."}]
    (tmp_path / OPERATOR_PLAN_FILE).write_text(json.dumps(plan))

    result = build_skeleton(_fake_ctx(tmp_path, task_ref=TASK_REF))
    assert result["skeleton_built"] is True
    assert result["skeleton_applied"] == 1
    assert (tmp_path / SKELETON_STATE_FILE).exists()
    state = json.loads((tmp_path / SKELETON_STATE_FILE).read_text())
    graph = Graph.from_state(state["graph"])
    gates = [n for n in graph.nodes if graph.nodes[n].kind == "gate"]
    assert len(gates) >= 1


def test_build_skeleton_op_reports_failure_on_empty_plan(tmp_path):
    """build_skeleton reports no skeleton when the plan is empty."""
    from refactory_dsh.skeleton import build_skeleton, OPERATOR_PLAN_FILE

    (tmp_path / OPERATOR_PLAN_FILE).write_text("[]")
    result = build_skeleton(_fake_ctx(tmp_path))
    assert result["skeleton_built"] is False
    assert "empty" in result["skeleton_status"]


def test_build_skeleton_op_reports_failure_on_missing_plan(tmp_path):
    """build_skeleton handles a missing operator-plan.json gracefully."""
    from refactory_dsh.skeleton import build_skeleton

    result = build_skeleton(_fake_ctx(tmp_path))
    assert result["skeleton_built"] is False
    assert "no operator plan" in result["skeleton_status"]


def test_build_skeleton_strips_code_fences(tmp_path):
    """build_skeleton strips markdown code fences before parsing JSON."""
    from refactory_dsh.skeleton import build_skeleton, OPERATOR_PLAN_FILE, SKELETON_STATE_FILE

    fenced = '```json\n[{"op": "loop", "step": "work", "judge": "agent", "text": "Check."}]\n```'
    (tmp_path / OPERATOR_PLAN_FILE).write_text(fenced)
    result = build_skeleton(_fake_ctx(tmp_path, task_ref=TASK_REF))
    assert result["skeleton_built"] is True
    assert result["skeleton_applied"] == 1


def test_build_skeleton_accepts_object_with_ops_key(tmp_path):
    """build_skeleton accepts {ops: [...]} format."""
    from refactory_dsh.skeleton import build_skeleton, OPERATOR_PLAN_FILE

    plan = {"ops": [{"op": "loop", "step": "work", "judge": "agent", "text": "Check."}]}
    (tmp_path / OPERATOR_PLAN_FILE).write_text(json.dumps(plan))
    result = build_skeleton(_fake_ctx(tmp_path, task_ref=TASK_REF))
    assert result["skeleton_built"] is True


def test_build_skeleton_rejects_non_dict_entries(tmp_path):
    """build_skeleton rejects ops entries that are not dicts."""
    from refactory_dsh.skeleton import build_skeleton, OPERATOR_PLAN_FILE

    plan = {"ops": ["not a dict", 42]}
    (tmp_path / OPERATOR_PLAN_FILE).write_text(json.dumps(plan))
    result = build_skeleton(_fake_ctx(tmp_path))
    assert result["skeleton_built"] is False
    assert "array of objects" in result["skeleton_status"]


def test_build_skeleton_uses_data_node_knob_not_fact(tmp_path):
    """build_skeleton uses ctx.knob('data_node') not ctx.facts.get('data_node')."""
    from refactory_dsh.skeleton import build_skeleton, OPERATOR_PLAN_FILE, SKELETON_STATE_FILE

    plan = [{"op": "loop", "step": "work", "judge": "agent", "text": "Check."}]
    (tmp_path / OPERATOR_PLAN_FILE).write_text(json.dumps(plan))
    result = build_skeleton(_fake_ctx(tmp_path, data_node=True))
    assert result["skeleton_built"] is True
    state = json.loads((tmp_path / SKELETON_STATE_FILE).read_text())
    graph = Graph.from_state(state["graph"])
    assert "data" in graph.nodes, "data_node=True via knob should produce data node"


def test_documented_operator_examples_accepted_by_attempt_op():
    """Every operator example in SKELETON_PROMPT is accepted by attempt_op on the seed."""
    from refactory_dsh.skeleton import build_seed_state
    from refactory_dsh.graph_op import attempt_op

    seed = build_seed_state(task_ref=TASK_REF, data_node=True)
    examples = [
        {"op": "insert", "after": "work", "kind": "agent",
         "text": "Double-check.", "takes_over": "work"},
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Is the output correct? Say proceed or reloop."},
        {"op": "fallback", "step": "work", "kind": "agent",
         "text": "A simpler approach."},
    ]
    for ex in examples:
        result = attempt_op(seed, ex)
        assert not isinstance(result, list), f"{ex['op']} refused: {result}"


def test_loop_route_edited_state_passes_runtime_validation():
    """A FixtureMode edited with loop + route passes validate_state(resolve_calls=True),
    the same check both the walker and the spine run before execution."""
    from refactory_dsh.graph_op import attempt_op
    from refactory_dsh.nn.validate import validate_state

    mode = FixtureMode()
    state = mode.state_dict()

    loop_result = attempt_op(state, {
        "op": "loop", "step": "work", "judge": "agent",
        "text": "Is the output correct? Say proceed or reloop.",
    }, invariants=mode.invariants(), protected=mode.protected_nodes(),
       graders=mode.grader_nodes())
    assert isinstance(loop_result, Candidate), f"loop refused: {loop_result}"

    route_result = attempt_op(loop_result.state, {
        "op": "route", "after": "work", "judge": "agent",
        "text": "Pick the branch.",
        "to": {"proceed": "review",
               "revise": {"kind": "agent", "text": "Fix it.", "takes_over": "work"}},
    }, invariants=mode.invariants(), protected=mode.protected_nodes(),
       graders=mode.grader_nodes())
    assert isinstance(route_result, Candidate), f"route refused: {route_result}"

    issues = validate_state(route_result.state, resolve_calls=True)
    assert issues == [], f"edited state fails runtime validation: {issues}"

    graph = Graph.from_state(route_result.state["graph"])
    gates = [n for n in graph.nodes if graph.nodes[n].kind == "gate"]
    assert len(gates) >= 2, "loop + route should produce at least 2 gates"
    agents = [n for n in graph.nodes if graph.nodes[n].kind == "agent"]
    assert len(agents) >= 2, "route should add an agent branch"


def test_route_skeleton_respects_knob():
    """route_skeleton returns 'skeleton' when knob is ON, 'proceed' when OFF."""
    from refactory_dsh.skeleton import route_skeleton

    class FakeCtxOn:
        def knob(self, name, default=None):
            return True if name == "structure_via_operators" else default

    class FakeCtxOff:
        def knob(self, name, default=None):
            return False if name == "structure_via_operators" else default

    assert route_skeleton(FakeCtxOn()) == "skeleton"
    assert route_skeleton(FakeCtxOff()) == "proceed"
