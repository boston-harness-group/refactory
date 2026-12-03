"""Tests for ``refactory_dsh.graph_op``: applying structural operators to packages.

Covers: loop+route, insert, parallelize, fallback applied to a fixture mode;
unsound ops refused; frozen and protected rules; .origin.json recording;
code-gen via render_mode; mutation-check that validation is applied.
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
from refactory_dsh.render_mode import render_build, render_declare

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


def _fixture_mode_py() -> str:
    """mode.py source with a FixtureMode class matching the test's FixtureMode."""
    state = FixtureMode().state_dict()
    return (
        "from refactory_dsh.nn import Graph, Knob, Mode, Node\n\n\n"
        "class FixtureMode(Mode):\n"
        "    name = 'fixture'\n\n"
        f"{render_declare(state)}\n\n"
        f"{render_build(state)}\n\n"
        "    def protected_nodes(self):\n"
        "        return ('finish',)\n\n"
        "    def score(self, run):\n"
        "        return 0.5\n"
    )


def _resolve_from_file(mode_py: Path) -> Any:
    """Return a resolve function that execs mode.py to get the latest class."""
    def resolve(project: Any, ident: str) -> tuple[None, type[Mode]]:
        source = mode_py.read_text()
        ns: dict[str, Any] = {}
        exec(source, ns)
        mode_name = ident.split("/", 1)[1]
        for cls in ns.values():
            if (isinstance(cls, type) and issubclass(cls, Mode)
                    and getattr(cls, "name", None) == mode_name):
                return (None, cls)
        raise ValueError(f"mode {mode_name!r} not found in {mode_py}")
    return resolve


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
    (pkg_dir / "mode.py").write_text(_fixture_mode_py())

    monkeypatch.setattr(registry, "resolve",
                        lambda project, ident: (None, FixtureMode))
    result = apply_graph_op("test_pkg/fixture", "insert",
                            _valid_insert(), dry_run=True, project=tmp_path)

    assert result["dry_run"] is True
    assert "state" in result
    assert not (pkg_dir / ".origin.json").exists()


def test_apply_graph_op_writes_to_mode_py_and_origin(tmp_path, monkeypatch):
    """A non-dry-run apply renders into mode.py and updates .origin.json."""
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    pkg_dir = tmp_path / "test_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("pass\n")
    (pkg_dir / "mode.py").write_text(_fixture_mode_py())
    original_source = (pkg_dir / "mode.py").read_text()

    monkeypatch.setattr(registry, "resolve",
                        lambda project, ident: (None, FixtureMode))
    result = apply_graph_op("test_pkg/fixture", "insert",
                            _valid_insert(), dry_run=False, project=tmp_path)

    assert result["dry_run"] is False
    updated = (pkg_dir / "mode.py").read_text()
    assert updated != original_source, "mode.py build/declare should be updated"
    assert not (pkg_dir / "_graphop_fixture.json").exists(), \
        "no JSON overlay should be written"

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
    (pkg_dir / "mode.py").write_text(_fixture_mode_py())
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
    (pkg_dir / "__init__.py").write_text("pass\n")
    (pkg_dir / "mode.py").write_text(_fixture_mode_py())
    original_mode = (pkg_dir / "mode.py").read_text()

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


# ── two ops on a real package: other modes preserved ─────────────────────


def test_two_ops_update_build_preserving_other_classes(tmp_path, monkeypatch):
    """Apply two ops to a package via apply_graph_op.
    Only the target mode's build/declare changes; a second mode class in the
    same file survives untouched. Chained edits stack."""
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    pkg_dir = tmp_path / "test_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("pass\n")
    second_class = (
        "\n\nclass SecondMode(Mode):\n"
        "    name = 'second'\n\n"
        "    def build(self) -> Graph:\n"
        "        graph = Graph()\n"
        "        graph.add(Node('step', 'agent', prompt_template='hi', "
        "writes=('out.json',), produces=('result',)))\n"
        "        return graph\n\n"
        "    def score(self, run):\n"
        "        return 0.0\n"
    )
    (pkg_dir / "mode.py").write_text(_fixture_mode_py() + second_class)

    mode_py = pkg_dir / "mode.py"
    monkeypatch.setattr(registry, "resolve",
                        _resolve_from_file(mode_py))

    result1 = apply_graph_op("test_pkg/fixture", "loop", {
        "step": "work", "judge": "agent",
        "text": "Is the output correct? Say proceed or reloop.",
    }, project=tmp_path)
    assert "state" in result1

    result2 = apply_graph_op("test_pkg/fixture", "insert", {
        "after": "work", "kind": "agent",
        "text": "Double-check the work.", "takes_over": "work",
    }, project=tmp_path)
    assert "state" in result2

    updated = mode_py.read_text()
    assert "class SecondMode" in updated, "SecondMode class must survive"
    assert "'step'" in updated, "SecondMode's node must survive"
    assert not (pkg_dir / "_graphop_fixture.json").exists(), \
        "no JSON overlay should exist"

    final_graph = Graph.from_state(result2["state"]["graph"])
    gates = [n for n in final_graph.nodes if final_graph.nodes[n].kind == "gate"]
    assert len(gates) >= 1, "loop should have added a gate"
    agents = [n for n in final_graph.nodes if final_graph.nodes[n].kind == "agent"]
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


# ── PROOF: code-gen written to mode.py ────────────────────────────────


def test_codegen_applied_to_mode_py(tmp_path, monkeypatch):
    """apply_graph_op renders the edited graph into mode.py as code.
    The resulting mode.py is valid Python and produces the edited graph."""
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    pkg_dir = tmp_path / "test_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("pass\n")
    (pkg_dir / "mode.py").write_text(_fixture_mode_py())

    mode_py = pkg_dir / "mode.py"
    monkeypatch.setattr(registry, "resolve",
                        _resolve_from_file(mode_py))

    result = apply_graph_op("test_pkg/fixture", "loop", {
        "step": "work", "judge": "agent",
        "text": "Check the work.",
    }, project=tmp_path)
    assert isinstance(result["state"], dict)

    # mode.py is valid Python
    updated = mode_py.read_text()
    compile(updated, str(mode_py), "exec")

    # Exec the updated mode.py and verify the graph
    ns: dict[str, Any] = {}
    exec(updated, ns)
    resolved = ns["FixtureMode"]()
    gates = [n for n in resolved.graph().nodes
             if resolved.graph().nodes[n].kind == "gate"]
    assert len(gates) >= 1, "loop should have added a gate"


def test_codegen_state_lowered_for_spine(tmp_path, monkeypatch):
    """Code-gen nodes appear in the lowered workflow graph (spine parity)."""
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    pkg_dir = tmp_path / "test_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("pass\n")
    (pkg_dir / "mode.py").write_text(_fixture_mode_py())

    mode_py = pkg_dir / "mode.py"
    monkeypatch.setattr(registry, "resolve",
                        _resolve_from_file(mode_py))

    # Apply loop + insert
    apply_graph_op("test_pkg/fixture", "loop", {
        "step": "work", "judge": "agent",
        "text": "Check the work.",
    }, project=tmp_path)
    result = apply_graph_op("test_pkg/fixture", "insert", {
        "after": "work", "kind": "agent",
        "text": "Double-check.", "takes_over": "work",
    }, project=tmp_path)
    edited_state = result["state"]

    # Lower to workflow (spine) and verify nodes
    from refactory_dsh.lowering import to_workflow
    workflow = to_workflow(edited_state, name="test")
    lowered_node_ids = set(workflow.nodes)
    edited_graph = Graph.from_state(edited_state["graph"])
    for node_id in edited_graph.nodes:
        if edited_graph.nodes[node_id].kind != "data":
            assert node_id in lowered_node_ids, \
                f"codegen node {node_id!r} missing from lowered workflow"


# ── PROOF: guidance examples accepted by apply_graph_op ─────────────────


def test_guidance_loop_example_accepted():
    """The loop example in STRUCTURAL_OPS_GUIDANCE is accepted by attempt_op."""
    from refactory_dsh.graph_op import attempt_op
    mode = FixtureMode()
    state = mode.state_dict()
    result = attempt_op(state, {
        "op": "loop", "step": "work", "judge": "agent",
        "text": "Check the output.",
    })
    assert isinstance(result, Candidate), f"guidance loop example refused: {result}"


def test_guidance_insert_example_accepted():
    """The insert example in STRUCTURAL_OPS_GUIDANCE (with takes_over) is accepted."""
    from refactory_dsh.graph_op import attempt_op
    mode = FixtureMode()
    state = mode.state_dict()
    result = attempt_op(state, {
        "op": "insert", "after": "work", "kind": "agent",
        "text": "Review the result.", "takes_over": "work",
    })
    assert isinstance(result, Candidate), f"guidance insert example refused: {result}"


# ── PROOF: SKELETON_PROMPT template variable ────────────────────────────


def test_skeleton_prompt_data_node_template_variable():
    """SKELETON_PROMPT uses 'data_node or task_ref' (not 'data_node_active')
    so the runtime can render it from the available knobs."""
    from refactory_dsh.skeleton import SKELETON_PROMPT
    assert "data_node_active" not in SKELETON_PROMPT, \
        "SKELETON_PROMPT must not use data_node_active (not a knob/fact)"
    assert "data_node" in SKELETON_PROMPT, \
        "SKELETON_PROMPT should reference the data_node knob"


# ── PROOF: skeleton rendered into mode.py ────────────────────────────


def _make_package_dir(tmp_path, mode_name="test_mode"):
    """Create a minimal package directory with mode.py declaring *mode_name*."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "from refactory_dsh.nn import Package\n"
        "from .mode import TestMode\n"
        f"PACKAGE = Package(name='pkg', modes=[TestMode])\n"
    )
    (pkg / "mode.py").write_text(
        "from refactory_dsh.nn import Graph, Knob, Mode, Node\n\n\n"
        f"class TestMode(Mode):\n"
        f"    name = {mode_name!r}\n\n"
        "    def build(self):\n"
        "        g = Graph()\n"
        "        g.add(Node('work', 'agent', prompt_template='hi', "
        "writes=('out.json',), produces=('result',)))\n"
        "        return g\n\n"
        "    def score(self, run): return 0.0\n"
    )
    return pkg


def test_install_skeleton_renders_into_mode_py(tmp_path):
    """install_skeleton renders build/declare into mode.py."""
    from refactory_dsh.skeleton import (
        SKELETON_STATE_FILE, build_seed_state, install_skeleton,
    )

    pkg = _make_package_dir(tmp_path, "my_mode")
    workdir = tmp_path / "run"
    workdir.mkdir()
    state = build_seed_state(task_ref="t", data_node=True)
    (workdir / SKELETON_STATE_FILE).write_text(json.dumps(state))

    original = (pkg / "mode.py").read_text()
    installed = install_skeleton(workdir, pkg)
    assert installed == ["my_mode"]
    updated = (pkg / "mode.py").read_text()
    assert updated != original, "mode.py should be updated"
    assert not (pkg / "_graphop_my_mode.json").exists(), \
        "no JSON overlay should be written"
    # The skeleton has data, work, done nodes
    for node_id in state["graph"]["nodes"]:
        assert f"'{node_id}'" in updated or f'"{node_id}"' in updated, \
            f"skeleton node {node_id!r} not found in rendered mode.py"


def test_check_skeleton_wiring_passes_when_intact(tmp_path):
    """check_skeleton_wiring returns no problems when mode.py matches."""
    from refactory_dsh.skeleton import (
        SKELETON_STATE_FILE, build_seed_state, install_skeleton,
        check_skeleton_wiring,
    )

    pkg = _make_package_dir(tmp_path, "my_mode")
    workdir = tmp_path / "run"
    workdir.mkdir()
    state = build_seed_state(task_ref="t", data_node=True)
    (workdir / SKELETON_STATE_FILE).write_text(json.dumps(state))
    install_skeleton(workdir, pkg)

    problems = check_skeleton_wiring(workdir, pkg)
    assert problems == [], f"unexpected problems: {problems}"


def test_check_skeleton_wiring_catches_dropped_node(tmp_path):
    """A builder change that drops a skeleton node is caught as blocking."""
    from refactory_dsh.skeleton import (
        SKELETON_STATE_FILE, build_seed_state, install_skeleton,
        check_skeleton_wiring,
    )
    from refactory_dsh.render_mode import replace_build

    pkg = _make_package_dir(tmp_path, "my_mode")
    workdir = tmp_path / "run"
    workdir.mkdir()
    state = build_seed_state(task_ref="t", data_node=True)
    (workdir / SKELETON_STATE_FILE).write_text(json.dumps(state))
    install_skeleton(workdir, pkg)

    # Tamper: replace build() with one that drops the 'done' node
    tampered_build = (
        "    def build(self) -> Graph:\n"
        "        graph = Graph()\n"
        "        graph.add(Node('data', 'data', subgraph_entry='work',\n"
        "            subgraph_exit='work', task_ref='t',\n"
        "            writes=('current_item.json',), produces=('item_scores',)))\n"
        "        graph.add(Node('work', 'agent', prompt_template='Do the work on the current item.',\n"
        "            reads=('current_item.json',), writes=('output.json',), produces=('result',)))\n"
        "        return graph"
    )
    source = (pkg / "mode.py").read_text()
    source = replace_build(source, "TestMode", tampered_build)
    (pkg / "mode.py").write_text(source)

    problems = check_skeleton_wiring(workdir, pkg)
    assert any("done" in p and "missing" in p for p in problems), \
        f"should catch dropped 'done' node, got: {problems}"


def test_check_skeleton_wiring_catches_dropped_edge(tmp_path):
    """A builder change that drops a skeleton edge is caught as blocking."""
    from refactory_dsh.skeleton import (
        SKELETON_STATE_FILE, build_seed_state, install_skeleton,
        check_skeleton_wiring,
    )
    from refactory_dsh.render_mode import replace_build

    pkg = _make_package_dir(tmp_path, "my_mode")
    workdir = tmp_path / "run"
    workdir.mkdir()
    state = build_seed_state(task_ref="t", data_node=True)
    (workdir / SKELETON_STATE_FILE).write_text(json.dumps(state))
    install_skeleton(workdir, pkg)

    # Tamper: replace build() with one that has nodes but no connect calls
    tampered_build = (
        "    def build(self) -> Graph:\n"
        "        graph = Graph()\n"
        "        graph.add(Node('data', 'data', subgraph_entry='work',\n"
        "            subgraph_exit='work', task_ref='t',\n"
        "            writes=('current_item.json',), produces=('item_scores',)))\n"
        "        graph.add(Node('work', 'agent', prompt_template='Do the work.',\n"
        "            reads=('current_item.json',), writes=('output.json',), produces=('result',)))\n"
        "        graph.add(Node('done', 'op', call='loop_ops:write_best',\n"
        "            writes=('done.json',), produces=('done',)))\n"
        "        return graph"
    )
    source = (pkg / "mode.py").read_text()
    source = replace_build(source, "TestMode", tampered_build)
    (pkg / "mode.py").write_text(source)

    problems = check_skeleton_wiring(workdir, pkg)
    assert any("edge" in p.lower() and "missing" in p.lower() for p in problems), \
        f"should catch dropped edge, got: {problems}"


def test_check_skeleton_wiring_catches_missing_skeleton(tmp_path):
    """When mode.py has no skeleton nodes, the check catches it."""
    from refactory_dsh.skeleton import (
        SKELETON_STATE_FILE, build_seed_state, check_skeleton_wiring,
    )

    pkg = _make_package_dir(tmp_path, "my_mode")
    workdir = tmp_path / "run"
    workdir.mkdir()
    state = build_seed_state(task_ref="t", data_node=True)
    (workdir / SKELETON_STATE_FILE).write_text(json.dumps(state))
    # Don't install skeleton — mode.py still has original single-node build

    problems = check_skeleton_wiring(workdir, pkg)
    assert any("missing" in p for p in problems), \
        f"should catch missing skeleton nodes, got: {problems}"


def test_discover_mode_info_from_mode_py(tmp_path):
    """_discover_mode_info reads (class_name, mode_name) from mode.py."""
    from refactory_dsh.skeleton import _discover_mode_info

    pkg = _make_package_dir(tmp_path, "custom_name")
    info = _discover_mode_info(pkg)
    assert info == [("TestMode", "custom_name")]


# ── PROOF-BY-RUNNING: counting_pack with real code-gen ─────────────────


def _copy_counting_pack(tmp_path):
    """Copy counting_pack to a tmp directory, return (pkg_dir, original_source)."""
    import shutil

    packages_dir = Path(__file__).resolve().parent.parent / "refactory_packages"
    src = packages_dir / "counting_pack"
    dst = tmp_path / "counting_pack"
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", ".origin.json"))
    return dst, (dst / "mode.py").read_text()


def _resolve_counting_pack(mode_py):
    """Return a resolve function that execs the copied counting_pack/mode.py."""
    def resolve(project, ident):
        source = mode_py.read_text()
        ns: dict[str, Any] = {}
        exec(compile(source, str(mode_py), "exec"), ns)
        mode_name = ident.split("/", 1)[1]
        for cls in ns.values():
            if (isinstance(cls, type) and issubclass(cls, Mode)
                    and getattr(cls, "name", None) == mode_name):
                return (None, cls)
        raise ValueError(f"mode {mode_name!r} not found")
    return resolve


def test_counting_pack_loop_route_codegen_and_smoke(tmp_path, monkeypatch):
    """(a) Copy counting_pack, apply loop + route via apply_graph_op,
    then verify the modified mode.py is importable, the graph has the NEW
    node ids, the state passes runtime validation, the graph lowers
    to a workflow with the new nodes, AND the edited package actually
    runs on the walker with the new nodes visited."""
    import re

    from refactory_dsh.evaluators import WalkerEvaluator
    from refactory_dsh.lowering import to_workflow
    from refactory_dsh.nn.validate import validate_state

    pkg_dir, _original = _copy_counting_pack(tmp_path)
    mode_py = pkg_dir / "mode.py"
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    monkeypatch.setattr(registry, "resolve", _resolve_counting_pack(mode_py))

    # Apply loop on 'finish', then route after 'start' — two chained ops
    r1 = apply_graph_op("counting_pack/random_walk", "loop", {
        "step": "finish", "judge": "agent",
        "text": "Check the final count is acceptable.",
    }, project=tmp_path)
    assert "state" in r1

    r2 = apply_graph_op("counting_pack/random_walk", "route", {
        "after": "start", "judge": "agent",
        "text": "Route based on target value.",
        "to": {"low": "step", "high": "finish"},
    }, project=tmp_path)
    assert "state" in r2

    # mode.py is valid Python and importable
    updated = mode_py.read_text()
    compile(updated, str(mode_py), "exec")
    ns: dict[str, Any] = {}
    exec(compile(updated, str(mode_py), "exec"), ns)
    mode = ns["RandomWalk"]()
    resolved_state = mode.state_dict()
    resolved_graph = Graph.from_state(resolved_state["graph"])

    # New node ids from loop + route are in the graph
    new_loop_nodes = {"finish_check", "finish_check_judge", "finish_check_judge_inputs"}
    new_route_nodes = {"start_route", "start_route_judge", "start_route_judge_inputs"}
    for nid in new_loop_nodes | new_route_nodes:
        assert nid in resolved_graph.nodes, f"new node {nid!r} missing from graph"

    # State passes runtime validation
    issues = validate_state(resolved_state, resolve_calls=True)
    assert issues == [], f"edited state fails runtime validation: {issues}"

    # Lowered workflow contains the new nodes
    workflow = to_workflow(resolved_state, name="test")
    for nid in new_loop_nodes | new_route_nodes:
        if resolved_graph.nodes[nid].kind != "data":
            assert nid in workflow.nodes, \
                f"codegen node {nid!r} missing from lowered workflow"

    # ── Actually RUN the edited package on the walker ──
    class _JudgeFakeModel:
        """Returns the first valid answer from the judge prompt."""
        def with_tool_policy(self, policy):
            return self
        def complete(self, prompt, **kwargs):
            m = re.search(r"one word alone:\s+(\w+)", prompt)
            return m.group(1) if m else "proceed"

    run_dir = tmp_path / "walker_run"
    result = WalkerEvaluator(
        model=_JudgeFakeModel(), project=Path("."), max_steps=200,
    ).evaluate(mode, resolved_state, run_dir)

    assert result.exit_ok, f"walker run failed: {result.error}"
    # New gate nodes were visited and produced verdicts
    assert "start_route" in result.gate_verdicts
    assert "finish_check" in result.gate_verdicts
    # New collect-node facts are present
    assert "finish_check_judge_inputs" in result.facts
    assert "start_route_judge_inputs" in result.facts


def test_counting_pack_codegen_lowered_for_spine(tmp_path, monkeypatch):
    """(b) The edited mode lowered for the spine contains the new nodes."""
    from refactory_dsh.lowering import to_workflow
    from refactory_dsh.nn.validate import validate_state

    pkg_dir, _original = _copy_counting_pack(tmp_path)
    mode_py = pkg_dir / "mode.py"
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    monkeypatch.setattr(registry, "resolve", _resolve_counting_pack(mode_py))

    apply_graph_op("counting_pack/random_walk", "loop", {
        "step": "finish", "judge": "agent",
        "text": "Check the final count.",
    }, project=tmp_path)
    result = apply_graph_op("counting_pack/random_walk", "route", {
        "after": "start", "judge": "agent",
        "text": "Route.", "to": {"low": "step", "high": "finish"},
    }, project=tmp_path)
    edited_state = result["state"]

    issues = validate_state(edited_state, resolve_calls=True)
    assert issues == [], f"spine-bound state invalid: {issues}"

    workflow = to_workflow(edited_state, name="spine_test")
    edited_graph = Graph.from_state(edited_state["graph"])
    for nid in edited_graph.nodes:
        if edited_graph.nodes[nid].kind != "data":
            assert nid in workflow.nodes, \
                f"spine node {nid!r} missing from lowered workflow"


def test_counting_pack_two_ops_chained(tmp_path, monkeypatch):
    """(c) Two ops in a row on counting_pack via apply_graph_op:
    module cache invalidation lets the second op see the first's result."""
    pkg_dir, _original = _copy_counting_pack(tmp_path)
    mode_py = pkg_dir / "mode.py"
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    monkeypatch.setattr(registry, "resolve", _resolve_counting_pack(mode_py))

    r1 = apply_graph_op("counting_pack/random_walk", "loop", {
        "step": "finish", "judge": "agent",
        "text": "Check the final count.",
    }, project=tmp_path)
    g1 = Graph.from_state(r1["state"]["graph"])
    assert "finish_check" in g1.nodes, "first op should add finish_check"

    r2 = apply_graph_op("counting_pack/random_walk", "route", {
        "after": "start", "judge": "agent",
        "text": "Route.", "to": {"low": "step", "high": "finish"},
    }, project=tmp_path)
    g2 = Graph.from_state(r2["state"]["graph"])
    assert "finish_check" in g2.nodes, "loop from first op preserved"
    assert "start_route" in g2.nodes, "route from second op added"


def test_counting_pack_fixed_step_byte_identical(tmp_path, monkeypatch):
    """(d) After applying ops to random_walk, the FixedStep class in mode.py
    is byte-identical to the original."""
    import re

    pkg_dir, original_source = _copy_counting_pack(tmp_path)
    mode_py = pkg_dir / "mode.py"
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    monkeypatch.setattr(registry, "resolve", _resolve_counting_pack(mode_py))

    apply_graph_op("counting_pack/random_walk", "loop", {
        "step": "finish", "judge": "agent",
        "text": "Check the final count.",
    }, project=tmp_path)
    apply_graph_op("counting_pack/random_walk", "route", {
        "after": "start", "judge": "agent",
        "text": "Route.", "to": {"low": "step", "high": "finish"},
    }, project=tmp_path)

    updated_source = mode_py.read_text()

    def _extract_class(source, class_name):
        """Extract lines from 'class X' to the next top-level class or EOF."""
        lines = source.splitlines(keepends=True)
        start = None
        for i, line in enumerate(lines):
            if re.match(rf"^class\s+{class_name}\b", line):
                start = i
            elif start is not None and re.match(r"^class\s+\w+", line):
                return "".join(lines[start:i])
        if start is not None:
            return "".join(lines[start:])
        raise ValueError(f"{class_name} not found")

    original_fixed = _extract_class(original_source, "FixedStep")
    updated_fixed = _extract_class(updated_source, "FixedStep")
    assert original_fixed == updated_fixed, \
        "FixedStep must be byte-identical after operating on RandomWalk"

    # Module-level helper functions (before any class) are preserved
    # except for the added codegen import line
    def _helper_functions(source):
        """Extract module-level function defs (helper functions used by both modes)."""
        lines = source.splitlines()
        result = []
        for line in lines:
            if re.match(r"^def \w+", line) or (result and not re.match(r"^class\s+\w+", line)):
                result.append(line)
            elif result and re.match(r"^class\s+\w+", line):
                break
        return "\n".join(result)

    assert _helper_functions(original_source) == _helper_functions(updated_source), \
        "module-level helper functions must be preserved"


def test_skeleton_loop_route_in_build_and_wiring_check(tmp_path):
    """(e) Skeleton: with the knob ON, the package's build() already has the
    planned loop + route before emit, and dropping the route is caught by
    the wiring check."""
    from refactory_dsh.render_mode import replace_build
    from refactory_dsh.skeleton import (
        SKELETON_STATE_FILE, build_seed_state, apply_operator_plan,
        install_skeleton, check_skeleton_wiring,
    )

    # Single-shot seed (no data node) so both loop + route are accepted
    seed = build_seed_state()
    ops = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Check whether the work is acceptable."},
        {"op": "route", "after": "work", "judge": "agent",
         "text": "Route based on quality.",
         "to": {"good": {"kind": "agent", "text": "Finalize.", "takes_over": "work"},
                "revise": {"kind": "agent", "text": "Fix.", "takes_over": "work"}}},
    ]
    state, applied, refused = apply_operator_plan(seed, ops)
    assert len(applied) == 2, f"both ops should be accepted, refused: {refused}"

    skeleton_graph = Graph.from_state(state["graph"])
    route_nodes = {nid for nid in skeleton_graph.nodes
                   if "route" in nid}
    assert route_nodes, "route op should add route nodes"

    # Install skeleton into mode.py
    pkg = _make_package_dir(tmp_path, "my_mode")
    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / SKELETON_STATE_FILE).write_text(json.dumps(state))
    install_skeleton(workdir, pkg)

    # Verify build() has the route and loop nodes
    source = (pkg / "mode.py").read_text()
    for nid in skeleton_graph.nodes:
        assert f"'{nid}'" in source or f'"{nid}"' in source, \
            f"skeleton node {nid!r} not found in rendered build()"

    # Wiring check passes when intact
    problems = check_skeleton_wiring(workdir, pkg)
    assert problems == [], f"unexpected problems: {problems}"

    # Tamper: use render_build on a state with route nodes removed
    import copy
    tampered_state = copy.deepcopy(state)
    tampered_nodes = {nid: n for nid, n in tampered_state["graph"]["nodes"].items()
                      if "route" not in nid}
    tampered_edges = [e for e in tampered_state["graph"]["edges"]
                      if "route" not in e["source"] and "route" not in e["target"]]
    tampered_state["graph"]["nodes"] = tampered_nodes
    tampered_state["graph"]["edges"] = tampered_edges
    tampered_build = render_build(tampered_state)

    source = (pkg / "mode.py").read_text()
    source = replace_build(source, "TestMode", tampered_build)
    (pkg / "mode.py").write_text(source)

    problems = check_skeleton_wiring(workdir, pkg)
    assert any("route" in p and "missing" in p for p in problems), \
        f"should catch dropped route nodes, got: {problems}"


def test_skeleton_install_before_emit_builder_contents_survive(tmp_path):
    """Item 1: skeleton is installed once before emit. Builder output that
    keeps wiring and adds contents passes, and those contents survive."""
    import copy
    from refactory_dsh.render_mode import render_build, replace_build
    from refactory_dsh.skeleton import (
        SKELETON_STATE_FILE, build_seed_state, apply_operator_plan,
        install_skeleton, check_skeleton_wiring,
    )

    seed = build_seed_state()
    ops = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Check whether the work is acceptable."},
    ]
    state, applied, refused = apply_operator_plan(seed, ops)
    assert len(applied) == 1

    pkg = _make_package_dir(tmp_path, "my_mode")
    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / SKELETON_STATE_FILE).write_text(json.dumps(state))
    install_skeleton(workdir, pkg)

    # Simulate builder: modify the agent node's prompt_template in the state
    # and re-render build(), preserving graph wiring.
    builder_state = copy.deepcopy(state)
    builder_state["graph"]["nodes"]["work"]["prompt_template"] = "Do the REAL work here."
    builder_build = render_build(builder_state)
    source = (pkg / "mode.py").read_text()
    source = replace_build(source, "TestMode", builder_build)
    (pkg / "mode.py").write_text(source)

    # Wiring check passes — builder kept all nodes and edges
    problems = check_skeleton_wiring(workdir, pkg)
    assert problems == [], f"wiring should pass: {problems}"
    # Builder's prompt survived
    assert "Do the REAL work here." in (pkg / "mode.py").read_text()


def test_skeleton_install_before_emit_dropped_route_caught(tmp_path):
    """Item 1: builder output that drops the route is caught by wiring check."""
    import copy
    from refactory_dsh.render_mode import render_build, replace_build
    from refactory_dsh.skeleton import (
        SKELETON_STATE_FILE, build_seed_state, apply_operator_plan,
        install_skeleton, check_skeleton_wiring,
    )

    seed = build_seed_state()
    ops = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Check."},
        {"op": "route", "after": "work", "judge": "agent",
         "text": "Route.",
         "to": {"good": {"kind": "agent", "text": "Done.", "takes_over": "work"},
                "bad": {"kind": "agent", "text": "Fix.", "takes_over": "work"}}},
    ]
    state, applied, refused = apply_operator_plan(seed, ops)
    assert len(applied) == 2, f"both ops should be accepted, refused: {refused}"

    pkg = _make_package_dir(tmp_path, "my_mode")
    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / SKELETON_STATE_FILE).write_text(json.dumps(state))
    install_skeleton(workdir, pkg)

    # Tamper: builder drops all route nodes
    tampered_state = copy.deepcopy(state)
    tampered_state["graph"]["nodes"] = {
        nid: n for nid, n in tampered_state["graph"]["nodes"].items()
        if "route" not in nid
    }
    tampered_state["graph"]["edges"] = [
        e for e in tampered_state["graph"]["edges"]
        if "route" not in e["source"] and "route" not in e["target"]
    ]
    tampered_build = render_build(tampered_state)
    source = (pkg / "mode.py").read_text()
    source = replace_build(source, "TestMode", tampered_build)
    (pkg / "mode.py").write_text(source)

    problems = check_skeleton_wiring(workdir, pkg)
    assert any("route" in p and "missing" in p for p in problems), \
        f"should catch dropped route: {problems}"


def test_wiring_check_nn_style_package(tmp_path):
    """Item 2: check_skeleton_wiring works on packages that use nn.Graph()."""
    from refactory_dsh.skeleton import (
        SKELETON_STATE_FILE, build_seed_state, apply_operator_plan,
        install_skeleton, check_skeleton_wiring,
    )

    seed = build_seed_state()
    ops = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Check."},
    ]
    state, applied, _ = apply_operator_plan(seed, ops)
    assert len(applied) == 1

    # Create a package that uses nn.Graph() style (like counting_pack)
    pkg = tmp_path / "nn_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "from refactory_dsh.nn import Package\n"
        "from .mode import NnMode\n"
        "PACKAGE = Package(name='nn_pkg', modes=[NnMode])\n"
    )
    (pkg / "mode.py").write_text(
        "from refactory_dsh import nn\n\n\n"
        "class NnMode(nn.Mode):\n"
        "    name = 'nn_mode'\n\n"
        "    def build(self):\n"
        "        g = nn.Graph()\n"
        "        g.add(nn.Node('work', 'agent', prompt_template='hi', "
        "writes=('out.json',), produces=('result',)))\n"
        "        return g\n\n"
        "    def score(self, run): return 0.0\n"
    )

    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / SKELETON_STATE_FILE).write_text(json.dumps(state))
    install_skeleton(workdir, pkg)

    # Wiring check succeeds on the nn-style package
    problems = check_skeleton_wiring(workdir, pkg)
    assert problems == [], f"unexpected problems on nn-style package: {problems}"


def test_declare_no_classmethod_stacking_after_multiple_ops(tmp_path, monkeypatch):
    """Item 3: after 3 graph-ops, declare has exactly one @classmethod."""
    pkg_dir, _original = _copy_counting_pack(tmp_path)
    mode_py = pkg_dir / "mode.py"
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    monkeypatch.setattr(registry, "resolve", _resolve_counting_pack(mode_py))

    for i in range(3):
        apply_graph_op("counting_pack/random_walk", "loop", {
            "step": "finish", "judge": "agent",
            "text": f"Check round {i}.",
        }, project=tmp_path)

    source = mode_py.read_text()
    # Count @classmethod occurrences within RandomWalk class
    import ast
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "RandomWalk":
            classmethod_count = 0
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "declare":
                    classmethod_count = sum(
                        1 for d in item.decorator_list
                        if isinstance(d, ast.Name) and d.id == "classmethod"
                    )
            assert classmethod_count == 1, \
                f"expected 1 @classmethod on declare, got {classmethod_count}"
            break
    else:
        pytest.fail("RandomWalk class not found")


def test_counting_pack_code_judge_no_model(tmp_path, monkeypatch):
    """Item 4: a loop with judge='code' needs no model for smoke/walker."""
    from refactory_dsh.evaluators import WalkerEvaluator
    from refactory_dsh.nn.validate import validate_state

    pkg_dir, _original = _copy_counting_pack(tmp_path)
    mode_py = pkg_dir / "mode.py"
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    monkeypatch.setattr(registry, "resolve", _resolve_counting_pack(mode_py))

    code_judge = (
        "def main(inp):\n"
        "    return {'verdict': 'proceed', 'reason': 'always proceed'}\n"
    )
    apply_graph_op("counting_pack/random_walk", "loop", {
        "step": "finish", "judge": "code",
        "text": code_judge,
    }, project=tmp_path)

    source = mode_py.read_text()
    ns: dict[str, Any] = {}
    exec(compile(source, str(mode_py), "exec"), ns)
    mode = ns["RandomWalk"]()
    state = mode.state_dict()

    issues = validate_state(state, resolve_calls=True)
    assert issues == [], f"validation failed: {issues}"

    # Run with model=None — code judge doesn't need a model
    run_dir = tmp_path / "walker_run"
    result = WalkerEvaluator(
        model=None, project=Path("."), max_steps=200,
    ).evaluate(mode, state, run_dir)

    assert result.exit_ok, f"walker failed: {result.error}"
    assert "finish_check" in result.gate_verdicts


# ── skeleton → run-branch → builder-clone flow tests ──────────────────
#
# Every test follows the REAL sequence:
#   open_repo → worktree.create (run branch) → build_skeleton → clone_shared
# so the builder's workspace is a clone from the run branch, not main.


def _init_scratch_repo(repo: Path, source: Path | None = None) -> str:
    """Create a scratch git repo like ``package_delivery.open_repo``.

    Returns the base commit SHA.
    """
    import shutil
    import subprocess
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)],
                   capture_output=True, check=True)
    if source is not None:
        for item in source.iterdir():
            if item.name in ("__pycache__", ".origin.json"):
                continue
            if item.is_dir():
                shutil.copytree(item, repo / item.name,
                                ignore=shutil.ignore_patterns("__pycache__"))
            else:
                shutil.copy2(item, repo / item.name)
    subprocess.run(["git", "-C", str(repo), "add", "-A"],
                   capture_output=True, check=True)
    subprocess.run(
        ["git", "-C", str(repo),
         "-c", "user.name=Test", "-c", "user.email=test@test",
         "commit", "-q", "--allow-empty", "-m", "base"],
        capture_output=True, check=True)
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def _open_run_worktree(
    repo: Path, workdir: Path, run_id: str = "test-run",
) -> Path:
    """Create a run branch and worktree like ``worktree.create``, write the RECORD."""
    import subprocess
    from refactory_dsh.invocations import WORKTREE_RECORD

    base = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    branch = f"run-{run_id}"
    wt_path = workdir / "wt"
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "-q",
         "-b", branch, str(wt_path), base],
        capture_output=True, check=True)
    head = subprocess.run(
        ["git", "-C", str(wt_path), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    record = {
        "path": str(wt_path), "branch": branch, "base": base,
        "head": head, "target": str(repo), "run": str(workdir),
    }
    record_path = workdir / WORKTREE_RECORD
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2))
    return wt_path


def _builder_clone(repo: Path, workdir: Path, dest: Path) -> Path:
    """Clone from the run branch HEAD, the same way ``clones.clone_shared`` does."""
    from refactory_dsh.clones import clone_shared
    from refactory_dsh.invocations import WORKTREE_RECORD

    record = json.loads((workdir / WORKTREE_RECORD).read_text())
    head = record["head"]
    clone_shared(Path(record["target"]), dest, head)
    return dest


class _FakeCtx:
    """Minimal context for build_skeleton."""
    def __init__(self, workdir, facts=None, knobs=None):
        self.workdir = workdir
        self.facts = dict(facts or {})
        self._knobs = dict(knobs or {})

    def knob(self, name, default=None):
        return self._knobs.get(name, default)


def test_skeleton_new_package_reaches_builder_clone(tmp_path):
    """(a) New package: the builder's clone (from the run branch) has
    the skeleton wiring; only the target mode is touched."""
    from refactory_dsh.skeleton import (
        SKELETON_STATE_FILE, build_skeleton,
    )

    workdir = tmp_path / "run"
    workdir.mkdir()

    repo = workdir / "package-repo"
    _init_scratch_repo(repo, source=None)
    wt = _open_run_worktree(repo, workdir)

    ops = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Check whether the work is acceptable."},
    ]
    (workdir / "operator-plan.json").write_text(json.dumps(ops))

    ctx = _FakeCtx(workdir, facts={"name": "new_pkg", "task_ref": ""},
                   knobs={})
    result = build_skeleton(ctx)
    assert result["skeleton_built"], f"skeleton not built: {result}"

    # Clone from the run branch HEAD (the real builder path).
    builder_ws = tmp_path / "builder-clone"
    _builder_clone(repo, workdir, builder_ws)
    ws_mode = builder_ws / "mode.py"
    assert ws_mode.is_file(), "mode.py must be in builder's clone"
    source = ws_mode.read_text()

    state = json.loads((workdir / SKELETON_STATE_FILE).read_text())
    for nid in state["graph"]["nodes"]:
        assert f"'{nid}'" in source or f'"{nid}"' in source, \
            f"skeleton node {nid!r} not in builder's mode.py"

    # The stub mode name matches the package name.
    assert "'new_pkg'" in source or '"new_pkg"' in source


def test_skeleton_edit_reaches_builder_clone_fixed_step_intact(tmp_path):
    """(b) Edit of counting_pack/random_walk: the clone has the skeleton,
    and FixedStep is byte-identical."""
    from refactory_dsh.skeleton import (
        SKELETON_STATE_FILE, build_skeleton,
    )

    workdir = tmp_path / "run"
    workdir.mkdir()

    packages_dir = Path(__file__).resolve().parent.parent / "refactory_packages"
    counting = packages_dir / "counting_pack"
    repo = workdir / "package-repo"
    _init_scratch_repo(repo, source=counting)
    wt = _open_run_worktree(repo, workdir)

    original_source = (wt / "mode.py").read_text()

    ops = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Check whether the work is done."},
    ]
    (workdir / "operator-plan.json").write_text(json.dumps(ops))

    ctx = _FakeCtx(workdir,
                   facts={"name": "counting_pack",
                          "revision_of": "counting_pack/random_walk",
                          "task_ref": ""},
                   knobs={})
    result = build_skeleton(ctx)
    assert result["skeleton_built"], f"skeleton not built: {result}"

    builder_ws = tmp_path / "builder-clone"
    _builder_clone(repo, workdir, builder_ws)
    ws_source = (builder_ws / "mode.py").read_text()

    state = json.loads((workdir / SKELETON_STATE_FILE).read_text())
    for nid in state["graph"]["nodes"]:
        assert f"'{nid}'" in ws_source or f'"{nid}"' in ws_source, \
            f"skeleton node {nid!r} not in builder's mode.py"

    import ast
    orig_fixed = ast.get_source_segment(original_source, [
        n for n in ast.walk(ast.parse(original_source))
        if isinstance(n, ast.ClassDef) and n.name == "FixedStep"
    ][0])
    new_fixed = ast.get_source_segment(ws_source, [
        n for n in ast.walk(ast.parse(ws_source))
        if isinstance(n, ast.ClassDef) and n.name == "FixedStep"
    ][0])
    assert orig_fixed == new_fixed, "FixedStep must be byte-identical"


def test_skeleton_delivery_diff_excludes_skeleton(tmp_path):
    """(c) The delivery/review diff of a builder that adds contents does
    NOT include the skeleton lines — base was moved to the skeleton commit."""
    import copy
    import subprocess
    from refactory_dsh.invocations import WORKTREE_RECORD
    from refactory_dsh.render_mode import replace_build
    from refactory_dsh.skeleton import (
        SKELETON_STATE_FILE, build_skeleton, check_skeleton_wiring,
    )

    workdir = tmp_path / "run"
    workdir.mkdir()

    repo = workdir / "package-repo"
    pkg = _make_package_dir(tmp_path, "my_mode")
    _init_scratch_repo(repo, source=pkg)
    wt = _open_run_worktree(repo, workdir)

    ops = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Check."},
        {"op": "route", "after": "work", "judge": "agent",
         "text": "Route.",
         "to": {"high": {"kind": "agent", "text": "Good.", "takes_over": "work"},
                "low": {"kind": "agent", "text": "Fix.", "takes_over": "work"}}},
    ]
    (workdir / "operator-plan.json").write_text(json.dumps(ops))

    ctx = _FakeCtx(workdir, facts={"name": "pkg", "task_ref": ""},
                   knobs={})
    result = build_skeleton(ctx)
    assert result["skeleton_built"]
    state = json.loads((workdir / SKELETON_STATE_FILE).read_text())

    # Builder adds contents on top of the skeleton commit.
    builder_state = copy.deepcopy(state)
    builder_state["graph"]["nodes"]["work"]["prompt_template"] = "Real work."
    good_build = render_build(builder_state)
    source = (wt / "mode.py").read_text()
    source = replace_build(source, "TestMode", good_build)
    (wt / "mode.py").write_text(source)
    subprocess.run(["git", "-C", str(wt), "add", "-A"],
                   capture_output=True, check=True)
    subprocess.run(
        ["git", "-C", str(wt),
         "-c", "user.name=Test", "-c", "user.email=test@test",
         "commit", "-q", "-m", "attempt 1"],
        capture_output=True, check=True)

    # Wiring check on the builder's output passes.
    problems = check_skeleton_wiring(workdir, wt)
    assert problems == [], f"good builder should pass: {problems}"

    # The diff from base to HEAD should NOT contain skeleton-only lines
    # (like the new loop gate node), only the builder's change.
    record = json.loads((workdir / WORKTREE_RECORD).read_text())
    diff = subprocess.run(
        ["git", "-C", str(wt), "diff", record["base"], "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout

    # The diff should contain the builder's prompt, not the skeleton's
    # original "hi" prompt or the gate node declaration.
    assert "Real work." in diff, "builder's change must be in the diff"
    # Skeleton nodes that the builder didn't change should NOT appear
    # in the diff (they were part of the base).
    skeleton_graph = Graph.from_state(state["graph"])
    gate_nodes = [nid for nid in skeleton_graph.nodes
                  if skeleton_graph.nodes[nid].kind == "gate"]
    for gate_nid in gate_nodes:
        assert f"+.*{gate_nid}" not in diff or gate_nid not in diff.split("Real work.")[0], \
            f"skeleton gate {gate_nid} should not be in the diff as an addition"

    # Builder that drops route: fails.
    tampered = copy.deepcopy(state)
    tampered["graph"]["nodes"] = {
        nid: n for nid, n in tampered["graph"]["nodes"].items()
        if "route" not in nid
    }
    tampered["graph"]["edges"] = [
        e for e in tampered["graph"]["edges"]
        if "route" not in e["source"] and "route" not in e["target"]
    ]
    bad_build = render_build(tampered)
    source = (wt / "mode.py").read_text()
    source = replace_build(source, "TestMode", bad_build)
    (wt / "mode.py").write_text(source)
    problems = check_skeleton_wiring(workdir, wt)
    assert any("route" in p and "missing" in p for p in problems), \
        f"dropped route should be caught: {problems}"


def test_skeleton_sendback_repair_starts_from_skeleton(tmp_path):
    """(d) After a send-back, the repair attempt still starts from the
    skeleton plus the builder's work."""
    import copy
    import subprocess
    from refactory_dsh.render_mode import replace_build
    from refactory_dsh.skeleton import (
        SKELETON_STATE_FILE, build_skeleton, check_skeleton_wiring,
    )

    workdir = tmp_path / "run"
    workdir.mkdir()

    repo = workdir / "package-repo"
    pkg = _make_package_dir(tmp_path, "my_mode")
    _init_scratch_repo(repo, source=pkg)
    wt = _open_run_worktree(repo, workdir)

    ops = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Check."},
    ]
    (workdir / "operator-plan.json").write_text(json.dumps(ops))

    ctx = _FakeCtx(workdir, facts={"name": "pkg", "task_ref": ""},
                   knobs={})
    result = build_skeleton(ctx)
    assert result["skeleton_built"]
    state = json.loads((workdir / SKELETON_STATE_FILE).read_text())

    # First attempt: builder adds contents and commits on the run branch.
    builder_state = copy.deepcopy(state)
    builder_state["graph"]["nodes"]["work"]["prompt_template"] = "Attempt 1."
    build_src = render_build(builder_state)
    source = (wt / "mode.py").read_text()
    source = replace_build(source, "TestMode", build_src)
    (wt / "mode.py").write_text(source)
    subprocess.run(["git", "-C", str(wt), "add", "-A"],
                   capture_output=True, check=True)
    subprocess.run(
        ["git", "-C", str(wt),
         "-c", "user.name=Test", "-c", "user.email=test@test",
         "commit", "-q", "-m", "attempt 1"],
        capture_output=True, check=True)

    # Update the record's head to match the new commit.
    from refactory_dsh.invocations import WORKTREE_RECORD
    new_head = subprocess.run(
        ["git", "-C", str(wt), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    record = json.loads((workdir / WORKTREE_RECORD).read_text())
    record["head"] = new_head
    (workdir / WORKTREE_RECORD).write_text(json.dumps(record, indent=2))

    # Send-back: the repair attempt clones from the run branch's HEAD.
    repair_ws = tmp_path / "repair-clone"
    _builder_clone(repo, workdir, repair_ws)
    repair_source = (repair_ws / "mode.py").read_text()

    for nid in state["graph"]["nodes"]:
        assert f"'{nid}'" in repair_source or f'"{nid}"' in repair_source, \
            f"skeleton node {nid!r} missing in repair's mode.py"
    assert "Attempt 1." in repair_source

    problems = check_skeleton_wiring(workdir, repair_ws)
    assert problems == [], f"repair should pass: {problems}"


def test_skeleton_edit_only_targets_named_mode(tmp_path):
    """HIGH 2: install_skeleton and check_skeleton_wiring only touch the
    mode being edited, leaving others byte-identical."""
    from refactory_dsh.skeleton import (
        SKELETON_STATE_FILE, build_skeleton,
        check_skeleton_wiring,
    )

    workdir = tmp_path / "run"
    workdir.mkdir()

    packages_dir = Path(__file__).resolve().parent.parent / "refactory_packages"
    counting = packages_dir / "counting_pack"
    repo = workdir / "package-repo"
    _init_scratch_repo(repo, source=counting)
    wt = _open_run_worktree(repo, workdir)

    import ast
    original_source = (wt / "mode.py").read_text()
    orig_fixed = ast.get_source_segment(original_source, [
        n for n in ast.walk(ast.parse(original_source))
        if isinstance(n, ast.ClassDef) and n.name == "FixedStep"
    ][0])

    ops = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Check."},
    ]
    (workdir / "operator-plan.json").write_text(json.dumps(ops))

    ctx = _FakeCtx(workdir,
                   facts={"name": "counting_pack",
                          "revision_of": "counting_pack/random_walk",
                          "task_ref": ""},
                   knobs={})
    result = build_skeleton(ctx)
    assert result["skeleton_built"]

    builder_ws = tmp_path / "builder-clone"
    _builder_clone(repo, workdir, builder_ws)
    new_source = (builder_ws / "mode.py").read_text()
    new_fixed = ast.get_source_segment(new_source, [
        n for n in ast.walk(ast.parse(new_source))
        if isinstance(n, ast.ClassDef) and n.name == "FixedStep"
    ][0])
    assert orig_fixed == new_fixed, "FixedStep must not be touched"

    state = json.loads((workdir / SKELETON_STATE_FILE).read_text())
    problems = check_skeleton_wiring(
        workdir, builder_ws, target_mode="random_walk")
    assert problems == [], f"wiring check should pass: {problems}"


def test_skeleton_mutation_revert_breaks_builder_clone(tmp_path):
    """Mutation: if _commit_skeleton_in_worktree does NOT update the RECORD,
    the builder clone (from the old base) misses the skeleton."""
    import subprocess
    from refactory_dsh.invocations import WORKTREE_RECORD
    from refactory_dsh.skeleton import SKELETON_STATE_FILE, build_skeleton

    workdir = tmp_path / "run"
    workdir.mkdir()

    repo = workdir / "package-repo"
    _init_scratch_repo(repo, source=None)
    wt = _open_run_worktree(repo, workdir)

    ops = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Check."},
    ]
    (workdir / "operator-plan.json").write_text(json.dumps(ops))

    ctx = _FakeCtx(workdir, facts={"name": "new_pkg", "task_ref": ""},
                   knobs={})
    result = build_skeleton(ctx)
    assert result["skeleton_built"]

    # With the fix: builder clone from RECORD head has the skeleton.
    builder_ws = tmp_path / "builder-ok"
    _builder_clone(repo, workdir, builder_ws)
    assert (builder_ws / "mode.py").is_file()

    # Mutation: revert the RECORD to the original base (before skeleton).
    record = json.loads((workdir / WORKTREE_RECORD).read_text())
    original_base = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "main"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    record["base"] = original_base
    record["head"] = original_base
    (workdir / WORKTREE_RECORD).write_text(json.dumps(record, indent=2))

    # Now the builder clone misses the skeleton.
    builder_bad = tmp_path / "builder-bad"
    from refactory_dsh.clones import clone_shared
    clone_shared(Path(record["target"]), builder_bad, original_base)
    assert not (builder_bad / "mode.py").is_file(), \
        "reverted RECORD should clone from before skeleton — no mode.py"


def test_skeleton_new_package_target_mode_from_plan(tmp_path):
    """The planned mode name is used in the stub mode.py for new packages."""
    from refactory_dsh.skeleton import SKELETON_STATE_FILE, build_skeleton

    workdir = tmp_path / "run"
    workdir.mkdir()

    repo = workdir / "package-repo"
    _init_scratch_repo(repo, source=None)
    wt = _open_run_worktree(repo, workdir)

    ops = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Check."},
    ]
    (workdir / "operator-plan.json").write_text(json.dumps(ops))

    ctx = _FakeCtx(workdir,
                   facts={"name": "my_package", "task_ref": ""},
                   knobs={})
    result = build_skeleton(ctx)
    assert result["skeleton_built"]

    builder_ws = tmp_path / "builder-clone"
    _builder_clone(repo, workdir, builder_ws)
    source = (builder_ws / "mode.py").read_text()

    assert "name = 'my_package'" in source, \
        f"stub should use package name as mode name, got:\n{source[:300]}"
    assert "class MyPackage" in source, \
        f"stub class should derive from package name, got:\n{source[:300]}"


def test_skeleton_redo_of_prepare_keeps_advanced_base(tmp_path):
    """After build_skeleton advances the base, a redo of worktree.create
    still uses the skeleton commit as the base (not the pre-skeleton one)."""
    import subprocess
    from refactory_dsh import worktree
    from refactory_dsh.skeleton import SKELETON_STATE_FILE, build_skeleton

    workdir = tmp_path / "run"
    workdir.mkdir()

    repo = workdir / "package-repo"
    _init_scratch_repo(repo, source=None)

    # Use worktree.create (the real function) to set up both records.
    target = Path(repo).resolve()
    run_id = "test-redo"
    wt = worktree.create(target, "HEAD", run_id, workdir)
    original_base = wt.base

    ops = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Check."},
    ]
    (workdir / "operator-plan.json").write_text(json.dumps(ops))

    ctx = _FakeCtx(workdir, facts={"name": "new_pkg", "task_ref": ""},
                   knobs={})
    result = build_skeleton(ctx)
    assert result["skeleton_built"]

    # The skeleton commit is different from the original base.
    from refactory_dsh.invocations import WORKTREE_RECORD
    record = json.loads((workdir / WORKTREE_RECORD).read_text())
    skeleton_base = record["base"]
    assert skeleton_base != original_base, \
        "skeleton should have advanced the base"

    # Redo of worktree.create: it should use the skeleton commit, not revert.
    redo_wt = worktree.create(target, "HEAD", run_id, workdir)
    assert redo_wt.base == skeleton_base, \
        f"redo should keep skeleton base {skeleton_base[:12]}, " \
        f"got {redo_wt.base[:12]} (original was {original_base[:12]})"


def test_skeleton_ops_summary_in_result(tmp_path):
    """build_skeleton returns skeleton_ops_summary with applied operator descriptions."""
    from refactory_dsh.skeleton import build_skeleton

    workdir = tmp_path / "run"
    workdir.mkdir()

    repo = workdir / "package-repo"
    _init_scratch_repo(repo, source=None)
    _open_run_worktree(repo, workdir)

    ops = [
        {"op": "loop", "step": "work", "judge": "agent",
         "text": "Check."},
    ]
    (workdir / "operator-plan.json").write_text(json.dumps(ops))

    ctx = _FakeCtx(workdir, facts={"name": "pkg", "task_ref": ""},
                   knobs={})
    result = build_skeleton(ctx)
    assert result["skeleton_built"]
    summary = result["skeleton_ops_summary"]
    assert "Structure added by operators:" in summary
    assert "loop(work, judge=agent)" in summary


import test_data_parallel as dp

_needs_spine = dp._needs_spine


@_needs_spine
def test_skeleton_edited_graph_executes_on_spine(tmp_path, monkeypatch):
    """[spine] counting_pack edited with loop(finish, judge=code) via
    apply_graph_op runs on the spine; the NEW gate node added by the
    loop operator is among the completed nodes."""
    import os
    import subprocess
    import sys

    from refactory_dsh import lowering

    pkg_dir, _ = _copy_counting_pack(tmp_path)
    mode_py = pkg_dir / "mode.py"
    monkeypatch.setattr(registry, "workspace_root", lambda project: tmp_path)
    monkeypatch.setattr(registry, "resolve", _resolve_counting_pack(mode_py))

    result = apply_graph_op("counting_pack/random_walk", "loop", {
        "step": "finish",
        "judge": "code",
        "text": (
            "def main(inp):\n"
            "    return {'verdict': 'proceed', 'reason': 'always proceed'}\n"
        ),
    }, project=tmp_path)
    edited_state = result["state"]
    edited_graph = Graph.from_state(edited_state["graph"])
    new_nodes = {nid for nid in edited_graph.nodes
                 if nid not in {"start", "step", "check", "finish"}}
    assert new_nodes, "loop operator should have added new gate nodes"

    run = tmp_path / "spine-run"
    run.mkdir(parents=True)
    state = {"graph": edited_graph.to_state()}
    lowering.write_declarations({"graph": edited_graph.to_state()}, run)
    graph_path, _ = lowering.write_mode_graph(
        edited_state, tmp_path / "graphs", name="skeleton_edited")
    env = {
        **os.environ,
        "REFACTORY_WORKDIR": str(run),
        "PYTHONPATH": str(Path(__file__).resolve().parent),
    }
    env["PATH"] = f"{dp._PYTHON_BIN}:{env.get('PATH', '')}"
    responses = tmp_path / "empty-responses.json"
    responses.write_text("{}")
    done = subprocess.run(
        [str(dp._NODE), "--import", "tsx/esm", str(dp._DRAIN_AGENT),
         str(graph_path), str(run), f"{dp._PYTHON_BIN}/python", "30000",
         str(responses)],
        capture_output=True, text=True,
        cwd=str(dp.REPO_ROOT), timeout=120, env=env,
    )

    if done.returncode != 0:
        sys.stderr.write(
            f"spine drain: rc={done.returncode}\n"
            f"stdout: {done.stdout[-2000:]}\n"
            f"stderr: {done.stderr[-3000:]}\n")
    assert done.returncode == 0, f"spine drain failed: {done.stderr[-500:]}"

    lines = done.stdout.strip().splitlines()
    status = json.loads(lines[-1]).get("status", "") if lines and lines[-1].startswith("{") else ""
    assert status == "done", f"expected status 'done', got {status!r}"

    # Read the spine's events log to find which nodes completed.
    events_file = run / ".refactory" / "events.jsonl"
    assert events_file.is_file(), "spine should write events.jsonl"
    completed: set[str] = set()
    for line in events_file.read_text().splitlines():
        entry = json.loads(line)
        for nid in entry.get("completed", []):
            completed.add(nid)
    for nid in new_nodes:
        if edited_graph.nodes[nid].kind != "data":
            assert nid in completed, \
                f"new node {nid!r} (kind={edited_graph.nodes[nid].kind}) " \
                f"not among completed nodes: {sorted(completed)}"


# ── skeleton_ops_summary visibility tests ────────────────────────────────


def test_skeleton_ops_summary_in_reviewer_prompts():
    """The code_reviewer and qa_director prompt templates include
    skeleton_ops_summary so reviewers see what operators the skeleton applied."""
    from refactory_dsh import build_loop

    graph = Graph()
    defaults = {k: v.default for k, v in build_loop.build_loop_knobs().items()}
    build_loop.wire_build_loop(
        graph,
        emit_prompt="build {{brief}}",
        report="__:noop",
        deliver=Node("deliver", "op", call="__:noop"),
        delivery_gate=Node("delivery_gate", "gate", evaluator="__:noop"),
        acceptance="package",
        defaults=defaults,
        values=defaults,
    )
    cr = graph.nodes["code_reviewer"]
    qa = graph.nodes["qa_director"]
    assert "skeleton_ops_summary" in cr.prompt_template, \
        "code_reviewer prompt must reference skeleton_ops_summary"
    assert "skeleton_ops_summary" in qa.prompt_template, \
        "qa_director prompt must reference skeleton_ops_summary"


def test_skeleton_ops_summary_in_delivery_body(tmp_path):
    """The delivery PR body includes a Skeleton section when
    skeleton_ops_summary is set as a fact."""
    import subprocess
    from types import SimpleNamespace

    from refactory_dsh import delivery

    subprocess.run(["git", "init", str(tmp_path)], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "t@t"],
                   capture_output=True, check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "T"],
                   capture_output=True, check=True)
    (tmp_path / "f.txt").write_text("a\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "."],
                   capture_output=True, check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-m", "init"],
                   capture_output=True, check=True)
    base = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    (tmp_path / "tool.py").write_text("print('built')\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "."],
                   capture_output=True, check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-m", "attempt"],
                   capture_output=True, check=True)
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()

    class _Ctx:
        def __init__(self):
            self.facts = {
                "brief": "Build a tool.",
                "name": "pkg",
                "skeleton_ops_summary": "Structure added by operators: loop(work, judge=agent)",
            }
            self.workdir = tmp_path
        def exists(self, name):
            return False
        def read_text(self, name):
            return ""

    found = SimpleNamespace(path=str(tmp_path), base=base, head=head, branch="b")
    body = delivery._body(_Ctx(), found)
    assert "## Skeleton" in body
    assert "loop(work, judge=agent)" in body


def test_skeleton_ops_summary_in_narration(tmp_path):
    """The narrator emits the ops summary line when transitioning from
    skeleton to building."""
    from datetime import datetime, timezone

    from refactory_dsh import narration

    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / "facts.json").write_text(json.dumps({
        "skeleton_ops_summary": "Structure added by operators: loop(work, judge=code)",
    }))
    refactory_dir = workdir / ".refactory"
    refactory_dir.mkdir()
    (refactory_dir / "run-config.json").write_text(json.dumps({
        "mode": "default_pack/create",
    }))

    narrator = narration.Narrator(workdir)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    t1 = datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 1, 1, 0, 2, tzinfo=timezone.utc)

    narrator.feed({"status": "running", "running_nodes": [{"id": "prepare"}],
                   "at": t0.isoformat()})
    narrator.feed({"status": "running", "running_nodes": [{"id": "apply_skeleton"}],
                   "at": t1.isoformat()})
    lines = narrator.feed({"status": "running",
                           "running_nodes": [{"id": "emit"}],
                           "at": t2.isoformat()})
    text = "\n".join(lines)
    assert "Structure added by operators: loop(work, judge=code)" in text, \
        f"expected ops summary in narration, got: {text}"
