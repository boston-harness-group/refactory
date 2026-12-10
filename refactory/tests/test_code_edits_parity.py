"""The code primitives and the graph primitives agree on the same edit: each case runs one edit
both ways (`nn.edits.apply` on the state, `code_edits.apply_code_op` on the code that
builds it) and asserts the same outcome, a refusal with the same reason or the same
state. Each case is one the structure fuzzer's long tier found the routes disagreeing on."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import structure_fuzz as sf  # noqa: E402

from refactory_dsh.code_edits import Refusal, apply_code_op  # noqa: E402
from refactory_dsh.nn import edits as nn_edits  # noqa: E402
from refactory_dsh.optim.base import candidate_id  # noqa: E402


def _seed(name: str):  # type: ignore[no-untyped-def]
    """The fuzz seed as a candidate that carries its mode's code, for the code primitives."""
    from conftest import seed_candidate

    mode_class = sf.seeds()[name].mode_class
    return seed_candidate(mode_class(), mode_class)


def _both(source: str, class_name: str, package: str, state: dict[str, Any],
          edit: dict[str, Any]) -> tuple[Any, Any]:
    """(graph outcome, code outcome): a state, or the refusal as ``"<code>: <message>"``."""
    try:
        graph: Any = nn_edits.apply(edit, state)
    except nn_edits.EditError as exc:
        graph = f"{exc.code}: {exc}"
    code = apply_code_op(source, class_name, edit, package=package)
    return graph, (f"{code.code}: {code.message}" if isinstance(code, Refusal) else code)


def _node(node_id: str) -> dict[str, Any]:
    return {"id": node_id, "kind": "op", "call": "structure_fuzz_graphs:step",
            "reads": [], "writes": [f"{node_id}.txt"]}


@pytest.mark.parametrize("seed, edit, reason", [
    # A taken id: refused as the primitive refuses it, before the code is written.
    ("fuzz_skip_path", {"op": "add_node", "node": _node("has_case"), "position": {"terminal": True}},
     "node 'has_case' already exists"),
    # "after" a step with two ways out: which one to splice is not the operator's call,
    # so it is refused, never left unconnected.
    ("fuzz_skip_path", {"op": "add_node", "node": _node("extra"),
                        "position": {"after": "has_case"}},
     "node 'has_case' has 2 out-edges, so 'after' does not say which one to splice"),
    # A position naming no step.
    ("fuzz_skip_path", {"op": "add_node", "node": _node("extra"),
                        "position": {"before": "nowhere"}},
     "no node 'nowhere'"),
])
def test_an_add_node_the_graph_primitive_refuses_the_code_route_refuses_alike(seed, edit,
                                                                             reason):
    parent = _seed(seed)
    graph, code = _both(parent.source, parent.class_name, parent.package, parent.state, edit)
    assert isinstance(graph, str) and reason in graph, graph
    assert isinstance(code, str) and reason in code, code
    # The same rule refuses it: the same code, not a later load failure.
    assert code.split(":")[0] == graph.split(":")[0], (graph, code)


def test_removing_a_knob_the_class_overrides_removes_the_parents_declaration_too():
    """``gather_task`` is declared by the seed's parent class. Once an edit sets it, the
    class declares its own copy; removing the knob then removes the knob, as the graph
    primitive does, never puts the parent's version back."""
    parent = _seed("fuzz_tool_step")
    assert "gather_task" in parent.state["knobs"] and "gather_task" not in parent.source
    value = parent.state["knobs"]["gather_task"]["value"] + "\nAlso, edit 1."
    first = apply_code_op(parent.source, parent.class_name,
                          {"op": "set_knob", "name": "gather_task", "value": value},
                          package=parent.package)
    assert not isinstance(first, Refusal), first
    graph, code = _both(first.source, parent.class_name, parent.package, first.state,
                        {"op": "remove_knob", "name": "gather_task"})
    assert not isinstance(graph, str) and not isinstance(code, str), (graph, code)
    assert "gather_task" not in graph["knobs"]
    assert "gather_task" not in code.state["knobs"]
    assert candidate_id(code.state) == candidate_id(graph)


@pytest.mark.parametrize("position", ["before", "after"])
def test_a_data_node_placed_at_its_own_pass_keeps_the_entry_and_exit_it_names(position):
    """A data node added before the step it names as its pass's entry (or after the step
    it names as its exit) keeps that step: a data node is never its own entry or exit."""
    parent = _seed("fuzz_data_pass")
    items = parent.state["graph"]["nodes"]["items"]
    entry, exit_ = items["subgraph_entry"], items["subgraph_exit"]
    node = {"id": "again", "kind": "data", "subgraph_entry": entry, "subgraph_exit": exit_,
            "task_ref": items.get("task_ref"), "writes": ["again_item.json"]}
    target = entry if position == "before" else exit_
    graph, code = _both(parent.source, parent.class_name, parent.package, parent.state,
                        {"op": "add_node", "node": node, "position": {position: target}})
    assert not isinstance(graph, str) and not isinstance(code, str), (graph, code)
    for state in (graph, code.state):
        again = state["graph"]["nodes"]["again"]
        assert (again["subgraph_entry"], again["subgraph_exit"]) == (entry, exit_)
    assert candidate_id(code.state) == candidate_id(graph)
