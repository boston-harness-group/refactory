"""`writeback.write_back`: a winner's state written into its mode's code as the smallest
change -- an existing line edited in place, or a statement appended after the author's
construction -- and a winner the code cannot be made to build refused with the reason."""
from __future__ import annotations

import copy
import difflib
import textwrap
from typing import Any

import pytest

from refactory_dsh.code_edits import load_mode_from_source
from refactory_dsh.nn.knob import Knob
from refactory_dsh.writeback import WriteBackError, state_mismatch, write_back

SOURCE = textwrap.dedent('''\
    from refactory_dsh import nn
    from refactory_dsh.nn import Graph, Knob, Node


    class Toy(nn.Mode):
        name = "toy"

        @classmethod
        def declare(cls):
            return {
                "prompt": nn.Knob("Do it.", "str", description="prompt"),
                "tries": nn.Knob(2, "int", description="how many tries"),
            }

        def build(self):
            # The author's construction: one literal node, then a loop.
            graph = nn.Graph()
            graph.add(Node("start", "op", call="test_ops:step", writes=("task.json",)))
            for name in ("draft", "check"):
                graph.add(Node(name, "op", call="test_ops:step", writes=(f"{name}.json",)))
            graph.connect("start", "draft")
            graph.connect("draft", "check")
            return graph

        def score(self, run):
            return 0.0
''')


def _seed() -> dict[str, Any]:
    _mode, state = load_mode_from_source(SOURCE, "Toy")
    return copy.deepcopy(state)


def _written(state: dict[str, Any]) -> tuple[str, list[Any]]:
    out, changes = write_back(SOURCE, "Toy", state)
    _mode, built = load_mode_from_source(out, "Toy")
    assert state_mismatch(built, state) is None
    return out, changes


def _edited(state: dict[str, Any], *edits: dict[str, Any]) -> dict[str, Any]:
    """``state`` with ``edits`` applied as the loop applies them (on graph data)."""
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.core_ops import on_graph_data

    with on_graph_data():
        return nn_edits.apply_many(list(edits), state)


def _removed_lines(after: str) -> list[str]:
    return [line[1:] for line in difflib.unified_diff(SOURCE.splitlines(), after.splitlines(),
                                                      lineterm="", n=0)
            if line.startswith("-") and not line.startswith("---")]


def test_the_seed_itself_writes_nothing():
    out, changes = write_back(SOURCE, "Toy", _seed())
    assert changes == []
    assert "def build(self):" in out


def test_a_knob_default_is_changed_on_its_declaration_line():
    state = _seed()
    state["knobs"]["tries"]["value"] = 5
    out, changes = _written(state)
    assert [c.to_json() for c in changes] == [
        {"kind": "set_knob_default", "target": "tries", "tier": "in_place"}]
    assert len(_removed_lines(out)) == 1
    assert "nn.Knob(5," in out


def test_a_literal_edge_is_removed_in_place():
    state = _edited(_seed(), {"op": "remove_edge", "source": "draft", "target": "check"})
    _out, changes = _written(state)
    assert [(c.kind, c.tier) for c in changes] == [("remove_edge", "in_place")]


def test_a_field_of_a_loop_built_node_is_set_after_the_loop():
    """The loop stays as the author wrote it; the change is a statement after it."""
    state = _seed()
    state["graph"]["nodes"]["check"]["writes"] = ["verdict.json"]
    out, changes = _written(state)
    assert [(c.kind, c.target, c.tier) for c in changes] == [
        ("set_field", "check.writes", "appended")]
    assert 'for name in ("draft", "check"):' in out
    assert _removed_lines(out) == [] or all(
        "return graph" in line for line in _removed_lines(out))


def test_a_new_node_keeps_the_authors_build_and_its_comment():
    seed = _seed()
    node = {**seed["graph"]["nodes"]["check"], "id": "report", "writes": ["report.json"]}
    state = _edited(seed,
                    {"op": "add_node", "node": node, "position": {"detached": True}},
                    {"op": "add_edge", "source": "check", "target": "report"})
    out, changes = _written(state)
    assert {(c.kind, c.tier) for c in changes} == {("add_node", "appended"),
                                                    ("add_edge", "appended")}
    assert "# The author's construction: one literal node, then a loop." in out
    assert 'graph.add(Node("start", "op", call="test_ops:step", writes=("task.json",)))' in out


def test_a_new_agent_node_gets_its_system_prompt_knob_from_the_mode_not_the_patch():
    """An added agent's own system-prompt knob, bound as the mode binds it, is not
    declared again: the mode adds it when it builds the node."""
    state = _seed()
    seeded = load_mode_from_source(SOURCE.replace(
        'graph.connect("start", "draft")',
        'graph.add(Node("ask", "agent", prompt_template="Ask.", writes=("ask.json",)))\n'
        '        graph.connect("start", "draft")'), "Toy")[1]
    state["graph"]["nodes"]["ask"] = seeded["graph"]["nodes"]["ask"]
    state["knobs"]["ask__system_prompt"] = seeded["knobs"]["ask__system_prompt"]
    state = _edited(state, {"op": "add_edge", "source": "check", "target": "ask"})
    _out, changes = _written(state)
    assert "add_knob" not in {c.kind for c in changes}


def test_a_copied_agents_knob_that_says_whose_it_is_is_declared():
    """An agent node copied from another keeps the original's system-prompt knob spec;
    the mode would not make that knob by itself, so it is declared explicitly."""
    base = load_mode_from_source(SOURCE.replace(
        'graph.connect("start", "draft")',
        'graph.add(Node("ask", "agent", prompt_template="Ask.", writes=("ask.json",)))\n'
        '        graph.connect("start", "draft")'), "Toy")[1]
    state = copy.deepcopy(base)
    node = copy.deepcopy(state["graph"]["nodes"]["ask"])
    node["id"] = "ask2"
    node["writes"] = ["ask2.json"]
    node["knobs"] = [k.replace("ask__", "ask2__") for k in node["knobs"]]
    node["field_bindings"] = [[f, k.replace("ask__", "ask2__")]
                              for f, k in node["field_bindings"]]
    state["graph"]["nodes"]["ask2"] = node
    entry = copy.deepcopy(state["knobs"]["ask__system_prompt"])  # says "for ask"
    state["knobs"]["ask2__system_prompt"] = entry
    state = _edited(state, {"op": "add_edge", "source": "ask", "target": "ask2"})
    source = SOURCE.replace(
        'graph.connect("start", "draft")',
        'graph.add(Node("ask", "agent", prompt_template="Ask.", writes=("ask.json",)))\n'
        '        graph.connect("start", "draft")')
    out, changes = write_back(source, "Toy", state)
    assert ("add_knob", "ask2__system_prompt") in {(c.kind, c.target) for c in changes}
    _mode, built = load_mode_from_source(out, "Toy")
    assert state_mismatch(built, state) is None


def test_a_part_made_outside_build_is_refused_at_the_first_change_that_did_not_take():
    """The mode rewrites a field after build() has run, where no patch reaches: the
    writer stops when the same change comes round again, rather than writing it twice."""
    source = SOURCE.replace(
        "    def score(self, run):\n",
        "    def __init__(self, *args, **kwargs):\n"
        "        super().__init__(*args, **kwargs)\n"
        '        self._graph_state["nodes"]["check"]["writes"] = ["check.json"]\n\n'
        "    def score(self, run):\n", 1)
    assert source != SOURCE
    _mode, state = load_mode_from_source(source, "Toy")
    state = copy.deepcopy(state)
    state["graph"]["nodes"]["check"]["writes"] = ["verdict.json"]
    with pytest.raises(WriteBackError,
                       match="set_field check.writes: written, but the mode.s code still builds"):
        write_back(source, "Toy", state)


def test_a_knob_whose_spec_changed_beyond_its_default_is_refused():
    state = _seed()
    state["knobs"]["tries"]["spec"] = {**Knob(2, "int", description="other").spec()}
    with pytest.raises(WriteBackError, match="spec changed"):
        write_back(SOURCE, "Toy", state)
