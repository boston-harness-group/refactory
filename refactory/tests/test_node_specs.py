"""The edited graph's nodes in full, and the node schemas, in the optimizer's prompt.

A structure edit needs a whole node object. ``ProposalContext.render()`` shows each
node of the edited graph in node-state form (long texts clipped, bound knobs named),
a schema per node kind generated from ``Node`` and its validator, and which edit
fields take a node. Each test fails when the behaviour it names is reverted.
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.loop import Loop, LoopConfig
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.nn import node_schema, validate_state
from refactory_dsh.nn.graph import GATE_KINDS, NODE_KINDS, GraphError, Node
from refactory_dsh.optim import ProposalContext
from refactory_packages.livemath.skill_graph import SkillGraph

MODE = "livemath/skill_graph"


def _prompt(tmp_path: Path) -> str:
    loop = Loop(MODE, LoopConfig(runs_root=tmp_path / "run", optimizer="random"), project=Path("."))
    loop.init()  # the seed is the mode's code: the request describes what that code builds
    return loop._context().render()


def _rendered_node(text: str, node_id: str) -> dict[str, Any]:
    match = re.search(rf"#### `{re.escape(node_id)}` \(\w+\)\n```json\n(.*?)\n```", text, re.S)
    assert match, node_id
    return json.loads(match.group(1))


def _copyable(state: dict[str, Any], knobs: dict[str, Any]) -> dict[str, Any]:
    """A node state as the prompt shows it: a bound field as a pointer to its knob (whose
    text the request shows once, under the settings), and no bindings (nor the bound
    knobs) to copy."""
    bound = {field: knob for field, knob in state.get("field_bindings") or ()}
    shown = {k: v for k, v in state.items() if k != "field_bindings"}
    shown["knobs"] = [k for k in state["knobs"] if k not in bound.values()]
    for field, knob in bound.items():
        assert knob in knobs
        shown[field] = nn_edits.KNOB_POINTER.format(knob=knob)
    return shown


def test_the_loop_shows_every_node_of_the_graph_in_full(tmp_path):
    """Through the loop: each skill_graph node's state, reads, writes, produces,
    knobs and prompts included, as add_node takes it."""
    text = _prompt(tmp_path)
    state = SkillGraph().state_dict()
    assert "### Each node in full" in text
    for node_id, node in state["graph"]["nodes"].items():
        assert _rendered_node(text, node_id) == _copyable(node, state["knobs"]), node_id


def test_a_bound_field_points_to_its_knob_whose_current_text_is_shown_once():
    """After set_knob on compare's system-prompt knob, the request shows the new prompt
    once (under the settings), the compare node points to that knob, and a copy keeping
    the pointer gets the knob's current text."""
    new = "NEW COMPARE PROMPT\n" + "Weigh every option against the question. " * 4
    state = nn_edits.apply({"op": "set_knob", "name": "compare__system_prompt",
                            "value": new}, SkillGraph().state_dict())
    described = SkillGraph(state=state).describe()
    text = ProposalContext(
        knobs=[{"name": name, **spec} for name, spec in described["knobs"].items()],
        node_states=list(state["graph"]["nodes"].values())).render()
    node = _rendered_node(text, "compare")
    assert node["system_prompt_template"] == nn_edits.KNOB_POINTER.format(
        knob="compare__system_prompt")
    assert text.count(new.strip()) == 1  # the pipeline view quotes only its opening words
    assert "field_bindings" not in node
    node.update(id="compare_check", writes=["compare_check_notes.txt"])
    built = nn_edits.apply({"op": "insert_after", "target": "compare", "node": node}, state)
    copied = built["graph"]["nodes"]["compare_check"]
    bound = dict(copied.get("field_bindings") or ())
    value = (built["knobs"][bound["system_prompt_template"]]["value"]
             if "system_prompt_template" in bound else copied["system_prompt_template"])
    assert value == new


def test_a_pointer_to_a_knob_the_graph_lacks_is_refused():
    node = {"id": "x", "kind": "agent",
            "system_prompt_template": nn_edits.KNOB_POINTER.format(knob="no_such_knob")}
    with pytest.raises(nn_edits.EditError, match="no_such_knob"):
        nn_edits.apply({"op": "insert_after", "target": "compare", "node": node},
                       SkillGraph().state_dict())


def test_a_copied_node_is_accepted_by_insert_after_and_validates(tmp_path):
    """A node copied from the prompt with a new id and output is spliced in by
    insert_after on the real graph, and the result passes validation."""
    text = _prompt(tmp_path)
    copy = _rendered_node(text, "compare")
    copy.update(id="compare_check", writes=["compare_check_notes.txt"])
    mode = SkillGraph()
    state = nn_edits.apply({"op": "insert_after", "target": "compare", "node": copy},
                           mode.state_dict())
    assert "compare_check" in state["graph"]["nodes"]
    assert validate_state(state, invariants=mode.invariants(), resolve_calls=True) == []


class _SystemLog:
    """A scripted model for skill_graph that logs each step's system prompt."""

    def __init__(self, log: list[tuple[str, str]] | None = None, node: str = "") -> None:
        self.log = [] if log is None else log
        self.node = node

    def for_node(self, node_id: str, role: str = "") -> "_SystemLog":
        return _SystemLog(self.log, node_id)

    def with_tool_policy(self, policy: str) -> "_SystemLog":
        return self

    def with_wall(self, wall: Any) -> "_SystemLog":
        return self

    def with_budget(self, budget: Any) -> "_SystemLog":
        return self

    def context(self) -> dict:
        return {}

    def route(self) -> dict:
        return {"worker_backend": "dsh"}

    def complete(self, prompt: str, *, system: str = "", **_: Any) -> str:
        self.log.append((self.node, system))
        return "<answer>B</answer>" if self.node == "decide" else f"{self.node} notes"


def test_an_inserted_copy_runs_its_own_prompt_on_its_own_knob(tmp_path, monkeypatch):
    """End to end on the real skill_graph: a copy of compare inserted with its own
    system prompt gets its own verify__system_prompt knob holding that prompt, and
    the run sends that prompt; a copy that keeps compare's binding is refused."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_livemath_blocks import _patch_task

    copy = _rendered_node(_prompt(tmp_path), "compare")
    copy.update(id="verify", writes=["verify_notes.txt"],
                system_prompt_template="VERIFY SYSTEM PROMPT")
    state = nn_edits.apply({"op": "insert_after", "target": "compare", "node": copy},
                           SkillGraph().state_dict())
    assert state["knobs"]["verify__system_prompt"]["value"] == "VERIFY SYSTEM PROMPT"
    # Its task text (prompt_template) is a knob of its own too, for a later set_knob.
    assert state["knobs"]["verify__task"]["value"] == copy["prompt_template"]
    assert state["graph"]["nodes"]["verify"]["field_bindings"] == [
        ["system_prompt_template", "verify__system_prompt"], ["prompt_template", "verify__task"]]
    assert validate_state(state, invariants=SkillGraph().invariants(), resolve_calls=True) == []
    _patch_task(monkeypatch)
    model = _SystemLog()
    (tmp_path / "pass").mkdir()
    result = SkillGraph(state=state).run(tmp_path / "pass", model=model)
    assert result.exit_ok, result.error
    assert {system for node, system in model.log if node == "verify"} == {"VERIFY SYSTEM PROMPT"}

    shared = dict(copy, id="verify2", knobs=[*copy["knobs"], "compare__system_prompt"],
                  field_bindings=[["system_prompt_template", "compare__system_prompt"]])
    with pytest.raises(nn_edits.EditError, match="binds knob 'compare__system_prompt', which "
                       "node 'compare' owns") as refused:
        nn_edits.apply({"op": "insert_after", "target": "compare", "node": shared},
                       SkillGraph().state_dict())
    assert refused.value.code == "E-binding"


def test_a_duplicate_gets_its_own_knob_at_the_originals_value():
    state = nn_edits.apply({"op": "set_knob", "name": "compare__system_prompt",
                            "value": "CURRENT COMPARE PROMPT"}, SkillGraph().state_dict())
    out = nn_edits.apply({"op": "duplicate", "target": "compare", "new_id": "compare2"}, state)
    assert out["knobs"]["compare2__system_prompt"]["value"] == "CURRENT COMPARE PROMPT"
    assert out["graph"]["nodes"]["compare2"]["field_bindings"] == [
        ["system_prompt_template", "compare2__system_prompt"], ["prompt_template", "compare2__task"]]
    assert "compare__system_prompt" not in out["graph"]["nodes"]["compare2"]["knobs"]
    assert out["knobs"]["compare__system_prompt"] == state["knobs"]["compare__system_prompt"]
    # The copy writes compare's notes file again without reading it, so compare's own
    # notes are lost (V19); that is the only thing the validator says.
    issues = validate_state(out, invariants=SkillGraph().invariants(), resolve_calls=True)
    assert [(i.code, i.node) for i in issues] == [("V19", "compare")]


@pytest.mark.parametrize("text, reason", [
    ("keep this\n[... 412 characters omitted ...]\nand this", "clipped text"),
    ("Answer {{question", "never closed"),
])
def test_a_node_carrying_a_clipped_or_broken_text_is_refused(tmp_path, text, reason):
    copy = _rendered_node(_prompt(tmp_path), "compare")
    copy.update(id="verify", writes=["verify_notes.txt"], prompt_template=text)
    with pytest.raises(nn_edits.EditError, match=reason) as refused:
        nn_edits.apply({"op": "insert_after", "target": "compare", "node": copy},
                       SkillGraph().state_dict())
    assert refused.value.code == "E-node-text"


def test_long_texts_are_clipped_with_the_bound_knob_named_and_the_cap_holds():
    mode = SkillGraph()
    states = list(mode.state_dict()["graph"]["nodes"].values())
    # Bound texts point to their knob and are never clipped; an unbound long text is.
    bare = [{**s, "field_bindings": []} for s in states]
    clipped = ProposalContext(node_states=bare, node_spec_text_chars=300).render()
    assert "`system_prompt_template` is clipped here (" in clipped and "do not copy it" in clipped
    assert "characters omitted" in clipped
    assert "must not be copied" in clipped

    def section(text: str) -> str:
        start = text.index("### Each node in full")
        return text[start:text.index("\n### The rules the validator checks", start)]

    full = len(section(ProposalContext(node_states=states).render()))
    for cap in range(full - 4000, full + 1, 251):
        assert len(section(ProposalContext(node_states=states, node_spec_section_chars=cap)
                           .render())) <= cap, cap
    tight = ProposalContext(node_states=states, node_spec_section_chars=12000).render()
    assert "not shown in full to stay within 12000 characters:" in tight
    assert "### Node schemas" in tight, "the schemas stay when nodes are left out"


def test_the_schema_covers_every_kind_and_its_examples_are_valid_nodes():
    schema = node_schema.node_schema()
    expected = [k for k in NODE_KINDS if k != "gate"] + [f"gate ({g})" for g in GATE_KINDS]
    assert sorted(schema) == sorted(expected)
    for name, entry in schema.items():
        Node.from_state(entry["example"])  # a valid node, as add_node would build it
        assert {"id", "kind"} <= set(entry["required"])
    assert "call" in schema["op"]["required"] and "prompt_template" in schema["agent"]["required"]
    assert {"subgraph_entry", "subgraph_exit"} <= set(schema["data"]["required"])
    assert "targets" in schema["fork"]["required"] and "targets" in schema["agent"]["refused"]
    assert "evaluator" in schema["gate (fn)"]["required"]
    assert "evaluator" in schema["gate (user)"]["refused"]
    assert "gate_kind" in schema["gate (agent)"]["required"]
    assert "retry" in schema["agent"]["optional"] and "retry" in schema["op"]["refused"]
    meanings = node_schema.field_meanings()
    assert all(meanings.get(f.name) for f in dataclasses.fields(Node)), "every field has a meaning"
    text = "\n".join(node_schema.render_schema())
    assert "(rule V8), so a new op or fn-gate node reuses a callable an existing node" in text
    assert "or is one of the generic ones in `refactory_dsh.snippet`" in text
    assert "`gate (user)`: required id, kind, gate_kind" in text


def test_the_schema_is_generated_from_the_node_definition(monkeypatch):
    """A field added to the node, with a rule that requires it for ops, shows up as
    required for ops, with its comment as its meaning."""

    @dataclasses.dataclass
    class Extended(Node):
        #: A field added only in this test.
        flavour: str = ""

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.kind == "op" and not self.flavour:
                raise GraphError(f"op node {self.id!r} declares no flavour")

    monkeypatch.setattr(node_schema, "Node", Extended)
    node_schema.node_schema.cache_clear()
    node_schema.field_meanings.cache_clear()
    try:
        assert "flavour" in node_schema.node_schema()["op"]["required"]
        assert "flavour" in node_schema.node_schema()["agent"]["optional"]
        assert node_schema.field_meanings()["flavour"] == "A field added only in this test."
    finally:
        node_schema.node_schema.cache_clear()
        node_schema.field_meanings.cache_clear()


def test_a_kind_the_schema_cannot_probe_does_not_break_the_request(monkeypatch):
    """A refusal that names no field: that kind says to see the validator, and the
    rest of the schema still renders."""

    @dataclasses.dataclass
    class Odd(Node):
        def __post_init__(self) -> None:
            super().__post_init__()
            if self.kind == "join":
                raise GraphError("an odd rule")

    monkeypatch.setattr(node_schema, "Node", Odd)
    node_schema.node_schema.cache_clear()
    node_schema.field_meanings.cache_clear()
    try:
        text = "\n".join(node_schema.render_schema())
        assert "`join`: required fields: see the validator" in text
        assert "`op`: required id, kind, call" in text
    finally:
        node_schema.node_schema.cache_clear()
        node_schema.field_meanings.cache_clear()


def test_catalogue_rows_say_which_fields_take_a_node():
    catalogue = [op for op in nn_edits.catalogue("broad")
                 if op["op"] in ("insert_after", "split", "loop", "add_node", "bypass")]
    text = ProposalContext(catalogue=catalogue).render()
    # Written-out operations are table rows; a core operator is its one line.
    rows = {line.split("|")[1].strip(): line for line in text.splitlines()
            if line.startswith("| ") and line.split("|")[1].strip() in
            ("insert_after", "add_node", "bypass")}
    rows |= {name: line for line in text.splitlines() for name in ("split", "loop")
             if line.startswith(f"- `{name}` (")}
    assert "node: a full node object (see the node schemas below)" in rows["insert_after"]
    assert "node: a full node object" in rows["add_node"]
    # A core operator's line is its one-line form only: no node object, no written-out
    # form (the lead says "the system does the wiring").
    assert "into: one or two steps, each like {kind, text, sees}" in rows["split"]
    for name in ("split", "loop"):
        assert "node object" not in rows[name] and "written out" not in rows[name], rows[name]
    assert rows["loop"].startswith("- `loop` (step, back_to, judge, text, sees, max_iterations, "
                                   "id, context): ")
    assert rows["split"].startswith("- `split` (step, into: one or two steps, each like "
                                    "{kind, text, sees}, context): ")
    assert "full node object" not in rows["bypass"]


def test_a_prompt_with_json_braces_is_accepted(tmp_path):
    """Nested JSON in a prompt (`}}` with no `{{`) is not a broken template slot."""
    copy = _rendered_node(_prompt(tmp_path), "compare")
    copy.update(id="verify", writes=["verify_notes.txt"],
                prompt_template='{{compare_prompt}}\nReply as {"a": {"b": 1}}')
    state = nn_edits.apply({"op": "insert_after", "target": "compare", "node": copy},
                           SkillGraph().state_dict())
    assert state["graph"]["nodes"]["verify"]["prompt_template"].endswith('{"b": 1}}')


def _with_verify(tmp_path: Path) -> dict[str, Any]:
    copy = _rendered_node(_prompt(tmp_path), "compare")
    copy.update(id="verify", writes=["verify_notes.txt"],
                system_prompt_template="VERIFY SYSTEM PROMPT")
    return nn_edits.apply({"op": "insert_after", "target": "compare", "node": copy},
                          SkillGraph().state_dict())


def test_removing_a_node_takes_its_own_knob_and_leaves_declared_ones(tmp_path):
    """An added node's own knob goes with it, so the id can be added again; a
    declared knob only the removed node read stays, and setting it is refused."""
    state = _with_verify(tmp_path)
    removed = nn_edits.apply({"op": "bypass", "target": "verify"}, state)
    assert "verify__system_prompt" not in removed["knobs"]
    assert validate_state(removed, invariants=SkillGraph().invariants(), resolve_calls=True) == []
    again = nn_edits.apply({"op": "insert_after", "target": "compare",
                            "node": state["graph"]["nodes"]["verify"] | {"field_bindings": [],
                            "knobs": ["max_completion_tokens"]}}, removed)
    assert again["knobs"]["verify__system_prompt"]["value"] == "VERIFY SYSTEM PROMPT"

    orphaned = nn_edits.apply({"op": "remove_node", "id": "decide_prompt"},
                              SkillGraph().state_dict())
    assert "decide_task" in orphaned["knobs"], "a declared knob is never dropped by an edit"
    with pytest.raises(nn_edits.EditError, match="read by no node") as refused:
        nn_edits.apply({"op": "set_knob", "name": "decide_task", "value": "x"}, orphaned)
    assert refused.value.code == "E-knob"


def test_a_new_node_may_not_bind_a_knob_another_node_reads(tmp_path):
    """compare_task is read (not bound) by prepare-side nodes; binding it is refused."""
    state = SkillGraph().state_dict()
    readers = SkillGraph().graph().knob_consumers()
    knob = "compare_task"
    assert knob in readers, "setup: another node reads it"
    copy = _rendered_node(_prompt(tmp_path), "compare")
    copy.update(id="verify", writes=["verify_notes.txt"], knobs=[*copy["knobs"], knob],
                field_bindings=[["prompt_template", knob]])
    with pytest.raises(nn_edits.EditError, match=f"binds knob '{knob}', which node .* reads"):
        nn_edits.apply({"op": "insert_after", "target": "compare", "node": copy}, state)


def test_lowering_binds_an_added_agents_own_system_prompt_knob(tmp_path):
    """The spine's graph for a state with an edit-added agent node: lowering succeeds
    and the node's system prompt is its own knob's value."""
    from refactory_dsh import lowering

    state = _with_verify(tmp_path)
    state = nn_edits.apply({"op": "set_knob", "name": "verify__system_prompt",
                            "value": "TUNED VERIFY PROMPT"}, state)
    path, _workflow = lowering.write_mode_graph(state, tmp_path / "lowered", name="verify-graph")
    text = path.read_text()
    assert "TUNED VERIFY PROMPT" in text
    lowered = json.loads(text)
    found = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if value.get("id") == "verify":
                found.append(value)
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(lowered)
    nodes = [node for node in found if "kind" in node or "reads" in node]
    assert nodes and all("TUNED VERIFY PROMPT" in json.dumps(n) and "VERIFY SYSTEM PROMPT"
                         not in json.dumps(n) for n in nodes), nodes


def test_the_spine_runs_an_added_agent_node(tmp_path):
    """The real spine drain runs the edited skill_graph: the added node is called on
    every item, and the pass completes."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_livemath_blocks import NODE, REPO_ROOT, _spine

    if NODE is None or not (REPO_ROOT / "packages/workflow/workflow-spine/node_modules/@deepseek-ai/cordis").exists():
        pytest.skip("the spine drain needs Node and the installed workspace")
    state = _with_verify(tmp_path)
    graph = SkillGraph(state=state).graph()
    answers = {"compare": "compare notes", "verify": "verify notes", "precision": "p notes",
               "hypotheses": "h notes", "decide": "<answer>B</answer>"}
    rc = _spine(graph, tmp_path / "spine", tmp_path, agent_responses=answers, mode_state=state)
    assert rc == 0
    records = json.loads((tmp_path / "spine" / "item_records.json").read_text())
    assert records and all("verify" in [e.get("node") for e in r.get("exchanges") or ()]
                           for r in records)


def test_a_new_agents_task_text_is_a_knob_the_next_round_can_move(tmp_path):
    """A new agent's prompt_template is bound to its own `<id>__task` knob holding the
    text the edit gave it, as its system prompt is to `<id>__system_prompt`: the next
    round's request lists the knob, a set_knob moves it, and the run sends the new text.
    Removing the node removes both knobs."""
    from refactory_dsh.nn.graph import Graph

    copy = _rendered_node(_prompt(tmp_path), "compare")
    copy.update(id="verify", writes=["verify_notes.txt"], prompt_template="CHECK {{compare_prompt}}")
    state = nn_edits.apply({"op": "insert_after", "target": "compare", "node": copy},
                           SkillGraph().state_dict())
    assert state["knobs"]["verify__task"]["value"] == "CHECK {{compare_prompt}}"
    knobs = SkillGraph(state=state).describe()["knobs"]
    assert "verify__task" in knobs and not knobs["verify__task"]["frozen"]
    listed = ProposalContext(knobs=[{"name": n, **k} for n, k in knobs.items()]).render()
    parameters = listed[listed.index("## Each step's settings"):].split("\n## ", 1)[0]
    assert "| verify__task |" in parameters
    moved = nn_edits.apply({"op": "set_knob", "name": "verify__task",
                            "value": "RECHECK {{compare_prompt}}"}, state)
    assert validate_state(moved, invariants=SkillGraph().invariants(), resolve_calls=True) == []
    graph = Graph.from_state(moved["graph"])
    assert graph.nodes["verify"].bound("prompt_template", {
        n: e["value"] for n, e in moved["knobs"].items()}) == "RECHECK {{compare_prompt}}"
    gone = nn_edits.apply({"op": "remove_node", "id": "verify"}, moved)
    assert not [k for k in gone["knobs"] if k.startswith("verify__")]


def test_the_schemas_kinds_column_names_only_kinds_a_field_applies_to():
    """The kinds column is what the validator accepts a field on, limited to the kinds the
    field's own comment says it applies to: a field a kind accepts but ignores (a
    gate_kind on an op) is not offered for it. max_iterations is the gate's, as both
    runtimes count it (the walker's ``_count_retry``, the spine's ``reloopCap``)."""
    from refactory_dsh.nn import node_schema

    text = "\n".join(node_schema.render_schema())
    rows = {line.split(" | ")[0][2:]: line.split(" | ") for line in text.splitlines()
            if line.startswith("| ") and not line.startswith("| field")}
    gates = "gate (fn), gate (user), gate (agent)"
    assert rows["gate_kind"][3] == gates and rows["max_iterations"][3] == gates
    assert "counted at the gate" in rows["max_iterations"][4]
    assert rows["evaluator"][3] == "gate (fn)" and rows["prompt_template"][3] == "agent"
    assert rows["subgraph_entry"][3] == "data" and rows["call"][3] == "op"
    applies = node_schema.field_kinds()
    for name, cells in rows.items():
        named = {k.split(" ")[0] for k in cells[3].split(", ")} if cells[3] != "all" else None
        assert named is None or named <= set(applies[name]), (name, cells[3])


def test_every_field_names_its_kinds_and_a_lost_prefix_is_loud(monkeypatch):
    """Every field's kinds are non-empty; the gate-only fields are the gate's; a comment
    that loses its kind prefix fails instead of widening the field to every kind."""
    import inspect

    from refactory_dsh.nn import node_schema
    from refactory_dsh.nn.graph import Node

    applies = node_schema.field_kinds()
    assert all(applies[f.name] for f in dataclasses.fields(Node))
    for name in ("gate_kind", "on_exhausted", "evaluator"):
        assert applies[name] == ("gate",), name
    source = inspect.getsource(Node)
    lost = source.replace("#: `op`: ", "#: ", 1)
    assert lost != source
    node_schema.field_kinds.cache_clear()
    monkeypatch.setattr(node_schema.inspect, "getsource", lambda _obj: lost)
    try:
        with pytest.raises(ValueError, match="names no kind, but EVERY_KIND_FIELDS omits"):
            node_schema.field_kinds()
    finally:
        monkeypatch.undo()
        node_schema.field_kinds.cache_clear()


def test_each_minimal_example_shows_only_its_kind_s_fields():
    from refactory_dsh.nn import node_schema

    applies = node_schema.field_kinds()
    text = "\n".join(node_schema.render_schema())
    for name, entry in node_schema.node_schema().items():
        if entry.get("example") is None:
            continue
        kind = name.split(" ", 1)[0]
        line = text.split(f"`{name}`: required", 1)[1].splitlines()[1].strip("`")
        shown = json.loads(line)
        assert all(kind in applies[field] or field in entry["set"] for field in shown), (
            name, [f for f in shown if kind not in applies[f]])
    assert '"prompt_template"' not in text.split("`op`: required", 1)[1].splitlines()[1]
