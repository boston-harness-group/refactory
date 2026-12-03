"""Lowering a mode state to refactory's IR, and the runner that executes a node.

The DSH issue: the IR is the seam between a mode's state dict and the runtime that
walks it. These are the fast checks; the end-to-end one is the equivalence test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import lowering, registry
from refactory_dsh.lowering import LoweringError
from refactory_dsh.nn import Graph, Node, validate_state

MODE = "circle_packing/adaptive"


def _state() -> dict:
    _package, mode_class = registry.resolve(Path("."), MODE)
    return mode_class().state_dict()


# ── the graph ──────────────────────────────────────────────────────────────
def test_a_mode_lowers_to_valid_ir():
    state = _state()
    issues = validate_state(state)
    assert not issues, f"the state has validation issues: {issues}"
    workflow = lowering.to_workflow(state, name=MODE)
    from refactory_dsh.ir import Workflow
    reconstructed = Workflow.from_dict(workflow.to_dict())
    assert sorted(reconstructed.nodes) == sorted(workflow.nodes)
    for edge in reconstructed.edges:
        assert edge.source in reconstructed.nodes, (
            f"edge source {edge.source!r} not in nodes"
        )
        assert edge.target in reconstructed.nodes, (
            f"edge target {edge.target!r} not in nodes"
        )


def test_every_node_survives_with_its_declarations():
    state = _state()
    workflow = lowering.to_workflow(state, name=MODE)
    graph = Graph.from_state(state["graph"])
    assert sorted(workflow.nodes) == sorted(graph.nodes)
    for node_id, node in graph.nodes.items():
        lowered = workflow.nodes[node_id]
        assert set(lowered.reads) == set(node.reads)
        assert set(lowered.writes) == set(node.writes)


def test_the_kinds_map_to_the_ir_vocabulary():
    workflow = lowering.to_workflow(_state(), name=MODE)
    assert type(workflow.nodes["generate"]).__name__ == "FnNode"
    assert type(workflow.nodes["budget_check"]).__name__ == "GateNode"
    assert workflow.nodes["budget_check"].evaluator_type == "fn"
    assert workflow.start_node == "task_input"


def test_an_op_runs_through_the_runner_and_not_a_baked_path():
    workflow = lowering.to_workflow(_state(), name=MODE)
    command = workflow.nodes["generate"].command
    assert command.startswith(lowering.RUNNER)
    assert "refactory_packages.circle_packing.ops:generate" in command
    assert "/" not in command.split(lowering.RUNNER)[1], (
        "the command must not bake an absolute path; --python-bin supplies the PATH"
    )


def test_a_gate_carries_its_iteration_bound():
    workflow = lowering.to_workflow(_state(), name=MODE)
    assert workflow.nodes["budget_check"].max_iterations == 64


def test_the_ir_round_trips_through_json():
    """What the science bundle actually does: write a file, load it back."""
    workflow = lowering.to_workflow(_state(), name=MODE)
    payload = json.loads(json.dumps(workflow.to_dict(), default=str))
    again = type(workflow).from_dict(payload)
    assert sorted(again.nodes) == sorted(workflow.nodes)
    assert again.start_node == workflow.start_node


def test_an_agent_node_lowers_to_the_ir_agent_node():
    class WithAgent(lowering.Graph.__class__ if False else object):  # noqa: SIM108
        pass

    graph = Graph()
    graph.add(Node("ask", "agent", prompt_template="say hi",
                   writes=("answer.txt",), produces=("answer",)))
    state = {"version": 1, "graph": graph.to_state(), "knobs": {}, "ports": [], "memory": []}
    workflow = lowering.to_workflow(state, name="agent-mode")
    lowered = workflow.nodes["ask"]
    assert type(lowered).__name__ == "AgentNode"
    assert lowered.prompt_template == "say hi"
    assert lowered.role.value == "ceo"


def test_an_unknown_agent_role_is_refused_with_the_known_ones():
    graph = Graph()
    graph.add(Node("ask", "agent", prompt_template="hi", role="wizard"))
    state = {"version": 1, "graph": graph.to_state(), "knobs": {}, "ports": [], "memory": []}
    with pytest.raises(lowering.LoweringError, match="wizard"):
        lowering.to_workflow(state, name="bad-role")


# ── knobs, declarations, files ─────────────────────────────────────────────
def test_knobs_travel_in_the_command_environment_with_their_types():
    state = _state()
    env = lowering.knob_environment(state)
    values = json.loads(env[lowering.KNOBS_ENV])
    assert values["grid"] == 10
    assert values["order"] == "desc"
    assert isinstance(values["grid"], int), "a numeric knob must stay numeric"


def test_extra_environment_is_merged():
    env = lowering.knob_environment(_state(), extra={"REFACTORY_WORKDIR": "/tmp/x"})
    assert env["REFACTORY_WORKDIR"] == "/tmp/x"
    assert lowering.KNOBS_ENV in env


def test_the_ir_records_the_knob_values_it_cannot_type():
    """The IR's field is `str | float` and strict, so bools are projected."""
    state = _state()
    workflow = lowering.to_workflow(state, name=MODE)
    assert isinstance(workflow.knob_values["grid"], float)
    assert workflow.knob_values["order"] == "desc"
    assert set(workflow.knob_specs) == set(state["knobs"])


def test_declarations_are_written_for_the_runner(tmp_path):
    state = _state()
    path = lowering.write_declarations(state, tmp_path)
    assert path.exists()
    loaded = lowering.read_declarations(tmp_path)
    assert loaded["generate"]["writes"] == ["candidate.json"]
    assert loaded["exit"]["produces"], "the facts a node produces must reach the runner"


def test_the_manifest_mirrors_what_the_spine_passes():
    state = _state()
    manifest = lowering.node_manifest(state, "budget_check")
    assert manifest["type"] == "GateNode"
    assert manifest["reads"] == ["budget_state.json"]


def test_the_graph_is_written_where_the_bundle_loads_it(tmp_path):
    path, workflow = lowering.write_mode_graph(_state(), tmp_path, name="circle_packing")
    assert path.name == "circle_packing.graph.json"
    payload = json.loads(path.read_text())
    assert payload["start_node"] == "task_input"
    assert payload["nodes"]["generate"]["_type"] == "FnNode"


def test_a_seed_state_with_no_ports_lowers_without_them():
    state = _state()
    assert state["ports"] == []
    assert lowering.to_workflow(state, name=MODE).name == MODE


# ── check envelope ─────────────────────────────────────────────────────────
#
# The check step runs dependency installs, generate, setup and the check
# itself.  Its spine envelope must cover all of them, or the spine kills it.


def _check_gate_state(*, check_timeout_s: int = 180) -> dict:
    """A minimal state with one fn gate whose produces include repo_change's check facts."""
    from refactory_dsh.repo_change import CHECK_PRODUCES, CHECK_WRITES

    graph = Graph()
    graph.add(Node(
        "check", "gate", evaluator="somepackage.ops:check_artifact",
        knobs=("check_timeout_s",),
        writes=("check.txt", *CHECK_WRITES),
        produces=("validation", *CHECK_PRODUCES),
        max_iterations=4,
    ))
    return {
        "version": 1,
        "graph": graph.to_state(),
        "knobs": {"check_timeout_s": {"value": check_timeout_s, "spec": {"default": 180}}},
        "ports": [],
        "memory": [],
    }


def _check_op_state(*, check_timeout_s: int = 60) -> dict:
    """A minimal state with one op whose produces include repo_change's check facts."""
    from refactory_dsh.repo_change import CHECK_PRODUCES, CHECK_WRITES

    graph = Graph()
    graph.add(Node(
        "focused_check", "op", call="somepackage.ops:focused_check",
        knobs=("check_timeout_s",),
        writes=("focused-check.json", *CHECK_WRITES),
        produces=("focused_check", *CHECK_PRODUCES),
    ))
    return {
        "version": 1,
        "graph": graph.to_state(),
        "knobs": {"check_timeout_s": {"value": check_timeout_s, "spec": {"default": 60}}},
        "ports": [],
        "memory": [],
    }


def _fix_pack_state(*, check_timeout_s: int = 300) -> dict:
    """A minimal state with fix_pack's check gate that produces repo_change's check facts."""
    from refactory_dsh.repo_change import CHECK_PRODUCES, CHECK_WRITES

    graph = Graph()
    graph.add(Node(
        "check", "gate", evaluator="refactory_packages.fix_pack.ops:check",
        knobs=("attempts", "check_timeout_s"),
        writes=("feedback.txt", *CHECK_WRITES),
        produces=("feedback", "attempts_used", *CHECK_PRODUCES),
        max_iterations=5,
    ))
    return {
        "version": 1,
        "graph": graph.to_state(),
        "knobs": {
            "attempts": {"value": 3, "spec": {"default": 3}},
            "check_timeout_s": {"value": check_timeout_s, "spec": {"default": 300}},
        },
        "ports": [],
        "memory": [],
    }


def test_check_gate_envelope_covers_each_command_phase():
    """The check envelope covers each of its commands up to the backstop, in sequence."""
    from refactory_dsh.model import NODE_DISPATCH_OVERHEAD_S
    from refactory_dsh.sandbox import COMMAND_BACKSTOP_S

    expected = lowering.CHECK_COMMAND_PHASES * COMMAND_BACKSTOP_S + NODE_DISPATCH_OVERHEAD_S
    for timeout in (180, 600, 1500):
        state = _check_gate_state(check_timeout_s=timeout)
        workflow = lowering.to_workflow(state, name="design")
        lowered = workflow.nodes["check"]
        assert lowered.command_timeout_s == expected, (
            f"check_timeout_s={timeout}: expected {expected}, got {lowered.command_timeout_s}"
        )
        assert lowered.command_timeout_s > timeout, (
            "the envelope must exceed the check's own budget"
        )


def test_focused_check_op_gets_check_envelope():
    from refactory_dsh.model import NODE_DISPATCH_OVERHEAD_S
    from refactory_dsh.sandbox import COMMAND_BACKSTOP_S

    timeout = 60
    state = _check_op_state(check_timeout_s=timeout)
    workflow = lowering.to_workflow(state, name="design_fast")
    lowered = workflow.nodes["focused_check"]
    expected = lowering.CHECK_COMMAND_PHASES * COMMAND_BACKSTOP_S + NODE_DISPATCH_OVERHEAD_S
    assert lowered.command_timeout_s == expected
    assert lowered.command_timeout_s > timeout


def test_fix_pack_check_gate_gets_check_envelope():
    from refactory_dsh.model import NODE_DISPATCH_OVERHEAD_S
    from refactory_dsh.sandbox import COMMAND_BACKSTOP_S

    timeout = 300
    state = _fix_pack_state(check_timeout_s=timeout)
    workflow = lowering.to_workflow(state, name="fix_pack")
    lowered = workflow.nodes["check"]
    expected = lowering.CHECK_COMMAND_PHASES * COMMAND_BACKSTOP_S + NODE_DISPATCH_OVERHEAD_S
    assert lowered.command_timeout_s == expected
    assert lowered.command_timeout_s > timeout


def test_non_check_gate_gets_default_timeout():
    workflow = lowering.to_workflow(_state(), name=MODE)
    assert workflow.nodes["budget_check"].command_timeout_s == lowering.DEFAULT_COMMAND_TIMEOUT_S


def test_check_timeout_s_out_of_range_is_refused():
    for bad_value in (0, 100000):
        state = _check_gate_state(check_timeout_s=bad_value)
        with pytest.raises(lowering.LoweringError, match="check_timeout_s must be between 1 and 86400"):
            lowering.to_workflow(state, name="design")


@pytest.mark.parametrize("mode_cls, check_node_id", [
    ("design", "check"),
    ("design", "prepare_check"),
    ("design_fast", "focused_check"),
    ("make_pass", "check"),
])
def test_real_modes_get_check_envelope(mode_cls, check_node_id):
    """The real modes' check nodes get the backstop-based envelope.

    This test instantiates the actual mode classes — not synthetic graphs —
    so it catches regressions where a real mode's check node stops declaring
    the facts or knobs the predicate needs.
    """
    from refactory_dsh.design import DesignMode
    from refactory_dsh.fast import DesignFastMode
    from refactory_dsh.model import NODE_DISPATCH_OVERHEAD_S
    from refactory_dsh.sandbox import COMMAND_BACKSTOP_S
    from refactory_packages.fix_pack.mode import MakePass  # noqa: F811

    expected = lowering.CHECK_COMMAND_PHASES * COMMAND_BACKSTOP_S + NODE_DISPATCH_OVERHEAD_S

    classes = {"design": DesignMode, "design_fast": DesignFastMode, "make_pass": MakePass}
    mode = classes[mode_cls]()
    state = mode.state_dict()
    workflow = lowering.to_workflow(state, name=mode_cls)

    lowered_check = workflow.nodes[check_node_id]
    assert lowered_check.command_timeout_s == expected, (
        f"{mode_cls}'s {check_node_id}: expected {expected}, "
        f"got {lowered_check.command_timeout_s}"
    )

    lowered_mat = workflow.nodes["materialise"]
    assert lowered_mat.command_timeout_s == lowering.DEFAULT_COMMAND_TIMEOUT_S, (
        f"{mode_cls}'s materialise should get the default timeout, "
        f"not the check envelope (got {lowered_mat.command_timeout_s})"
    )


def test_op_without_check_produces_keeps_default_timeout():
    """An op without CHECK_PRODUCES gets the default timeout, not the check envelope."""
    graph = Graph()
    graph.add(Node("work", "op", call="refactory_dsh.fast_ops:focused_check",
                    produces=("focused_check", "output_path"),
                    writes=("focused-check.json",)))
    state = {
        "version": 1,
        "graph": graph.to_state(),
        "knobs": {"check_timeout_s": {"value": 60, "spec": {"default": 60}}},
        "ports": [],
        "memory": [],
    }
    wf = lowering.to_workflow(state, name="fast_no_artifact")
    assert wf.nodes["work"].command_timeout_s == lowering.DEFAULT_COMMAND_TIMEOUT_S, (
        "an op without CHECK_PRODUCES should get the default timeout, not the check envelope"
    )


# ── delivery envelope ──────────────────────────────────────────────────────
#
# The deliver node runs the merged check plus merge/regeneration overhead.
# Its spine envelope must cover all of them, or the spine kills it.


def _deliver_op_state(*, check_timeout_s: int = 180) -> dict:
    """A minimal state with both a check gate and a deliver op that declares check_timeout_s."""
    from refactory_dsh.repo_change import CHECK_PRODUCES, CHECK_WRITES

    graph = Graph()
    graph.add(Node(
        "check", "gate", evaluator="somepackage.ops:check_artifact",
        knobs=("check_timeout_s",),
        writes=("check.txt", *CHECK_WRITES),
        produces=("validation", *CHECK_PRODUCES),
        max_iterations=4,
    ))
    graph.add(Node(
        "deliver", "op", call="refactory_dsh.delivery:deliver_design",
        knobs=("check_timeout_s",),
        writes=("delivery.json", "pull-request.md"),
        produces=("delivery_result", "pull_request"),
    ))
    return {
        "version": 1,
        "graph": graph.to_state(),
        "knobs": {"check_timeout_s": {"value": check_timeout_s, "spec": {"default": 180}}},
        "ports": [],
        "memory": [],
    }


def test_deliver_node_gets_delivery_envelope():
    """The real DesignMode's deliver node gets a backstop-based command_timeout_s.
    It covers the merged check's commands and the merged tree's install and regeneration.
    """
    from refactory_dsh.design import DesignMode
    from refactory_dsh.model import NODE_DISPATCH_OVERHEAD_S
    from refactory_dsh.sandbox import COMMAND_BACKSTOP_S

    mode = DesignMode()
    state = mode.state_dict()
    workflow = lowering.to_workflow(state, name="design")

    expected = lowering.DELIVERY_COMMAND_PHASES * COMMAND_BACKSTOP_S + NODE_DISPATCH_OVERHEAD_S

    lowered_deliver = workflow.nodes["deliver"]
    assert lowered_deliver.command_timeout_s == expected, (
        f"deliver: expected {expected}, got {lowered_deliver.command_timeout_s}"
    )
    # The delivery runs the merged check and more, so its envelope exceeds the check's.
    lowered_check = workflow.nodes["check"]
    assert lowered_deliver.command_timeout_s > lowered_check.command_timeout_s, (
        f"deliver ({lowered_deliver.command_timeout_s}) must exceed "
        f"check ({lowered_check.command_timeout_s})"
    )


def test_deliver_timeout_exceeds_spine_default():
    """The delivery envelope far exceeds the spine's default 600 s (now backstop-based)."""
    from refactory_dsh.sandbox import COMMAND_BACKSTOP_S
    from refactory_dsh.model import NODE_DISPATCH_OVERHEAD_S

    state = _deliver_op_state(check_timeout_s=1800)
    workflow = lowering.to_workflow(state, name="design")
    lowered = workflow.nodes["deliver"]
    expected = lowering.DELIVERY_COMMAND_PHASES * COMMAND_BACKSTOP_S + NODE_DISPATCH_OVERHEAD_S
    assert lowered.command_timeout_s == expected
    assert lowered.command_timeout_s > 600, (
        f"delivery envelope {lowered.command_timeout_s} must exceed "
        f"the spine's default 600 s"
    )
    assert lowered.command_timeout_s > 10000, (
        f"the backstop-based envelope should be > 10000, "
        f"got {lowered.command_timeout_s}"
    )


def test_synthetic_deliver_op_gets_delivery_envelope():
    """A synthetic op under a different name that declares check_timeout_s gets
    the delivery envelope (backstop-based), not the spine's default.

    This tests the knob-declaration predicate, not a function name match:
    the node is named 'ship_it', not 'deliver', and its call is not
    'delivery:deliver'.
    """
    from refactory_dsh.repo_change import CHECK_PRODUCES, CHECK_WRITES
    from refactory_dsh.model import NODE_DISPATCH_OVERHEAD_S
    from refactory_dsh.sandbox import COMMAND_BACKSTOP_S

    graph = Graph()
    graph.add(Node(
        "check", "gate", evaluator="somepackage.ops:check_artifact",
        knobs=("check_timeout_s",),
        writes=("check.txt", *CHECK_WRITES),
        produces=("validation", *CHECK_PRODUCES),
        max_iterations=4,
    ))
    graph.add(Node(
        "ship_it", "op", call="custom_mode.ops:ship_it",
        knobs=("check_timeout_s",),
        writes=("delivery.json",),
        produces=("delivery_result",),
    ))
    state = {
        "version": 1,
        "graph": graph.to_state(),
        "knobs": {"check_timeout_s": {"value": 180, "spec": {"default": 180}}},
        "ports": [],
        "memory": [],
    }
    workflow = lowering.to_workflow(state, name="custom_mode")
    lowered = workflow.nodes["ship_it"]
    expected = lowering.DELIVERY_COMMAND_PHASES * COMMAND_BACKSTOP_S + NODE_DISPATCH_OVERHEAD_S
    assert lowered.command_timeout_s == expected, (
        f"ship_it: expected {expected}, got {lowered.command_timeout_s}"
    )


def test_deliver_envelope_covers_each_command_phase():
    """The delivery envelope covers its commands up to the backstop, whatever check_timeout_s is."""
    from refactory_dsh.model import NODE_DISPATCH_OVERHEAD_S
    from refactory_dsh.sandbox import COMMAND_BACKSTOP_S

    expected = lowering.DELIVERY_COMMAND_PHASES * COMMAND_BACKSTOP_S + NODE_DISPATCH_OVERHEAD_S
    for timeout in (180, 600, 1500):
        state = _deliver_op_state(check_timeout_s=timeout)
        workflow = lowering.to_workflow(state, name="design")
        lowered = workflow.nodes["deliver"]
        assert lowered.command_timeout_s == expected, (
            f"check_timeout_s={timeout}: expected {expected}, got {lowered.command_timeout_s}"
        )


# ── fidelity to refactory's IR ─────────────────────────────────────────────
#
# Issue #21 said not to invent a command string, because `FnNode.callable_name`
# already exists. It does exist — in refactory's own `FnNode`
# (`factory/workflow/primitives.py`). What the issue did not know is that DSH's
# spine does not model it: its `WorkflowNode` has `command` and no
# `callable_name`, and it executes the command. So a graph carrying only
# `callable_name` is a graph whose nodes never run. Both fields, and these hold it.


def test_an_op_node_names_its_callable_as_well_as_its_command(tmp_path):
    """The IR keeps the language's own field; the runtime keeps the one it reads."""
    from pathlib import Path as _Path
    from refactory_dsh import registry

    mode = registry.resolve(_Path("."), "circle_packing/adaptive")[1]()
    path, _workflow = lowering.write_mode_graph(
        mode.state_dict(), tmp_path, name="circle_packing"
    )
    written = json.loads(path.read_text())
    ops = [node for node in written["nodes"].values() if node["_type"] == "FnNode"]
    assert ops, "the mode lowered to no op nodes"
    for node in ops:
        assert node.get("callable_name"), (
            f"FnNode {node['id']} drops refactory's own way of naming what it runs"
        )
        assert node.get("command"), (
            f"FnNode {node['id']} has no command, and DSH's spine executes the "
            "command — this node would never run"
        )


def test_every_declared_callable_resolves(tmp_path):
    """`callable_name` is a claim a reader will try to import."""
    from pathlib import Path as _Path
    from refactory_dsh import registry
    from refactory_dsh.nn.resolve import resolve as resolve_target

    mode = registry.resolve(_Path("."), "circle_packing/adaptive")[1]()
    path, _workflow = lowering.write_mode_graph(
        mode.state_dict(), tmp_path, name="circle_packing"
    )
    for node in json.loads(path.read_text())["nodes"].values():
        target = node.get("callable_name")
        if target:
            assert callable(resolve_target(target)), f"{target} does not resolve"


# ── fork-shape validation ─────────────────────────────────────────────────


def _fork_graph(a_writes, a_reads, b_writes, b_reads):
    """A minimal fork graph with two branches, each with declared writes and reads."""
    graph = Graph()
    graph.add(Node("start", "op", call="loop_ops:noop"))
    graph.add(Node("fork", "fork", targets=("a", "b")))
    graph.add(Node("a", "op", call="loop_ops:noop",
                    writes=tuple(a_writes), reads=tuple(a_reads)))
    graph.add(Node("b", "op", call="loop_ops:noop",
                    writes=tuple(b_writes), reads=tuple(b_reads)))
    graph.add(Node("join", "join", sources=("a", "b")))
    graph.add(Node("end", "op", call="loop_ops:noop"))
    graph.connect("start", "fork")
    graph.connect("fork", "join")
    graph.connect("a", "join")
    graph.connect("b", "join")
    graph.connect("join", "end")
    return graph


def test_fork_directory_containment_refused():
    """Lowering refuses a fork where branch a writes 'out' and branch b reads 'out/x.txt'
    (directory containment overlap), matching the walker's _overlap check."""
    graph = _fork_graph(a_writes=["out"], a_reads=[], b_writes=[], b_reads=["out/x.txt"])
    state = {"graph": graph.to_state(), "knobs": {}}
    with pytest.raises(LoweringError, match="conflicting declared file access"):
        lowering.to_workflow(state)


def test_fork_refactory_write_refused():
    """Lowering refuses a fork branch that writes inside .refactory."""
    graph = _fork_graph(a_writes=[".refactory/foo"], a_reads=[], b_writes=[], b_reads=[])
    state = {"graph": graph.to_state(), "knobs": {}}
    with pytest.raises(LoweringError, match="executor metadata as output"):
        lowering.to_workflow(state)


def _sibling_fact_graph(*, nested: bool) -> Graph:
    """Branch ``a`` produces ``finding``; branch ``b``'s prompt reads it. With ``nested``,
    ``a``'s producer sits inside a fork nested in that branch."""
    graph = Graph()
    graph.add(Node("start", "op", call="loop_ops:noop"))
    graph.add(Node("fork", "fork", targets=("a", "b")))
    graph.connect("start", "fork")
    if nested:
        graph.add(Node("a", "fork", targets=("a1", "a2")))
        graph.add(Node("a1", "op", call="loop_ops:noop", produces=("finding",)))
        graph.add(Node("a2", "op", call="loop_ops:noop"))
        graph.add(Node("a_join", "join", sources=("a1", "a2")))
        graph.connect("a", "a_join")
        graph.connect("a1", "a_join")
        graph.connect("a2", "a_join")
        last = "a_join"
    else:
        graph.add(Node("a", "op", call="loop_ops:noop", produces=("finding",)))
        last = "a"
    graph.add(Node("b", "agent", prompt_template="Review {{finding}}", writes=("b.md",)))
    graph.add(Node("join", "join", sources=(last, "b")))
    graph.connect("fork", "join")
    graph.connect(last, "join")
    graph.connect("b", "join")
    return graph


@pytest.mark.parametrize("nested", [False, True])
def test_fork_branch_prompt_reading_a_siblings_fact_refused(nested):
    """Lowering refuses a branch whose prompt reads a fact a sibling branch produces -- the
    branches run at once, so the fact is not there yet -- as the walker's fork does, also
    when the sibling produces it inside a nested fork."""
    state = {"graph": _sibling_fact_graph(nested=nested).to_state(), "knobs": {}}
    with pytest.raises(LoweringError, match="a branch prompt depends on a sibling's facts"):
        lowering.to_workflow(state)


def test_design_lowers_the_sizer_and_widening():
    """The change sizer, its fork and the widening gate lower for the spine as the walker runs
    them: an optional sizer with no tool policy or retry, ops with no required reads, and a
    gate whose one reloop goes back to research_director."""
    from refactory_dsh.design import DesignMode
    from refactory_dsh.ir import GateNode

    state = DesignMode().state_dict()
    workflow = lowering.to_workflow(state)
    widen = workflow.nodes["widen_research"]
    assert isinstance(widen, GateNode) and widen.evaluator_type == "fn"
    assert widen.evaluator_command.endswith("refactory_dsh.design_ops:widen_research")
    assert widen.max_iterations == 1
    assert state["graph"]["nodes"]["widen_research"]["on_exhausted"] == "continue"
    assert {(e.target, e.condition) for e in workflow.edges if e.source == "widen_research"} == {
        ("research_director", "reloop"), ("pitfalls_researcher", "proceed")}
    sizer = workflow.nodes["size_change"]
    assert sizer.tool_policy is None and sizer.retry is None and sizer.timeout == 600
    declared = lowering.node_declarations(state)
    assert declared["size_change"].get("optional") is True
    for op in ("clear_sizing", "presize_scale"):
        assert not declared[op].get("required_reads"), op
    # Every file the sizing ops and the widening gate touch is declared (a deletion or a
    # move included), so the lowered contract shows what they do.
    # In the order the node declares them, which is the order its op is handed them.
    assert declared["presize_scale"]["reads"] == ["sizing.json", "reviews/size_change-missing.txt"]
    assert sorted(state["graph"]["nodes"]["clear_sizing"]["writes"]) == [
        "reviews/size_change-missing.txt", "sizing.json"]
    assert set(state["graph"]["nodes"]["widen_research"]["writes"]) == {
        "research-review.txt", "research-lean/", "research-plan.json", "research/"}
    assert set(state["graph"]["nodes"]["widen_research"]["reads"]) == {
        "research-plan.json", "research/"}
    agents = [node for node, entry in declared.items() if entry["kind"] == "agent"]
    assert [node for node in agents if "sizing.json" in declared[node]["reads"]] == []


def test_an_op_envelope_never_fires_before_its_commands_own_limits(monkeypatch):
    """A check op runs its install, generate, setup, check and base commands one after
    another, each allowed up to the backstop while it prints; the lowered envelope covers
    them all, on both runtimes (the walker reads the same ``command_timeout_s``)."""
    from refactory_dsh import sandbox
    from refactory_dsh.design import DesignMode
    from refactory_dsh.model import NODE_DISPATCH_OVERHEAD_S

    monkeypatch.setattr(sandbox, "COMMAND_BACKSTOP_S", 1000)
    workflow = lowering.to_workflow(DesignMode().state_dict(), name="design")
    for node_id in ("prepare_check", "check", "gate_check"):
        envelope = workflow.nodes[node_id].command_timeout_s
        # Install, generate, setup and the check alone are four commands in sequence.
        assert envelope >= 4 * 1000 + NODE_DISPATCH_OVERHEAD_S, (node_id, envelope)
        assert envelope == lowering.CHECK_COMMAND_PHASES * 1000 + NODE_DISPATCH_OVERHEAD_S
    deliver = workflow.nodes["deliver"].command_timeout_s
    assert deliver == lowering.DELIVERY_COMMAND_PHASES * 1000 + NODE_DISPATCH_OVERHEAD_S
    assert deliver > workflow.nodes["check"].command_timeout_s
